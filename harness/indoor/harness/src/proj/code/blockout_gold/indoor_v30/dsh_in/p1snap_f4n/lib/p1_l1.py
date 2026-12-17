"""L1 perception base (local_p1). Input: base/ (p1_l0) + structure_mesh.py (plane fit, per-triangle structure label) + seg_gpu.py
(Mask2Former COCO panoptic of EVERY frame + metric mesh depth rendered into every GT camera).
Builds 3-D instances with category + frame numbers on the static metric mesh (GT twin / scan / fused, see the pkg SOURCES.md):
  1. candidate triangles = non-structure, centre > floor + 3 cm; 5 cm voxels.
  2. each voxel: visibility-checked panoptic hits over all frames (|z - mesh depth| < 5 cm + 3 %) -> (frame, segment id, label); person
     pixels are occluders (people are dynamic, built by L4); label = majority vote; unseen voxels take a seen neighbour's label (<=0.5 m).
  3. connected components within one label (as the old start) and THEN instance split: in the frames that see >= 50 % of the component,
     count the panoptic instances (same label) that each cover >= 15 % of its visible voxels; if >= 2 instances in >= 40 % of those frames
     (and >= 3 frames), seed with the best such frame and give every voxel to the nearest seed voxel (rows of chairs / benches stay apart).
  4. dynamic split: people -> dynamic (L4); ADT: GT objects that move in the window (objects_gt moved_in_window_m) -> dyn_tracks.json.
     Scan datasets (EgoBody / LaMAR) only have a static mesh, so moved furniture cannot be seen in the mesh (listed as limitation).
Outputs base/{points_inst.npz, instances.json, dyn_tracks.json, floor_candidates.json}.   usage: python p1_l1.py SID"""
import sys, os, time, json, numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from collections import Counter, defaultdict
from tcommon import *
VS = 0.05; NL = 134
GEO_OK = {"cabinet", "counter", "couch", "bench", "refrigerator", "oven", "sink", "bed"}   # layered classes (shelf, table, curtain) are never cut by height
ID2L = {int(k): v for k, v in json.load(open(f"{P}/ckpt/m2f_coco_panoptic/config.json"))["id2label"].items()}
STRUCT = ("wall", "floor", "ceiling", "window", "door", "rug", "mirror", "building", "sky", "roof", "house", "pavement", "road", "light", "banner")
REN = {"tv": "television", "table-merged": "table", "cabinet-merged": "cabinet"}


def lname(i):
    n = ID2L.get(int(i), "?"); return REN.get(n, n)


def _gaps(vals, w, gap):
    """class index per value: valleys of the run-size weighted 5 cm histogram between two modes (each >= 8 % of the mass) whose minimum is
    < 15 % of the smaller peak and that lie >= gap apart"""
    w = np.ones(len(vals)) if w is None else w
    if np.ptp(vals) < gap:
        return np.zeros(len(vals), int)
    b = np.arange(vals.min() - 0.05, vals.max() + 0.1, 0.05); h, _ = np.histogram(vals, b, weights=w); hs = ndi.uniform_filter1d(h.astype(float), 3)
    tot = h.sum(); pk = [i for i in range(len(hs)) if hs[i] > 0 and (i == 0 or hs[i] >= hs[i - 1]) and (i == len(hs) - 1 or hs[i] > hs[i + 1])]
    pk = [i for i in pk if h[max(0, i - 2):i + 3].sum() >= 0.08 * tot]
    cuts = []
    for i, j in zip(pk[:-1], pk[1:]):
        if (j - i) * 0.05 < gap: continue
        k = i + int(np.argmin(hs[i:j + 1]))
        if hs[k] < 0.15 * min(hs[i], hs[j]):
            cuts.append(b[k] + 0.025)
    return np.searchsorted(np.array(cuts), vals) if cuts else np.zeros(len(vals), int)


def profile_split(kv, min_big=40):
    """geometric split of one connected component (voxel int coords kv, Nx3): per top-view column the voxel runs separated by >= 0.15 m gaps;
    runs grouped by their bottom height (gaps >= 0.25 m: counter vs wall cabinet above it) and then by their top height (gaps >= 0.40 m:
    counter vs tall fridge column); 26-connected regions of one group = parts; parts < min_big voxels go to the nearest big part.
    Returns a part index per voxel (all 0 = no split)."""
    n = len(kv); lo = kv.min(0); g = kv - lo
    order = np.lexsort((g[:, 2], g[:, 1], g[:, 0])); gs = g[order]
    col = gs[:, 0] * 100000 + gs[:, 1]; newrun = np.r_[True, (col[1:] != col[:-1]) | (gs[1:, 2] - gs[:-1, 2] > 3)]
    rid = np.cumsum(newrun) - 1; nr = rid[-1] + 1
    zlo = np.full(nr, 10 ** 6); zhi = np.full(nr, -1); np.minimum.at(zlo, rid, gs[:, 2]); np.maximum.at(zhi, rid, gs[:, 2])
    rs = np.bincount(rid, minlength=nr).astype(float); clo = _gaps(zlo * VS, rs, 0.25); cls = np.zeros(nr, int)
    for c in np.unique(clo):
        m = clo == c; chi = _gaps(zhi[m] * VS, rs[m], 0.40); cls[m] = c * 100 + chi
    vcls = np.empty(n, int); vcls[order] = cls[rid]
    shp = g.max(0) + 1; part = np.full(n, -1); npart = 0; sizes = []
    for c in np.unique(vcls):
        m = vcls == c; gm = np.zeros(shp, bool); gm[tuple(g[m].T)] = True
        lb, k = ndi.label(gm, structure=np.ones((3, 3, 3))); q = lb[tuple(g[m].T)]
        idx = np.nonzero(m)[0]
        for j in range(1, k + 1):
            part[idx[q == j]] = npart; sizes.append(int((q == j).sum())); npart += 1
    sizes = np.array(sizes); big = np.nonzero(sizes >= min_big)[0]
    if len(big) < 2:
        return np.zeros(n, int)
    isb = np.isin(part, big); _, nn = cKDTree(g[isb]).query(g[~isb]); part[~isb] = part[isb][nn]
    remap = {b: i for i, b in enumerate(big)}
    return np.array([remap[p_] for p_ in part])


def _max_rect(m):
    """largest all-True axis-aligned rectangle in a 2-D bool mask -> (area, r0, r1, c0, c1) inclusive"""
    h = np.zeros(m.shape[1], int); best = (0, 0, 0, 0, 0)
    for r in range(m.shape[0]):
        h = np.where(m[r], h + 1, 0); st = []
        for c in range(len(h) + 1):
            cur = h[c] if c < len(h) else 0; start = c
            while st and st[-1][1] >= cur:
                s0, hh = st.pop(); a = hh * (c - s0)
                if a > best[0]: best = (a, r - hh + 1, r, s0, c - 1)
                start = s0
            st.append((start, cur))
    return best


def mar_frame(xy):
    """2x2 rotation whose first column is the long side of the minimum-area rectangle of the points (edge-aligned for L / U shapes,
    where the PCA axis runs diagonally and the box fills the empty corner, e.g. ego_kitchen counter, nym_Loc32 sectional sofa)"""
    import cv2
    if os.environ.get("P1_FRAME", "pca") == "pca":   # default PCA (A/B: mar frame raised ego_kitchen err_c 0.154 -> 0.218); P1_FRAME=mar to test
        w_, E = np.linalg.eigh(np.cov(np.asarray(xy, float).T)); return E[:, ::-1]
    (cx, cy), (w, h), a = cv2.minAreaRect(np.ascontiguousarray(xy, np.float32)); a = np.deg2rad(a) + (np.pi / 2 if w < h else 0.0)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def footprint_split(X, res=0.05, min_fill=0.6, min_part=0.15):
    """L-/U-shaped runs (kitchen counters, desk rows): top-view footprint in the instance's own PCA frame; if the occupied share of its
    bounding rectangle is < min_fill, peel off the largest inscribed rectangle again and again (each >= min_part of the points);
    the rest goes to the nearest rectangle.  Returns part index per point (all 0 = no split)."""
    xy = X[:, :2] - X[:, :2].mean(0); E = mar_frame(xy); q = xy @ E      # min-area-rect frame (PCA of an L is diagonal)
    ij = np.floor((q - q.min(0)) / res).astype(int); m = np.zeros(ij.max(0) + 1, bool); m[ij[:, 0], ij[:, 1]] = True
    m = ndi.binary_closing(m, np.ones((3, 3)), border_value=0) | m
    if m.mean() >= min_fill or max(m.shape) * res < 1.2:
        return np.zeros(len(X), int)
    lab = np.full(len(X), -1); left = m.copy(); k = 0
    while k < 4:
        a, r0, r1, c0, c1 = _max_rect(left)
        inr = (ij[:, 0] >= r0) & (ij[:, 0] <= r1) & (ij[:, 1] >= c0) & (ij[:, 1] <= c1) & (lab < 0)
        if a == 0 or inr.sum() < min_part * len(X): break
        lab[inr] = k; k += 1; left[r0:r1 + 1, c0:c1 + 1] = False
        if (lab < 0).sum() < min_part * len(X): break
    if k < 2:
        return np.zeros(len(X), int)
    un = lab < 0
    if un.any():
        _, nn = cKDTree(q[~un]).query(q[un]); lab[un] = lab[~un][nn]
    return lab


def main(sid):
    t0 = time.time(); cm = cams(sid); N = len(cm["frames"]); H, W = cm["height"], cm["width"]
    st = jload(f"{sd(sid)}/structure.json"); fz = st["info"]["floor_z"]
    V, F = load_mesh(sid); lab = np.load(f"{sd(sid)}/struct_trilabel.npy"); cen = V[F].mean(1)
    if len(lab) < len(F): lab = np.concatenate([lab, np.zeros(len(F) - len(lab), lab.dtype)])     # estfill cubes (p1_estfill.py): non-structure
    cand = np.nonzero((lab == 0) & (cen[:, 2] > fz + 0.03))[0]
    k = np.floor(cen[cand] / VS).astype(np.int64); lo = k.min(0); shp = k.max(0) - lo + 1
    flat = np.ravel_multi_index(tuple((k - lo).T), shp); uv_, tvox = np.unique(flat, return_inverse=True); nv = len(uv_)
    vc_ = np.zeros((nv, 3)); np.add.at(vc_, tvox, cen[cand]); vc_ /= np.bincount(tvox, minlength=nv)[:, None]
    D = np.load(f"{sd(sid)}/obj_work/mesh_depth.npz")["d"]
    fe = f"{sd(sid)}/obj_work/estfill_depth.npz"
    if os.path.exists(fe) and os.environ.get("P1_ESTFILL", "0") == "1" and os.path.exists(f"{sd(sid)}/estfill.npz"):    # visibility incl. the estfill cubes
        Df = np.load(fe)["d"]
        if Df.shape == D.shape: D = np.where((Df > 0) & ((D <= 0) | (Df < D)), Df, D)
    pan = np.load(f"{sd(sid)}/obj_work/pan.npz")["pan"]; segs = jload(f"{sd(sid)}/obj_work/pan_segments.json")
    votes = np.zeros((nv, NL), np.int32); nfr = np.zeros(nv, np.int32); ff = np.full(nv, 10 ** 6); lf = np.full(nv, -1)
    hv, hf, hs, hl = [], [], [], []
    for f in range(N):
        K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"]))
        pc = vc_ @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]; ok = z > 0.1
        u = np.full(nv, -1); v = np.full(nv, -1)
        u[ok] = np.floor(pc[ok, 0] / z[ok] * K[0, 0] + K[0, 2]).astype(int); v[ok] = np.floor(pc[ok, 1] / z[ok] * K[1, 1] + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ii = np.nonzero(ok)[0]; d = D[f][v[ii], u[ii]].astype(np.float32)
        ii = ii[(d > 0) & (np.abs(z[ii] - d) < 0.05 + 0.03 * d)]
        lut = np.full(65536, NL - 1, np.int32)
        for s_ in segs[f]:
            lut[s_["id"]] = s_["label"]
        sid_px = pan[f][v[ii], u[ii]].astype(np.int32); L = lut[sid_px]
        np.add.at(votes, (ii, L), 1); nfr[ii] += 1; ff[ii] = np.minimum(ff[ii], f); lf[ii] = np.maximum(lf[ii], f)
        m = (L != 0) & (L != NL - 1)
        hv.append(ii[m]); hf.append(np.full(m.sum(), f, np.int32)); hs.append(sid_px[m]); hl.append(L[m])
    hv = np.concatenate(hv); hf = np.concatenate(hf); hs = np.concatenate(hs); hl = np.concatenate(hl)
    votes[:, 0] = 0; votes[:, NL - 1] = 0
    seen = votes.sum(1) >= 2; vlab = np.where(seen, votes.argmax(1), -1)
    isS = np.array([lname(i).startswith(STRUCT) for i in range(NL)])
    g = np.zeros(shp, np.int32) - 2; g.ravel()[uv_] = vlab
    for _ in range(10):
        un = g == -1
        if not un.any(): break
        best = np.full(shp, -1, np.int32)
        for ax in range(3):
            for sh in (-1, 1):
                r = np.roll(g, sh, axis=ax); m = un & (best < 0) & (r >= 0); best[m] = r[m]
        g[un & (best >= 0)] = best[un & (best >= 0)]
    vlab = g.ravel()[uv_]
    inst = np.full(nv, -1, np.int32); rows = []; skipped = []; nsplit = 0; nsplit_geo = [0]
    order = np.argsort(hv, kind="stable"); hv_s = hv[order]; starts = np.searchsorted(hv_s, np.arange(nv + 1))
    def hits_of(vs):
        idx = np.concatenate([order[starts[i]:starts[i + 1]] for i in vs]) if len(vs) else np.zeros(0, int)
        return idx
    for L_ in np.unique(vlab):
        if L_ < 0 or isS[L_]:
            skipped.append(dict(label=("unseen" if L_ < 0 else lname(L_)), n_vox=int((vlab == L_).sum()), reason="not seen" if L_ < 0 else "structure leftover")); continue
        gm = np.zeros(shp, bool); gm.ravel()[uv_[vlab == L_]] = True
        lb, n = ndi.label(gm, structure=np.ones((3, 3, 3))); vq = lb.ravel()[uv_]
        for q in range(1, n + 1):
            vs = np.nonzero(vq == q)[0]
            parts = [vs]; split_info = None
            if L_ < 80 and len(vs) >= 20:          # thing class -> instance split
                hi_ = hits_of(vs); hi_ = hi_[hl[hi_] == L_]
                if len(hi_):
                    fr_ = hf[hi_]; sg_ = hs[hi_]; vv_ = hv[hi_]
                    kf = {}; nvis = Counter(fr_.tolist())
                    for f in nvis:
                        if nvis[f] < 0.3 * len(vs):
                            continue
                        m = fr_ == f; c = Counter(sg_[m].tolist()); tot = m.sum()
                        sig = [s for s, cnt in c.items() if cnt >= max(15, 0.15 * tot)]
                        kf[f] = sig
                    if len(kf) >= 3:
                        ks = np.array([len(s) for s in kf.values()]); share = (ks >= 2).mean()
                        if share >= 0.4:
                            kk = int(np.median(ks[ks >= 2])); cands = [f for f, s in kf.items() if len(s) == kk] or [f for f, s in kf.items() if len(s) >= 2]
                            fb = max(cands, key=lambda f: nvis[f]); m = fr_ == fb
                            seeds = [(vv_[m & (sg_ == s)]) for s in kf[fb]]
                            seeds = [np.unique(s) for s in seeds if len(np.unique(s)) >= 5]
                            if len(seeds) >= 2:
                                sp = np.concatenate(seeds); sl = np.concatenate([np.full(len(s), j) for j, s in enumerate(seeds)])
                                _, nn = cKDTree(vc_[sp]).query(vc_[vs]); asg = sl[nn]
                                pp = [vs[asg == j] for j in range(len(seeds))]
                                if all(len(p_) >= 8 for p_ in pp):
                                    parts = pp; nsplit += 1
                                    split_info = dict(frame=int(fb), k=len(seeds), share=round(float(share), 2), n_frames=len(kf))
            parts2 = []; psplit = 0
            for p_ in parts:
                X_ = vc_[p_]; ex_ = X_.max(0) - X_.min(0)
                if lname(L_) in GEO_OK and len(p_) >= 80 and (max(ex_[0], ex_[1]) > 1.0 or ex_[2] > 1.2):
                    kv = np.stack(np.unravel_index(uv_[p_], shp), 1); pi = profile_split(kv)
                    if pi.max() > 0:
                        psplit += 1; parts2 += [p_[pi == j] for j in range(pi.max() + 1)]; continue
                parts2.append(p_)
            parts3 = []
            for p_ in parts2:
                if lname(L_) in GEO_OK | {"table", "dining table", "desk"} and len(p_) >= 80:
                    fi = footprint_split(vc_[p_])
                    if fi.max() > 0:
                        psplit += 1; parts3 += [p_[fi == j] for j in range(fi.max() + 1)]; continue
                parts3.append(p_)
            parts2 = parts3
            if psplit:
                nsplit_geo[0] += 1
                split_info = dict(split_info or {}, geo_parts=len(parts2))
            parts = parts2
            for p_ in parts:
                tv_ = int(votes[p_].sum()); nf_ = int(nfr[p_].max())
                iid = len(rows); inst[p_] = iid
                X = vc_[p_]; e = np.sort(X.max(0) - X.min(0))
                rows.append(dict(iid=iid, label=lname(L_), label_id=int(L_), n_vox=int(len(p_)), votes=tv_, max_vis_frames=nf_,
                                 frames=[int(ff[p_].min()), int(lf[p_].max())], ext=np.round(X.max(0) - X.min(0), 3).tolist(),
                                 center=np.round((X.max(0) + X.min(0)) / 2, 3).tolist(), split=split_info, comp_vox=int(len(vs))))
    np.savez_compressed(f"{sd(sid)}/points_inst.npz", xyz=vc_.astype(np.float32), label=vlab.astype(np.int16), inst=inst, nfr=nfr.astype(np.int16),
                        first=np.minimum(ff, 9999).astype(np.int16), last=lf.astype(np.int16), tri=cand, tvox=tvox.astype(np.int32))
    jdump(dict(n_vox=int(nv), n_inst=len(rows), n_split_comps=nsplit, n_geo_split=nsplit_geo[0], instances=rows, skipped=skipped, wall_s=round(time.time() - t0, 1)), f"{sd(sid)}/instances.json")
    dyn = dict(humans="L4 (truth / repaired PromptHMR layers)", objects=[])
    og = f"{pkg(sid)}/materials/labels/objects_gt.json"
    if os.path.exists(og):
        for o in jload(og)["objects"]:
            if o.get("motion_type") != "static" and float(o.get("moved_in_window_m", 0) or 0) > 0.05:
                dyn["objects"].append(dict(id=o["id"], category=o["category"], moved_m=o["moved_in_window_m"], frames_in_view=o.get("frames_in_view")))
    else:
        dyn["limitation"] = "static scan mesh only: moved furniture not observable from the mesh"
    jdump(dyn, f"{sd(sid)}/dyn_tracks.json")
    info = st["info"]
    jdump(dict(floor_z=info.get("floor_z"), ceil_z=info.get("ceil_z"), ceil_heights=info.get("ceil_heights"), room_h=info.get("room_h"),
               floors=[e["id"] for e in st["entities"] if e["class"] == "floor"]), f"{sd(sid)}/floor_candidates.json")
    print(sid, "L1 vox", nv, "inst", len(rows), "split comps", nsplit, "geo split", nsplit_geo[0], "dyn objs", len(dyn["objects"]), round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
