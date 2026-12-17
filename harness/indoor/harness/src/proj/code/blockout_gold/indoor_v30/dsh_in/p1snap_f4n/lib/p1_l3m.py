"""L3 static objects, MESH ROUTE (local_p1, f round; LaMAR + EgoBody).  Replaces the L1-voxel instances of p1_l3.py for these two datasets
(the gold approach on LaMAR / EgoBody: cut the scan / laser mesh into pieces, decide the class by looking at the photos, fit a template whose
position / size come from the mesh).
  1. candidate triangles = scan triangles not on a fitted floor / ceiling / wall plane (struct_trilabel 0), centre > floor + 3 cm, surface-sampled
     (1.5 cm) into 3 cm voxels; 26-connected components of the voxels (no panoptic label used for the cut -> a desk row and its monitors, or two
     benches 5 cm apart, are no longer joined / split by a 2-D label).
  2. support-surface cut: every up-facing level of a component (area >= 0.06 m2, >= 15 cm above the floor; desk / counter / seat / shelf top) gets
     a 4.5 cm slab above it removed inside its footprint; a piece that falls off and stands INSIDE the eroded footprint (>= 70 % of its base
     cells) is a separate object (monitor, keyboard, coffee machine); pieces on the edge (chair back, cabinet side) are joined back.
  3. side-touching objects: footprint split (L / U runs) + top-height split (p1_split.split_pieces) for pieces with a side > 1.2 m.
  4. visibility (|z - mesh depth| < 5 cm + 3 %, every 2nd frame): >= 50 visible voxel hits and >= 3 frames, else not built (outside the video).
  5. class: one image with the piece outlined in 3 photos (most-visible frames, >= 15 frames apart) -> qwen3.8 judge + qwen3-vl-30b checker.
     Both name the same object class -> built.  Both structure / nothing -> not built.  Disagreement: large piece (side >= 1.2 m or >= 0.3 m3)
     -> NOT built (logged); small piece -> the answer that the Mask2Former vote of the piece supports, else other_object if both said 'an object'.
  6. template: p1_l3.CH map (gold-style templates, W228), objects_video.work fitter; frame = top-view PCA of the piece, snapped to the building
     axis (structure dirs) only when the snapped box is not larger than 3 % (mesh supports it); W227 oversize at the source as in p1_l3.
Outputs l3_objects.json (route 'mesh ...'), l3_vlm.json, base/points_inst_m.npz (voxel xyz / piece / tri / tvox, read by p1_regen), l3_crops/.
usage: python p1_l3m.py SID [nproc]"""
import sys, os, time, json, numpy as np, cv2
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from scipy import ndimage as ndi
from tcommon import *
from objects_video import work
from p1_split import split_pieces, fit_job, cut_to_cap
from p1_l3 import CH, STRUCTW, CHOICES, M2F, canon
import p1_w227 as W227
import vlm
import p1_holo as HOLO
VS = 0.03
STRUCT_M2F = ("wall", "floor", "ceiling", "window", "door", "rug", "mirror", "building", "sky", "roof", "house", "pavement", "road", "light", "banner")
ID2L = {int(k): v for k, v in json.load(open(f"{P}/ckpt/m2f_coco_panoptic/config.json"))["id2label"].items()}
PROMPT3 = ("The three photos show the SAME object from different viewpoints, outlined in green in each photo. What is it? Answer with exactly "
           "one item from this list and nothing else: " + ", ".join(CHOICES) + ". If the outline is mostly on a wall, floor, ceiling, door or window "
           "(not a separate object), answer that word.")

# the 'both an object, classes differ' fallback is asked once more with an OBJECT-ONLY list (no structure words), so a
# separate object lands on a concrete class where the two judges can agree; still split -> other_object
PROMPT_OBJ = ("The three photos show the SAME separate object from different viewpoints, outlined in green in each photo. What object is it? "
              "Answer with exactly one item from this list and nothing else: " + ", ".join(CH) + ".")


def sample_tris(V, F, idx, step=0.015):
    A = V[F[idx, 0]]; B = V[F[idx, 1]]; C = V[F[idx, 2]]; ar = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    n = np.clip(np.ceil(ar / step ** 2), 1, 400).astype(int); rep = np.repeat(np.arange(len(idx)), n); rng = np.random.default_rng(0)
    r1 = np.sqrt(rng.random(len(rep))); r2 = rng.random(len(rep))
    X = (1 - r1)[:, None] * A[rep] + (r1 * (1 - r2))[:, None] * B[rep] + (r1 * r2)[:, None] * C[rep]
    return np.concatenate([X, (A + B + C) / 3]), np.concatenate([rep, np.arange(len(idx))])


BAND_C, BAND_W, BAND_CZ = 0.35, 0.07, 1.8     # ceiling band: within 35 cm below the local scan ceiling and > 1.8 m above the floor; wall band: 7 cm


def bands(G, lo, V, F, lab, fz):
    """voxel masks of the ceiling band (below the local ceiling surface, struct_trilabel 2, per 3 cm column; columns without ceiling take the
    nearest ceiling column within 1.5 m) and the wall band (within 7 cm of a wall surface, struct_trilabel 3)"""
    from scipy.spatial import cKDTree
    occ = np.argwhere(G); xyz = ((occ + lo) + 0.5) * VS; bc = np.zeros(G.shape, bool); bw = np.zeros(G.shape, bool)
    ci = np.nonzero(lab == 2)[0]
    if len(ci):
        Xc, _ = sample_tris(V, F, ci, step=0.05); kc = np.floor(Xc / VS).astype(np.int64) - lo
        ok = (kc[:, 0] >= 0) & (kc[:, 1] >= 0) & (kc[:, 0] < G.shape[0]) & (kc[:, 1] < G.shape[1]); kc, Xc = kc[ok], Xc[ok]
        cz = np.full(G.shape[:2], np.inf); np.minimum.at(cz, (kc[:, 0], kc[:, 1]), Xc[:, 2])
        miss = ~np.isfinite(cz)
        if (~miss).any():
            d, (ix, iy) = ndi.distance_transform_edt(miss, return_indices=True); cz = cz[ix, iy]; cz[d * VS > 1.5] = np.inf
            zc = cz[occ[:, 0], occ[:, 1]]; m = (xyz[:, 2] > zc - BAND_C) & (xyz[:, 2] > fz + BAND_CZ)
            bc[tuple(occ[m].T)] = True
    wi = np.nonzero(lab == 3)[0]
    if len(wi):
        Xw, _ = sample_tris(V, F, wi, step=0.04); tw = cKDTree(Xw); d, _ = tw.query(xyz, distance_upper_bound=BAND_W)
        bw[tuple(occ[np.isfinite(d)].T)] = True
    return bc, bw & ~bc


def support_cut(G, comp, k, up_ij, up_z, up_a, fz, lo):
    """component k of the label grid comp: list of (level z, footprint mask) of its up-facing levels"""
    sel = up_ij[:, 3] == k
    if not sel.any(): return []
    z = up_z[sel]; a = up_a[sel]; ij = up_ij[sel, :2]
    hb = np.floor((z - fz) / 0.02).astype(int); hb[hb < 0] = 0; h = np.bincount(hb, weights=a); out = []
    for b in np.argsort(-h):
        if h[b] < 0.06: break
        zb = fz + (b + 0.5) * 0.02
        if zb < fz + 0.15 or any(abs(zb - q[0]) < 0.06 for q in out): continue
        m = np.abs(z - zb) < 0.025; fp = set(map(tuple, ij[m])); out.append((zb, fp))
    return out


def label_split(vs, xyz, vlab, occ, min_share=0.15, min_n=60):
    """a geometric piece whose seen voxels carry >= 2 Mask2Former OBJECT labels with >= 15 % and >= 60 voxels each (bench + planter in line,
    sofa + side table) is split per label (26-connected within the label); structure / unseen / minor-label voxels join the nearest part"""
    L = vlab[vs]; obj = np.array([l_ >= 0 and not ID2L.get(int(l_), "?").startswith(STRUCT_M2F) for l_ in L])
    if obj.sum() < 2 * min_n: return [vs]
    u, c = np.unique(L[obj], return_counts=True); big = u[(c >= min_n) & (c >= min_share * obj.sum())]
    if len(big) < 2: return [vs]
    parts = []; owner = np.full(len(vs), -1)
    for l_ in big:
        m = L == l_; o_ = occ[vs[m]]; lo_ = o_.min(0); g = np.zeros(o_.max(0) - lo_ + 1, bool); g[tuple((o_ - lo_).T)] = True
        lb, n = ndi.label(g, np.ones((3, 3, 3))); q = lb[tuple((o_ - lo_).T)]; idx = np.nonzero(m)[0]
        for t in range(1, n + 1):
            if (q == t).sum() >= 12: owner[idx[q == t]] = len(parts); parts.append(None)
    if len(parts) < 2: return [vs]
    from scipy.spatial import cKDTree
    a = owner >= 0; tr = cKDTree(xyz[vs[a]]); _, nn = tr.query(xyz[vs[~a]]); owner[~a] = owner[a][nn]
    return [vs[owner == t] for t in range(len(parts)) if (owner == t).sum() >= 12]


def level_split(vs, xyz, cell=0.05):
    """a seat / desk / counter run with a taller object standing beside it in line (bench + planter, counter + tall cabinet): the dominant flat
    top level (>= 0.3 m2 of 5 cm columns whose top is within 6 cm) is the support object; connected column regions whose top is > 12 cm above
    it, >= 0.15 m2 and >= 0.35 m thick (min-area rectangle; sofa / chair backs are thinner) become their own pieces"""
    X = xyz[vs]; ij = np.floor((X[:, :2] - X[:, :2].min(0)) / cell).astype(int); shp = ij.max(0) + 1
    top = np.full(shp, -np.inf); np.maximum.at(top, (ij[:, 0], ij[:, 1]), X[:, 2]); occ = np.isfinite(top)
    t = top[occ]; hb = np.round(t / 0.03).astype(int); vals, cnt = np.unique(hb, return_counts=True)
    best = None
    for v_ in vals[np.argsort(-cnt)]:
        a = (np.abs(t - v_ * 0.03) < 0.06).sum() * cell ** 2
        if a >= 0.3: best = v_ * 0.03; break
    if best is None: return [vs]
    hi = occ & (top > best + 0.12); lb, n = ndi.label(hi, np.ones((3, 3))); out = []; taken = np.zeros(len(vs), bool)
    for q in range(1, n + 1):
        cq = np.argwhere(lb == q)
        if len(cq) * cell ** 2 < 0.15: continue
        (cx, cy), (w, h), _ = cv2.minAreaRect(cq.astype(np.float32))
        if min(w, h) * cell < 0.35: continue
        m = (lb[ij[:, 0], ij[:, 1]] == q); out.append(vs[m]); taken |= m
    if not out: return [vs]
    return [vs[~taken]] + out


SOFAS = ("sofa", "armchair", "couch")


def l_split(vs, xyz, dirs, res=0.05, min_fill=0.8, min_part=0.15):
    """L / U sectional sofa (ego_kitchen: two sofas meeting in a corner -> one 1.8 x 2.0 m piece, no back side for the template): top view in the
    BUILDING axis frame (an L lies along the walls; its PCA frame is diagonal), fill of the bounding rectangle < 80 % -> peel the largest
    inscribed rectangles (p1_l1._max_rect), each >= 15 % of the voxels; the rest joins the nearest rectangle"""
    from p1_l1 import _max_rect
    from scipy.spatial import cKDTree
    best = None
    for d in (dirs or [0.0]):
        c, s_ = np.cos(d), np.sin(d); q = xyz[vs, :2] @ np.array([[c, -s_], [s_, c]])
        ij = np.floor((q - q.min(0)) / res).astype(int); m = np.zeros(ij.max(0) + 1, bool); m[ij[:, 0], ij[:, 1]] = True
        m = ndi.binary_fill_holes(ndi.binary_closing(m, np.ones((5, 5)), border_value=0) | m)     # scan gaps in the cushions
        if best is None or m.mean() > best[0]: best = (m.mean(), ij, m, q)
    fill, ij, m, q = best
    if fill >= min_fill or max(m.shape) * res < 1.4: return [vs]
    lab = np.full(len(vs), -1); left = m.copy(); k = 0
    while k < 3:
        a, r0, r1, c0, c1 = _max_rect(left)
        inr = (ij[:, 0] >= r0) & (ij[:, 0] <= r1) & (ij[:, 1] >= c0) & (ij[:, 1] <= c1) & (lab < 0)
        if a == 0 or inr.sum() < min_part * len(vs): break
        lab[inr] = k; k += 1; left[r0:r1 + 1, c0:c1 + 1] = False
        if (lab < 0).sum() < min_part * len(vs): break
    if k < 2: return [vs]
    un = lab < 0
    if un.any(): _, nn = cKDTree(q[~un]).query(q[un]); lab[un] = lab[~un][nn]
    return [vs[lab == t] for t in range(k)]


TABLES = ("table", "desk", "coffee table")
# g5 (no loose other_object bits): the 'both an object, classes differ' fallback goes to the STRUCTURE layer when Mask2Former calls
# the piece ceiling and it hangs > 1.6 m above the floor (pipes / trays / lamps rails: lamar_1501 103 of 285 other_object), or wall and it is a
# thin wall-hugging piece (wall band or short side < 15 cm: skirting, conduits, wall bumps); both are still built (real scan geometry, err_c)
STRUCT_MAP = {"ceiling_duct": ("other_structure", "ceiling_duct", "obb"), "wall_cladding": ("other_structure", "wall_cladding", "obb"),
              "column_part": ("other_structure", "column_part", "obb")}   # j round W246: residual column seed (pilaster / moulding / pier part the column layer did not explain)   # 71-class list: structure group other_structure
PANELS = ("curtain", "whiteboard", "picture")


def desk_split(vs, occ, top_share=0.4, slab=3, min_n=60):
    """table / desk piece: the top slab = the highest voxel layer with >= 40 % of the largest layer + 2 layers below (9 cm); material under it
    that does NOT touch the slab (PC case, bin, bag on the floor) and is >= 60 voxels with a side >= 15 cm -> own pieces; legs / side panels /
    drawer pedestals touch the slab and stay"""
    k = occ[vs]; k0 = k.min(0); g = np.zeros(k.max(0) - k0 + 1, bool); g[tuple((k - k0).T)] = True
    ar = g.sum((0, 1)); kt = int(np.nonzero(ar >= top_share * ar.max())[0].max()); kb = max(0, kt - slab + 1)
    if kb < 4: return vs, []
    lb, n = ndi.label(g[:, :, :kb], np.ones((3, 3, 3))); out = []; keep = np.ones(len(vs), bool)
    kk = k - k0; inb = kk[:, 2] < kb; lv = np.zeros(len(vs), int); lv[inb] = lb[kk[inb, 0], kk[inb, 1], kk[inb, 2]]
    for q, sl in enumerate(ndi.find_objects(lb), 1):
        if sl is None or sl[2].stop >= kb: continue           # touches the slab
        m = lv == q
        if m.sum() < min_n or max(s_.stop - s_.start for s_ in sl) * VS < 0.15: continue
        out.append(vs[m]); keep &= ~m
    return vs[keep], out


def panel_trim(vs, xyz, half=0.125):
    """curtain / whiteboard / picture: only the voxels within 12.5 cm of the densest vertical plane of the piece (top-view thin direction) are
    the panel (ceiling pipes / furniture behind joined into the piece are not)"""
    X = xyz[vs, :2] - xyz[vs, :2].mean(0); w, U = np.linalg.eigh(np.cov(X.T)); n = U[:, 0]; s = X @ n
    h, ed = np.histogram(s, bins=np.arange(s.min(), s.max() + VS + 1e-6, VS)); p = 0.5 * (ed[h.argmax()] + ed[h.argmax() + 1])
    m = np.abs(s - p) <= half
    return vs[m] if m.sum() >= 12 else vs


def stairs_entity(eid, vs, occ, lo, min_area=0.12, min_side=0.18, thick=0.2):
    """gold stairs (lamar_CAB_0620 m_stairs_5 / stairs_down): one 20 cm box per tread.  Treads = top-surface voxels of the piece (voxel above
    empty) grouped by height (adjacent layers merged) and 8-connected in top view, >= 0.12 m2 with the short side of the min-area rectangle
    >= 18 cm (hand rails / balusters are thinner).  < 2 treads -> None (generic fitter)"""
    k = occ[vs]; k0 = k.min(0); g = np.zeros(k.max(0) - k0 + 3, bool); g[tuple((k - k0).T)] = True
    top = g[:, :, :-1] & ~g[:, :, 1:]; zs = np.nonzero(top.any((0, 1)))[0]; parts = []; used = np.zeros(top.shape[2], bool)
    for z in zs:
        if used[z]: continue
        zz = [z] + [z + 1] * bool(z + 1 < top.shape[2] and top[:, :, z + 1].any()); used[zz] = True
        m2 = top[:, :, zz].any(2); lb, n = ndi.label(m2, np.ones((3, 3)))
        for q in range(1, n + 1):
            c = np.argwhere(lb == q)
            if len(c) * VS ** 2 < min_area: continue
            (cx, cy), (w, h), ang = cv2.minAreaRect(c.astype(np.float32))
            if min(w, h) * VS < min_side: continue
            zt = (max(zz) + k0[2] + lo[2] + 1) * VS; a = np.deg2rad(ang); R = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
            ctr = [(cx + k0[0] + lo[0] + 0.5) * VS, (cy + k0[1] + lo[1] + 0.5) * VS, zt - thick / 2]
            parts.append(dict(shape="box", center=np.round(ctr, 5).tolist(), size_xyz=[round((w + 1) * VS, 4), round((h + 1) * VS, 4), thick], R=R))
    if len(parts) < 2: return None
    P = np.array([p["center"] for p in parts]); X = ((k + lo) + 0.5) * VS; lo_, hi_ = X.min(0), X.max(0)
    return dict(id=eid, layer="object", **{"class": "stairs"}, subtype="treads", src_cls="stairs", motion="S",
                pose=dict(center=np.round((lo_ + hi_) / 2, 5).tolist(), R=np.eye(3).tolist()), size_xyz=np.round(hi_ - lo_, 5).tolist(), presence="present",
                template="stairs", parts={"step": parts}, provenance={"class": "vlm2x3view:class", "pose": "gtmesh:pose", "size_xyz": "gtmesh:mesh", "parts.step": "fit:treads"},
                notes=dict(gate="treads", fitter="stairs_entity(p1 g)", why=f"{len(parts)} treads from top-surface voxels"))


def main(sid, nproc=8):
    t0 = time.time(); o = od(sid); cm = cams(sid); N = len(cm["frames"]); H, W = cm["height"], cm["width"]
    st = jload(f"{sd(sid)}/structure.json"); fz = st["info"]["floor_z"]; dirs = [np.deg2rad(d) for d in st["info"].get("dirs_deg", [])]
    V, F = load_mesh(sid, aug=False); lab = np.load(f"{sd(sid)}/struct_trilabel.npy")
    nF0 = len(F); V, F, lab = HOLO.augment(sid, V, F, lab); cen = V[F].mean(1)      # W300 (k round): EgoBody HoloLens depth cubes where the scan has no surface
    nrm, area = tri_normals(V, F)
    cand = np.nonzero((lab == 0) & (cen[:, 2] > fz + 0.03))[0]
    X, rep = sample_tris(V, F, cand)
    lo = np.floor(X.min(0) / VS).astype(np.int64) - 2; kk = np.floor(X / VS).astype(np.int64) - lo; shp = kk.max(0) + 3
    G = np.zeros(shp, bool); G[kk[:, 0], kk[:, 1], kk[:, 2]] = True
    hs = cand[rep] >= nF0; GH = np.zeros(shp, bool); GH[tuple(kk[hs].T)] = True; GS = np.zeros(shp, bool); GS[tuple(kk[~hs].T)] = True   # W300 source grids
    # connectivity above floor + 8 cm only (scan floor bumps / skirting joined neighbouring benches), the low voxels then take the label of the
    # piece above them (geodesic growth <= 4 voxels), the rest of the low voxels are their own pieces (rugs, floor clutter)
    kfz = int(np.floor((fz + 0.08) / VS)) - lo[2]; Gh = G.copy(); Gh[:, :, :max(0, kfz)] = False
    # g round: ceiling band / wall band do not connect pieces (lamar_1501: ducts + cable trays under the ceiling joined whole desk areas
    # into 11 x 5 x 4 m 'curtain' / 'chair' pieces that W227 then chopped into ~150 objects). Band voxels are grown back <= 4 voxels into the
    # piece they touch (cabinet backs, shelf tops); the rest are their own band pieces (ceiling clutter -> structure, see BAND below)
    bandC, bandW = bands(G, lo, V, F, lab, fz)
    comp, nc = ndi.label(Gh & ~bandC & ~bandW, structure=np.ones((3, 3, 3))); print(sid, 'T label', round(time.time() - t0, 1), 'band C/W', int(bandC.sum()), int(bandW.sum()), flush=True)
    bnd = (bandC | bandW) & Gh
    for _ in range(4):
        gd = ndi.grey_dilation(comp, size=(3, 3, 3)); m_ = bnd & (comp == 0) & (gd > 0); comp[m_] = gd[m_]
    rb, nb = ndi.label(bnd & (comp == 0), structure=np.ones((3, 3, 3))); comp[rb > 0] = rb[rb > 0] + nc; nc += nb
    zb_ = max(1, kfz + 1); cl, Gl = comp[:, :, :zb_ + 1], G[:, :, :zb_ + 1]        # only the low band changes (view into comp)
    for _ in range(4):
        gd = ndi.grey_dilation(cl, size=(3, 3, 3)); m_ = Gl & (cl == 0) & (gd > 0); cl[m_] = gd[m_]
    rl, nr = ndi.label(G & (comp == 0), structure=np.ones((3, 3, 3))); comp[rl > 0] = rl[rl > 0] + nc; nc += nr
    # k7 (W300 guard): HoloLens voxels are evidence where the scan has no surface, they must not BRIDGE two scan objects into one
    # piece (ego_seminar: under-desk HoloLens voxels glued a desk, its monitor and the chair under it into one 1.28 x 0.76 x 1.26 m 'desk';
    # err_c 0.070 -> 0.090).  A component whose scan-only voxels fall apart into >= 2 parts of >= 40 voxels is re-split: every voxel takes the
    # label of the nearest scan part (<= 15 cm), HoloLens voxels farther away become their own components.
    nbr = 0
    if nF0 < len(F) and os.environ.get("P1_HOLOBRIDGE", "1") == "1":
        for k, bb in enumerate(ndi.find_objects(comp), 1):
            if bb is None: continue
            L = comp[bb]; mk = L == k; ms = mk & GS[bb]
            if not (mk & ~GS[bb]).any(): continue
            sl, ns = ndi.label(ms, structure=np.ones((3, 3, 3)))
            if ns < 2: continue
            szs = np.bincount(sl.ravel(), minlength=ns + 1); szs[0] = 0; keep = np.nonzero(szs >= 40)[0]
            if len(keep) < 2: continue
            seed = np.where(np.isin(sl, keep), sl, 0); dist, ind = ndi.distance_transform_edt(seed == 0, return_indices=True)
            near = seed[tuple(ind)]; new = np.zeros_like(L)
            for q in keep:
                new[mk & (near == q) & (dist * VS <= 0.15)] = nxt_q = nc + 1; nc += 1
            rest = mk & (new == 0); rl2, nr2 = ndi.label(rest, structure=np.ones((3, 3, 3))); new[rl2 > 0] = rl2[rl2 > 0] + nc; nc += nr2
            L[mk] = new[mk]; nbr += 1
        print(sid, "W300 guard: holo-bridged components re-split", nbr, flush=True)
    # up-facing candidate triangles (support levels)
    up = cand[np.abs(nrm[cand, 2]) > 0.9]; ku = np.floor(cen[up] / VS).astype(np.int64) - lo
    up_ij = np.c_[ku[:, 0], ku[:, 1], ku[:, 2], comp[ku[:, 0], ku[:, 1], ku[:, 2]]]; up_z = cen[up, 2]; up_a = area[up]
    sizes = np.bincount(comp.ravel(), minlength=nc + 1); sizes[0] = 0
    nxt = nc + 1; ncut = 0; bbs = ndi.find_objects(comp)
    for k in np.nonzero(sizes >= 40)[0]:
        bb = bbs[k - 1]; L = comp[bb]; o0 = np.array([s_.start for s_ in bb])
        for zb, fp in support_cut(G, comp, k, up_ij, up_z, up_a, fz, lo):
            ij = np.array(list(fp)) - o0[:2]; fpm = np.zeros(L.shape[:2], bool); fpm[ij[:, 0], ij[:, 1]] = True
            fpm = ndi.binary_closing(fpm, np.ones((3, 3))) | fpm; fpe = ndi.binary_erosion(fpm, np.ones((5, 5)))
            z1 = int(np.floor(zb / VS)) - lo[2] - o0[2] + 1        # slab = the 2 voxels (3 cm) above the level voxel
            if z1 >= L.shape[2] - 1 or z1 < 0: continue
            xs = slice(max(0, ij[:, 0].min() - 3), ij[:, 0].max() + 4); ys = slice(max(0, ij[:, 1].min() - 3), ij[:, 1].max() + 4)
            fpm, fpe = fpm[xs, ys], fpe[xs, ys]                    # only the footprint box (+ 9 cm), <= 2 m above the level
            sub = L[xs, ys, z1:z1 + int(2.0 / VS)]; mk = sub == k
            if not mk.any(): continue
            cut = mk.copy(); cut[:, :, 2:] = False; cut &= fpm[:, :, None]
            lb, n = ndi.label(mk & ~cut, structure=np.ones((3, 3, 3)))
            if n <= 1 and not cut.any(): continue
            szq = np.bincount(lb.ravel(), minlength=n + 1); obq = ndi.find_objects(lb)
            for q in range(1, n + 1):
                if szq[q] < 8 or obq[q - 1] is None: continue
                bq = obq[q - 1]
                if bq[2].start > 3: continue                  # does not start right above the level
                if bq[0].start == 0 or bq[1].start == 0 or bq[0].stop >= lb.shape[0] or bq[1].stop >= lb.shape[1] or bq[2].stop >= lb.shape[2]: continue   # leaves the box
                sl3 = (bq[0], bq[1], slice(bq[2].start, min(bq[2].start + 2, lb.shape[2])))
                base = (lb[sl3] == q).any(2); inside = (base & fpe[bq[0], bq[1]]).sum() / max(1, base.sum())
                if os.environ.get("P1_L3M_DBG"): print("cut dbg comp", k, "z", round(zb - fz, 2), "piece", int(szq[q]), "inside", round(inside, 2), flush=True)
                if inside < 0.7: continue
                dz = (slice(max(0, bq[0].start - 1), bq[0].stop + 1), slice(max(0, bq[1].start - 1), bq[1].stop + 1), slice(0, min(bq[2].stop + 1, lb.shape[2])))
                mq = lb[dz] == q
                sub[dz][mq | (cut[dz] & ndi.binary_dilation(mq, np.ones((3, 3, 3))))] = nxt; nxt += 1; ncut += 1
                continue
    print(sid, 'T support cut done', round(time.time() - t0, 1), flush=True)
    # voxel index space
    occ = np.argwhere(G); vid = np.full(shp, -1, np.int64); vid[occ[:, 0], occ[:, 1], occ[:, 2]] = np.arange(len(occ))
    xyz = ((occ + lo) + 0.5) * VS; vcomp = comp[occ[:, 0], occ[:, 1], occ[:, 2]]
    kc = np.floor(cen[cand] / VS).astype(np.int64) - lo; tvox = vid[kc[:, 0], kc[:, 1], kc[:, 2]]; ok = tvox >= 0; tri = cand[ok]; tvox = tvox[ok]
    # visibility pass over every voxel: visible voxel ids per frame + per-voxel Mask2Former label votes
    D = HOLO.aug_depth(sid, np.load(f"{sd(sid)}/obj_work/mesh_depth.npz")["d"]); pan = np.load(f"{sd(sid)}/obj_work/pan.npz")["pan"]
    segs = jload(f"{sd(sid)}/obj_work/pan_segments.json"); NL = 134
    fr_list = list(range(0, N, 2)); vvis = []; vv = np.zeros((len(xyz), NL), np.int16)
    for j, f in enumerate(fr_list):
        K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"])); pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]
        okk = z > 0.1; u = np.zeros(len(z), int); v = np.zeros(len(z), int)
        u[okk] = np.floor(pc[okk, 0] / z[okk] * K[0, 0] + K[0, 2]); v[okk] = np.floor(pc[okk, 1] / z[okk] * K[1, 1] + K[1, 2])
        okk &= (u >= 0) & (u < W) & (v >= 0) & (v < H); ii = np.nonzero(okk)[0]; d = D[f][v[ii], u[ii]].astype(np.float32)
        ii = ii[(d > 0) & (np.abs(z[ii] - d) < 0.05 + 0.03 * d)]; vvis.append(ii)
        lut = np.full(65536, NL - 1, np.int32)
        for s_ in segs[f]: lut[s_["id"]] = s_["label"]
        np.add.at(vv, (ii, lut[pan[f][v[ii], u[ii]]]), 1)
    vv[:, 0] = 0; vv[:, NL - 1] = 0
    vlab = np.where(vv.sum(1) >= 2, vv.argmax(1), -1); print(sid, 'T vis pass done', round(time.time() - t0, 1), flush=True)
    # pieces: components (after the support cut) -> label split (gold objects_mesh rule, only between OBJECT labels) -> footprint / top / level split
    pieces = []
    for k in np.unique(vcomp):
        vs = np.nonzero(vcomp == k)[0]
        if len(vs) < 12: continue
        for p in label_split(vs, xyz, vlab, occ):
            e = xyz[p].max(0) - xyz[p].min(0)
            if max(e[0], e[1]) > 1.2:
                pieces += [q for p2 in split_pieces(p, xyz) for q in level_split(p2, xyz) if len(q) >= 12]
            elif len(p) >= 12:
                pieces.append(p)
    if nF0 < len(F) and pieces:   # W300: HoloLens-only specks (thin chair legs / rockers / tripod feet seen sparsely) join the nearest piece <= 0.3 m, else not built
        vh = GH[occ[:, 0], occ[:, 1], occ[:, 2]] & ~GS[occ[:, 0], occ[:, 1], occ[:, 2]]; big, small = [], []
        for p in pieces:
            e = xyz[p].max(0) - xyz[p].min(0)
            (small if vh[p].mean() >= 0.5 and (max(e) < 0.3 or len(p) < 40) else big).append(p)
        nj = nd = 0
        if small and big:
            from scipy.spatial import cKDTree
            own = np.concatenate([np.full(len(p), i) for i, p in enumerate(big)]); trb = cKDTree(xyz[np.concatenate(big)]); add = [[] for _ in big]
            for p in small:
                d_, j_ = trb.query(xyz[p]); k_ = int(np.argmin(d_))
                if d_[k_] <= 0.30: add[own[j_[k_]]].append(p); nj += 1
                else: nd += 1
            pieces = [np.concatenate([p] + add[i]) if add[i] else p for i, p in enumerate(big)]
        elif small: pieces, nd = big, len(small)
        print(sid, "W300 holo specks joined", nj, "dropped", nd, "holo voxels", int(vh.sum()), flush=True)
    pid = np.full(len(xyz), -1); [pid.__setitem__(p, i) for i, p in enumerate(pieces)]
    print(sid, "L3m voxels", len(xyz), "comps", nc, "support cuts", ncut, "pieces", len(pieces), round(time.time() - t0, 1), "s", flush=True)
    npc = len(pieces); vis = np.zeros((npc, len(fr_list)), np.int32)
    for j, ii in enumerate(vvis):
        pp = pid[ii]; vis[:, j] = np.bincount(pp[pp >= 0], minlength=npc)
    vband = np.zeros(len(xyz), np.int8); vband[bandW[occ[:, 0], occ[:, 1], occ[:, 2]]] = 2; vband[bandC[occ[:, 0], occ[:, 1], occ[:, 2]]] = 1
    os.makedirs(f"{o}/l3_crops", exist_ok=True); skipped = Counter(); rows = []
    if os.environ.get("P1_L3M_DRY") == "1":
        np.savez_compressed(f"{o}/l3m_dry.npz", xyz=xyz.astype(np.float32), inst=pid, band=vband)
        print(sid, "DRY pieces", len(pieces), "ceiling-band pieces", sum((vband[p] == 1).mean() >= 0.8 for p in pieces), round(time.time() - t0, 1), "s"); return

    def vis_of(vs):
        m = np.zeros(len(xyz), bool); m[vs] = True; return np.array([int(m[ii].sum()) for ii in vvis])

    def crop(vs, visv, avoid=(), tag=None, gap_avoid=15):   # g2 tried 5: 1501 0.124 -> 0.131
        order = np.argsort(-visv); pick = []
        for j in order:
            if visv[j] < 10: break
            if all(abs(fr_list[j] - fr_list[q]) >= 15 for q in pick) and all(abs(fr_list[j] - f0) >= gap_avoid for f0 in avoid): pick.append(j)
            if len(pick) == 3: break
        tiles = []
        for j in pick:
            f = fr_list[j]; K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"])); pc = xyz[vs] @ w2c[:3, :3].T + w2c[:3, 3]
            z = pc[:, 2]; okk = z > 0.1; u = (pc[okk, 0] / z[okk] * K[0, 0] + K[0, 2]).astype(int); v = (pc[okk, 1] / z[okk] * K[1, 1] + K[1, 2]).astype(int)
            inn = (u >= 0) & (u < W) & (v >= 0) & (v < H); u, v = u[inn], v[inn]
            if len(u) < 3: continue
            im = cv2.imread(f"{sd(sid)}/frames/{f:05d}.jpg"); msk = np.zeros((H, W), np.uint8); msk[v, u] = 255
            msk = cv2.dilate(msk, np.ones((7, 7), np.uint8)); msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            cs, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, (0, 255, 0), 2)
            x0, y0, x1, y1 = u.min(), v.min(), u.max(), v.max(); pad = int(max(x1 - x0, y1 - y0) * 0.6 + 30)
            cr = im[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]; s = 336 / cr.shape[0]
            tiles.append(cv2.resize(cr, (max(8, int(cr.shape[1] * s)), 336)))
        if not tiles: return None, []
        img = np.concatenate([np.concatenate([t, np.full((336, 8, 3), 255, np.uint8)], 1) for t in tiles], 1)
        if img.shape[1] > 1400: img = cv2.resize(img, (1400, int(336 * 1400 / img.shape[1])))
        if tag: cv2.imwrite(f"{o}/l3_crops/{tag}.jpg", img)
        return img, [fr_list[j] for j in pick]

    ext_of = lambda vs: (xyz[vs].max(0) - xyz[vs].min(0) + VS).tolist()
    is_big = lambda ext: max(ext[0], ext[1]) >= 1.2 or np.prod(ext) >= 0.3
    isobj = lambda c: c is not None and c not in STRUCTW
    key = lambda tag, ext, fr: (tag, tuple(np.round(ext, 3).tolist()), tuple(fr))
    cache = {}
    if os.environ.get("P1_VLM_CACHE", "1") == "1" and os.path.exists(f"{o}/l3_vlm.json"):
        prev = jload(f"{o}/l3_vlm.json")
        if str(prev.get("route", "")).startswith("mesh"):
            for w in prev.get("rows", []):
                tg = w.get("tag", f"m{w.get('iid')}"); cache[key(tg, w["ext"], w["frames"])] = (w["qwen38"], w["q30b"])
                if w.get("frames2"): cache[key(tg, w["ext"], w["frames2"])] = (w["qwen38_2"], w["q30b_2"])
                if w.get("qwen38_o") is not None: cache[key(tg + "_o", w["ext"], w["frames"])] = (w["qwen38_o"], w["q30b_o"])
    nask = [0]

    def ask_all(todo, prompt=None):
        todo = [t for t in todo if t not in cache]; nask[0] += len(todo)
        if not todo: return
        pr = prompt or PROMPT3
        def q(t): return t, (vlm.ask("qwen38", imgs[t], pr), vlm.ask("q30b", imgs[t], pr))
        with ThreadPoolExecutor(6) as ex:
            for t, a in ex.map(q, todo): cache[t] = a
    imgs = {}

    def decide(a1, a2, votes_, ext, wallband, sec, zbot=0.0, short=1.0):
        c1, c2 = canon(a1), canon(a2)
        lm = ID2L.get(int(votes_.argmax()), "?") if votes_.sum() else "?"; lm = {"table-merged": "table", "cabinet-merged": "cabinet", "tv": "television"}.get(lm, lm)
        cm2f = M2F.get(lm, lm if lm in CH else None)
        if c1 and c1 == c2: return c1, "qwen3.8 = 30B", lm
        if is_big(ext):
            if sec is None: return "nothing", "large piece, qwen3.8 != 30B, no second view -> not built", lm
            b1, b2 = canon(sec[0]), canon(sec[1])
            if b1 and b1 == b2: return b1, "large piece: 2nd view qwen3.8 = 30B", lm
            for c in (c1, c2, b1, b2):
                if isobj(c) and c == cm2f: return c, "large piece: 2nd view still differs, M2F supports " + c, lm
            return "nothing", "large piece: 2nd view still differs, M2F supports neither -> not built", lm
        if wallband: return "nothing", "wall-band piece, qwen3.8 != 30B -> not built", lm
        if isobj(c1) and c1 == cm2f: return c1, "qwen3.8 = M2F (30B differs)", lm
        if isobj(c2) and c2 == cm2f: return c2, "30B = M2F (qwen3.8 differs)", lm
        if isobj(c1) and isobj(c2):
            if lm.startswith("ceiling") and zbot > 1.6: return "ceiling_duct", "both an object, classes differ, M2F ceiling, > 1.6 m -> structure (ceiling_duct)", lm
            if lm.startswith("wall") and (wallband or short < 0.15): return "wall_cladding", "both an object, classes differ, M2F wall, thin on the wall -> structure (wall_cladding)", lm
            return "other", "both an object, classes differ -> other_object", lm   # g2 tried 'M2F must say object too': extras 332->237 but 1501 err 0.124->0.135 (real geometry lost) -> back to g1
        return "nothing", "no agreement on an object -> not built", lm

    def classify(items):
        """items [(tag, voxel ids, per-frame visibility or None)] -> [(tag, vs, decision)]; unseen / fragment / ceiling clutter not asked"""
        prep = []
        for tag, vs, visv in items:
            e = np.sort(np.array(ext_of(vs)))
            if visv is None: visv = vis_of(vs)
            if visv.sum() < 50 or (visv > 0).sum() < 3: skipped["unseen"] += 1; continue
            if e[0] < 0.05 or np.prod(e) < 0.001 or e[2] < 0.12: skipped["fragment"] += 1; continue
            fb = np.bincount(vband[vs], minlength=3) / len(vs)
            if fb[1] >= 0.8 and (e[2] >= 3 * e[1] or e[0] < 0.10 or e[2] >= 1.0): skipped["ceiling_clutter"] += 1; continue
            img, fr = crop(vs, visv, tag=tag)
            if img is None: skipped["no_crop"] += 1; continue
            p = dict(tag=tag, vs=vs, visv=visv, fr=fr, ext=ext_of(vs), wallband=bool(fb[2] >= 0.8)); p["k1"] = key(tag, p["ext"], fr); imgs[p["k1"]] = img
            prep.append(p)
        ask_all([p["k1"] for p in prep])
        for p in prep:          # large piece, the two judges differ -> ask again with three other views
            c1, c2 = (canon(a) for a in cache[p["k1"]])
            if not (c1 and c1 == c2) and is_big(p["ext"]):
                img2, fr2 = crop(p["vs"], p["visv"], avoid=p["fr"], tag=p["tag"] + "_v2")
                if img2 is not None: p["fr2"] = fr2; p["k2"] = key(p["tag"], p["ext"], fr2); imgs[p["k2"]] = img2
        ask_all([p["k2"] for p in prep if "k2" in p])
        dec0 = {}
        for p in prep:
            a1, a2 = cache[p["k1"]]; sec = cache.get(p["k2"]) if "k2" in p else None
            X_ = xyz[p["vs"]]; dec0[p["tag"]] = decide(a1, a2, vv[p["vs"]].sum(0), p["ext"], p["wallband"], sec, float(X_[:, 2].min() - fz), float(min(p["ext"][0], p["ext"][1])))
            if dec0[p["tag"]][0] == "other": p["ko"] = key(p["tag"] + "_o", p["ext"], p["fr"]); imgs[p["ko"]] = imgs[p["k1"]]
        ask_all([p["ko"] for p in prep if "ko" in p], PROMPT_OBJ)
        out = []
        for p in prep:
            a1, a2 = cache[p["k1"]]; sec = cache.get(p["k2"]) if "k2" in p else None
            dec, why, lm = dec0[p["tag"]]; ro = None
            if "ko" in p:
                ro = cache[p["ko"]]; o1, o2 = canon(ro[0]), canon(ro[1]); cm2f = M2F.get(lm, lm if lm in CH else None)
                if isobj(o1) and o1 == o2: dec, why = o1, "other -> object-only list: qwen3.8 = 30B"
                elif isobj(o1) and o1 == cm2f: dec, why = o1, "other -> object-only list: qwen3.8 = M2F"
                elif isobj(o2) and o2 == cm2f: dec, why = o2, "other -> object-only list: 30B = M2F"
                else: why += " (object-only list still split)"
            r = dict(tag=p["tag"], m2f=lm, qwen38=a1, q30b=a2, c1=canon(a1), c2=canon(a2), decision=dec, why=why, frames=p["fr"], frame=p["fr"][0],
                     ext=p["ext"], big=bool(is_big(p["ext"])), wallband=p["wallband"], n_vox=len(p["vs"]))
            if sec: r.update(frames2=p["fr2"], qwen38_2=sec[0], q30b_2=sec[1])
            if ro: r.update(qwen38_o=ro[0], q30b_o=ro[1])
            rows.append(r); out.append((p["tag"], p["vs"], dec))
        return out

    fit = []; meta = {}; direct = []; col_seeds = []

    def build(items, split_desk=True):
        """decided pieces -> fit jobs (gold templates); desk / table: free-standing material under the top (PC case, bin) split off and returned
        for its own VLM question; panels trimmed to the main vertical plane; stairs -> tread template"""
        more = []
        for tag, vs, dec in items:
            if dec in STRUCTW: continue
            if split_desk and dec in TABLES:
                vs, unders = desk_split(vs, occ); more += [(f"{tag}_u{k}", u, None) for k, u in enumerate(unders)]
            if dec in PANELS: vs = panel_trim(vs, xyz)
            if split_desk and dec in SOFAS:
                ls = l_split(vs, xyz, dirs)
                if len(ls) > 1: vs = ls[0]; more_fit = [(f"{tag}_s{k}", v_, dec) for k, v_ in enumerate(ls[1:], 1)]; items.extend(more_fit)
            if dec == "column": col_seeds.append((tag, vs)); continue   # i round: W244 column layer (p1_column) rebuilds columns / arches whole
            eid = f"p1_{dec.replace(' ', '_') if dec != 'other' else 'obj'}_{tag[1:]}"
            if dec == "stairs":
                e = stairs_entity(eid, vs, occ, lo)
                if e is not None: direct.append(e); continue
            mp = CH.get(dec) or STRUCT_MAP.get(dec) or ("other_object", "object", "obb")
            j = fit_job(eid, vs, V, F, tri, tvox, mp, dec)
            if j is None: continue
            eid, Vo, Fo, T, _, _ = j
            # building-axis snap only when the mesh supports it (box area in the snapped frame <= 1.03 x the PCA frame)
            xy = Vo[:, :2] - Vo[:, :2].mean(0); yaw = np.arctan2(T[1, 0], T[0, 0])
            def boxa(a): c, s = np.cos(a), np.sin(a); q = xy @ np.array([[c, -s], [s, c]]); return np.prod(q.max(0) - q.min(0))
            best = min(dirs, key=lambda d: abs(((yaw - d + np.pi / 4) % (np.pi / 2)) - np.pi / 4), default=None)
            if best is not None:
                ys = yaw - (((yaw - best + np.pi / 4) % (np.pi / 2)) - np.pi / 4)
                if boxa(ys) <= 1.03 * boxa(yaw):
                    T[:3, :3] = [[np.cos(ys), -np.sin(ys), 0], [np.sin(ys), np.cos(ys), 0], [0, 0, 1]]
            fit.append((eid, Vo, Fo, T, mp, dec)); meta[eid] = (tag, vs, mp, dec)
        return more

    first = classify([(f"m{i}", vs, vis[i]) for i, vs in enumerate(pieces)])
    under = build(first); nunder = len(under)
    if under: build(classify(under), split_desk=False)
    print(sid, "L3m VLM asked", nask[0], "cached", len(rows) + sum("frames2" in r for r in rows) - nask[0], "under-desk pieces", nunder, flush=True)
    ovlog = []
    with Pool(nproc) as pool:
        res = pool.map(work, fit, chunksize=1); ents = [e for _, e, _ in res if e] + direct; fails = [dict(id=i, why=w) for i, e, w in res if w]
        for rnd in range(2):          # W227 at the source; g round: the split pieces are asked again (no class inherited from the oversize parent)
            over = [e for e in ents if e["id"] in meta and e.get("subtype") not in STRUCT_MAP and W227.over_v02(e)]
            if not over: break
            sub = []
            for e in over:
                tg, vs_, m_, dec_ = meta[e["id"]]; ps = split_pieces(vs_, xyz); how = "footprint/height"
                if len(ps) <= 1: ps = cut_to_cap(vs_, xyz, W227.cap_of(e["class"])[0]); how = "least-material cut"
                ovlog.append(dict(id=e["id"], round=rnd, pieces=len(ps) if len(ps) > 1 else 0, how=how))
                sub += [(f"{tg}_r{k}", pv, None) for k, pv in enumerate(ps if len(ps) > 1 else [])]
            ids_over = {e["id"] for e in over}; n0 = len(fit)
            build(classify(sub), split_desk=False); jobs2 = fit[n0:]
            ents = [e for e in ents if e["id"] not in ids_over] + [e for _, e, _ in (pool.map(work, jobs2, chunksize=1) if jobs2 else []) if e]
        if os.environ.get("P1_COLUMN", "1") == "1":       # W244 i round: column pieces are seeds of one column / arch layer (no per-fragment columns)
            import p1_column as PC
            cents, clog = PC.column_layer(sid, [v_ for _, v_ in col_seeds], xyz, V, F, lab, fz, dirs); ents += cents
            # W246 (j round): residual seeds (not explained by any column / arch) whose bottom is below 1.6 m: the pair agreed on 'column' (a
            # structure word) but no floor-to-top column / arch was found -> pilaster, pier part, moulding (and the odd basin / plinth) ->
            # fitted as before the column layer (obb per piece) but kept in the structure group (other_structure / column_part, as the VLM
            # decision says).  Dropping them (i round) lost real surface: lamar_0613 0.131 vs 0.123 with them; other_object instead doubled
            # the extras.  Higher residuals = vault / ceiling material (not built here).  Pieces over the other_object size cap are split once.
            res_items = []
            for i_ in clog.get("residual", []):
                tg, vs_ = col_seeds[i_]
                if xyz[vs_, 2].min() - fz < 1.6: res_items.append((tg + "_cr", vs_, "column_part"))
            if os.environ.get("P1_COLRES", "1") == "1" and res_items:
                n0 = len(fit); build(res_items, split_desk=False); jobs2 = fit[n0:]
                rents = [e for _, e, _ in (pool.map(work, jobs2, chunksize=1) if jobs2 else []) if e]
                over = [e for e in rents if W227.over_v02(dict(e, **{"class": "other_object"}))]; sub = []
                for e in over:
                    tg, vs_, m_, dec_ = meta[e["id"]]; ps = split_pieces(vs_, xyz)
                    if len(ps) <= 1: ps = cut_to_cap(vs_, xyz, W227.cap_of(e["class"])[0])
                    sub += [(f"{tg}_r{k}", pv, "column_part") for k, pv in enumerate(ps if len(ps) > 1 else [])]
                n0 = len(fit); build(sub, split_desk=False); jobs2 = fit[n0:]
                rents = [e for e in rents if e not in over] + [e for _, e, _ in (pool.map(work, jobs2, chunksize=1) if jobs2 else []) if e]
                still = [e["id"] for e in rents if W227.over_v02(dict(e, **{"class": "other_object"}))]      # as the object path: still over the cap after
                rents = [e for e in rents if e["id"] not in still]                                         # the split -> not built (lamar_0118 8212: one
                ents += rents; clog["residual_built"] = dict(pieces=len(res_items), ents=len(rents), split=len(over), dropped_still_over=still)   # 2 m obb in front of the vault)
            print(sid, "column layer", {k: v for k, v in clog.items() if k not in ("arch_log", "residual")}, round(time.time() - t0, 1), "s", flush=True)
        else:
            clog = dict(off=True)
        drop = [e["id"] for e in ents if e.get("subtype") not in STRUCT_MAP and e.get("layer") != "structure" and W227.over_v02(e)]; ents = [e for e in ents if e["id"] not in drop]; ovlog.append(dict(dropped_still_over=drop))
    for e in ents:
        e["provenance"] = {k: v.replace("sam3v:", "gtmesh:") for k, v in e["provenance"].items()}; e["provenance"]["class"] = "vlm2x3view:class"
    np.savez_compressed(f"{sd(sid)}/points_inst_m.npz", xyz=xyz.astype(np.float32), inst=pid, tri=tri, tvox=tvox)
    agree = Counter(r["why"] for r in rows)
    jdump(dict(entities=ents, n=len(ents), fails=fails, route="mesh g (scan pieces: ceiling/wall bands, support cut + footprint/top split, 3-view VLM pair + 2nd view for large, gold templates)"), f"{o}/l3_objects.json")
    jdump(dict(route="mesh", rows=rows, oversize=ovlog, column_layer=clog, agree=agree, skipped=skipped, n_pieces=len(pieces), n_asked=nask[0], support_cuts=ncut, under_desk=nunder,
               wall_s=round(time.time() - t0, 1)), f"{o}/l3_vlm.json")
    print(sid, "L3m pieces", len(pieces), "asked", nask[0], "built", len(ents), dict(agree), dict(skipped), round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
