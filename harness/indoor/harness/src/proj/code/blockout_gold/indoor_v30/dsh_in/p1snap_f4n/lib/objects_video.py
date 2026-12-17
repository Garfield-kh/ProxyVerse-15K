"""③c (LaMAR / CroCoDL, CPU): SAM3 tracks -> project onto scan mesh depth (same rasterizer render) -> 3D voxels -> cut out mesh submesh -> apply template (build_sim.fit_object).
  1. per trajectory per frame: erode the mask 2 px, take the mesh depth, keep only mask median depth +-25 % (same rule as inst_weak) -> world points; count 5 cm voxels per frame, keep only if >= 2 frames (>= 1 when the trajectory has < 3 frames).
  2. 3D dedup: two trajectories whose voxels overlap >= 60 % of the smaller one or IoU >= 0.3 -> merge (take the class with the higher mean score).
  3. cut mesh: triangle centres inside the voxels (dilated 1 cell), not structure faces (floor / wall / ceiling labels), >= 2 cm above the ground; take the 5 cm voxel connected component overlapping the trajectory voxels the most.
  4. local frame = top-view PCA main axis (no default orientation); class -> 71 classes + fitter (VMAP). person / door / window / building are not built (person is dynamic, door / window go to the structure layer).
  5. time inconsistency: ARKit sensor depth (capture day) vs mesh depth (scan day); fraction of pixels inside the object mask with |diff| > max(0.15 m, 10 %) -> changed_frac.
usage: python objects_video.py <sid> [nproc]"""
import sys, os, time, numpy as np, cv2
from multiprocessing import Pool
from scipy import ndimage as ndi
from tcommon import *
VS = 0.05
VMAP = {"chair": ("seat", "chair", "fit_seat_v03"), "couch": ("seat", "sofa", "fit_seat_v03"), "bench": ("seat", "bench", "fit_seat_v03"),
        "bed": ("bed", None, "obb"), "table": ("table", None, "fit_table_v03"), "counter": ("counter", None, "obb"),
        "cabinet": ("cabinet", None, "fit_boards_v03:cabinet_open"), "shelf": ("shelf", None, "fit_boards_v03:shelf_open_v03"),
        "potted plant": ("potted_plant", None, "fit_plant"), "television": ("display", "tv", "fit_small"), "laptop": ("appliance", "laptop", "fit_small"),
        "keyboard": ("appliance", "keyboard", "fit_small"), "mouse": ("appliance", "mouse", "fit_small"), "remote": ("appliance", "remote", "fit_small"),
        "cell phone": ("appliance", "phone", "fit_small"), "microwave": ("appliance", "microwave", "fit_small"), "oven": ("appliance", "oven", "fit_small"),
        "toaster": ("appliance", "toaster", "fit_small"), "refrigerator": ("appliance", "refrigerator", "fit_small"), "sink": ("sink", None, "obb"),
        "toilet": ("fixture", "toilet", "fit_small"), "book": ("book", None, "fit_small"), "clock": ("decor", "clock", "fit_small"),
        "vase": ("decor", "vase", "fit_small"), "teddy bear": ("decor", "toy", "fit_small"), "bottle": ("bottle", None, "fit_small"),
        "wine glass": ("cup", "wine_glass", "fit_small"), "cup": ("cup", None, "fit_small"), "bowl": ("bowl", None, "fit_small"),
        "backpack": ("bag", "backpack", "fit_small"), "handbag": ("bag", "handbag", "fit_small"), "suitcase": ("bag", "suitcase", "fit_small"),
        "lamp": ("lamp", None, "fit_small"), "pillow": ("cushion", None, "fit_small"), "curtain": ("textile", "curtain", "fit_small"),
        "stairs": ("stairs", None, "fit_split_as:slope"), "umbrella": ("other_object", "umbrella", "fit_small"),
        "bicycle": ("bicycle", None, "fit_small"), "dining table": ("table", "dining_table", "fit_table_v03"), "rock": ("rock", "rubble", "obb")}
CHG = 0.30


def fit_box_pts(pts):      # same as labelpack/weak/inst_weak.py fit_box (2-98 percentile, top-view PCA)
    xy = pts[:, :2] - np.median(pts[:, :2], 0); w, V = np.linalg.eigh(np.cov(xy.T)); ax = V[:, 1]; yaw = np.arctan2(ax[1], ax[0])
    Rm = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); loc = pts @ Rm
    lo = np.percentile(loc, 2, axis=0); hi = np.percentile(loc, 98, axis=0); size = np.maximum(hi - lo, 0.02); cl = (hi + lo) / 2
    return dict(center=(Rm @ cl).tolist(), size=size.tolist(), R=Rm.tolist())


SKIP = {"person", "door", "window", "building", "house", "tree", "fence", "bridge", "tent", "car", "truck", "bus", "motorcycle"}


def vkey(X):
    return np.floor(X / VS).astype(np.int64)


def pack(k):
    k = k + 100000
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


import tobj as _tobj_local      # local_p1 tobj (gold-style fitters p1_tmpl); imported here so a later sys.path insert of mesh/ cannot shadow it


def work(a):
    tobj = _tobj_local
    eid, Vw, F, T, mpx, txt = a
    try:
        return eid, tobj.fit_entity(eid, Vw, F, T, tobj.mp(*mpx), txt, "sam3v"), None
    except Exception as ex:
        return eid, None, f"fit failed {type(ex).__name__}: {ex}"


def main(sid, nproc=16):
    t0 = time.time(); cm = cams(sid); N = len(cm["frames"]); H, W = cm["height"], cm["width"]
    wd = f"{sd(sid)}/obj_work"; meta = jload(f"{wd}/sam_tracks.json"); z = np.load(f"{wd}/sam_tracks.npz")
    D = np.load(f"{wd}/mesh_depth.npz")["d"].astype(np.float32)
    prompts = meta["prompts"]; tr = {}
    for j, (pi, oid, f, pb) in enumerate(meta["items"]):
        tr.setdefault((pi, oid), {})[f] = (np.unpackbits(z["m"][j])[:H * W].reshape(H, W).astype(bool), pb)
    st = jload(f"{sd(sid)}/structure.json"); fz = st["info"]["floor_z"]
    # ARKit sensor depth (capture day)
    SD = []
    for fr in cm["frames"]:
        p = fr.get("sensor_depth")
        if p and os.path.exists(p):
            d = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST); d = d / 1000.0 if np.median(d[d > 0]) > 50 else d
            SD.append(d)
        else:
            SD.append(None)
    er = np.ones((5, 5), np.uint8); objs = []
    for key, fr_ in tr.items():
        pm = prompts[key[0]]; txt = pm["text"]
        cnt = {}; nf = 0; ch_n = 0; ch_d = 0; scores = []; spts = []
        for f, (m, pb) in fr_.items():
            mk = cv2.erode(m.astype(np.uint8), er) > 0
            d = D[f]; sel = mk & (d > 0)
            if sel.sum() < 30:
                continue
            md = np.median(d[sel]); sel &= np.abs(d - md) < 0.25 * md
            v, u = np.nonzero(sel)
            if len(u) > 3000:
                k = np.random.default_rng(f).choice(len(u), 3000, replace=False); u, v = u[k], v[k]
            zz = d[v, u]; K = np.array(cm["frames"][f]["K"]); C = np.array(cm["frames"][f]["c2w"])
            pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * zz, (v + 0.5 - K[1, 2]) / K[1, 1] * zz, zz], 1)
            X = pc @ C[:3, :3].T + C[:3, 3]
            for kk in set(pack(vkey(X)).tolist()):
                cnt[kk] = cnt.get(kk, 0) + 1
            nf += 1; scores.append(pb)
            if SD[f] is not None:
                s = SD[f]; ok = mk & (s > 0) & (d > 0)
                ch_d += int(ok.sum()); ch_n += int((ok & (np.abs(s - d) > np.maximum(0.15, 0.1 * d))).sum())
                sm = mk & (s > 0.2) & (s < 4.5)
                if sm.sum() >= 30:
                    ms_ = np.median(s[sm]); sm &= np.abs(s - ms_) < 0.25 * ms_
                    v2, u2 = np.nonzero(sm)
                    if len(u2) > 800:
                        k2 = np.random.default_rng(f).choice(len(u2), 800, replace=False); u2, v2 = u2[k2], v2[k2]
                    z2 = s[v2, u2]; p2 = np.stack([(u2 + 0.5 - K[0, 2]) / K[0, 0] * z2, (v2 + 0.5 - K[1, 2]) / K[1, 1] * z2, z2], 1)
                    spts.append(p2 @ C[:3, :3].T + C[:3, 3])
        if nf == 0:
            continue
        thr = 2 if nf >= 3 else 1
        vox = {k for k, c in cnt.items() if c >= thr}
        if len(vox) < 4:
            continue
        objs.append(dict(key=key, txt=txt, vox=vox, nf=nf, score=float(np.mean(scores)), changed_frac=(ch_n / ch_d if ch_d else None), sensor_px=ch_d,
                         spts=(np.concatenate(spts) if spts else None)))
    # 3D dedup
    objs.sort(key=lambda o: -len(o["vox"])); keep = []
    for o in objs:
        dup = None
        for k in keep:
            inter = len(o["vox"] & k["vox"])
            if inter >= 0.6 * min(len(o["vox"]), len(k["vox"])) or inter >= 0.3 * len(o["vox"] | k["vox"]):
                dup = k; break
        if dup is None:
            keep.append(o)
        else:
            dup["vox"] |= o["vox"]; dup.setdefault("merged", []).append(o["txt"])
            if o["score"] > dup["score"] and o["txt"] not in SKIP:
                dup["txt"], dup["score"] = o["txt"], o["score"]
    # cut mesh
    V, F = load_mesh(sid); lab = np.load(f"{sd(sid)}/struct_trilabel.npy"); cen = V[F].mean(1)
    CK = vkey(cen); okf = (lab == 0) & (cen[:, 2] > fz + 0.02)
    jobs = []; skipped = []; rows = []; arkit_ents = []
    for j, o in enumerate(keep):
        if o["txt"] in SKIP or o["txt"] not in VMAP:
            skipped.append(dict(txt=o["txt"], n_vox=len(o["vox"]), reason="person / door-window / outdoor classes not built" if o["txt"] in SKIP else "no mapping")); continue
        if o["changed_frac"] is not None and o["changed_frac"] > CHG and o.get("spts") is not None and len(o["spts"]) >= 200:
            # time inconsistency: the mesh does not match the video here (object moved / not present at scan time) -> use the ARKit depth points of the capture day, PCA envelope (obb)
            X = o["spts"]; X = X[X[:, 2] > fz + 0.02]
            if len(X) >= 200:
                bx = fit_box_pts(X)
                eid = f"v_{o['txt'].replace(' ', '_')}_{j}"; cls, sub, _ = VMAP[o["txt"]]
                e = dict(id=eid, layer="object", **{"class": cls}, subtype=sub, src_cls=o["txt"], motion="S", presence="present", template="obb",
                         pose=dict(center=bx["center"], R=bx["R"]), size_xyz=bx["size"],
                         parts={"body": [dict(shape="box", center=bx["center"], size_xyz=bx["size"], R=bx["R"])]},
                         provenance={"class": "sam3v:class", "pose": "arkit:pose", "size_xyz": "arkit:pose", "parts.body": "arkit:pose"},
                         notes=dict(gate="arkit_obb", why=f"mesh does not match the video (changed_frac {o['changed_frac']:.2f} > {CHG}), so use the ARKit depth point envelope from the capture day"))
                r = dict(id=eid, txt=o["txt"], frames=o["nf"], score=round(o["score"], 3), n_vox=len(o["vox"]), n_tri=0, changed_frac=o["changed_frac"],
                         sensor_px=o["sensor_px"], merged=o.get("merged", []), route="arkit_obb")
                e["notes"]["track"] = r; arkit_ents.append(e); rows.append(r)
                continue
        vk = np.array(sorted(o["vox"]), np.int64)
        ks = np.stack([(vk >> 42) & ((1 << 21) - 1), (vk >> 21) & ((1 << 21) - 1), vk & ((1 << 21) - 1)], 1) - 100000
        lo = ks.min(0) - 2; shp = ks.max(0) - lo + 3
        g = np.zeros(shp, bool); g[tuple((ks - lo).T)] = True; gd = ndi.binary_dilation(g, iterations=1)
        ck = CK - lo; inb = np.all((ck >= 0) & (ck < shp), 1) & okf
        sel = np.zeros(len(F), bool); sel[inb] = gd[tuple(ck[inb].T)]
        if sel.sum() < 50:
            skipped.append(dict(txt=o["txt"], n_vox=len(o["vox"]), reason=f"too few mesh faces cut ({int(sel.sum())})")); continue
        occ = np.zeros(shp, bool); occ[tuple(ck[sel].T)] = True
        lb, n = ndi.label(occ, structure=np.ones((3, 3, 3)))
        best = np.argmax([(lb[g] == q).sum() for q in range(1, n + 1)]) + 1
        idx = np.nonzero(sel)[0]; sel = np.zeros(len(F), bool); sel[idx[lb[tuple(ck[idx].T)] == best]] = True
        Fi = F[sel]; u_, inv = np.unique(Fi.ravel(), return_inverse=True); Vo = V[u_]; Fo = inv.reshape(-1, 3)
        if len(Fo) > 60000:
            Fo = Fo[np.random.default_rng(0).choice(len(Fo), 60000, replace=False)]
        xy = Vo[:, :2] - Vo[:, :2].mean(0); w_, E = np.linalg.eigh(np.cov(xy.T)); ax = E[:, 1]; yaw = np.arctan2(ax[1], ax[0])
        T = np.eye(4); T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]; T[:3, 3] = Vo.mean(0)
        eid = f"v_{o['txt'].replace(' ', '_')}_{j}"
        jobs.append((eid, Vo, Fo, T, VMAP[o["txt"]], o["txt"]))
        rows.append(dict(id=eid, txt=o["txt"], frames=o["nf"], score=round(o["score"], 3), n_vox=len(o["vox"]), n_tri=int(len(Fo)),
                         changed_frac=o["changed_frac"], sensor_px=o["sensor_px"], merged=o.get("merged", [])))
    with Pool(nproc) as pool:
        res = pool.map(work, [(a[0], a[1], a[2], a[3], a[4], a[5]) for a in jobs], chunksize=1)
    ents = [e for _, e, _ in res if e] + arkit_ents; fails = [dict(id=i, why=w) for i, e, w in res if w]
    rmap = {r["id"]: r for r in rows}
    for e in ents:
        e["notes"]["track"] = rmap.get(e["id"], e["notes"].get("track"))
    jdump(dict(entities=ents, tracks=rows, skipped=skipped, fails=fails, n_tracks=len(tr), n_after_3d_dedup=len(keep),
               prompts=[p["text"] for p in prompts], wall_s=round(time.time() - t0, 1)), f"{sd(sid)}/objects.json")
    print(sid, "tracks", len(tr), "3d-dedup", len(keep), "objects", len(ents), "skipped", len(skipped), "fails", len(fails), round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
