"""W231 SHELL_INSIDE_ROOM (local_p1, ego_cab_h_tables_01: "no wall, no floor, grey background + one table").
Cause: EgoBody / LaMAR scans stop short of the room (EgoBody cut at ~2.6 m height and at the scan range); the W200 closing walls are then put
on the scan edge, 2-3 m in front of the camera, and the hall behind (elevators, 8 m away) is never built; the floor stops at the scan edge and
there is no ceiling.  The golds build the room from the photos (GOLD_EXEMPLARS EgoBody: "Upper walls and ceiling inferred from photos. GT camera
rays x known planes for everything above the scan").  Deterministic evidence here: the scan-anchored estimated depth (p1_estdepth.py, ext_rgbd
v2 = median of DA3 / VGGT-Omega / pi3, conf >= 2 = >= 2 models agree; base/estdepth) - used for the SHELL only, never for object voxels.
detect: every 4th estimated-depth frame, render the blockout (gold renderer); a pixel is SEEN-THROUGH when the estimated depth (conf >= 2, not a
        flying pixel, not a person) is farther than the rendered wall by > 20 % + 0.3 m.  item = wall whose seen-through share of its valid
        rendered pixels >= SHARE in >= NF frames (both from the 20-gold tally, python p1_w231.py --cal -> gold false positives 0); also reports
        the share of valid estimated-depth pixels with no blockout at all (room never closed above the scan).
fix (whole-layer, as W221 but on the estimated depth): drop the flagged walls; back-project the estimated-depth pixels that were behind them or
        hit nothing (camera-facing normals) and rebuild floor / ceiling polygons and wall slabs with p1_w221.build (same rules: floor = up-facing
        > 1 m below the camera, ceiling = down-facing > 0.3 m above, walls = vertical cells spanning >= 1 m, RANSAC lines); W229 then joins the
        new floor / ceiling slabs to the existing level.  Segments without estimated depth (ADT, Nymeria) -> not judged."""
import os, sys, glob, json, numpy as np, cv2, torch
from scipy import ndimage as ndi
from tcommon import *
import p1_w221 as W221
from p1_w225 import render
CALF = f"{OUT}/_goldfp/w231_cal.json"; STEP = 4; SCALE = 0.5


def est_frames(sid):
    E = {}
    for ch in sorted(glob.glob(f"{sd(sid)}/estdepth/chunk_*.npz")):
        z = np.load(ch)
        for i, t in enumerate(z["t"]): E[int(t)] = (z["depth"][i].astype(np.float32), z["conf"][i], z["K"].astype(float))
    return E


def _valid(d, c):
    v = (d > 0.1) & (d < 15) & (c >= 2)
    mx = ndi.maximum_filter(np.where(v, d, 0), 3); mn = ndi.minimum_filter(np.where(v, d, 1e9), 3)
    return v & ~(mx / np.maximum(mn, 1e-6) > 1.12)


def per_frame(GR, raster, sc, scene_dir, pk, sid, pan, segs, E=None):
    E = E if E is not None else est_frames(sid)
    frames = [t for t in sorted(E) if t in pk.cam][::STEP]
    if not frames: return [], {}
    R = render(GR, raster, sc, frames, SCALE, scene_dir, pk); out = []
    for f in frames:
        dr, idx = R[f]; H, W = idx.shape; d, c, K = E[f]
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST); c = cv2.resize(c.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        v = _valid(d, c) & ~W221.person_mask(pan, segs, f, (H, W))
        thru = v & (idx > 0) & (d > dr * 1.2 + 0.3); none = v & (idx == 0)
        out.append((f, d, v, thru, none, idx))
    return out, E


def wall_stats(sc, PF):
    st = {}
    for f, d, v, thru, none, idx in PF:
        ids, cnt = np.unique(idx[v & (idx > 0)], return_counts=True)
        for i, n in zip(ids, cnt):
            x = sc["objects"][int(i) - 1]
            if x.get("category") != "wall" or n < 50: continue
            t = int((thru & (idx == i)).sum()); a = st.setdefault(x["id"], dict(fr=0, share=[]))
            a["share"].append(t / n); a["fr"] += 1
    return st


def calibrate(stats_by_seg):
    """stats_by_seg: {sid: wall_stats(gold)} (from p1_l6 --detect runs) -> thresholds above the gold maxima"""
    mx = 0.0; where = None
    for k, st in stats_by_seg.items():
        for w, a in st.items():
            sh = sorted(a["share"], reverse=True); s3 = sh[2] if len(sh) >= 3 else 0.0     # 3rd best frame share (robust to one bad frame)
            if s3 > mx: mx, where = s3, f"{k}:{w}"
    r = dict(gold_max_share_3rd=round(mx, 4), where=where, share=round(min(mx + 0.05, 0.95), 3), nf=3); jdump(r, CALF); return r


def thr(): return jload(CALF) if os.path.exists(CALF) else dict(share=0.5, nf=3)


def detect_from(sc, PF):
    T = thr(); st = wall_stats(sc, PF); out = []
    for w, a in st.items():
        k = sum(1 for s in a["share"] if s >= T["share"])
        if k >= T["nf"]: out.append(dict(id=w, frames=k, share_max=round(max(a["share"]), 3)))
    ns = none_share(PF)
    if ns > T.get("none_max", 1.0) + 0.01: out.append(dict(id="__open__", none_share=round(ns, 4)))   # estimated depth sees a surface where nothing is built
    return out


def points(sc, PF, drop_ids, K_full, pk):
    """estimated-depth pixels behind the dropped walls or on no blockout -> (N, 8) like W221.holes"""
    drop_idx = {i + 1 for i, x in enumerate(sc["objects"]) if x["id"] in drop_ids}; pts = []
    for f, d, v, thru, none, idx in PF:
        m = none | (thru & np.isin(idx, list(drop_idx)))
        if m.sum() < 30: continue
        K, c2w = pk.cam[f]; H, W = d.shape; sx = W / pk.W; sy = H / pk.H
        vv, uu = np.mgrid[0:H, 0:W]
        x = ((uu + 0.5) / sx - K[0, 2]) / K[0, 0] * d; y = ((vv + 0.5) / sy - K[1, 2]) / K[1, 1] * d
        Pc = np.dstack([x, y, d]); du = np.zeros_like(Pc); dv = np.zeros_like(Pc); du[:, 1:-1] = Pc[:, 2:] - Pc[:, :-2]; dv[1:-1] = Pc[2:] - Pc[:-2]
        n = np.cross(du, dv); nn = np.linalg.norm(n, axis=2, keepdims=True); n = n / np.maximum(nn, 1e-9)
        ok = m & (nn[..., 0] > 0); ok[:, [0, -1]] = False; ok[[0, -1]] = False
        gl = np.abs(Pc[:, 2:, 2] - Pc[:, :-2, 2]); gv = np.abs(Pc[2:, :, 2] - Pc[:-2, :, 2])
        sm = np.zeros_like(ok); sm[1:-1, 1:-1] = (gl[1:-1] < 0.05 * d[1:-1, 1:-1]) & (gv[:, 1:-1] < 0.05 * d[1:-1, 1:-1]); ok &= sm
        r, c = np.nonzero(ok[::2, ::2]); r, c = r * 2, c * 2
        Pw = Pc[r, c] @ c2w[:3, :3].T + c2w[:3, 3]; Nw = n[r, c] @ c2w[:3, :3].T
        cam = c2w[:3, 3]; s = np.sign(np.sum(Nw * (cam - Pw), axis=1)); Nw *= s[:, None]
        pts.append(np.c_[Pw, Nw, np.full(len(Pw), cam[2]), np.full(len(Pw), f)])
    return np.concatenate(pts) if pts else np.zeros((0, 8))


def fix(sc, items, PF, pk):
    drop = {it["id"] for it in items if it["id"] != "__open__"}
    P = points(sc, PF, drop, None, pk)
    fz = [float(np.mean(np.asarray(x["poly"])[:, 2])) for x in sc["objects"] if x.get("category") == "floor" and "poly" in x]
    new = W221.build(P, fz, tag="w231")
    if not drop and not new: return 0
    sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop] + new
    return len(drop) + len(new)


def none_share(PF):
    a = sum(int(none.sum()) for f, d, v, thru, none, idx in PF); b = sum(int(v.sum()) for f, d, v, thru, none, idx in PF); return a / max(b, 1)


if __name__ == "__main__":
    # python p1_w231.py --cal [KEY ...]  (GPU, main env): gold tally on the segments that have estimated depth
    import chk_in as CK
    keys = [a for a in sys.argv[2:]] or [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip() and os.path.exists(f"{sd(l.strip())}/estdepth/DONE")]
    S = {}; NS = {}
    for k in keys:
        pk = CK.Pkg(pkg(k)); M = CK.Metric(pk); g = gold_scene(k); sc = jload(g)
        pan = np.load(f"{sd(k)}/obj_work/pan.npz")["pan"]; segs = jload(f"{sd(k)}/obj_work/pan_segments.json")
        PF, _ = per_frame(M.GR, M.raster, sc, os.path.dirname(os.path.abspath(g)), pk, k, pan, segs)
        S[k] = wall_stats(sc, PF); NS[k] = round(none_share(PF), 4)
        top = sorted(((sorted(a["share"], reverse=True)[2] if len(a["share"]) >= 3 else 0, w) for w, a in S[k].items()), reverse=True)[:3]
        print(k, "none_share", NS[k], "top walls (3rd-best share)", [(round(s, 3), w) for s, w in top], flush=True)
    r = calibrate(S); r["gold_none_share"] = NS; r["none_max"] = max(NS.values()) if NS else 0; jdump(r, CALF); print(r)
