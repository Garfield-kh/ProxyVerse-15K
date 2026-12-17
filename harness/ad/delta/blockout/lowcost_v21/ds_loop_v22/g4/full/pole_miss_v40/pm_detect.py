#!/usr/bin/env python3
"""pm_detect.py SCENE KEY OUT.json -- detection of whole missing poles (pole_miss_v40)
Find vertical slender columns in LiDAR P (GT): 0.3 m grid, >= MINBIN occupied 0.5 m height bins at 0.5-6 m above ground;
slender: small horizontal spread of points within 0.5 m; isolated: few points at the same height in the 0.8-2.0 m ring (excludes walls, tree crowns);
semantics: Waymo lidar_seg majority 8/9/10 in the column supports, 14/15/16 (building/vegetation/trunk) vetoes; nus has no LiDAR semantics, points_static_sem 5/6/7 (projected photo segmentation) is only a hint.
Excluded: an existing pole/traffic light/sign/traffic_sign/signal arm/fixture/beam within 2 m; inside the horizontal bounding box (+0.3 m) of another entity (building/wall/tree/vehicle...).
Ground: 5th percentile of LiDAR on a 2 m grid; fewer than 8 low points within 2.5 m (no reliable ground) -> no candidate."""
import json, sys, os, numpy as np, collections
from scipy.spatial import cKDTree
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
POLELIKE = {"pole", "traffic light", "traffic_light", "sign", "traffic_sign", "signal arm", "fixture", "beam"}
GROUND = {"terrain", "marking", "road", "crosswalk", "curb", "sidewalk", "lane", "parking", "ground"}

def obj_aabbs(o):
    """Returns [(cx,cy,R2x2,hx,hy,zmin,zmax)] horizontal oriented boxes; parts first, else static boxes, else poly (as AABB)."""
    out = []
    items = o.get("parts") or [b for b in (o.get("boxes") or []) if isinstance(b, dict) and b.get("frame") == -1]
    for p in items:
        if p.get("center") is None or p.get("size") is None: continue
        c = np.asarray(p["center"], float); s = np.asarray(p["size"], float) / 2; R = np.asarray(p.get("R") or np.eye(3), float)
        e = np.abs(R) @ s
        if abs(R[2, 2]) > 0.95: out.append((c[0], c[1], R[:2, :2], s[0], s[1], c[2] - e[2], c[2] + e[2]))
        else: out.append((c[0], c[1], np.eye(2), e[0], e[1], c[2] - e[2], c[2] + e[2]))
    if not out and o.get("poly"):
        q = np.asarray(o["poly"], float); z0 = q[:, 2].min() if q.shape[1] > 2 else -1e3
        out.append(((q[:,0].min()+q[:,0].max())/2, (q[:,1].min()+q[:,1].max())/2, np.eye(2), (q[:,0].max()-q[:,0].min())/2, (q[:,1].max()-q[:,1].min())/2, z0, z0 + float(o.get("height", 3))))
    return out

def in_obb(bb, xy, pad=0.3):
    d = bb[2].T @ (np.asarray(xy) - [bb[0], bb[1]])
    return abs(d[0]) < bb[3] + pad and abs(d[1]) < bb[4] + pad

def main(scene, key, outp, MINBIN=None):
    S = json.load(open(scene)); m = ST + key + "/materials/"
    z = np.load(m + "points.npz"); P = z["P"].astype(np.float64); seg = z["lidar_seg"] if "lidar_seg" in z.files else -np.ones(len(P), int)
    waymo = key.startswith("waymo")
    if MINBIN is None: MINBIN = 5 if waymo else 4
    T = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
    # only within 45 m of the trajectory
    dT = cKDTree(T[:, :2]).query(P[:, :2])[0]; keep = dT < 45; P = P[keep]; seg = seg[keep]
    # ground grid (2 m, 5th percentile)
    g = np.floor(P[:, :2] / 2).astype(int); gd = collections.defaultdict(list)
    for i, k in enumerate(map(tuple, g)): gd[k].append(P[i, 2])
    gk = np.array(list(gd.keys()))
    def gcell(v):   # independent low-point support is required (>= 8 points within 0.3 m above the 5th percentile, with height spread <= 0.3 m) to count as ground
        if len(v) < 8: return np.nan
        v = np.asarray(v); q = np.percentile(v, 5); lo = v[(v >= q - 0.3) & (v <= q + 0.3)]
        return q if len(lo) >= 8 and np.percentile(lo, 90) - np.percentile(lo, 10) <= 0.3 else np.nan
    gz = np.array([gcell(v) for v in gd.values()])
    ok = np.isfinite(gz)
    if ok.sum() < 4:
        json.dump(dict(key=key, n_seed=0, cands=[], note="no ground cells"), open(outp + ".new", "w")); os.replace(outp + ".new", outp); print(key, "no ground"); return
    GT = cKDTree((gk[ok] + .5) * 2); gzz = gz[ok]
    def ground(xy):
        d, j = GT.query(xy, k=4)
        j = j[d < 2.5]
        return float(np.median(gzz[j])) if len(j) else None
    gi = GT.query(P[:, :2])[1]; hag = P[:, 2] - gzz[gi]
    A = (hag > 0.5) & (hag < 15); Pa = P[A]; ha = hag[A]; sa = seg[A]
    KT = cKDTree(Pa[:, :2])
    cell = np.floor(Pa[:, :2] / 0.3).astype(int)
    bins = collections.defaultdict(set)
    for (cx, cy), h in zip(map(tuple, cell), ha):
        if h < 6: bins[(cx, cy)].add(int(h / 0.5))
    # merge 3x3 neighbour cells (nus LiDAR is sparse with horizontal smearing; one cell has too few height bins)
    nb3 = {}
    for (cx, cy) in bins:
        u = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1): u |= bins.get((cx + dx, cy + dy), set())
        nb3[(cx, cy)] = u
    seeds = [(len(b), k) for k, b in nb3.items() if len(b) >= MINBIN]
    seeds.sort(reverse=True)
    # existing objects
    pl = []; boxes = []
    for o in S["objects"]:
        c = o.get("category")
        if c in GROUND or o.get("kind") == "dynamic": continue
        for bb in obj_aabbs(o):
            if c in POLELIKE: pl.append((bb[0], bb[1]))
            else: boxes.append((c, o.get("id"), bb))
    PL = cKDTree(np.array(pl)) if pl else None
    cands = []; taken = []
    for nb, (cx, cy) in seeds:
        xy0 = (np.array([cx, cy]) + .5) * 0.3
        ii = np.array(KT.query_ball_point(xy0, 0.5))
        if len(ii) < 8: continue
        sel = ii[(ha[ii] > 0.5) & (ha[ii] < 6)]
        if len(sel) < 6: continue
        xy = Pa[sel, :2].mean(0)
        if any(np.linalg.norm(xy - t) < 2.0 for t in taken): continue
        spread = float(np.sqrt(((Pa[sel, :2] - xy) ** 2).sum(1).mean()))
        jj = np.array(KT.query_ball_point(xy, 2.0)); r = np.linalg.norm(Pa[jj, :2] - xy, axis=1)
        ring = jj[(r > 0.8) & (ha[jj] > 1.0) & (ha[jj] < 6)]
        core = jj[(r < 0.5) & (ha[jj] > 1.0) & (ha[jj] < 6)]
        ring_ratio = len(ring) / max(len(core), 1)
        colz = ha[jj[r < 0.6]]; top = float(np.percentile(colz, 98)); hmin = float(np.percentile(ha[jj[r < 0.6]], 2))
        sc = collections.Counter(sa[jj[r < 0.6]].tolist()); lab = {k: v for k, v in sc.items() if k >= 0}
        nl = sum(lab.values()); polev = sum(lab.get(k, 0) for k in (8, 9, 10)); veto = sum(lab.get(k, 0) for k in (14, 15, 16))
        g0 = ground(xy)
        dpl = float(PL.query(xy)[0]) if PL is not None else 99.
        inside = [(c, i) for c, i, bb in boxes if in_obb(bb, xy) and bb[6] > (g0 if g0 is not None else -1e3) + 1.0]
        dtraj = float(np.linalg.norm(T[:, :2] - xy, axis=1).min())
        c = dict(xy=[round(float(v), 3) for v in xy], ground=None if g0 is None else round(g0, 3), top_hag=round(top, 2), low_hag=round(hmin, 2),
                 nbin=nb, spread=round(spread, 3), ring=round(ring_ratio, 2), ncore=int(len(core)), lab_n=nl, lab_pole=polev, lab_veto=veto,
                 d_pole=round(dpl, 2), inside=inside[:3], d_traj=round(dtraj, 1))
        why = []
        if g0 is None: why.append("no_ground")
        if spread > (0.22 if waymo else 0.30): why.append("fat")
        if ring_ratio > 0.6: why.append("not_isolated")
        if hmin > 2.0: why.append("floating")
        if dpl < 2.0: why.append("has_pole")
        # inside a tree/bush box = most likely a trunk; inside a large building/wall box with an empty LiDAR ring -> the box is too coarse, no veto (Qwen decides)
        if any(ci in ("tree", "shrub", "palm", "vegetation", "bush") for ci, _ in inside) or (inside and ring_ratio > 0.3): why.append("inside_obj")
        if nl >= 5 and veto > polev: why.append("seg_veto")
        if dtraj < 2.5: why.append("on_path")
        c["why"] = why; c["cand"] = not why
        cands.append(c); taken.append(xy)
    R = dict(key=key, n_seed=len(seeds), cands=cands)
    json.dump(R, open(outp + ".new", "w")); os.replace(outp + ".new", outp)
    W = collections.Counter(w for c in cands for w in c["why"])
    print(key, "cols", len(cands), "cand", sum(c["cand"] for c in cands), dict(W))

if __name__ == "__main__": main(*sys.argv[1:4])
