#!/usr/bin/env python3
"""oh_detect.py SCENE.json KEY OUT.json -- overhead structure (road bridge / footbridge / skyway / interchange) detection D1 (overhead_v40).
Uses only real LiDAR points.npz (photo-segmentation pseudo-depth points points_static_sem are only used for the vegetation fraction) and the camera trajectory; rule-based, no large model.
Trajectory frame (s = arc length along the trajectory, d = lateral): both trajectory ends are extended straight along the camera heading by EXT m.
Overhead points = LiDAR points 4.3-16 m above ground with |d| < 12. Per arc-length slice, measure lateral coverage directly above the lane (|d| < 4); continuous high-coverage runs = candidates;
then require: not too long (elevated roads along the route are handled separately), flat bottom, clearance under the bridge, not vegetation, no existing entity in v6."""
import json, sys, os, numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
EXT = 80.0; CELL = 0.5; HMIN = 4.3; HMAX = 16.0
NONSOLID = {"terrain", "marking", "road", "sidewalk", "crosswalk", "curb", "lane", "parking", "ground", "grass"}


def cam_path(S):
    C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
    Fw = np.array([np.asarray(f["c2w"], float)[:3, 2] for f in S["frames"]])[:, :2]
    keep = [0]
    for i in range(1, len(C)):
        if np.linalg.norm(C[i, :2] - C[keep[-1], :2]) > 0.5: keep.append(i)
    Q = C[keep, :2]
    f0 = Fw[:5].mean(0); f0 /= np.linalg.norm(f0) + 1e-9
    f1 = Fw[-5:].mean(0); f1 /= np.linalg.norm(f1) + 1e-9
    pre = np.array([Q[0] - f0 * s for s in np.arange(EXT, 0, -1.0)])
    post = np.array([Q[-1] + f1 * s for s in np.arange(1, EXT + 1, 1.0)])
    Q = np.vstack([pre, Q, post])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    ss = np.arange(0, s[-1], 0.25)
    X = np.c_[np.interp(ss, s, Q[:, 0]), np.interp(ss, s, Q[:, 1])]
    T = np.gradient(X, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    sa, sb = s[len(pre)], s[len(pre) + len(keep) - 1]
    Zc = np.interp(ss, s[len(pre):len(pre) + len(keep)], C[keep, 2]) if len(keep) > 1 else np.full(len(ss), C[0, 2])
    return C, X, T, ss, (sa, sb), Zc


def to_sd(XY, X, T, ss):
    t = cKDTree(X); dd, ii = t.query(XY)
    v = XY - X[ii]; d = T[ii, 0] * v[:, 1] - T[ii, 1] * v[:, 0]
    return ss[ii], d, dd


def solid_boxes(S):
    out = []
    for o in S["objects"]:
        if o.get("category") in NONSOLID or o.get("kind") == "dynamic": continue
        ps = o.get("parts", []) or []
        for p in ps: out.append((o.get("id"), p["center"], p["size"], p.get("R")))
        if ps: continue   # when parts exist the renderer draws parts; boxes are only placeholders (e.g. waymo_8454 overpass_bridge boxes are a big box from the ground; the deck part was removed by f16)
        bx = o.get("boxes")
        if isinstance(bx, str):
            try: bx = json.loads(bx)
            except Exception: bx = None
        if isinstance(bx, list):
            for b in bx:
                if isinstance(b, dict) and b.get("frame", -1) in (-1, None): out.append((o.get("id"), b["center"], b["size"], b.get("R")))
    return out


def occupied_by_v6(S, pts, pad=0.3):
    """pts (N,3) world points; returns the fraction enclosed by v6 solid objects (non-ground, non-dynamic) and the id of the object enclosing the most"""
    hit = np.zeros(len(pts), bool); cnt = {}
    for oid, c, sz, R in solid_boxes(S):
        R = np.eye(3) if R is None else np.asarray(R, float)
        loc = (pts - np.asarray(c, float)) @ R
        h = np.all(np.abs(loc) <= np.asarray(sz, float) / 2 + pad, axis=1)
        if h.any(): cnt[oid] = cnt.get(oid, 0) + int(h.sum())
        hit |= h
    top = sorted(cnt.items(), key=lambda x: -x[1])[:3]
    return (float(hit.mean()) if len(pts) else 0.0), top


def detect(S, key):
    C, X, T, ss, (sa, sb), Zc = cam_path(S)
    z = np.load(ST + key + "/materials/points.npz"); P = z["P"].astype(np.float64); seg = z["lidar_seg"]
    s, d, dd = to_sd(P[:, :2], X, T, ss)
    m = (np.abs(d) < 16) & (dd < 16.5); P, s, d, seg = P[m], s[m], d[m], seg[m]
    # ground: LiDAR p5 per 2 m of arc length with |d| < 6
    nb = int(ss[-1] // 2) + 1; b = np.clip((s // 2).astype(int), 0, nb - 1); g = np.full(nb, np.nan)
    road = np.abs(d) < 6
    # r2: p5 gets pulled several meters underground by wet-road reflections / noise (nus 1098 ground estimated 9 m below the camera) -> limit to 0.5-4 m below the camera and take the lowest "dense enough" 0.2 m layer
    zcb = np.interp(np.arange(nb) * 2 + 1, ss, Zc)
    for k in np.unique(b[road]):
        zz = P[road & (b == k), 2]; zz = zz[(zz > zcb[k] - 4) & (zz < zcb[k] - 0.5)]
        if len(zz) >= 20:
            ed = np.r_[np.arange(zcb[k] - 4, zcb[k] - 0.5, 0.2), zcb[k] - 0.5 + 1e-6]   # also cover the last cell boundary
            hist, ed = np.histogram(zz, bins=ed)
            ok_ = np.where((hist >= 0.25 * hist.max()) & (hist >= 10))[0]                # absolute point count >= 10
            if len(ok_): j = int(ok_[0]); g[k] = float(np.median(zz[(zz >= ed[j]) & (zz <= ed[j + 1])]))
    ok = ~np.isnan(g)
    if ok.sum() < 3: return dict(key=key, cands=[], note="no ground")
    g = np.interp(np.arange(nb), np.where(ok)[0], g[ok]); gb = g[b]
    h = P[:, 2] - gb
    hi = (h > HMIN) & (h < HMAX) & (np.abs(d) < 12)
    hiw = (h > HMIN) & (h < HMAX)   # for lateral extension (|d| < 16)
    # per arc-length slice, "lateral coverage directly above the lane": s 0.5 m x d 1 m grid, core |d| < 4 (8 cells), window s +-1 m
    si = (s // CELL).astype(int); di = np.clip(np.floor(d + 12).astype(int), 0, 23)
    ns = int(ss[-1] // CELL) + 2
    occ = np.zeros((ns, 24), bool); occ[si[hi], di[hi]] = True
    core = occ[:, 8:16]
    win = ndimage.maximum_filter1d(core.astype(np.uint8), size=5, axis=0) > 0
    cov = win.mean(1)
    run = ndimage.binary_closing(cov >= 0.6, structure=np.ones(5)) & (cov > 0)
    rl, nr = ndimage.label(run)
    zs = np.load(ST + key + "/materials/points_static_sem.npz"); PS = zs["xyz"].astype(np.float64); SM = zs["sem"]
    s2, d2, dd2 = to_sd(PS[:, :2], X, T, ss); m2 = (np.abs(d2) < 16) & (dd2 < 16.5)
    PS, SM, s2, d2 = PS[m2], SM[m2], s2[m2], d2[m2]
    h2 = PS[:, 2] - g[np.clip((s2 // 2).astype(int), 0, nb - 1)]
    cands = []
    for c in range(1, nr + 1):
        idx = np.where(rl == c)[0]; sl, sh = idx.min() * CELL - 1.0, (idx.max() + 1) * CELL + 1.0
        pin = hi & (s >= sl) & (s <= sh)
        pc = pin & (np.abs(d) < 4)
        if pc.sum() < 15: continue
        info = dict(s=[round(float(sl), 1), round(float(sh), 1)], npts=int(pin.sum()), npts_core=int(pc.sum()),
                    traj_s=[round(float(sa), 1), round(float(sb), 1)], cov=round(float(cov[idx].mean()), 2))
        rej = []
        if sh - sl > 40: rej.append("long_along")
        # bottom face: lowest height per core cell (s 0.5 x d 1)
        cid = si[pc] * 24 + di[pc]; uc = np.unique(cid)
        mins = np.asarray(ndimage.minimum(h[pc], labels=cid, index=uc))
        hb = float(np.percentile(mins, 10)); info["h_bottom"] = round(hb, 2)
        info["h_top"] = round(float(np.percentile(h[pc], 97)), 2)
        info["bottom_std"] = round(float(np.std(mins)), 2)
        if np.std(mins) > 1.5: rej.append("bottom_not_flat")
        if hb < HMIN + 0.3: rej.append("bottom_at_cut")   # bottom face hugging the 4.3 m cut line = still connected downward (tree crown / building), not a floating deck
        # clearance under the bridge: fraction of core footprint cells with LiDAR points between 2.5 m and bottom-0.6 m
        fp = np.zeros((ns, 24), bool); fp[si[pc], di[pc]] = True
        und = (h > 2.5) & (h < hb - 0.6) & (np.abs(d) < 4) & (s >= sl) & (s <= sh)
        ub = np.zeros((ns, 24), bool); ub[si[und], di[und]] = True
        info["under_frac"] = round(float((ub & fp).sum() / max(fp.sum(), 1)), 2)
        if info["under_frac"] > 0.4: rej.append("not_clear_below")
        lab_ok = seg[pc] > 0   # Waymo 0 = TYPE_UNDEFINED and -1 = unlabeled; neither counts as valid semantics
        info["lidar_veg"] = round(float(np.isin(seg[pc][lab_ok], [15, 16]).mean()), 2) if lab_ok.sum() >= 20 else None
        q = (h2 > HMIN) & (h2 < HMAX) & (s2 >= sl) & (s2 <= sh) & (np.abs(d2) < 5) & (SM < 255)
        if q.sum() >= 30:
            info["photo_veg"] = round(float((SM[q] == 8).mean()), 2); info["photo_bld"] = round(float(np.isin(SM[q], [2, 3, 4]).mean()), 2)
        else: info["photo_veg"] = None
        if (info["lidar_veg"] or 0) > 0.3 or (info["photo_veg"] or 0) > 0.5: rej.append("vegetation")
        Pc = P[pc]
        cov6, top6 = occupied_by_v6(S, Pc[np.random.default_rng(0).choice(len(Pc), min(400, len(Pc)), replace=False)])
        info["v6_cover"] = round(cov6, 2); info["v6_top"] = top6
        if cov6 > 0.5: rej.append("v6_has")
        # lateral extent: d cells within |d| < 12 continuously containing overhead points outward from the core (1-cell gaps allowed)
        # lateral extent: 1 m cells within the same height band (bottom-0.5 .. top+1) and |d| < 16 continuously containing points outward from the core (1-cell gaps allowed)
        band = hiw & (s >= sl) & (s <= sh) & (h > hb - 0.5) & (h < info["h_top"] + 1.0)
        colocc = np.zeros(32, bool); colocc[np.clip(np.floor(d[band] + 16).astype(int), 0, 31)] = True
        lo = 12; hi_ = 19
        while lo - 1 >= 0 and (colocc[lo - 1] or (lo - 2 >= 0 and colocc[lo - 2])): lo -= 1
        while hi_ + 1 < 32 and (colocc[hi_ + 1] or (hi_ + 2 < 32 and colocc[hi_ + 2])): hi_ += 1
        info["d"] = [lo - 16, hi_ + 1 - 16]
        # vertical supports under the bridge (pier candidates): LiDAR points inside the footprint with |d| >= 2.5 and 0.5..bottom-0.5 m, clustered on a 1 m grid, vertical span >= 60% of clearance
        sup = (h > 0.5) & (h < hb - 0.5) & (s >= sl) & (s <= sh) & (np.abs(d) >= 2.5) & (d >= info["d"][0] - 1) & (d <= info["d"][1] + 1)
        piers = []
        if sup.any():
            dbin = np.floor(d[sup]).astype(int)
            for v in np.unique(dbin):
                mm = dbin == v; hh = h[sup][mm]
                if mm.sum() >= 15 and (np.percentile(hh, 95) - np.percentile(hh, 5)) >= 0.6 * (hb - 1.0):
                    piers.append(dict(d=float(v + 0.5), s=float(np.median(s[sup][mm])), n=int(mm.sum())))
        info["piers_lidar"] = piers   # not used by the fix since r2 (binning by d only stitches points from different places into fake piers; trials also showed fake walls beside the lane)
        # world-frame bridge bottom: p10 of the lowest "world z" per core cell
        wmins = np.asarray(ndimage.minimum(P[pc, 2], labels=cid, index=uc))
        zb_w = float(np.percentile(wmins, 10)); info["z_bottom_world"] = round(zb_w, 2)
        # grow along the road (r2): Waymo top LiDAR cannot see directly overhead, so the deck only leaves points at its front/back edges;
        # within |d| < 8 and the same height band world z in [bottom-0.5, bottom+3], grow forward/backward from the candidate run, gaps <= 6 m, total length <= 60 m
        bandp = (np.abs(d) < 8) & (P[:, 2] > zb_w - 0.5) & (P[:, 2] < zb_w + 3.0) & (h > HMIN - 0.5)
        sb_ = np.sort(s[bandp]); g0, g1 = sl + 1.0, sh - 1.0
        GAP = 6.0 if key.startswith("waymo") else 3.0   # nus 32-beam LiDAR can see the bridge bottom, so a gap is a real gap: only 3 m allowed
        if len(sb_):
            up = sb_[sb_ > g1]
            for v in up:
                if v - g1 <= GAP: g1 = v
                else: break
            dn = sb_[sb_ < g0][::-1]
            for v in dn:
                if g0 - v <= GAP: g0 = v
                else: break
        info["s_grown"] = [round(float(g0), 2), round(float(g1), 2)]
        if g1 - g0 > 60: rej.append("grown_too_long")
        # along-road distribution of core points: densest 1 m run + shortest interval covering 60% of points (for the thin footbridge template)
        sc = np.sort(s[pc]); k60 = max(int(0.6 * len(sc)), 1)
        w = sc[k60 - 1:] - sc[:len(sc) - k60 + 1]; j = int(np.argmin(w))
        info["s_core60"] = [round(float(sc[j]), 2), round(float(sc[j + k60 - 1]), 2)]
        info["rej"] = rej
        # geometry: crossing direction = trajectory normal at the slice midpoint
        sm = (sl + sh) / 2; k = int(np.argmin(np.abs(ss - sm))); t = T[k]; nrm = np.array([-t[1], t[0]])
        ctr = X[k] + nrm * (info["d"][0] + info["d"][1]) / 2
        zg = float(np.median(gb[pc]))
        info["deck"] = dict(s_mid=round(float(sm), 2), center_xy=[round(float(v), 3) for v in ctr], span_dir=[round(float(v), 4) for v in nrm], along_dir=[round(float(v), 4) for v in t],
                            span=float(info["d"][1] - info["d"][0]), depth=round(float(sh - sl - 2.0), 2), z_ground=round(zg, 2), z_bottom=round(zg + hb, 2))
        cands.append(info)
    trajxy = [[round(float(a), 2), round(float(b), 2)] for a, b in C[::2, :2]]
    return dict(key=key, cands=cands, traj_xy=trajxy)


if __name__ == "__main__":
    S = json.load(open(sys.argv[1])); r = detect(S, sys.argv[2])
    json.dump(r, open(sys.argv[3] + ".new", "w"), indent=1)
    os.replace(sys.argv[3] + ".new", sys.argv[3])
    for c in r["cands"]:
        print(r["key"], c["s"], c["traj_s"], c["d"], c["npts_core"], c["cov"], c["h_bottom"], c["h_top"], c["bottom_std"], c["under_frac"],
              c["lidar_veg"], c.get("photo_veg"), c["v6_cover"], c["rej"])
