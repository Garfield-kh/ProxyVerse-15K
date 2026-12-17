

import json, os, sys, re, numpy as np
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
STEP, HALF, NS, ARC, COV, RMAX, SPREAD, MINRUN = 5.0, 2.5, 13, 110.0, 0.8, 20.0, 1.5, 40.0
def load(key):
    M = f"{PP}/_staging/{key}/materials"; C = json.load(open(f"{M}/cameras.json")); cams = np.array([np.array(f["c2w"])[:3, 3] for f in C["frames"]]); P = np.load(f"{M}/points.npz")["P"]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cams[:, :2], axis=0), axis=1))]; return cams, P, s
def profile(cams, P, s):
    Ls = np.arange(0, s[-1] + 1e-3, STEP); th = np.radians(np.linspace(-ARC, ARC, NS)); dth = th[1] - th[0]; Rr = np.full((len(Ls), NS), np.nan); Sp = np.full((len(Ls), NS), np.nan); O = []
    from scipy.spatial import cKDTree
    pre = cKDTree(P[:, :2][::1]) if False else None
    for i, l in enumerate(Ls):
        c = np.array([np.interp(l, s, cams[:, a]) for a in range(3)]); j = min(np.searchsorted(s, l), len(s) - 2); a = max(j - 5, 0); b = min(j + 5, len(s) - 1); d = cams[b, :2] - cams[a, :2]; d = d / max(np.linalg.norm(d), 1e-3); n = np.array([-d[1], d[0]]); O.append((c, d, n))
        Q = P - c; al = Q[:, :2] @ d; m = np.abs(al) <= HALF; Q = Q[m]; lat = Q[:, :2] @ n; up = Q[:, 2] + 1.6 - 1.6
        a_ = np.arctan2(lat, up); r = np.hypot(lat, up)
        for k, t in enumerate(th):
            q = (np.abs(a_ - t) <= dth / 2) & (r <= RMAX) & (r >= 1.5)
            if q.sum() >= 5: Rr[i, k] = float(np.median(r[q])); Sp[i, k] = float(np.percentile(r[q], 75) - np.percentile(r[q], 25))
    return Ls, np.degrees(th), Rr, Sp, O
def runs(Ls, th, Rr, Sp):
    mid = np.abs(th) <= 60; rf = []
    for i in range(len(Ls)):
        ok = np.isfinite(Rr[i, mid]) & (Sp[i, mid] < SPREAD); rf.append(ok.mean() >= COV)
    rf = np.array(rf); out = []; i = 0
    while i < len(rf):
        if not rf[i]: i += 1; continue
        j = i
        while j + 1 < len(rf) and (rf[j + 1] or (j + 2 < len(rf) and rf[j + 2])): j += 1
        if (Ls[j] - Ls[i]) >= MINRUN: out.append((i, j))
        i = j + 1
    return rf, out
def det(key):
    cams, P, s = load(key); Ls, th, Rr, Sp, O = profile(cams, P, s); rf, R = runs(Ls, th, Rr, Sp)
    print(key, "len", round(s[-1]), "roofed", int(rf.sum()), "/", len(rf), "runs_m", [(round(Ls[a]), round(Ls[b])) for a, b in R], "r_up", round(float(np.nanmedian(Rr[rf][:, 6])), 1) if rf.any() else None, flush=True)
if sys.argv[1] == "det": det(sys.argv[2])
def smooth_fill(Rr):
    from scipy.ndimage import median_filter
    R = Rr.copy()
    for k in range(R.shape[1]):
        g = np.isfinite(R[:, k])
        if g.sum() >= 2: R[:, k] = np.interp(np.arange(len(R)), np.nonzero(g)[0], R[g, k])
    for i in range(R.shape[0]):
        g = np.isfinite(R[i])
        if g.sum() >= 2: R[i] = np.interp(np.arange(R.shape[1]), np.nonzero(g)[0], R[i, g])
    return median_filter(R, size=(5, 3), mode="nearest")
def poly_obj(i, k, cat, pts):
    return dict(id=f"tunnel_a10b_{i}_{k}", category=cat, kind="stuff", poly=[[float(x) for x in p] for p in pts], thickness=0.12, provenance="LiDAR-fitted tunnel lining (m_tunnel a10b)")
def fix(key, inp, out, rep):
    S = json.load(open(inp)); cams, P, s = load(key); Ls, th, Rr, Sp, O = profile(cams, P, s); rf, R = runs(Ls, th, Rr, Sp)
    if not R: json.dump(dict(key=key, n=0), open(rep, "w")); print(key, "no tunnel"); return
    Rs = smooth_fill(Rr); tr = np.radians(th); rem = {}; chains = []; EXT, NE = 150.0, 15
    for a, b in R:
        ch = [(O[i][0], O[i][1], O[i][2], Rs[i]) for i in range(a, b + 1)]
        if a <= 1:
            c, d, n, r = ch[0]; d3 = np.array([d[0], d[1], 0.0]); ch = [(c - d3 * (EXT * (k + 1) / NE), d, n, r) for k in range(NE)][::-1] + ch
        if b >= len(Ls) - 2:
            c, d, n, r = ch[-1]; d3 = np.array([d[0], d[1], 0.0]); ch = ch + [(c + d3 * (EXT * (k + 1) / NE), d, n, r) for k in range(NE)]
        chains.append(ch)
    flat = [x for ch in chains for x in ch]; CC = np.array([x[0][:2] for x in flat]); DD = np.array([x[1] for x in flat]); NN = np.array([x[2] for x in flat]); ZZ = np.array([x[0][2] for x in flat]); WR = np.array([max(x[3][1], x[3][-2]) for x in flat])
    def bore_of(xy):
        j = ((xy[:, None] - CC[None]) ** 2).sum(2).argmin(1); q = xy - CC[j]; return np.abs((q * DD[j]).sum(1)) <= STEP, (q * NN[j]).sum(1), j
    REM = re.compile(r"building|wall|shelter|\btree|shrub|hedge|bush|fence|guardrail|canopy|bridge|^other", re.I); kept = []; roadpts = []
    for o in S["objects"]:
        cat = str(o.get("category")); ctr = None
        if o.get("kind") == "dynamic": kept.append(o); continue
        if o.get("parts"): ctr = np.array([p["center"] for p in o["parts"]], float)
        elif o.get("boxes"): ctr = np.array([b["center"] for b in o["boxes"]], float)
        elif o.get("poly") is not None:
            a_ = np.array(o["poly"], float)
            if a_.ndim == 2 and a_.shape[1] == 3: ctr = a_
        if ctr is None or not ctr.size: kept.append(o); continue
        inr, lat, j = bore_of(ctr[:, :2])
        if REM.search(cat) and inr.mean() >= 0.5 and np.mean(np.abs(lat) <= WR[j] + 6.0) >= 0.5: rem[cat] = rem.get(cat, 0) + 1; continue
        if re.fullmatch("terrain|sidewalk|curb|road|ground", cat) and inr.mean() >= 0.5 and np.mean(np.abs(lat) <= WR[j] + 1.0) >= 0.5:
            if cat == "road": roadpts.append(ctr)
            rem[cat] = rem.get(cat, 0) + 1; continue
        kept.append(o)
    def pt(x, k):
        c, d, n, r = x; t = tr[k]; return np.array([*(c[:2] + n * (r[k] * np.sin(t))), c[2] + r[k] * np.cos(t)])
    def rd(x, k):
        c, d, n, r = x; return np.array([*(c[:2] + n * (r[k] * np.sin(tr[k]))), c[2] - 1.6 - 0.3])
    nf = 0; RP = np.concatenate(roadpts) if roadpts else None
    def floor_z(x):
        if RP is None: return x[0][2] - 1.6
        q = np.linalg.norm(RP[:, :2] - x[0][:2], axis=1); return float(np.median(RP[q <= 8, 2])) if (q <= 8).sum() >= 3 else x[0][2] - 1.6
    def fl(x, k, z):
        c, d, n, r = x; return np.array([*(c[:2] + n * (r[k] * np.sin(tr[k]))), z])
    for ci, ch in enumerate(chains):
        for i in range(len(ch) - 1):
            A, B = ch[i], ch[i + 1]; za, zb = floor_z(A), floor_z(B)
            kept.append(dict(id=f"tunnel_a10b_floor_{ci}_{i}", category="road", kind="stuff", poly=[list(map(float, p)) for p in (fl(A, 1, za), fl(B, 1, zb), fl(B, NS - 2, zb), fl(A, NS - 2, za))], thickness=0.12, provenance="tunnel floor (m_tunnel a10b)")); nf += 1
            for k in range(1, NS - 2):
                cat = "ceiling" if abs(th[k] + th[k + 1]) / 2 <= 60 else "wall"
                kept.append(poly_obj(f"{ci}_{i}", k, cat, [pt(A, k), pt(B, k), pt(B, k + 1), pt(A, k + 1)])); nf += 1
            for k in (1, NS - 2):
                kept.append(poly_obj(f"{ci}_{i}", f"s{k}", "wall", [rd(A, k), rd(B, k), pt(B, k), pt(A, k)])); nf += 1
    S["objects"] = kept; os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(S, open(out, "w")); r = dict(key=key, runs_m=[(float(Ls[a]), float(Ls[b])) for a, b in R], facets=nf, removed=rem); json.dump(r, open(rep, "w")); print(r, flush=True)
if sys.argv[1] == "fix": fix(*sys.argv[2:6])
