"""W217 FURN_INTERPEN v2 (gold-tally rewrite): two static estimated objects whose PART volumes (not the envelopes: a chair under a
table top, a PC on a desk do not count) interpenetrate by > R_MIN (0.40) of the smaller object's part volume (6^3 samples per part, point-in-OBB);
openings / structure / soft hangings excluded (window, door, curtain, column, arch, duct, pipe, railing, stairs, frame, lamp, rug, bag).
fix (p1_l6.f217): smaller object moved out along its least-penetration axis (<= 0.6 m)."""
import re, numpy as np
EXC = re.compile(r"window|door|curtain|column|pillar|arch|duct|pipe|rail|stair|frame|lamp|light|rug|carpet|mat\b|bag|blind|shade|beam|wall|floor|ceiling|plant|textile|towel|cushion|pillow", re.I)
R_MIN = 0.40      # gold tally: gold max 0.35 (table vs couch, nym Loc29) -> threshold above it
_g = (np.stack(np.meshgrid(*[np.arange(6) / 5 - 0.5] * 3, indexing="ij"), -1).reshape(-1, 3)) * 0.98


def parts(x):
    out = []
    for p in (x.get("parts") or x.get("boxes") or []):
        if "center" not in p or "size" not in p: continue
        out.append((np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float)))
    return out


def inside(X, P):
    m = np.zeros(len(X), bool)
    for c, R, s in P:
        L = (X - c) @ R; m |= np.all(np.abs(L) <= s / 2 + 1e-6, axis=1)
    return m


def samples(P):
    pts, w = [], []
    for c, R, s in P:
        pts.append(c + (_g * s) @ R.T); w.append(np.full(len(_g), np.prod(s) / len(_g)))
    return (np.concatenate(pts), np.concatenate(w)) if pts else (np.zeros((0, 3)), np.zeros(0))


def detect(statics, is_gt):
    xs = [x for x in statics if not is_gt(x) and not EXC.search(f"{x.get('category', '')} {x.get('id', '')}")]
    P = [parts(x) for x in xs]; S = [samples(p) for p in P]
    env = []
    for p in P:
        if not p: env.append(None); continue
        C = np.concatenate([c + (np.array([[a, b, d] for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)]) * s) @ R.T for c, R, s in p]); env.append((C.min(0), C.max(0)))
    out = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if env[i] is None or env[j] is None: continue
            ov = np.minimum(env[i][1], env[j][1]) - np.maximum(env[i][0], env[j][0])
            if np.any(ov <= 0): continue
            vi, vj = S[i][1].sum(), S[j][1].sum()
            a, b = (i, j) if vi <= vj else (j, i)
            Xa, wa = S[a]; r = float(wa[inside(Xa, P[b])].sum() / max(wa.sum(), 1e-9))
            if r > R_MIN: out.append(dict(small=xs[a]["id"], big=xs[b]["id"], cat=(xs[a].get("category"), xs[b].get("category")), r=round(r, 2)))
    return out


def carve(sc, items):
    """W217 fix v3 (local_p1 j round; visual check: lamar_1501 start carries 39 interpenetrating furniture pairs; moving the smaller one out is
    gated OUT there because both are fitted to the scan where they are).  Mesh-route fix (LaMAR / EgoBody, called by p1_l6.f217): the BIGGER object's envelope is
    carved (W222 greedy axis cuts in its box frame; samples inside the smaller object's parts are to be removed, a kept sample costs 3), parts
    mapped with the same per-axis affine.  Nothing is moved.  Returns the number of objects changed."""
    from p1_w222 import _grid, best_cuts
    byid = {x["id"]: x for x in sc["objects"]}; n = 0; drop = set()
    for it in items:
        if it["small"] in drop or it["big"] in drop or it["small"] not in byid or it["big"] not in byid: continue
        a, x = byid[it["small"]], byid[it["big"]]
        # (dropping the smaller of a same-category pair was tried: ego_kitchen lost an armchair inside a sofa and split cabinet pieces,
        #  recall 21 -> 17 for err 0.1069 -> 0.1066 -> removed; pairs are only carved)
        b = x["boxes"][0]; c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float); s = np.asarray(b["size"], float)
        L = _grid() * s; X = c + L @ R.T; free = inside(X, parts(a))
        if not free.any() or free.mean() > 0.88: continue
        lo, hi = best_cuts(L, free, s)
        if np.all(hi - lo > 0.97 * s): continue
        mid = (lo + hi) / 2; k = (hi - lo) / s
        def mp(p):
            pc = np.asarray(p["center"], float); pl = R.T @ (pc - c); p["center"] = (c + R @ (mid + k * pl)).tolist()
            if "size" in p:
                Rp = np.asarray(p.get("R", R), float); M = np.abs(Rp.T @ R)
                p["size"] = (np.asarray(p["size"], float) * (M @ k) / np.maximum(M.sum(1), 1e-6)).tolist()
        for bb in x["boxes"]: mp(bb)
        for p in x.get("parts") or []: mp(p)
        if isinstance(x.get("fixed_by", []), list): x.setdefault("fixed_by", []).append(dict(det="W217c", around=a["id"], scale=np.round(k, 3).tolist()))
        n += 1
    if drop: sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop]
    return n
