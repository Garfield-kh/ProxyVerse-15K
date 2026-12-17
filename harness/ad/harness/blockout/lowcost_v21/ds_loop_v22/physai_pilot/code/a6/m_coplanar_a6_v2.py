

import argparse, json, os, copy
import numpy as np
from scipy.spatial import cKDTree

COS = np.cos(np.deg2rad(3.0)); DMAX = 0.05; AMIN = 0.25

def faces(p):
    c = np.array(p["center"], float); sz = np.array(p["size"], float); R = np.array(p["R"], float)
    out = []
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for s in (-1, 1):
            n = R[:, k] * s; fc = c + n * sz[k] / 2
            out.append((n, fc, R[:, a], R[:, b], sz[a], sz[b], k, s))
    return out

def rect_overlap(f1, f2):

    n1, c1, u1, v1, a1, b1 = f1[:6]; n2, c2, u2, v2, a2, b2 = f2[:6]
    corners = np.array([c2 + su * u2 * a2 / 2 + sv * v2 * b2 / 2 for su in (-1, 1) for sv in (-1, 1)])
    pu = (corners - c1) @ u1; pv = (corners - c1) @ v1
    lo2 = np.array([pu.min(), pv.min()]); hi2 = np.array([pu.max(), pv.max()])
    lo1 = np.array([-a1 / 2, -b1 / 2]); hi1 = -lo1
    lo = np.maximum(lo1, lo2); hi = np.minimum(hi1, hi2)
    wh = np.clip(hi - lo, 0, None)
    return float(wh[0] * wh[1]), lo, hi, lo1, hi1, lo2, hi2

GROUND_CATS = ("road", "terrain", "ground", "marking", "sidewalk", "curb")

def poly_side_parts(S):

    out = []
    for o in S["objects"]:
        if "poly" not in o or float(o.get("thickness", 0)) < 0.3 or o.get("category") in GROUND_CATS: continue
        P = np.array(o["poly"], float); th = float(o["thickness"])
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]; e = b[:2] - a[:2]; L = np.linalg.norm(e)
            if L < 0.5: continue
            u = np.r_[e / L, 0]; n = np.array([-u[1], u[0], 0.0]); z = (a[2] + b[2]) / 2
            out.append(dict(shape="box", center=[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z - th / 2], size=[L, 0.001, th],
                            R=np.stack([u, n, [0, 0, 1.0]], 1).tolist(), _poly=o["id"]))
    return out

def skirt_scope_fix(S):

    n = 0
    for o in S["objects"]:
        sk = o.get("skirt_a5")
        if sk and o.get("category") not in GROUND_CATS and float(o.get("thickness", 0)) != float(sk["thickness_before"]):
            o["thickness"] = sk["thickness_before"]; o["skirt_a5"] = dict(sk, reverted_a6="non-ground class"); n += 1
    return n

def detect(S):
    refs = [p for o in S["objects"] if o.get("category") in ("building", "wall") for p in o.get("parts", []) if p.get("shape") == "box"]
    pp = poly_side_parts(S)
    allp = refs + pp
    pairs = find_pairs(allp)
    n_poly = sum(1 for i, j, _ in pairs if ("_poly" in allp[i]) != ("_poly" in allp[j]))
    n_pp = sum(1 for i, j, _ in pairs if "_poly" in allp[i] and "_poly" in allp[j] and allp[i]["_poly"] == allp[j]["_poly"])
    return len(pairs) - n_pp, n_poly

def find_pairs(parts):
    cs = np.array([p["center"] for p in parts]); rad = np.array([np.linalg.norm(p["size"]) / 2 for p in parts])
    T = cKDTree(cs); rmax = rad.max() if len(rad) else 0
    F = [faces(p) for p in parts]; res = []
    for i in range(len(parts)):
        for j in T.query_ball_point(cs[i], rad[i] + rmax + 0.1):
            if j <= i or np.linalg.norm(cs[i] - cs[j]) > rad[i] + rad[j] + 0.1: continue
            best = None
            for f1 in F[i]:
                for f2 in F[j]:
                    if f1[0] @ f2[0] < COS: continue
                    if abs((f2[1] - f1[1]) @ f1[0]) > DMAX: continue
                    ar = rect_overlap(f1, f2)
                    if ar[0] > AMIN and (best is None or ar[0] > best[0][0]): best = (ar, f1, f2)
            if best: res.append((i, j, best))
    return res

def fix_pair(parts, i, j, best):
    (area, lo, hi, lo1, hi1, lo2, hi2), f1, f2 = best
    A1 = f1[4] * f1[5]; A2 = f2[4] * f2[5]

    if A1 >= A2: Li, si, fL, fs = i, j, f1, f2
    else: Li, si, fL, fs = j, i, f2, f1
    area, lo, hi, loL, hiL, los, his = rect_overlap(fL, fs)
    As = (his - los).prod()
    if As <= 0: return "skip", None
    if area >= 0.8 * As:
        return "contained", ("drop", si)

    ulo = np.minimum(loL, los); uhi = np.maximum(hiL, his)
    uni = (hiL - loL).prod() + As - area
    if uni >= 0.85 * (uhi - ulo).prod():
        pL = parts[Li]; ps = parts[si]
        n, cf, u, v = fL[0], fL[1], fL[2], fL[3]
        k = fL[6]; szL = np.array(pL["size"], float); R = np.array(pL["R"], float)
        th = max(szL[k], float(np.array(ps["size"])[fs[6]]))
        mid = (ulo + uhi) / 2; ext = uhi - ulo
        c = cf + u * mid[0] + v * mid[1] - n * th / 2
        a, b = [jj for jj in range(3) if jj != k]
        sz = np.zeros(3); sz[k] = th; sz[a] = ext[0]; sz[b] = ext[1]
        newp = dict(pL); newp["center"] = c.tolist(); newp["size"] = sz.tolist(); newp["a6_coplanar"] = "union merge"
        return "merge", ("merge", Li, si, newp)

    for d in (0, 1):
        o = 1 - d
        if lo[o] <= los[o] + 1e-3 and hi[o] >= his[o] - 1e-3:

            left = lo[d] - los[d]; right = his[d] - hi[d]
            keep_lo, keep_hi = (los[d], lo[d]) if left >= right else (hi[d], his[d])
            if keep_hi - keep_lo < 0.3: return "clip_drop", ("drop", si)
            ps = parts[si]; R = np.array(ps["R"], float); sz = np.array(ps["size"], float); c = np.array(ps["center"], float)
            axw = fL[2] if d == 0 else fL[3]

            ka = int(np.argmax(np.abs(R.T @ axw)))
            cur_lo = ((c - fL[1]) @ axw) - sz[ka] / 2
            shift = (keep_lo + keep_hi) / 2 - ((c - fL[1]) @ axw)
            newp = dict(ps); sz2 = sz.copy(); sz2[ka] = keep_hi - keep_lo
            newp["center"] = (c + axw * shift).tolist(); newp["size"] = sz2.tolist(); newp["a6_coplanar"] = "1-D clip"
            return "clip", ("replace", si, newp)
    return "remaining", None

MODE = "full"

def run(S, max_pass=6):
    S = copy.deepcopy(S)
    stats = dict(before=None, after=None, contained=0, merge=0, clip=0, clip_drop=0, remaining=0)
    for it in range(max_pass + 1):
        refs = [(oi, pi) for oi, o in enumerate(S["objects"]) if o.get("category") in ("building", "wall")
                for pi, p in enumerate(o.get("parts", [])) if p.get("shape") == "box" and not p.get("_dead")]
        parts = [S["objects"][oi]["parts"][pi] for oi, pi in refs]
        pairs = find_pairs(parts)
        if stats["before"] is None: stats["before"] = len(pairs)
        if it == max_pass: break
        touched = set(); nfix = 0
        for i, j, best in sorted(pairs, key=lambda t: -t[2][0][0]):
            if i in touched or j in touched: continue
            kind, act = fix_pair(parts, i, j, best)
            if act is None: continue
            if MODE == "contained" and kind != "contained": stats["remaining"] += 1; continue
            stats[kind] += 1; nfix += 1
            if act[0] == "drop":
                oi, pi = refs[act[1]]; S["objects"][oi]["parts"][pi]["_dead"] = 1; touched.add(act[1])
            elif act[0] == "merge":
                oi, pi = refs[act[1]]; S["objects"][oi]["parts"][pi] = act[3]
                oj, pj = refs[act[2]]; S["objects"][oj]["parts"][pj]["_dead"] = 1; touched.update((act[1], act[2]))
            elif act[0] == "replace":
                oi, pi = refs[act[1]]; S["objects"][oi]["parts"][pi] = act[2]; touched.add(act[1])
        if nfix == 0: break
    stats["after"] = len(pairs)
    objs = []
    for o in S["objects"]:
        if "parts" in o and any(p.get("_dead") for p in o["parts"]):
            o["parts"] = [p for p in o["parts"] if not p.get("_dead")]
            if not o["parts"]: continue
            o.setdefault("provenance_a6", {})["coplanar"] = "coplanar duplicate parts removed/merged"
        objs.append(o)
    S["objects"] = objs
    return S, stats

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--mode", default="full", choices=["full", "contained"])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); global MODE; MODE = a.mode
    S = json.load(open(a.scene))
    if a.detect_only:
        n, npoly = detect(S); json.dump(dict(coplanar_ovl=n, polyside=npoly), open(f"{a.out}/coplanar.json", "w")); print("COPLANAR_OVL", n, npoly); return
    det0 = detect(S)
    n_sk = skirt_scope_fix(S)
    S2, st = run(S)
    det1 = detect(S2)
    st.update(det_before=det0[0], det_before_polyside=det0[1], skirt_reverted=n_sk, det_after=det1[0], det_after_polyside=det1[1])
    json.dump(st, open(f"{a.out}/coplanar.json", "w"), indent=1)
    json.dump(S2, open(f"{a.out}/scene.json", "w")); print(st)

if __name__ == "__main__":
    main()
