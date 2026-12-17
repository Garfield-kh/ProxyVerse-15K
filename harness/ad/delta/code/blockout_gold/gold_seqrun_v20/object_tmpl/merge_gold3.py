

import argparse, collections, copy, json, math, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
G = (__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20")
RNG = np.random.default_rng(0); NS = 3000

def diff(base, lay):
    bi = {o["id"]: o for o in base["objects"]}; li = {o["id"]: o for o in lay["objects"]}
    return dict(changed={i: li[i] for i in li if i in bi and li[i] != bi[i]}, removed=[i for i in bi if i not in li],
                added=[li[i] for i in li if i not in bi], order=[o["id"] for o in lay["objects"]],
                top={k: lay.get(k) for k in set(lay) | set(base) if k not in ("objects",) and lay.get(k) != base.get(k)})

def prism(o):
    return "poly" in o and float(o.get("height") or 0) >= 1.0 and grp(o) == "building"

def static(o):
    if prism(o):
        return True
    return "poly" not in o and o.get("boxes") and len(o["boxes"]) == 1 and o["boxes"][0].get("frame") == -1 and o.get("kind") not in ("human",)

def solids(o):
    if prism(o):
        V = np.asarray(o["poly"], float); z0 = float(V[:, 2].min()) if V.shape[1] > 2 else 0.0
        return [("prism", V[:, :2], z0, z0 + float(o["height"]))]
    out = []
    for p in (o.get("parts") or []):
        if p.get("shape", "box") in ("box", "cyl", "ell", "cone"):
            out.append((p.get("shape", "box"), np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float), p.get("axis")))
    if not out and o.get("boxes"):
        b = o["boxes"][0]; out.append(("box", np.asarray(b["center"], float), np.asarray(b["R"], float), np.asarray(b["size"], float), None))
    return out

FILL = {"box": 1.0, "cyl": math.pi / 4, "ell": math.pi / 6, "cone": math.pi / 12}

def _pip(V, X):
    x, y = X[:, 0:1], X[:, 1:2]; xi, yi = V[:, 0][None], V[:, 1][None]; xj, yj = np.roll(V[:, 0], 1)[None], np.roll(V[:, 1], 1)[None]
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj - yi == 0, 1e-12, yj - yi) + xi)
    return c.sum(1) % 2 == 1

def inside(s, X):
    if s[0] == "prism":
        return _pip(s[1], X) & (X[:, 2] >= s[2]) & (X[:, 2] <= s[3])
    sh, c, R, sz, ax = s; u = (X - c) @ R / np.maximum(sz, 1e-6)
    if sh == "box":
        return np.all(np.abs(u) <= 0.5, 1)
    if sh == "cyl":
        a = 2 if ax is None else int(ax); o = [i for i in range(3) if i != a]
        return (np.hypot(u[:, o[0]], u[:, o[1]]) <= 0.5) & (np.abs(u[:, a]) <= 0.5)
    if sh == "ell":
        return np.linalg.norm(u, axis=1) <= 0.5
    if sh == "cone":
        return (np.abs(u[:, 2]) <= 0.5) & (np.hypot(u[:, 0], u[:, 1]) <= 0.5 * (0.5 - u[:, 2]))
    return np.zeros(len(X), bool)

def sample(S):
    if S and S[0][0] == "prism":
        V, z0, z1 = S[0][1], S[0][2], S[0][3]; lo, hi = V.min(0), V.max(0)
        U = RNG.random((NS * 4, 3)); X = np.c_[lo + U[:, :2] * (hi - lo), z0 + U[:, 2] * (z1 - z0)]; m = inside(S[0], X)
        area = abs(0.5 * np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1]))
        return X[m][:NS], float(area * (z1 - z0))
    vols = np.array([np.prod(s[3]) * FILL[s[0]] for s in S]); tot = vols.sum()
    if tot <= 0:
        return np.zeros((0, 3)), 0.0
    P = []
    for s, v in zip(S, vols):
        n = max(int(NS * v / tot), 8); U = RNG.random((n * 3, 3)) - 0.5; X = s[1] + (U * s[3]) @ s[2].T; X = X[inside(s, X)][:n]; P.append(X)
    return np.concatenate(P), float(tot)

def overlap(A, B):

    X, va = A[0], A[1]
    if not len(X):
        return 0.0
    m = np.zeros(len(X), bool)
    for s in B[2]:
        m |= inside(s, X)
    return va * m.mean()

GRP = {"building": ("building", "wall", "house"), "vehicle": ("car", "truck", "bus", "trailer", "van", "vehicle", "motorcycle", "bicycle",
       "construction_vehicle", "emergency_vehicle"), "vegetation": ("tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"),
       "sign": ("sign", "board", "traffic sign"), "light": ("traffic light", "housing", "traffic_light"), "pole": ("pole", "street light", "lamp")}

def grp(o):
    c = str(o.get("category", "")).lower()
    return next((g for g, cs in GRP.items() if c in cs), c)

TREE = ("tree", "palm tree", "palm")

def is_tree(o):
    return str(o.get("category", "")).lower() in TREE

def trunk_solids(o):
    out = []
    for p in (o.get("parts") or []):
        sz = p["size"]; ax = p.get("axis"); ax = 2 if ax is None else int(ax)
        if p.get("shape", "box") == "cyl" and ax == 2 and max(sz[0], sz[1]) <= 1.0 and sz[2] >= 1.5 * max(sz[0], sz[1]):
            out.append(("cyl", np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float), p.get("axis")))
    if not out and not (o.get("parts") or []) and o.get("boxes"):

        b = o["boxes"][0]; c = np.asarray(b["center"], float); sz = np.abs(np.asarray(b["size"], float)); h = 0.4 * sz[2]
        out.append(("cyl", c + np.array([0, 0, -sz[2] / 2 + h / 2]), np.eye(3), np.array([0.3, 0.3, h]), 2))
    return out

def share_inside(Sa, B):

    if not Sa:
        return 0.0
    X, v = sample(Sa)
    if not len(X):
        return 0.0
    m = np.zeros(len(X), bool)
    for s in B[2]:
        m |= inside(s, X)
    return float(m.mean())

NP = 20000

def aabb(S):
    lo, hi = [], []
    for s in S:
        if s[0] == "prism":
            lo.append(np.r_[s[1].min(0), s[2]]); hi.append(np.r_[s[1].max(0), s[3]])
        else:
            C = s[1] + (np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * s[3]) @ s[2].T
            lo.append(C.min(0)); hi.append(C.max(0))
    return np.min(lo, 0), np.max(hi, 0)

def _in(S, X):
    m = np.zeros(len(X), bool)
    for s in S:
        m |= inside(s, X)
    return m

def pair_ov(A, B):

    lo = np.maximum(A[5][0], B[5][0]); hi = np.minimum(A[5][1], B[5][1])
    if np.any(hi <= lo):
        return 0.0
    X = lo + RNG.random((NP, 3)) * (hi - lo)
    return float(np.prod(hi - lo) * (_in(A[2], X) & _in(B[2], X)).mean())

def uvol(A):

    lo, hi = A[5]; X = lo + RNG.random((NP, 3)) * (hi - lo)
    return float(np.prod(hi - lo) * _in(A[2], X).mean())

def geom(o):
    g = _geom(o); S = g[2]; bb = aabb(S); g = g + (bb,); return g[:1] + (uvol(g),) + g[2:]

def _geom(o):
    S = solids(o); X, v = sample(S)
    if S[0][0] == "prism":
        V = S[0][1]; c = np.r_[(V.min(0) + V.max(0)) / 2, (S[0][2] + S[0][3]) / 2]
        return (X, v, S, c, float(np.linalg.norm(np.r_[V.max(0) - V.min(0), S[0][3] - S[0][2]]) / 2))
    C = np.vstack([s[1] for s in S]); r = max(np.linalg.norm(s[3]) / 2 for s in S)
    return (X, v, S, C.mean(0), r + float(np.max(np.linalg.norm(C - C.mean(0), axis=1))))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", default="")
    ap.add_argument("--bld", required=True); ap.add_argument("--vt", required=True); ap.add_argument("--ot", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gf", default="", help="optional 4th layer: ground_fill scene_filled.json (base + added gfill_ ground objects)")
    ap.add_argument("--write_on_fail", action="store_true", help="write scene.json even when duplicates are found (conflicts / dup ids never)")
    a = ap.parse_args(); t0 = time.time()
    bp = a.base or json.load(open(f"{G}/vehicle_tmpl/picks_map.json"))["picks"][a.key]
    base = json.load(open(bp)); L = {"bld": json.load(open(a.bld)), "vt": json.load(open(a.vt)), "ot": json.load(open(a.ot))}
    if a.gf:
        L["gf"] = json.load(open(a.gf))
    D = {n: diff(base, s) for n, s in L.items()}
    rep = dict(key=a.key, base=bp, inputs=dict(bld=a.bld, vt=a.vt, ot=a.ot, gf=a.gf or None), rule=__doc__,
               layers={n: dict(changed=len(d["changed"]), removed=len(d["removed"]), added=len(d["added"]),
                               changed_cats=dict(collections.Counter(o.get("category") for o in d["changed"].values())),
                               added_cats=dict(collections.Counter(o.get("category") for o in d["added"])),
                               removed_ids=d["removed"][:50], top=sorted(d["top"])) for n, d in D.items()})

    conf = []
    owner = {}
    for n, d in D.items():
        for i, o in d["changed"].items():
            if i in owner and owner[i][1] != o:
                conf.append(dict(id=i, layers=[owner[i][0], n], why="changed by two layers differently"))
            owner.setdefault(i, (n, o))
        for i in d["removed"]:
            if i in owner and owner[i][0] != n:
                conf.append(dict(id=i, layers=[owner[i][0], n], why="changed by one layer, removed by another"))
    rem = {i: n for n, d in D.items() for i in d["removed"]}
    for i, (n, o) in owner.items():
        if i in rem and rem[i] != n:
            conf.append(dict(id=i, layers=[n, rem[i]], why="changed by one layer, removed by another"))
    topv = {}
    for n, d in D.items():
        for k, v in d["top"].items():
            if k == "converted_from":
                continue
            if k in topv and topv[k][1] != v:
                conf.append(dict(id=f"<top:{k}>", layers=[topv[k][0], n], why="top-level key changed by two layers differently"))
            topv.setdefault(k, (n, v))

    out = copy.deepcopy(base); objs = []
    for o in base["objects"]:
        i = o["id"]
        if i in rem:
            continue
        objs.append(copy.deepcopy(owner[i][1]) if i in owner else o)
    src = {}
    for n, d in D.items():
        for o in d["added"]:
            objs.append(copy.deepcopy(o)); src[o["id"]] = n
    for i, (n, _) in owner.items():
        src[i] = n
    out["objects"] = objs
    for k, (n, v) in topv.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    cf = dict(base.get("converted_from") or {})
    for n, s in L.items():
        for k, v in (s.get("converted_from") or {}).items():
            if k not in cf or cf[k] != v:
                cf[f"{k}" if k not in cf else f"{n}:{k}"] = v
    cf["merge_gold3"] = f"merge_gold3.py: base {bp} + bld {a.bld} + vt {a.vt} + ot {a.ot}" + (f" + gf {a.gf}" if a.gf else "")
    out["converted_from"] = cf
    dup = [i for i, c in collections.Counter(o.get("id") for o in objs).items() if c > 1]

    bi = {o["id"]: o for o in base["objects"]}
    st = [o for o in objs if static(o)]; gm = {}; gb = {}
    for o in st:
        gm[o["id"]] = geom(o)
    ids = [o["id"] for o in st]; C = np.array([gm[i][3] for i in ids]); Rr = np.array([gm[i][4] for i in ids]); kd = cKDTree(C)
    touched = set(src)
    pen, dups, warn = [], [], []
    for ia, i in enumerate(ids):
        if i not in touched:
            continue
        for jb in kd.query_ball_point(C[ia], Rr[ia] + Rr.max()):
            j = ids[jb]
            if j == i or (j in touched and j < i) or np.linalg.norm(C[ia] - C[jb]) > Rr[ia] + Rr[jb]:
                continue
            if src.get(i, "base") == src.get(j, "base"):
                continue
            A, B = gm[i], gm[j]; vmin = max(min(A[1], B[1]), 1e-6)
            ov = pair_ov(A, B)
            if ov <= 0:
                continue
            ob = 0.0
            if i in bi and j in bi and static(bi[i]) and static(bi[j]):
                for x in (i, j):
                    if x not in gb:
                        gb[x] = geom(bi[x])
                ob = pair_ov(gb[i], gb[j])
            o1 = next(o for o in st if o["id"] == i); o2 = next(o for o in st if o["id"] == j)
            row = dict(a=i, a_cat=o1.get("category"), a_layer=src.get(i, "base"), b=j, b_cat=o2.get("category"), b_layer=src.get(j, "base"),
                       overlap_m3=round(ov, 3), base_overlap_m3=round(ob, 3), share_of_smaller=round(ov / vmin, 3))
            row["base_pair_measured"] = bool(i in bi and j in bi and static(bi[i]) and static(bi[j]))
            row["increment_m3"] = round(ov - ob, 3)
            if ov / vmin > 0.5 and ob / vmin < 0.1 and grp(o1) == grp(o2):
                dups.append(row); continue
            if ov - ob <= max(0.05, 0.05 * vmin):
                continue
            ti, tj = is_tree(o1), is_tree(o2)
            if ti or tj:
                bad = []
                for T, X, gT, gX, idT, idX in ((o1, o2, A, B, i, j), (o2, o1, B, A, j, i)):
                    if not is_tree(T):
                        continue
                    tr = trunk_solids(T); sh = share_inside(tr, gX) if tr else 0.0
                    shb = share_inside(trunk_solids(bi[idT]), gb[idX]) if (row["base_pair_measured"] and idT in bi and idX in gb and trunk_solids(bi[idT])) else 0.0
                    enc = pair_ov(gT, gX) / max(gT[1], 1e-6)
                    encb = (pair_ov(gb[idT], gb[idX]) / max(gb[idT][1], 1e-6)) if (row["base_pair_measured"] and idT in gb and idX in gb) else 0.0
                    if tr and sh - shb > 0.2:
                        bad.append(f"trunk_inside {idT} {sh:.2f} (base {shb:.2f})")
                    if enc > 0.9 and encb <= 0.9:
                        bad.append(f"tree_enclosed {idT} {enc:.2f}")
                    elif not is_tree(X) and enc > 0.5 and ov - ob > 0.5:
                        bad.append(f"crown_cap {idT} {enc:.2f} inside, +{ov - ob:.2f} m3")
                row["rule"] = "; ".join(bad) if bad else "crown_soft"
                (pen if bad else warn).append(row)
            elif ov - ob <= 0.5:
                row["rule"] = "hard_le_0.5m3"; warn.append(row)
            else:
                row["rule"] = "hard_gt_0.5m3"; pen.append(row)
    rep.update(conflicts=conf, dup_ids=dup, duplicates=dups, interpenetration=sorted(pen, key=lambda r: -r["overlap_m3"]), warn=sorted(warn, key=lambda r: -r["overlap_m3"]),
               n_objects=dict(base=len(base["objects"]), merged=len(objs)), secs=round(time.time() - t0, 1))
    ok = not conf and not dup and not dups and not pen
    a.write_on_fail = a.write_on_fail and not conf and not dup
    rep["status"] = "ok" if ok else "FAIL"
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(f"{a.out}/merge_report.json", "w"), indent=1, default=float)
    if ok or a.write_on_fail:
        json.dump(out, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    print(a.key, rep["status"], "layers", {n: (v["changed"], v["removed"], v["added"]) for n, v in rep["layers"].items()},
          "conflicts", len(conf), "dup_ids", len(dup), "duplicates", len(dups), "interpen", len(pen), "warn", len(warn), rep["secs"], "s", flush=True)
    sys.exit(0 if ok else 2)

if __name__ == "__main__":
    main()
