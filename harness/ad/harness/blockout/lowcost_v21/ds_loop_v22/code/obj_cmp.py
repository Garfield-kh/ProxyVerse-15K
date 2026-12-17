#!/usr/bin/env python
"""ds_loop_v22 object-level shape comparison: a candidate scene.json vs the teacher gold scene.json (laser-independent geometry).
Groups (category regex + geometry, works on any category naming):
  poles  : slender vertical shafts (pole / street lamp / traffic light / sign posts ...), xy extent <= 1.0 m, height >= 3 m;
           attachments (beam / arm / fixture / lamp head / signal head ...) above 2.5 m within 4 m are merged into the nearest shaft
           -> per instance: base xy, top z, arm length (max horizontal reach from shaft axis), arm direction
  trees  : tree / palm / vegetation / crown / trunk parts with top >= 3 m, xy extent <= 15 m, clustered by centre distance <= 1.5 m
           -> per instance: xy, top z, crown width (max xy extent of the cluster)
  bld    : building / wall / facade prisms rasterised to a 2 m grid of top height; near (<= 40 m from the camera path) and far (40-200 m)
Matching: Hungarian on xy distance (poles <= 2 m, trees <= 3 m), only instances within 50 m of the camera path.
  python obj_cmp.py --gold G.json --cand C.json [--out out.json] [--tag name]
"""
import argparse, json, math, re, sys
import numpy as np
from scipy.optimize import linear_sum_assignment


def inpoly(q, poly):
    x, y = q[:, 0], q[:, 1]; ins = np.zeros(len(q), bool); n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1)
        ins ^= c
    return ins

POLE_RE = re.compile(r"pole|lamp|luminaire|light|signal|fixture|beam|arm|column|post|housing|sign", re.I)
TREE_RE = re.compile(r"(?<!s)tree|palm|vegetation|crown|trunk|branch|foliage|canopy_tree", re.I)
NOT_TREE = re.compile(r"shrub|hedge|bush|grass", re.I)
BLD_RE = re.compile(r"building|wall|facade|house|skyline|tower", re.I)
SKIP_RE = re.compile(r"person|human|pedestrian|car|vehicle|truck|bus|bicycle|motorcycle|trailer|rider|cone|barrier", re.I)
R_NEAR, THR = 50.0, dict(poles=2.0, trees=3.0)
import os
FO = os.environ.get("DSL_BLD_FACADE_ONLY", "0") == "1"   # R8B: bld grid = only polygon edges facing the camera path (cos > 0.3 to the nearest camera), no interior fill: on position + camera-facing facade only (no depth / volume / footprint)


def obj_pts(o):
    out = []
    for b in o.get("boxes") or []:
        if b.get("frame", -1) not in (-1, None):
            continue
        c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
        g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s
        out.append(g @ R.T + c)
    if o.get("poly") is not None and o.get("height") is not None:
        p = np.array(o["poly"], float)
        if p.ndim == 2 and p.shape[1] >= 3 and len(p):
            out.append(np.concatenate([p[:, :3], p[:, :3] + [0, 0, float(o["height"])]]))
    return np.concatenate(out) if out else None


def load(fn):
    s = json.load(open(fn)); cams = []
    for f in s.get("frames", []):
        if f.get("c2w"):
            cams.append(np.array(f["c2w"], float)[:3, 3])
    cams = np.array(cams) if cams else np.zeros((1, 3))
    items = []
    for o in s["objects"]:
        cat = str(o.get("category", "")); kind = o.get("kind")
        if kind == "dynamic" or SKIP_RE.search(cat):
            continue
        p = obj_pts(o)
        if p is None:
            continue
        items.append(dict(id=o.get("id"), cat=cat, kind=kind, parent=o.get("parent_id") or o.get("parent"), pts=p,
                          lo=p.min(0), hi=p.max(0), poly=o.get("poly"), height=o.get("height")))
    return s, cams, items


def dist_path(xy, cams):
    if len(xy) == 0:
        return np.zeros(0)
    d = np.linalg.norm(xy[:, None, :] - cams[None, ::3, :2], axis=2)
    return d.min(1)


def poles(items):
    cand = [it for it in items if it["kind"] != "stuff" and POLE_RE.search(it["cat"]) and not TREE_RE.search(it["cat"])]
    shafts, att = [], []
    for it in cand:
        ext = it["hi"][:2] - it["lo"][:2]; h = it["hi"][2] - it["lo"][2]
        (shafts if (max(ext) <= 1.0 and h >= 3.0) else att).append(it)
    inst = []
    for it in sorted(shafts, key=lambda t: -(t["hi"][2] - t["lo"][2])):
        xy = (it["lo"][:2] + it["hi"][:2]) / 2
        for q in inst:
            if np.linalg.norm(q["xy"] - xy) < 0.6:
                q["top"] = max(q["top"], it["hi"][2]); q["ids"].append(it["id"]); break
        else:
            inst.append(dict(xy=xy, z0=it["lo"][2], top=it["hi"][2], ids=[it["id"]], cats={it["cat"]}, arm=0.0, adir=None))
    byid = {i: q for q in inst for i in q["ids"]}
    for it in att:
        if it["lo"][2] < 2.5 or not inst:
            continue
        q = byid.get(it["parent"])
        if q is None:
            c = (it["lo"][:2] + it["hi"][:2]) / 2
            d = [np.linalg.norm(q_["xy"] - c) for q_ in inst]; j = int(np.argmin(d))
            if d[j] > 4.0:
                continue
            q = inst[j]
        r = np.linalg.norm(it["pts"][:, :2] - q["xy"], axis=1); k = int(np.argmax(r))
        q["top"] = max(q["top"], it["hi"][2]); q["cats"].add(it["cat"])
        if r[k] > q["arm"]:
            q["arm"] = float(r[k]); v = it["pts"][k, :2] - q["xy"]; q["adir"] = v / (np.linalg.norm(v) + 1e-9)
    for q in inst:
        q["cats"] = sorted(q["cats"]); q["h"] = q["top"] - q["z0"]
    return inst


def trees(items):
    parts = []
    for it in items:
        if not TREE_RE.search(it["cat"]) or NOT_TREE.search(it["cat"]):
            continue
        ext = it["hi"][:2] - it["lo"][:2]
        if max(ext) > 15.0 or it["hi"][2] < 1.0:
            continue
        parts.append(it)
    n = len(parts); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    C = np.array([(p["lo"][:2] + p["hi"][:2]) / 2 for p in parts]) if n else np.zeros((0, 2))
    for i in range(n):
        if n:
            d = np.linalg.norm(C - C[i], axis=1)
            for j in np.nonzero(d <= 1.5)[0]:
                par[f(i)] = f(int(j))
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(parts[i])
    inst = []
    for g in groups.values():
        lo = np.min([p["lo"] for p in g], 0); hi = np.max([p["hi"] for p in g], 0)
        if hi[2] < 3.0:
            continue
        low = min(g, key=lambda p: p["lo"][2])
        inst.append(dict(xy=(low["lo"][:2] + low["hi"][:2]) / 2, z0=float(lo[2]), top=float(hi[2]), h=float(hi[2] - lo[2]),
                         crown=float(max(hi[:2] - lo[:2])), n_parts=len(g), cats=sorted({p["cat"] for p in g}), ids=[p["id"] for p in g][:6]))
    return inst


def match(G, Cd, thr):
    if not G or not Cd:
        return []
    D = np.linalg.norm(np.array([g["xy"] for g in G])[:, None] - np.array([c["xy"] for c in Cd])[None], axis=2)
    r, c = linear_sum_assignment(np.where(D <= thr, D, 1e6))
    return [(int(i), int(j), float(D[i, j])) for i, j in zip(r, c) if D[i, j] <= thr]


def med(x):
    return round(float(np.median(x)), 3) if len(x) else None


def near(inst, cams):
    if not inst:
        return []
    d = dist_path(np.array([q["xy"] for q in inst]), cams)
    for q, dd in zip(inst, d):
        q["dpath"] = float(dd)
    return [q for q in inst if q["dpath"] <= R_NEAR]


def bld_grid(items, cams, cell=2.0, rx=BLD_RE, minz=0.0):
    g = {}
    for it in items:
        if not rx.search(it["cat"]) or (rx is TREE_RE and NOT_TREE.search(it["cat"])):
            continue
        if it["poly"] is not None and it["height"] is not None:
            p = np.array(it["poly"], float)[:, :3]; top = float(p[:, 2].max() + float(it["height"]))
        elif it["poly"] is None:
            P = it["pts"]; top = float(it["hi"][2]); c = P[:, :2].mean(0)
            ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]); o = np.argsort(ang); p = np.c_[P[o, :2], np.zeros(len(P))]
            p = p[np.r_[True, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-6]]
        else:
            continue
        if top - float(it["lo"][2]) < minz:
            continue
        pts = []
        fo = FO and rx is BLD_RE
        if fo:   # facade-only: orientation from the signed area, keep edges whose outward normal faces the nearest camera
            xy_ = p[:, :2]; sa = 0.5 * float(np.sum(xy_[:, 0] * np.roll(xy_[:, 1], -1) - np.roll(xy_[:, 0], -1) * xy_[:, 1]))
        for a, b in zip(p, np.roll(p, -1, 0)):
            L = np.linalg.norm(b[:2] - a[:2]); m = max(2, int(L / 0.5) + 1)
            if fo and len(p) >= 3:
                if L < 1e-6:
                    continue
                t = (b[:2] - a[:2]) / L; nrm = np.array([t[1], -t[0]]) * (1.0 if sa >= 0 else -1.0); mid = (a[:2] + b[:2]) / 2
                cc = cams[np.argmin(np.linalg.norm(cams[:, :2] - mid, axis=1)), :2] - mid; dc = np.linalg.norm(cc)
                if dc < 1e-6 or float(nrm @ cc) / dc <= 0.3:
                    continue
            pts.append(a[None, :2] + np.linspace(0, 1, m)[:, None] * (b[:2] - a[:2])[None])
        if fo and not pts:
            continue
        if len(p) >= 3 and not fo:
            lo, hi = p[:, :2].min(0), p[:, :2].max(0)
            if (hi - lo).prod() > 4:
                gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 1.0), np.arange(lo[1], hi[1], 1.0))
                q = np.c_[gx.ravel(), gy.ravel()]
                if len(q):
                    pts.append(q[inpoly(q, p[:, :2])])
        for xy in np.concatenate(pts):
            k = (int(math.floor(xy[0] / cell)), int(math.floor(xy[1] / cell)))
            if top > g.get(k, -1e9):
                g[k] = top
    if not g:
        return {}
    ks = list(g); d = dist_path((np.array(ks, float) + 0.5) * cell, cams)
    return {k: (v, float(dd)) for (k, v), dd in zip(g.items(), d) if dd <= 200}


def bld_cmp(Gg, Cg):
    out = {}
    for band, (a, b) in dict(near=(0, 40), far=(40, 200)).items():
        G = {k: v for k, (v, d) in Gg.items() if a <= d < b}; C = {k: v for k, (v, d) in Cg.items() if a <= d < b}
        def hit(k, S):
            return [S[(k[0] + i, k[1] + j)] for i in (-1, 0, 1) for j in (-1, 0, 1) if (k[0] + i, k[1] + j) in S]
        rec = [k for k in G if hit(k, C)]; prec = [k for k in C if hit(k, G)]
        dh = [max(hit(k, C)) - G[k] for k in rec]
        out[band] = dict(cells_gold=len(G), cells_cand=len(C), recall=round(len(rec) / max(1, len(G)), 3), precision=round(len(prec) / max(1, len(C)), 3),
                         dh_med=med(dh), dh_abs_med=med(np.abs(dh)) if dh else None,
                         gold_top_p90=round(float(np.percentile(list(G.values()), 90)), 2) if G else None,
                         cand_top_p90=round(float(np.percentile(list(C.values()), 90)), 2) if C else None)
    return out


def cmp(gold_fn, cand_fn):
    _, cams, gi = load(gold_fn); _, _, ci = load(cand_fn)
    res = {}
    for name, fn in (("poles", poles), ("trees", trees)):
        G = near(fn(gi), cams); Cd = near(fn(ci), cams); M = match(G, Cd, THR[name])
        r = dict(n_gold=len(G), n_cand=len(Cd), n_match=len(M), recall=round(len(M) / max(1, len(G)), 3), precision=round(len(M) / max(1, len(Cd)), 3),
                 xy_err_med=med([m[2] for m in M]), dtop_med=med([Cd[j]["top"] - G[i]["top"] for i, j, _ in M]),
                 dtop_abs_med=med([abs(Cd[j]["top"] - G[i]["top"]) for i, j, _ in M]),
                 gold_top_med=med([g["top"] for g in G]), cand_top_med=med([c["top"] for c in Cd]))
        mi = {i for i, _, _ in M}; mj = {j for _, j, _ in M}
        if name == "poles":
            ga = [(i, j) for i, j, _ in M if G[i]["arm"] >= 1.0]
            r["gold_with_arm"] = sum(g["arm"] >= 1.0 for g in G); r["cand_with_arm"] = sum(c["arm"] >= 1.0 for c in Cd)
            r["arm_recall"] = round(sum(Cd[j]["arm"] >= 1.0 for i, j in ga) / max(1, len(ga)), 3) if ga else None
            r["darm_med"] = med([Cd[j]["arm"] - G[i]["arm"] for i, j in ga if Cd[j]["arm"] >= 1.0])
            r["arm_dir_cos_med"] = med([float(G[i]["adir"] @ Cd[j]["adir"]) for i, j in ga if Cd[j]["adir"] is not None and G[i]["adir"] is not None])
            r["arm_spurious"] = sum(1 for i, j, _ in M if G[i]["arm"] < 0.5 and Cd[j]["arm"] >= 1.0)
        else:
            r["crown_ratio_med"] = med([Cd[j]["crown"] / max(0.3, G[i]["crown"]) for i, j, _ in M])
            r["crown_ratio_p90"] = round(float(np.percentile([Cd[j]["crown"] / max(0.3, G[i]["crown"]) for i, j, _ in M], 90)), 3) if M else None
            r["n_cand_crown_gt12m"] = sum(c["crown"] > 12 for c in Cd); r["n_gold_crown_gt12m"] = sum(g["crown"] > 12 for g in G)
            r["n_gold_gt10m"] = sum(g["top"] - g["z0"] > 10 for g in G); r["n_cand_gt10m"] = sum(c["top"] - c["z0"] > 10 for c in Cd)
        def brief(q):
            d = dict(xy=[round(float(q["xy"][0]), 1), round(float(q["xy"][1]), 1)], top=round(q["top"], 2), cats=q["cats"][:3])
            if "arm" in q:
                d["arm"] = round(q["arm"], 2)
            if "crown" in q:
                d["crown"] = round(q["crown"], 2)
            return d
        miss = sorted([G[i] for i in range(len(G)) if i not in mi], key=lambda q: -q["top"])
        extra = sorted([Cd[j] for j in range(len(Cd)) if j not in mj], key=lambda q: -q["top"])
        worst = sorted(M, key=lambda m: -abs(Cd[m[1]]["top"] - G[m[0]]["top"]))[:6]
        r["missing_top"] = [brief(q) for q in miss[:8]]; r["extra_top"] = [brief(q) for q in extra[:8]]
        r["worst_height"] = [dict(gold=brief(G[i]), cand=brief(Cd[j])) for i, j, _ in worst]
        res[name] = r
    res["bld"] = bld_cmp(bld_grid(gi, cams), bld_grid(ci, cams))
    if FO:
        res["bld_facade_only"] = True
    res["veg"] = bld_cmp(bld_grid(gi, cams, rx=TREE_RE, minz=2.0), bld_grid(ci, cams, rx=TREE_RE, minz=2.0))   # canopy footprint (2 m grid): over-wide crowns -> low precision
    return res


def line(tag, r):
    p, t, b = r["poles"], r["trees"], r["bld"]
    return (f"{tag:10s} POLE rec {p['recall']:.2f} prec {p['precision']:.2f} ({p['n_match']}/{p['n_gold']}g/{p['n_cand']}c) dtop {p['dtop_med']} "
            f"arm g{p['gold_with_arm']}/c{p['cand_with_arm']} armrec {p['arm_recall']} darm {p['darm_med']} cos {p['arm_dir_cos_med']} | "
            f"TREE rec {t['recall']:.2f} prec {t['precision']:.2f} ({t['n_match']}/{t['n_gold']}g/{t['n_cand']}c) dtop {t['dtop_med']} crown x{t['crown_ratio_med']} "
            f">10m g{t['n_gold_gt10m']}/c{t['n_cand_gt10m']} | BLD near rec {b['near']['recall']} prec {b['near']['precision']} dh {b['near']['dh_med']} "
            f"far rec {b['far']['recall']} prec {b['far']['precision']} dh {b['far']['dh_med']} | VEGcells near g{r['veg']['near']['cells_gold']}/c{r['veg']['near']['cells_cand']} rec {r['veg']['near']['recall']} prec {r['veg']['near']['precision']} dh {r['veg']['near']['dh_med']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gold", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--out"); ap.add_argument("--tag", default="cand"); a = ap.parse_args()
    r = cmp(a.gold, a.cand); r["gold"] = a.gold; r["cand"] = a.cand
    print(line(a.tag, r))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1, default=float)
