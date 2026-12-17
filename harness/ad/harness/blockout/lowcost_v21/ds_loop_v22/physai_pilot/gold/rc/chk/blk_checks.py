

import argparse, json, os, subprocess, sys
import numpy as np, cv2
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
PROBE = f"{PP}/../harness_gold_v3/gate/registry_eval3/probe.py"; OPY = ((__import__('os').environ.get('PV_PY_MAIN') or 'python'))
DIST = f"{PP}/gold/rc/chk/old_dist.json"; GROUND = ("terrain", "ground", "grass", "soil"); RES = 0.5
PROBE_DETS = "ground_holes,ground_gap,ground_cc,gfrag,ground_broken"

def tris(p):
    return [(p[0], p[i], p[i + 1]) for i in range(1, len(p) - 1)]

def polys(sc, cats):
    for o in sc["objects"]:
        if o.get("category") in cats and o.get("poly") and len(o["poly"]) >= 3:
            p = np.array(o["poly"], float)
            if p.ndim == 2 and p.shape[1] == 3: yield o, p

def cluster(xy, w, cell=20.0, n=6):
    d = {}
    for (x, y), a in zip(xy, w):
        k = (round(x / cell), round(y / cell)); e = d.setdefault(k, [0.0, 0.0, 0.0]); e[0] += a; e[1] += a * x; e[2] += a * y
    o = sorted(d.values(), key=lambda e: -e[0])[:n]
    return [dict(area_m2=round(e[0], 1), at=[round(e[1] / max(e[0], 1e-6), 1), round(e[2] / max(e[0], 1e-6), 1)]) for e in o]

def fold(sc):
    A, Sl, C = [], [], []
    for _, p in polys(sc, GROUND):
        for a, b, c in tris(p):
            n = np.cross(b - a, c - a); ar = np.linalg.norm(n) / 2
            if ar < 1e-6: continue
            A.append(ar); Sl.append(np.degrees(np.arccos(min(1, abs(n[2]) / (2 * ar))))); C.append(((a + b + c) / 3)[:2])
    if not A: return dict(s15=0.0, s30=0.0, area_m2=0, items=[])
    A, Sl, C = np.array(A), np.array(Sl), np.array(C); m = Sl > 30
    return dict(s15=round(float(A[Sl > 15].sum() / A.sum()), 4), s30=round(float(A[m].sum() / A.sum()), 4), area_m2=round(float(A.sum())), items=cluster(C[m], A[m]))

class Grid:
    def __init__(self, sc):
        pts = [p[:, :2] for _, p in polys(sc, GROUND + ("road",))]
        a = np.vstack(pts) if pts else np.zeros((1, 2)); self.o = a.min(0) - 2; s = np.ceil((a.max(0) + 2 - self.o) / RES).astype(int) + 1; self.h, self.w = int(s[1]), int(s[0])

    def px(self, xy): return np.round((np.asarray(xy) - self.o) / RES).astype(np.int32)

    def xy(self, ij): return np.asarray(ij) * RES + self.o

def surf_max(g, sc, cats):
    Z = np.full((g.h, g.w), -1e9, np.float32)
    for _, p in polys(sc, cats):
        for a, b, c in tris(p):
            q = g.px([a[:2], b[:2], c[:2]]); x0, y0 = q.min(0); x1, y1 = q.max(0)
            if x1 < 0 or y1 < 0 or x0 >= g.w or y0 >= g.h: continue
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, g.w - 1), min(y1, g.h - 1)
            X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); P = g.xy(np.stack([X, Y], -1))
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-9: continue
            l0 = ((b[1] - c[1]) * (P[..., 0] - c[0]) + (c[0] - b[0]) * (P[..., 1] - c[1])) / d
            l1 = ((c[1] - a[1]) * (P[..., 0] - c[0]) + (a[0] - c[0]) * (P[..., 1] - c[1])) / d; l2 = 1 - l0 - l1
            m = (l0 >= -.02) & (l1 >= -.02) & (l2 >= -.02); z = l0 * a[2] + l1 * b[2] + l2 * c[2]
            v = Z[y0:y1 + 1, x0:x1 + 1]; v[m] = np.maximum(v[m], z[m])
    return Z

def road_mask(g, sc):
    M = np.zeros((g.h, g.w), np.uint8); Zr = np.full((g.h, g.w), np.nan, np.float32)
    for _, p in polys(sc, ("road",)):
        m = np.zeros_like(M); cv2.fillPoly(m, [g.px(p[:, :2])], 1)
        A = np.c_[p[:, :2], np.ones(len(p))]; c = np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
        ys, xs = np.nonzero(m); P = g.xy(np.stack([xs, ys], -1)); z = P[:, 0] * c[0] + P[:, 1] * c[1] + c[2]
        cur = Zr[ys, xs]; Zr[ys, xs] = np.where(np.isnan(cur), z, np.maximum(cur, z)); M |= m
    return M, Zr

def road_cover(sc, g, T):
    M, Zr = road_mask(g, sc); c = (M > 0) & (T > Zr + 0.05); ys, xs = np.nonzero(c); P = g.xy(np.stack([xs, ys], -1)) if len(xs) else np.zeros((0, 2))
    return dict(road_m2=round(float(M.sum()) * RES * RES), covered_m2=round(float(c.sum()) * RES * RES, 1), share=round(float(c.sum()) / max(int(M.sum()), 1), 4), items=cluster(P, np.full(len(P), RES * RES)))

def half_buried(sc, g, T):
    out, F = [], []
    for o, p in polys(sc, ("building",)):
        h = float(o.get("height") or 0)
        if h < 1: continue
        m = np.zeros((g.h, g.w), np.uint8); cv2.fillPoly(m, [g.px(p[:, :2])], 1)
        ring = cv2.dilate(m, np.ones((5, 5), np.uint8)); v = T[ring > 0]; v = v[v > -1e8]
        if len(v) < 4: continue
        bot = float(p[:, 2].min()); fr = float((np.percentile(v, 75) - bot) / h); F.append(fr); c = p[:, :2].mean(0)
        out.append(dict(id=o["id"], buried_frac=round(fr, 3), height=round(h, 1), at=[round(float(c[0]), 1), round(float(c[1]), 1)]))
    out.sort(key=lambda e: -e["buried_frac"])
    return dict(n=len(out), max=round(max(F), 3) if F else 0.0, items=out[:6])

def crowns(sc):
    R = []
    for o in sc["objects"]:
        if o.get("category") != "tree": continue
        for p in o.get("parts") or []:
            if p.get("shape") == "ell":
                a, b, c = p["size"]; w = max(a, b); R.append(dict(id=o["id"], ar=round(w / max(c, 1e-3), 2), w=round(w, 1), h=round(c, 1), base=round(float(p["center"][2] - c / 2), 1), at=[round(p["center"][0], 1), round(p["center"][1], 1)]))
    R.sort(key=lambda e: -e["ar"]); A = np.array([e["ar"] for e in R]) if R else np.zeros(1)
    return dict(n=len(R), ar_p90=round(float(np.percentile(A, 90)), 2), ar_max=round(float(A.max()), 2), gt2=round(float((A > 2).mean()), 3), items=R[:8])

def road_lost(sc, sc0, g):
    M, _ = road_mask(g, sc); M0, _ = road_mask(g, sc0); l = (M0 > 0) & (M == 0); ys, xs = np.nonzero(l); P = g.xy(np.stack([xs, ys], -1)) if len(xs) else np.zeros((0, 2))
    return dict(start_m2=round(float(M0.sum()) * RES * RES), lost_m2=round(float(l.sum()) * RES * RES, 1), items=cluster(P, np.full(len(P), RES * RES)))

def probes(key, scene, tmp):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "B40_AUDIT_LOG")}; env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    subprocess.run([OPY, PROBE, "--scene", scene, "--out", tmp, "--key", key, "--ref", "none", "--nosky", "--det", PROBE_DETS], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    return json.load(open(tmp))["det"]

def run(key, scene, start=None, tmp=None):
    sc = json.load(open(scene)); g = Grid(sc); T = surf_max(g, sc, GROUND)
    r = dict(fold=fold(sc), road_cover=road_cover(sc, g, T), half_buried=half_buried(sc, g, T), crown=crowns(sc))
    d = probes(key, scene, tmp or scene + ".probe.json")
    for k in PROBE_DETS.split(","): r[k] = {a: d[k].get(a) for a in ("n", "area_m2", "items") if a in d.get(k, {})}
    if start: r["road_lost"] = road_lost(sc, json.load(open(start)), g)
    return r

def flat(r):
    return {"ground_holes": r["ground_holes"].get("n"), "ground_gap": r["ground_gap"].get("n"), "ground_cc": r["ground_cc"].get("n"), "gfrag": r["gfrag"].get("n"), "ground_broken": r["ground_broken"].get("n"),
            "fold_s15": r["fold"]["s15"], "fold_s30": r["fold"]["s30"], "road_cover_share": r["road_cover"]["share"], "half_buried_max": r["half_buried"]["max"], "crown_ar_p90": r["crown"]["ar_p90"], "crown_ar_max": r["crown"]["ar_max"], "crown_gt2": r["crown"]["gt2"]}

def text(r):
    D = json.load(open(DIST)) if os.path.exists(DIST) else {}; F = flat(r)
    def t(k, unit=""):
        m = D.get(k); v = F.get(k); s = f"{v}{unit}" + (f" (reference gold scenes: median {m['med']}, max {m['max']})" if m else "")
        return ("** ABOVE REFERENCE ** " if m and v is not None and v > m["max"] else "") + s
    def its(k, n=6): return "; ".join(json.dumps(i, separators=(",", ":")) for i in (r[k].get("items") or [])[:n]) or "-"
    L = ["GEOMETRY HINTS (repair entry points, each item has world x,y; not pass/fail, no quota; check each one in the views, ignore it if the photos show it is real):"]
    for k in ("ground_holes", "ground_gap", "ground_cc", "gfrag", "ground_broken"): L.append(f"  {k}: {t(k)}  {its(k)}")
    L.append(f"  terrain slope >15 deg share {t('fold_s15')}, >30 deg share {t('fold_s30')}  steep areas: {its('fold')}")
    L.append(f"  road covered by ground: share {t('road_cover_share')} of {r['road_cover']['road_m2']} m2, {r['road_cover']['covered_m2']} m2  where: {its('road_cover')}")
    if "road_lost" in r: L.append(f"  road area of the start scene no longer road: {r['road_lost']['lost_m2']} of {r['road_lost']['start_m2']} m2  where: {its('road_lost')}")
    L.append(f"  building buried by ground (ground height around it over building height): largest {t('half_buried_max')}  {its('half_buried')}")
    L.append(f"  tree crown width/height: p90 {t('crown_ar_p90')}, max {t('crown_ar_max')}, share >2 {t('crown_gt2')}  flattest: {its('crown')}")
    return "\n".join(L)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("--start"); ap.add_argument("--json"); ap.add_argument("--tmp")
    a = ap.parse_args(); r = run(a.key, a.scene, a.start, a.tmp)
    if a.json: json.dump(dict(flat=flat(r), full=r), open(a.json, "w"))
    print(text(r))
