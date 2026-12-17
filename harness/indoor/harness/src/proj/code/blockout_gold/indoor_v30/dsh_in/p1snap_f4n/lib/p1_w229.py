"""W229 SLAB_LAYERED (local_p1, lamar_CAB_0120_1501 t=45 s: the corridor floor shows "layers of tan plates").
Cause: the shell candidates carry one floor / ceiling polygon PER st_fit room plus the W221 completion slabs a few mm off, overlapping each
other -> the prisms' edges / side faces show as steps in the render.  The golds build one connected floor polygon per level ("Floor = structure
plane, one polygon", GOLD_EXEMPLARS LaMAR / EgoBody / Nymeria).
finding: no count / overlap threshold separates this from the golds (nym_Loc49 gold has 47 abutting floor slabs), so it is built
into the assembly as a LAYER RULE (p1_l7 + the final L6 pass union every touching coplanar group, max_n=1), not a gold-calibrated detector.
detect: floor (resp. ceiling) polygons whose levels differ by <= 0.10 m and whose footprints touch or overlap (5 cm raster, 1 cell) form a
        group; a group with MORE slabs than the largest such group in the 20 dev golds (python p1_w229.py --cal; h_tables gold has 4 abutting
        floors) is one finding -> gold FP 0.  (The renderer shades every slab boundary of a big concave set as a step: lamar_1501 has 25.)
fix:    the group is rebuilt as ONE polygon (raster union at 5 cm, same closing / contour as the W221 merge) at the area-weighted level of the
        group, thickness = the largest; holes in the union (real stair wells) are kept by keeping only the external contour of the union of
        the slabs themselves (no fill of uncovered area).  usage: --cal | import detect(scene) / fix(scene, items)"""
import sys, os, json, numpy as np, cv2
from tcommon import *
CELL = 0.05; DZ = 0.10; CALF = f"{OUT}/_goldfp/w229_cal.json"


def slabs(s, cat):
    out = []
    for x in s["objects"]:
        if x.get("category") == cat and "poly" in x and len(x["poly"]) >= 3:
            q = np.asarray(x["poly"], float); out.append((x["id"], q[:, :2], float(q[:, 2].mean()), float(x.get("thickness", 0.05))))
    return out


def _masks(sl):
    A = np.vstack([q for _, q, _, _ in sl]); lo = A.min(0) - 0.2; hi = A.max(0) + 0.2
    W, H = (np.ceil((hi - lo) / CELL)).astype(int) + 1
    ms = []
    for _, q, _, _ in sl:
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [((q - lo) / CELL).astype(np.int32)], 1); ms.append(m.astype(bool))
    return ms, lo, (H, W)


def groups(s, cat, max_n):
    sl = slabs(s, cat)
    if len(sl) < 2: return [], 1
    ms, lo, shp = _masks(sl); n = len(sl); par = list(range(n)); best = 0.0
    dl = [cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) for m in ms]
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if abs(sl[i][2] - sl[j][2]) > DZ: continue
            if (dl[i] & ms[j]).any(): par[f(i)] = f(j)
    G = {}
    for i in range(n): G.setdefault(f(i), []).append(i)
    big = max(len(g) for g in G.values())
    return [dict(cat=cat, ids=[sl[i][0] for i in g], levels=[round(sl[i][2], 3) for i in g]) for g in G.values() if len(g) > max_n], big


def calibrate():
    keys = [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip()]; mx = {"floor": 1, "ceiling": 1}; where = {}
    for k in keys:
        s = jload(gold_scene(k))
        for cat in ("floor", "ceiling"):
            _, b = groups(s, cat, 10 ** 6)
            if b > mx[cat]: mx[cat], where[cat] = b, k
    r = dict(gold_max_group=mx, where=where); jdump(r, CALF); return r


def max_n(cat): return (jload(CALF) if os.path.exists(CALF) else calibrate())["gold_max_group"][cat]


def detect(s):
    return groups(s, "floor", max_n("floor"))[0] + groups(s, "ceiling", max_n("ceiling"))[0]


def fix(s, items):
    by = {x["id"]: x for x in s["objects"]}; n = 0
    for it in items:
        xs = [by[i] for i in it["ids"] if i in by]
        if len(xs) < 2: continue
        sl = [(x["id"], np.asarray(x["poly"], float)[:, :2], float(np.asarray(x["poly"], float)[:, 2].mean()), float(x.get("thickness", 0.05))) for x in xs]
        ms, lo, shp = _masks(sl); U = np.zeros(shp, np.uint8)
        for m in ms: U |= m.astype(np.uint8)
        U = cv2.morphologyEx(U, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, hier = cv2.findContours(U, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cs: continue
        holes = [c for c, h in zip(cs, hier[0]) if h[3] >= 0 and cv2.contourArea(c) * CELL * CELL >= 0.25]
        if holes: it["skipped"] = f"union would fill {len(holes)} enclosed hole(s) (stair well?)"; continue
        cs = [c for c, h in zip(cs, hier[0]) if h[3] < 0]
        area = np.array([m.sum() for m in ms], float); z = float(np.sum(area * np.array([q[2] for q in sl])) / area.sum()); th = max(q[3] for q in sl)
        keep = xs[int(np.argmax(area))]; new = []
        for ci, c in enumerate(sorted(cs, key=cv2.contourArea, reverse=True)):
            if cv2.contourArea(c) * CELL * CELL < 0.25: continue
            a = cv2.approxPolyDP(c, 1.0, True)[:, 0, :].astype(float); P = (a + 0.5) * CELL + lo
            o = dict(keep) if ci == 0 else dict(keep, id=f"{keep['id']}_u{ci}")
            o["poly"] = [[float(p[0]), float(p[1]), z] for p in P]; o["thickness"] = th; o["merged_slabs"] = it["ids"]; o.pop("extended_by", None); new.append(o)
        drop = set(it["ids"]); s["objects"] = [x for x in s["objects"] if x["id"] not in drop] + new; n += 1
    return n


if __name__ == "__main__":
    if "--cal" in sys.argv: print(calibrate())
    else:
        for f in sys.argv[1:]: r = detect(jload(f)); print(f.split("/")[-2], len(r), [(i["cat"], len(i["ids"])) for i in r])
