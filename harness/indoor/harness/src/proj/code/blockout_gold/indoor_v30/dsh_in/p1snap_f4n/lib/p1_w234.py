"""W234 FLOOR_RAGGED (local_p1: "the floor W231 fills in is ragged fragments", rule "the blockout must not have fragments" + golds: one floor polygon per level).
Cause: W221 / W231 back-project depth pixels into 10 cm cells and trace the raster contour -> a saw-tooth outline (1-2.5 vertices per metre) and
small separate floor islands; W229 unions touching slabs but keeps the raster outline.
detect (EgoBody / LaMAR only, the datasets of this route; Nymeria golds themselves are jagged, ADT floors come from the GT mesh):
  a floor slab with more than D vertices (beyond the 4 of a rectangle) per metre of outline, D = the maximum over the 10 EgoBody / LaMAR dev golds (python p1_w234.py --cal;
  h_tables gold 0.53), or a floor piece < 1 m2 (speck; the smallest gold floor piece is 3.5 m2) -> one finding per floor level group (W229 grouping, 10 cm).
fix: every floor level group is rebuilt as ONE polygon in the building frame (structure dirs_deg[0], so raster edges run along the walls):
  union of the slabs at 5 cm -> closing 0.30 m (bridges the gaps between back-projected islands; no growth past the slabs otherwise) -> external
  contour (a group whose union encloses a hole >= 1 m2 = stair well is left as it is: blk polygons have no holes) -> Douglas-Peucker 0.20 m, coarser (up to 0.75 m) while the area changes < 3 % and the outline is still above the gold vertex density; pieces < 1 m2 are dropped (specks; dropping the 1-3.5 m2 raised plates on bench / table tops beyond the scan raised err_c 0.105 -> 0.111 on benches, they cover real surfaces); level = area-weighted mean.
usage: --cal | import detect(scene, sid) / fix(scene, items, sid)"""
import sys, os, json, numpy as np, cv2
from tcommon import *
import p1_w229 as W229
SPECK = 1.0; EPS = 0.20; CELL = 0.05; CALF = f"{OUT}/_goldfp/w234_cal.json"; DS_ON = ("egobody", "lamar")


def stats(q):
    q = np.asarray(q, float)[:, :2]; per = float(np.sum(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)))
    a = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    return max(0, len(q) - 4) / max(per, 1e-6), float(a)       # vertices beyond a rectangle per metre (a small rectangle is not ragged)


def calibrate():
    keys = [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip() and ds_of(l.strip()) in DS_ON]; dmax = 0; amin = 1e9; where = None
    for k in keys:
        for x in jload(gold_scene(k))["objects"]:
            if x.get("category") == "floor" and len(x.get("poly", [])) >= 3:
                d, a = stats(x["poly"]); amin = min(amin, a)
                if d > dmax: dmax, where = d, f"{k}:{x['id']}"
    r = dict(max_vert_per_m=round(dmax + 0.005, 3), min_piece_m2=float(np.floor(amin * 100) / 100 - 0.01), where=where, keys=keys); jdump(r, CALF); return r


def thr(): return jload(CALF) if os.path.exists(CALF) else calibrate()


def detect(s, sid):
    if ds_of(sid) not in DS_ON: return []
    t = thr(); sl = W229.slabs(s, "floor")
    if not sl: return []
    G = W229.groups(s, "floor", 0)[0] or [dict(cat="floor", ids=[sl[0][0]])]
    by = {x["id"]: x for x in s["objects"]}; out = []
    for g in G:
        bad = []
        for i in g["ids"]:
            d, a = stats(by[i]["poly"])
            if d > t["max_vert_per_m"] or a < SPECK: bad.append(dict(id=i, vert_per_m=round(d, 2), area=round(a, 2)))
        if bad: out.append(dict(ids=g["ids"], bad=bad))
    return out


def fix(s, items, sid):
    st = jload(f"{sd(sid)}/structure.json"); a0 = np.deg2rad((st["info"].get("dirs_deg") or [0])[0]); R = np.array([[np.cos(a0), np.sin(a0)], [-np.sin(a0), np.cos(a0)]])
    by = {x["id"]: x for x in s["objects"]}; n = 0
    for it in items:
        xs = [by[i] for i in it["ids"] if i in by]
        if not xs: continue
        Q = [np.asarray(x["poly"], float) for x in xs]; Pr = [q[:, :2] @ R.T for q in Q]; A = np.vstack(Pr); lo = A.min(0) - 0.6
        Wd, Ht = (np.ceil((A.max(0) + 0.6 - lo) / CELL)).astype(int) + 1; U = np.zeros((Ht, Wd), np.uint8); ar = []
        for q in Pr:
            m = np.zeros_like(U); cv2.fillPoly(m, [np.round((q - lo) / CELL).astype(np.int32)], 1); U |= m; ar.append(m.sum())
        k = int(round(0.30 / CELL)) * 2 + 1; U = cv2.morphologyEx(U, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        cs, hier = cv2.findContours(U, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cs: continue
        # holes under furniture (the depth never sees the floor below a bench / counter) or smaller than the smallest gold floor piece are filled;
        # a big hole not under furniture (stair well) is kept -> group skipped below (blk polygons have no holes)
        zf = min(q[:, 2].mean() for q in Q); FP = np.zeros_like(U)
        for x in s["objects"]:
            if x.get("kind") != "static" or x.get("category") in ("floor", "ceiling", "wall", "door", "window"): continue
            for p in (x.get("parts") or x.get("boxes") or []):
                c_ = np.asarray(p["center"], float); h_ = np.asarray(p.get("size", p.get("size_xyz")), float) / 2; R3 = np.asarray(p.get("R", np.eye(3)), float)
                if c_[2] - np.abs(R3 @ h_)[2] > zf + 0.6: continue
                cr = np.array([c_ + R3 @ (h_ * np.array([a, b, 0])) for a in (-1, 1) for b in (-1, 1)])[[0, 1, 3, 2], :2] @ R.T
                cv2.fillPoly(FP, [np.round((cr - lo) / CELL).astype(np.int32)], 1)
        for c, h in zip(cs, hier[0]):
            if h[3] < 0: continue
            hm = np.zeros_like(U); cv2.drawContours(hm, [c], -1, 1, -1); ah = hm.sum() * CELL ** 2
            if ah < thr()["min_piece_m2"] or (hm & FP).sum() >= 0.5 * hm.sum(): U |= hm
        cs, hier = cv2.findContours(U, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        z = float(np.sum(np.array(ar, float) * np.array([q[:, 2].mean() for q in Q])) / max(1, sum(ar))); th = max(float(x.get("thickness", 0.05)) for x in xs)
        keep = xs[int(np.argmax(ar))]; new = []
        if any(h[3] >= 0 and cv2.contourArea(c) * CELL ** 2 >= thr()["min_piece_m2"] for c, h in zip(cs, hier[0])):
            it["skipped"] = "union encloses a hole >= 1 m2 (stair well): the blk floor polygon has no holes -> slabs kept"; continue
        outer = [(i, c) for i, (c, h) in enumerate(zip(cs, hier[0])) if h[3] < 0 and cv2.contourArea(c) * CELL ** 2 >= SPECK]
        for oi, (ci, c) in enumerate(sorted(outer, key=lambda t: -cv2.contourArea(t[1]))):
            a0 = cv2.contourArea(c)
            for eps in (EPS, 0.3, 0.4, 0.5, 0.75):       # coarser only while the area stays within 3 % (the outline the depth saw)
                a_ = cv2.approxPolyDP(c, eps / CELL, True)
                if abs(cv2.contourArea(a_) - a0) > 0.03 * a0 and eps > EPS: break
                a = a_[:, 0, :].astype(float); per = cv2.arcLength(a_, True) * CELL
                if max(0, len(a) - 4) / max(per, 1e-6) <= thr()["max_vert_per_m"]: break
            Pw = ((a * CELL) + lo) @ np.linalg.inv(R).T
            o = dict(keep) if oi == 0 else dict(keep, id=f"{keep['id']}_f{oi}")
            o["poly"] = [[float(p[0]), float(p[1]), z] for p in Pw]; o["thickness"] = th; o["merged_slabs"] = it["ids"]; o["rebuilt_by"] = "W234"
            o.pop("extended_by", None); new.append(o)
        drop = set(it["ids"]); s["objects"] = [x for x in s["objects"] if x["id"] not in drop] + new; n += 1
    return n


if __name__ == "__main__":
    if "--cal" in sys.argv: print(calibrate())
    else:
        for f in sys.argv[2:]: print(f, detect(jload(f), sys.argv[1]))
