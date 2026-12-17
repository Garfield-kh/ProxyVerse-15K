"""det_wallfrag.py <scene.json> [--fix out.json] : "wall fragmentation" detector (+ generic merge fix) for any blk scene.

Wall line of a part = its box (R columns: along, up, normal) projected to the floor; parts lower than 1.0 m are lintels / sills (skipped).
  split piece : two DIFFERENT wall objects whose lines are coplanar (direction <= 5 deg, normal offset <= 0.10 m) and whose extents
                overlap or are <= 0.50 m apart along the line -> the plane is cut into several objects.  count = sum over coplanar groups (n_obj - 1)
  seam        : such a pair with a gap of 0.02-0.50 m between them (a visible slit in one wall).  count per gap
  chip        : a wall object whose full-height extent is < 0.50 m long (wall chip, not a wall)
count = split + seam + chip.
--fix : every coplanar group -> ONE wall object (parts moved onto the group's length-weighted normal offset, seams <= 0.50 m filled by
        stretching the neighbouring full-height parts; ids: first member kept, others listed in "merged_from").  Chips that end up in no
        group are left and listed (they need a look, not an automatic delete).
"""
import sys, json, math, numpy as np
sc = json.load(open(sys.argv[1])); objs = sc["objects"]
fix = "--fix" in sys.argv; fout = sys.argv[sys.argv.index("--fix") + 1] if fix else None
W = []
for i, o in enumerate(objs):
    if o.get("category") != "wall" or not o.get("parts"):
        continue
    segs = []
    for p in o["parts"]:
        R = np.array(p["R"], float); c = np.array(p["center"], float); s = np.array(p["size"], float)
        up = int(np.argmax(np.abs(R[2, :])))          # which local axis is vertical
        hz = s[up]
        if hz < 1.0:
            continue
        hor = [k for k in range(3) if k != up]
        k_al = hor[int(np.argmax([s[k] for k in hor]))]; k_n = [k for k in hor if k != k_al][0]
        t = R[:2, k_al]; t = t / (np.linalg.norm(t) + 1e-12)
        if t[0] < 0 or (abs(t[0]) < 1e-9 and t[1] < 0):
            t = -t
        n = np.array([-t[1], t[0]]); a = float(c[:2] @ t)
        segs.append(dict(t=t, n=n, off=float(c[:2] @ n), a0=a - s[k_al] / 2, a1=a + s[k_al] / 2, th=float(s[k_n])))
    if not segs:
        continue
    L = max(sg["a1"] for sg in segs) - min(sg["a0"] for sg in segs)
    W.append(dict(i=i, id=o["id"], segs=segs, len=L))
pairs = []; par = list(range(len(W)))


def root(k):
    while par[k] != k:
        k = par[k]
    return k


for x in range(len(W)):
    for y in range(x):
        best = None
        for s1 in W[x]["segs"]:
            for s2 in W[y]["segs"]:
                ang = math.degrees(math.acos(min(1.0, abs(float(s1["t"] @ s2["t"])))))
                if ang > 5:
                    continue
                t = s1["t"]; n = s1["n"]
                o1 = s1["off"]; o2 = float((s2["n"] * s2["off"] + s2["t"] * (s2["a0"] + s2["a1"]) / 2) @ n)
                if abs(o1 - o2) > 0.10:
                    continue
                c2 = s2["t"] * (s2["a0"] + s2["a1"]) / 2 + s2["n"] * s2["off"]; h2 = (s2["a1"] - s2["a0"]) / 2
                b0, b1 = float(c2 @ t) - h2, float(c2 @ t) + h2
                gap = max(b0 - s1["a1"], s1["a0"] - b1)
                if gap <= 0.50 and (best is None or gap < best):
                    best = gap
        if best is not None:
            pairs.append(dict(a=W[x]["id"], b=W[y]["id"], gap=round(best, 3))); par[root(x)] = root(y)
groups = {}
for k in range(len(W)):
    groups.setdefault(root(k), []).append(k)
split = sum(len(g) - 1 for g in groups.values())
seams = [p for p in pairs if 0.02 <= p["gap"] <= 0.50]
chips = [w["id"] for w in W if w["len"] < 0.50]
res = dict(scene=sys.argv[1], n_walls=len(W), count=split + len(seams) + len(chips), split=split, seams=len(seams), chips=len(chips),
           groups=[[W[k]["id"] for k in g] for g in groups.values() if len(g) > 1], seam_pairs=seams, chip_ids=chips)
if fix:
    new = []; drop = set()
    for g in groups.values():
        if len(g) < 2:
            continue
        segs = [s for k in g for s in W[k]["segs"]]; t = segs[0]["t"]; n = segs[0]["n"]
        lw = np.array([s["a1"] - s["a0"] for s in segs]); offs = np.array([float((s["n"] * s["off"]) @ n) for s in segs]); off = float((lw * offs).sum() / lw.sum())
        base = objs[W[g[0]]["i"]]; m = dict(base); parts = []
        for k in g:
            for p in objs[W[k]["i"]]["parts"]:
                q = dict(p); c = np.array(p["center"], float); d = off - float(c[:2] @ n); c[:2] += n * d; q["center"] = c.tolist(); parts.append(q)
        # fill seams: sort full-height parts along t, stretch to close gaps <= 0.5 m
        full = [q for q in parts if max(q["size"]) > 0 and np.array(q["size"])[int(np.argmax(np.abs(np.array(q["R"])[2, :])))] >= 1.0]
        def span(q):
            R = np.array(q["R"]); s = np.array(q["size"]); up = int(np.argmax(np.abs(R[2, :]))); hor = [k_ for k_ in range(3) if k_ != up]
            ka = hor[int(np.argmax([s[k_] for k_ in hor]))]; tt = R[:2, ka] / (np.linalg.norm(R[:2, ka]) + 1e-12); c = np.array(q["center"])[:2] @ t
            return c - s[ka] / 2, c + s[ka] / 2, ka, float(np.sign(tt @ t) or 1)
        full.sort(key=lambda q: span(q)[0])
        for q1, q2 in zip(full[:-1], full[1:]):
            a0, a1, ka, sg = span(q1); b0, b1, _, _ = span(q2)
            if 0.0 < b0 - a1 <= 0.50:
                g_ = b0 - a1; s = list(q1["size"]); s[ka] += g_; q1["size"] = s
                c = np.array(q1["center"], float); c[:2] += t * g_ / 2; q1["center"] = c.tolist()
        m["parts"] = parts; m["merged_from"] = [objs[W[k]["i"]]["id"] for k in g]
        m["evidence"] = (base.get("evidence", "") + f" | det_wallfrag: {len(g)} coplanar wall objects merged into one").strip(" |")
        new.append(m); drop |= {W[k]["i"] for k in g}
    out = [o for i, o in enumerate(objs) if i not in drop] + new
    sc2 = dict(sc); sc2["objects"] = out; json.dump(sc2, open(fout, "w"))
    res["fix"] = dict(groups_merged=len(new), objects_removed=len(drop) - len(new), chips_left=chips)
print(json.dumps(res))
