#!/usr/bin/env python3
"""add5.py: from sweep5 found things to template-ready add items. prepare(): multi-view box fit (footprint + height + yaw from the boxes qwen drew and sensor points), eye check, hard gates. CLI: add5.py KEY SCENE SWEEP.json OUT.json. gates are code, not prompt. Conservative: wrong add is worse than a miss."""
import json, os, re, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eye3, tpl5
FAMW = [("seat", "chair|stool|bench|ottoman|sofa|couch|armchair|recliner|seat"), ("table", "table|desk|nightstand"), ("store", "cabinet|dresser|wardrobe|shelf|shelves|bookcase|drawer|rack"), ("bed", "bed"), ("appl", "microwave|oven|stove|range|fridge|refrigerator|dishwasher|washing|washer|dryer"), ("bin", "bin|trash|garbage"), ("lamp", "lamp"), ("plant", "plant"), ("mat", "mat$")]
def famw(n):
    n = str(n).lower(); return next((f for f, r in FAMW if re.search(r, n)), None)
LIM = dict(seat=((.3, 2.6), (.3, 1.2), (.35, 1.3)), table=((.3, 2.6), (.3, 1.4), (.3, 1.1)), store=((.25, 3), (.2, 1.0), (.3, 2.5)), bed=((1.5, 2.6), (.8, 2.2), (.3, 1.4)), appl=((.3, 1.2), (.25, 1), (.2, 2.1)), bin=((.15, .7), (.15, .7), (.2, 1.1)), lamp=((.15, .8), (.15, .8), (.8, 2.1)), plant=((.2, 1.4), (.2, 1.4), (.4, 2.4)), mat=((.4, 3), (.3, 2), (.0, .3)))
STRUCT = re.compile("wall|window|door|glass")
def obbs(sc, rx=STRUCT):
    L = []
    for o in sc["objects"]:
        if not rx.search(str(o.get("category")).lower()): continue
        for c, h, R in eye3.solids(o): L.append((c, h, R, str(o.get("id"))))
    return L
def seg_hits(p, q, W, skip=()):
    """segment p-q crosses a solid structure box? slab test in its frame; returns ids"""
    out = []
    for c, h, R, i in W:
        if i in skip: continue
        a = (p - c) @ R; b = (q - c) @ R; d = b - a; t0, t1 = 0., 1.; ok = True
        for k in range(3):
            if abs(d[k]) < 1e-9:
                if abs(a[k]) > h[k]: ok = False; break
            else:
                u, v = sorted(((-h[k] - a[k]) / d[k], (h[k] - a[k]) / d[k])); t0, t1 = max(t0, u), min(t1, v)
                if t0 > t1: ok = False; break
        if ok and t1 - t0 > 1e-4: out.append(i)
    return out
def floor_z(sc, x, y, zmin):
    best = None
    for o in sc["objects"]:
        if "floor" not in str(o.get("category")).lower() or "poly" not in o: continue
        P = np.array(o["poly"], float)
        if P.shape[1] < 3: continue
        xs, ys = P[:, 0], P[:, 1]; ins = False; j = len(P) - 1
        for i in range(len(P)):
            if (ys[i] > y) != (ys[j] > y) and x < (xs[j] - xs[i]) * (y - ys[i]) / (ys[j] - ys[i] + 1e-12) + xs[i]: ins = not ins
            j = i
        z = float(P[:, 2].max())
        if ins and z <= zmin + .35 and (best is None or z > best): best = z
    return best
def yaw_corners(c, L, W, z0, H, yaw):
    ca, sa = math.cos(yaw), math.sin(yaw); R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]); return (np.array([[x * L / 2, y * W / 2, z] for x in (-1, 1) for y in (-1, 1) for z in (0, H)]) @ R.T) + [c[0], c[1], z0]
def edge(b, e=12): return b[0] < e or b[1] < e or b[2] > 1000 - e or b[3] > 1000 - e
def prepare(E, sc, f, objs_aabb):
    """f: one sweep5 found. returns item dict with why_not when gated"""
    fam = famw(f["name"]); it = dict(kind="found", name=f["name"], fam=fam, times=f["times"], shapes=[s for s in f["shape"] if s][:3], colors=[c for c in f["color"] if c][:2])
    if fam is None: it["why_not"] = "not a furniture word"; return it
    W_, H_ = E.W, E.H; A = []
    for v in f["views"]:
        b = v["bbox"]
        if edge(b) or v["frame"] not in E.idx: continue
        box = [b[0] * W_ / 1000, b[1] * H_ / 1000, b[2] * W_ / 1000, b[3] * H_ / 1000]; a = dict(frame=v["frame"], box=box, t=v["t"], inside="this", exposed="full", cut=False)
        D = E.depth(E.idx[v["frame"]])
        if D is not None:
            B = [int(t) for t in box]; mw, mh = (B[2] - B[0]) // 4, (B[3] - B[1]) // 4; q = D[B[1] + mh:B[3] - mh, B[0] + mw:B[2] - mw]; q = q[q > 0]
            if q.size > 15: a["md"] = float(np.percentile(q, 25))
        A.append(a)
    if len(A) < 2: it["why_not"] = "fewer than 2 whole views"; return it
    c = np.array(f["c"], float); s = np.array(f["size"], float); zlo = c[2] - s[2] / 2; zf = floor_z(sc, c[0], c[1], zlo); onfloor = zf is not None and zlo - zf < .3 or fam in ("seat", "bed", "lamp", "plant", "bin", "mat")
    z0 = zf if (onfloor and zf is not None) else zlo; H = max(c[2] + s[2] / 2 - z0, .25); L, W = max(s[0], .3), max(s[1], .3); best = None
    for yaw in np.arange(0, math.pi, math.pi / 12):
        X = yaw_corners(c, L, W, z0, H, yaw); F = None
        v = E.iou_at(X, A, 1)[0]
        if best is None or v > best[0]: best = (v, yaw)
    yaw = float(best[1]); X = yaw_corners(c, L, W, z0, H, yaw); F = E.fit(X, A, "x")
    if F is None: it["why_not"] = "no fit"; return it
    c2 = c[:2] + [F["dx"], F["dy"]]; L, W, H = L * F["sh"], W * F["sh"], H * F["sv"]
    X = yaw_corners(c2, L, W, z0, H, yaw); F2 = E.fit(X, A, "x")     # second pass: sizes far from the depth guess
    if F2: c2 = c2 + [F2["dx"], F2["dy"]]; L, W, H = L * F2["sh"], W * F2["sh"], H * F2["sv"]; F = F2
    if L < W: L, W, yaw = W, L, yaw + math.pi / 2
    X = yaw_corners(c2, L, W, z0, H, yaw); it.update(c=[round(float(c2[0]), 2), round(float(c2[1]), 2), round(z0 + H / 2, 2)], size=[round(float(L), 2), round(float(W), 2), round(float(H), 2)], z0=round(float(z0), 2), yaw=round(yaw, 3), fit_iou=F["iou1"], fit_views=F["views"], on_floor=bool(onfloor))
    lim = LIM[fam]
    if not all(a <= v <= b for (a, b), v in zip(lim, (L, W, H))): it["why_not"] = f"size {L:.2f}x{W:.2f}x{H:.2f} odd for {fam}"; return it
    if re.search("chair|stool|ottoman", f["name"]) and L / max(W, .01) > 1.6: it["why_not"] = f"chair {L:.2f}x{W:.2f} too long"; return it
    if F["iou1"] < .55: it["why_not"] = f"views do not agree iou {F['iou1']}"; return it
    lo, hi = X.min(0), X.max(0); v0 = float(np.prod(np.maximum(hi - lo, .02)))
    for i_, c_, a, b in objs_aabb:
        ov = float(np.prod(np.maximum(np.minimum(hi, b) - np.maximum(lo, a), 0)))
        if ov > .15 * min(v0, float(np.prod(np.maximum(b - a, .02)))): it["why_not"] = f"overlaps {i_} {c_}"; return it
        if famw(c_) == fam and np.linalg.norm(((a + b) / 2 - (lo + hi) / 2)[:2]) < .6 and fam != "seat": it["why_not"] = f"same kind at {i_}"; return it
    cam = E.pos[(E.pos[:, 2] > z0) & (E.pos[:, 2] < z0 + 2.2)]
    if len(cam) and (np.hypot(*(cam[:, :2] - c2).T) < .75 * min(L, W) / 2 + .02).sum() > 2: it["why_not"] = "camera walked through it"; return it
    Wl = obbs(sc); ctr = np.array([c2[0], c2[1], z0 + H / 2]); bl = [bool(seg_hits(E.pos[E.idx[a["frame"]]], ctr, Wl)) for a in A]
    if sum(bl) * 2 > len(bl): it["why_not"] = "behind a wall in most views"; return it
    if seg_hits(ctr + [0, 0, .01], ctr - [0, 0, .01], Wl): it["why_not"] = "inside a wall"; return it
    S = eye3.summary(E_look(E, X, f["name"])); it["eye"] = {k: S[k] for k in ("photos", "exposed", "this", "other", "empty")}; it["eye_what"] = [p.get("what") for p in S["per_photo"]][:4]; it["eye_shape"] = [p.get("shape") for p in S["per_photo"]][:3]; it["eye_beside"] = [p.get("beside") for p in S["per_photo"]][:4]
    if S["this"] < 2: it["why_not"] = f"eye this {S['this']}"
    return it
def E_look(E, X, name): return E.look(X, name)
def aabbs(sc):
    NS = re.compile("wall|floor|ceil|door|window|stair|rail|opening|ground|beam|column|glass|curtain|baseboard|human|person|rug|carpet|mat$"); L = []
    for o in sc["objects"]:
        if o.get("kind") == "human" or NS.search(str(o.get("category")).lower()): continue
        Y = eye3.corners(o)
        if Y is not None: L.append((str(o["id"]), str(o.get("category")).split("__#")[0], Y.min(0), Y.max(0)))
    return L
def run(E, sc, J):
    ab = aabbs(sc); return [prepare(E, sc, f, ab) for f in J["found"]]
if __name__ == "__main__":
    k, s, j, o = sys.argv[1:5]; E = eye3.Eye(k); E.idx = {int(f["frame"]): i for i, f in enumerate(E.F)}; sc = json.load(open(s)); I = run(E, sc, json.load(open(j))); json.dump(I, open(o, "w"), ensure_ascii=False, indent=0)
    for i in I: print(i.get("why_not") or "PASS", "|", i["name"], i.get("c"), i.get("size"), i.get("fit_iou"), i.get("eye"), i.get("shapes", [])[:1], i["times"][:4])
