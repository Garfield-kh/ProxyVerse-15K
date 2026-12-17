"""tvscan.py (tvghost): read-only full scan for 'person seen on a TV / in a mirror / in a picture / through a window put into the scene as a real person'.
Generic geometry only (no window/recording names, no models). One frame of a human track is a PANEL frame when
  (a) its projected body box lies >=60% inside the projected box of a panel-like object (screen, mirror, picture, window), and
  (b) the camera->pelvis ray hits that panel and the body sits at/behind the panel face (behind >= +0.05 m), or close to it (>= -0.5 m) with feet off the floor (> 0.20 m).
Per window, per track: ghost = >=50% of in-view frames are PANEL frames (and >=10 such frames); partial = a run of >=15 PANEL frames otherwise.
usage: tvscan.py OUTDIR KEY [KEY ...]   (windows from wins810/KEY.txt; scene = the one the current site was rendered from;
  roll776/final_summary.tsv column 3 = new_clip_replaced | kept_batch_clip | other)"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tvlib import *
RD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FD = os.path.join(os.path.dirname(RD), "full_v40")
SUM = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in open(os.path.join(RD, "roll776/final_summary.tsv")) if l.startswith("nym_")}
def rer(base, K):
    p = os.path.join(RD, base, "seam", K, "rerender.txt")
    return set(open(p).read().split()) if os.path.exists(p) else set()
def scene_of(K, w):
    r = SUM.get(K, [K, "", ""]); cat = r[2]; why = r[3] if len(r) > 3 else ""
    if cat == "new_clip_replaced" and w in rer("roll776", K): return os.path.join(RD, "roll776/chain", w, "final.json"), "roll776"
    if cat == "kept_batch_clip":
        b = "batch150" if "batch150" in why else "batch50"
        if w in rer(b, K): return os.path.join(RD, b, "chain", w, "final.json"), b
    return os.path.join(FD, "run", w, "final.json"), "full_v40"
FLOORC = ("floor", "ground", "terrain")
def _pip(x, y, P):
    n = len(P); ins = False; j = n - 1
    for i in range(n):
        xi, yi, xj, yj = P[i][0], P[i][1], P[j][0], P[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi: ins = not ins
        j = i
    return ins
def floor_fn(s):
    """v3: floor = polygon floors (obj['poly'], constant z) and box floor parts. Height under a point = highest floor containing it (xy, +0.3 m for boxes)
    that is not above the feet + 0.3 m; None when no floor contains the point (then the feet test is skipped)."""
    polys, boxes = [], []
    for o in s["objects"]:
        if str(o.get("category", "")).lower() not in FLOORC: continue
        P = o.get("poly")
        if isinstance(P, str):
            try: P = json.loads(P)
            except Exception: P = None
        if P and len(P) >= 3: polys.append((np.array(P, float), float(np.median([q[2] for q in P]))))
        for p in parts_of(o):
            boxes.append((np.array(p["center"], float), np.array(p["size"], float) / 2, np.array(p.get("R", np.eye(3)), float)))
    def f(pt):
        zs = []
        for P, z in polys:
            if P[:, 0].min() - 0.3 <= pt[0] <= P[:, 0].max() + 0.3 and P[:, 1].min() - 0.3 <= pt[1] <= P[:, 1].max() + 0.3 and _pip(pt[0], pt[1], P): zs.append(z)
        for c, h, R in boxes:
            l = (np.array([pt[0], pt[1], c[2]]) - c) @ R
            if abs(l[0]) <= h[0] + 0.3 and abs(l[1]) <= h[1] + 0.3: zs.append(c[2] + h[2])
        zs = [z for z in zs if z <= pt[2]]
        return max(zs) if zs else None
    return f
PANEL2 = ("screen", "mirror", "picture", "tv", "monitor", "television", "painting", "artwork")   # v2: window dropped (real people outside / in doorways)
def scan_window(s):
    """v2: per track, a code per in-view frame:  P = panel frame (body box >=60% in a screen/mirror/picture, at/behind its face, AND the body
    is behind a wall or >0.30 m off the floor),  S = suspicious only (v3: P needs the body at/behind the panel face, or within 0.5 m of it AND behind a wall) (behind a wall or feet >0.30 m off the floor),  . = normal."""
    W, H = s["width"], s["height"]; Fr = s["frames"]; nF = len(Fr)
    pan = [(o["id"], str(o["category"]).lower(), p, corners(p)) for o in s["objects"] if o.get("kind") != "human" and str(o.get("category", "")).lower() in PANEL2 for p in parts_of(o)]
    wal = [p for o in s["objects"] if str(o.get("category", "")).lower() == "wall" for p in parts_of(o)]
    flo = floor_fn(s); SB = sam_boxes(s, Fr[0]["image"]); pbc = {}
    out = []
    for o in s["objects"]:
        if o.get("kind") != "human" or not o.get("poses") or o.get("is_observer") in (True, "True"): continue
        hide = set(int(x) for x in (o.get("hide_frames") or []))
        fr_, code, cats, beh, gaps, sams = [], [], {}, [], [], []
        for k in sorted(o["poses"], key=int):
            f = int(k)
            if f >= nF or f in hide: continue
            J = np.array(o["poses"][k], float)[:, :3]; F = Fr[f]; cam = np.array(F["c2w"], float)[:3, 3]; pel = J[0]
            u, v, z = proj(F, pel, W, H)
            if not (z[0] > 0.1 and 0 <= u[0] < W and 0 <= v[0] < H): continue
            b = box2d(F, J, W, H)
            fz = flo(J[[7, 8, 10, 11]].min(0) + np.array([0, 0, 0.3])); gap = (float(J[[7, 8, 10, 11], 2].min()) - fz) if fz is not None else 0.0
            thru = any((lambda r: r is not None and r[0] > 0.02 and r[1] < 0.98)(seg_box(cam, pel, p)) for p in wal)
            sus = thru or gap > 0.30
            d = float(np.linalg.norm(pel - cam)); hit = None
            if sus and b is not None:
                for pid, cat, p, C in pan:
                    kk = (f, pid, id(p))
                    if kk not in pbc: pbc[kk] = box2d(F, C, W, H, 1)
                    fr = inter(b, pbc[kk]) / (area(b) + 1e-9)
                    if fr < 0.6: continue
                    r = seg_box(cam, cam + (pel - cam) * 3.0, p)
                    if r is None: continue
                    bh = d - r[0] * 3.0 * d
                    if (bh >= 0.05 or (bh >= -0.5 and thru)) and (hit is None or fr > hit[2]): hit = (pid, cat, fr, bh)
            fr_.append(f); gaps.append(gap)
            if hit: code.append("P"); cats[hit[1]] = cats.get(hit[1], 0) + 1; beh.append(hit[3]); sams.append(max([iou(b, x) for x in SB.get(f, [])] or [0.0]))
            else: code.append("S" if sus else ".")
        if not fr_: continue
        out.append(dict(id=o["id"], frames=fr_, code="".join(code), npan=code.count("P"), nsus=code.count("S"), cats=cats,
                        behind=round(float(np.median(beh)), 2) if beh else None, gap=round(float(np.median(gaps)), 2), sam=round(float(np.median(sams)), 3) if sams else None))
    return out
if __name__ == "__main__":
    od = sys.argv[1]; os.makedirs(od, exist_ok=True)
    for K in sys.argv[2:]:
        o = os.path.join(od, K + ".jsonl")
        if os.path.exists(o): continue
        L = []
        for w in open(os.path.join(RD, "wins810", K + ".txt")).read().split():
            p, src = scene_of(K, w)
            if not os.path.exists(p): L.append(dict(win=w, src=src, err="no scene")); continue
            try: L.append(dict(win=w, src=src, scene=p, hits=scan_window(jl(p))))
            except Exception as e: L.append(dict(win=w, src=src, err=repr(e)[:200]))
        open(o + ".tmp", "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in L)); os.rename(o + ".tmp", o)
