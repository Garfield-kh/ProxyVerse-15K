"""plib.py: photo agreement of a person before/after a step, judged by the SAM3 person boxes of the same frame.
Generic: no window / recording / object names.  Used by pscan.py (read-only full scan) and pgate.py (the guard)."""
import os, json, glob, numpy as np
def jl(p): return json.load(open(p))
def sam_boxes(s):
    d = os.path.dirname(s["frames"][0]["image"]).rsplit("/frames", 1)[0] + "/sam/" + s["seq"] + ".json"
    SB = {}
    if os.path.exists(d):
        for x in jl(d)["dets"]:
            if x["prompt"] == "person" and x["score"] >= 0.5: SB.setdefault(int(x["frame"]), []).append(x["box"])
    return SB
def pbox(s, f, J, pad=0.12):
    """image box of a body (24 joints, world) on frame f: joints in front of the lens, padded by pad x head-pelvis pixel length, clipped. None = not in view."""
    F = s["frames"][f]; K = np.array(F["K"], float); c = np.array(F["c2w"], float); W, H = s["width"], s["height"]
    pc = (np.array(J, float)[:, :3] - c[:3, 3]) @ c[:3, :3]; m = pc[:, 2] > 0.1
    if m.sum() < 4: return None
    pc = pc[m]; u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]; v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
    p = pad * max(u.max() - u.min(), v.max() - v.min())
    b = [max(0, u.min() - p), max(0, v.min() - p), min(W, u.max() + p), min(H, v.max() + p)]
    if b[2] - b[0] < 2 or b[3] - b[1] < 2: return None
    return b
def area(b): return 0.0 if b is None else max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def iou(a, b):
    if a is None or b is None: return 0.0
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / (area(a) + area(b) - i + 1e-9)
def runs(idx, gap=5):
    out = []
    for i in idx:
        if out and i - out[-1][1] <= gap + 1: out[-1][1] = i
        else: out.append([i, i])
    return out
def person_runs(sa, sb, SB, minlen=5, eps=0.03):
    """for every human in both scenes: runs of frames whose pose changed, with SAM agreement before/after."""
    A = {o["id"]: o for o in sa["objects"] if o.get("kind") == "human" and o.get("poses")}
    out = []; nF = len(sb["frames"])
    for o in sb["objects"]:
        if o.get("kind") != "human" or o["id"] not in A: continue
        pa, pb_ = A[o["id"]]["poses"], o.get("poses") or {}
        hb = set(int(x) for x in (o.get("hide_frames") or [])); ha = set(int(x) for x in (A[o["id"]].get("hide_frames") or []))
        ch = []
        for k in pa:
            f = int(k)
            if f >= nF: continue
            if k not in pb_ or (f in hb) != (f in ha): ch.append(f); continue
            if pa[k] != pb_[k] and np.abs(np.array(pa[k], float)[:, :3] - np.array(pb_[k], float)[:, :3]).max() > eps: ch.append(f)
        for a, b in runs(sorted(ch)):
            if b - a + 1 < minlen: continue
            ib, ia, ab, aa, sh, gone = [], [], [], [], [], 0
            for f in range(a, b + 1):
                k = str(f)
                if k not in pa: continue
                bb = None if f in ha else pbox(sa, f, pa[k]); ba = pbox(sb, f, pb_[k]) if (k in pb_ and f not in hb) else None
                if k not in pb_ or f in hb: gone += 1
                else: sh.append(float(np.linalg.norm(np.array(pa[k][0][:3]) - np.array(pb_[k][0][:3]))))
                ab.append(area(bb)); aa.append(area(ba))
                best = None
                for x in SB.get(f, []):
                    m = max(iou(bb, x), iou(ba, x))
                    if m >= 0.05 and (best is None or m > best[0]): best = (m, x)
                if best is None: continue
                ib.append(iou(bb, best[1])); ia.append(iou(ba, best[1]))
            r = dict(id=o["id"], run=[a, b], n=b - a + 1, gone=gone, matched=len(ib), shift=round(float(np.median(sh)), 3) if sh else None,
                     area_b=round(float(np.median(ab)), 0) if ab else 0, area_a=round(float(np.median(aa)), 0) if aa else 0,
                     obs=A[o["id"]].get("is_observer") in (True, "True"))
            if ib: r.update(iou_b=round(float(np.median(ib)), 3), iou_a=round(float(np.median(ia)), 3), worse=int(sum(1 for x, y in zip(ib, ia) if y < x - 0.1)), better=int(sum(1 for x, y in zip(ib, ia) if y > x + 0.1)))
            out.append(r)
    return out
