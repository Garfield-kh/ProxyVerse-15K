

import sys, os, json, numpy as np, cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hp_common import Scene, WH, TR, jload, jdump
key = sys.argv[1]; WD = f"{WH}/{key}"
sam = f"{TR}/segs/{key}/obj_work/sam_person.json"
sc = Scene(key, sam if os.path.exists(sam) else "/nonexistent")
d = np.load(f"{WD}/det2d.npz"); keep = (d["score"] >= 0.5) & ((d["box"][:, 3] - d["box"][:, 1]) >= 16)
DF, DB, DS, DK = d["f"][keep], d["box"][keep], d["score"][keep], d["kps"][keep]

_k = np.where(keep)[0]; _drop = set()
for f in np.unique(d["f"][_k]):
    ii = sorted(_k[d["f"][_k] == f], key=lambda i: -d["score"][i]); kept_ = []
    for i in ii:
        b = d["box"][i]; ab = (b[2] - b[0]) * (b[3] - b[1]); bad = False
        for j in kept_:
            c = d["box"][j]; ac = (c[2] - c[0]) * (c[3] - c[1])
            inter = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
            if inter / max(ab, 1e-6) > 0.6 or inter / max(ac, 1e-6) > 0.6: bad = True; break
        (_drop.add(i) if bad else kept_.append(i))
keep[list(_drop)] = False
DF, DB, DS, DK = d["f"][keep], d["box"][keep], d["score"][keep], d["kps"][keep]
KPT = 0.05

def ground(i):
    f = int(DF[i]); b = DB[i]; k = DK[i]; K = sc.K[f]; R = sc.c2w[f, :3, :3]; C = sc.c2w[f, :3, 3]
    ray = lambda u, v: R @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    an = [j for j in (15, 16) if k[j, 2] > KPT]
    if an and b[3] < sc.H - 4:
        u = k[an, 0].mean(); v = k[an, 1].max() + 0.03 * (b[3] - b[1]); r = ray(u, v)
        if r[2] < -1e-3:
            t = (sc.floor_z - C[2]) / r[2]
            if 0.3 < t < 60: G = C + t * r; return G, float((np.linalg.inv(R) @ (G - C))[2]), "feet"
    sh = [j for j in (5, 6) if k[j, 2] > KPT]; hp = [j for j in (11, 12) if k[j, 2] > KPT]
    if sh and hp:
        tor = np.linalg.norm(k[sh, :2].mean(0) - k[hp, :2].mean(0)); u, v = k[hp, :2].mean(0)
        if tor > 4: z = K[1, 1] * 0.50 / tor; G = C + R @ (np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) * z); G[2] = sc.floor_z; return G, z, "torso"
    h = b[3] - b[1]; z = K[1, 1] * 1.65 / max(h, 1); u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    G = C + R @ (np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) * z); G[2] = sc.floor_z; return G, z, "box"

def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-6)

GD = [ground(i) for i in range(len(DF))]
tracks = []
for f in range(sc.n):
    ids = np.where(DF == f)[0]
    act = [t for t in tracks if f - DF[t["dets"][-1]] <= 12]
    if len(ids) and act:
        Cm = np.full((len(act), len(ids)), 9.0)
        for a, t in enumerate(act):
            j = t["dets"][-1]; dt = f - DF[j]
            for c, i in enumerate(ids):
                best = 9.0
                if dt <= 2:
                    o = iou(DB[j], DB[i])
                    if o > 0.2: best = 1 - o
                dxy = np.linalg.norm(GD[i][0][:2] - GD[j][0][:2]); gate = 0.8 + 0.4 * dt + 0.08 * max(GD[i][1], GD[j][1])
                if dxy < gate: best = min(best, dxy / gate)
                Cm[a, c] = best
        ra, ca = linear_sum_assignment(Cm); used = set()
        for a, c in zip(ra, ca):
            if Cm[a, c] < 1.0: act[a]["dets"].append(int(ids[c])); used.add(c)
        ids = [i for c, i in enumerate(ids) if c not in used]
    for i in ids: tracks.append(dict(dets=[int(i)]))
tracks = [t for t in tracks if len(t["dets"]) >= 3 and max(DS[t["dets"]]) >= 0.7]

items, masks, out = [], [], []
for ti, t in enumerate(tracks):
    seg, k = [], 0; prev = None
    for i in t["dets"]:
        f = int(DF[i])
        if prev is not None and f - prev > 6: k += 1
        prev = f; sid = 10 * ti + k; b = DB[i]; m = None; best = 0.5
        for (q, ff), j in sc.mask_ix.items():
            if ff != f: continue
            mm = sc.mask(q, f); ys, xs = np.nonzero(mm)
            o = iou(b, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            if o > best: best, m = o, mm
        if m is None:
            kk = DK[i]; pts = kk[kk[:, 2] > KPT, :2]
            m8 = np.zeros((sc.H, sc.W), np.uint8)
            if len(pts) >= 4:
                hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32); cv2.fillConvexPoly(m8, hull, 1)
                m8 = cv2.dilate(m8, np.ones((5, 5), np.uint8))
            else:
                x0, y0, x1, y1 = np.round(b).astype(int); cx, w_ = (x0 + x1) // 2, max((x1 - x0) // 5, 1)
                m8[max(y0 + (y1 - y0) // 5, 0):y1 - (y1 - y0) // 5, max(cx - w_, 0):cx + w_] = 1
            m = m8 > 0
        items.append((0, sid, f, float(DS[i]))); masks.append(np.packbits(m.reshape(-1))); seg.append(dict(f=f, sid=sid, box=np.round(b, 1).tolist(), score=round(float(DS[i]), 3),
                                                                                                          ground=np.round(GD[i][0], 3).tolist(), depth=round(GD[i][1], 2), gsrc=GD[i][2], sam=m is not None and best > 0.5))
    out.append(dict(track=ti, n=len(seg), f0=seg[0]["f"], f1=seg[-1]["f"], dets=seg))
np.savez_compressed(f"{WD}/det_person.npz", m=np.array(masks) if masks else np.zeros((0, 1), np.uint8))
jdump(dict(items=items, H=sc.H, W=sc.W, src="hp_track.py: Detectron2 keypoint R-CNN detections tracked in world space; masks = matched SAM3 masks or boxes"), f"{WD}/det_person.json")
jdump(out, f"{WD}/det_tracks.json")
print(key, "detections", int(keep.sum()), "tracks", len(out), [(t["f0"], t["f1"], t["n"]) for t in out])
