"""ghost_v42 wscan2.py OUTDIR WINLIST [i n] : read-only per (window, person track) photo-support scan.
For every frame where a person track has >=6 of its sampled body points (24 SMPL joints + 4 points on each bone) projected in front of the
camera and inside the image:
  cov  = fraction of those points that fall inside the union of SAM 'person' masks of that frame (photo support of the body)
  hcov = fraction inside SAM hand/arm masks whose box touches the bottom or a side edge (wearer's own hand/arm)
  dup  = another track in the same frame has cov >= cov+0.3 and its projected box overlaps this one (IoU >= 0.2)
  ctr  = pelvis depth (m)
Writes OUTDIR/part_ii.jsonl: one line per track with per-frame arrays f, cov, hcov, dup, ctr, bot (box touches bottom edge)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from glib import *
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
TS = np.linspace(0.2, 0.8, 4)
def body_pts(J):
    J = np.asarray(J, float); P = [J]
    for c, p in enumerate(PAR):
        if p >= 0: P.append(J[p] + TS[:, None] * (J[c] - J[p]))
    return np.concatenate(P, 0)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
    return I / U if U > 0 else 0.0
def masks(w, W, H):
    K = w.rsplit("_", 2)[0]; pj = f"{PP}/{w}/sam/{K}.json"; pz = f"{PP}/{w}/sam/{K}.npz"
    if not (os.path.exists(pj) and os.path.exists(pz)): return None, None
    d = json.load(open(pj))["dets"]; Z = np.load(pz)["m"]; MP = {}; MH = {}
    for x in d:
        b = x["box"]; f = x["frame"]
        if x["prompt"] == "person": MP.setdefault(f, []).append(x["row"])
        elif x["prompt"] in ("hand", "human arm", "gloved hand") and x["score"] >= 0.3 and (b[3] >= H - 4 or b[0] <= 3 or b[2] >= W - 4):
            MH.setdefault(f, []).append(x["row"])
    return Lazy(MP, Z, W, H), Lazy(MH, Z, W, H)
class Lazy:
    """frame -> union mask (packed bitwise OR, unpacked once on demand)"""
    def __init__(s, rows, Z, W, H): s.r, s.Z, s.W, s.H, s.c = rows, Z, W, H, {}
    def get(s, f):
        if f not in s.r: return None
        if f not in s.c: s.c[f] = np.unpackbits(np.bitwise_or.reduce(s.Z[s.r[f]], axis=0))[:s.W * s.H].reshape(s.H, s.W).astype(bool)
        return s.c[f]
def scan(w, scene=None):
    if scene is None: scene, src = site_scene(w)
    else: src = "given"
    if not scene or not os.path.exists(scene): return [dict(win=w, err="noscene", src=src)]
    s = json.load(open(scene)); W, H = s.get("width", 640), s.get("height", 480); F = s["frames"]
    MP, MH = masks(w, W, H)
    if MP is None: return [dict(win=w, err="nosam", src=src)]
    pp = people(s); per = []
    for o in pp:
        rec = {}
        for k, J in o["poses"].items():
            f = int(k)
            if f >= len(F): continue
            J = np.asarray(J, float)
            if J.ndim != 2 or J.shape[0] != 24: continue
            uv, z = cam_proj(F[f], body_pts(J)); ok = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if ok.sum() < 6: continue
            u = uv[ok].astype(int); m = MP.get(f); h = MH.get(f)
            cov = float(m[u[:, 1], u[:, 0]].mean()) if m is not None else 0.0
            hcov = float(h[u[:, 1], u[:, 0]].mean()) if h is not None else 0.0
            a = uv[z > 0.1]; box = [a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()]
            rec[f] = [cov, hcov, box, float(z[0]), int(box[3] >= H - 6), int(ok.sum())]
        per.append(rec)
    out = []
    for i, o in enumerate(pp):
        fs = sorted(per[i]); dup = []
        for f in fs:
            c, _, b = per[i][f][:3]; dd = 0
            for j in range(len(pp)):
                if j != i and f in per[j] and per[j][f][0] >= c + 0.3 and iou(per[j][f][2], b) >= 0.2: dd = 1
            dup.append(dd)
        out.append(dict(win=w, src=src, id=o.get("id"), n=len(o["poses"]), lc=o.get("low_conf"), f=fs,
                        cov=[round(per[i][f][0], 2) for f in fs], hcov=[round(per[i][f][1], 2) for f in fs], dup=dup,
                        ctr=[round(per[i][f][3], 2) for f in fs], bot=[per[i][f][4] for f in fs]))
    return out
if __name__ == "__main__":
    O = sys.argv[1]; wins = open(sys.argv[2]).read().split()
    i, n = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    os.makedirs(O, exist_ok=True); fo = open(f"{O}/part_{i:02d}.jsonl", "w")
    for j, w in enumerate(wins):
        if j % n != i: continue
        try: R_ = scan(w)
        except Exception as e: R_ = [dict(win=w, err=repr(e)[:200])]
        for r in R_: fo.write(json.dumps(r) + "\n")
        fo.flush()
    open(f"{O}/part_{i:02d}.done", "w").write("ok\n")
