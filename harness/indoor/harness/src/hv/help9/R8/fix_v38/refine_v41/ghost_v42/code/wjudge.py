"""ghost_v42 wjudge.py SCANDIR OUT.jsonl [WINLIST] : class-1 decisions ('fake person': duplicate of a real person or a person with no photo support;
the checker's case is a wearer-hand-started track that ends up as a T-armed duplicate beside the real person).
Candidates: tracks with >=8 in-view frames and median cov < 0.35 (wscan2). For each candidate track X in its window, per in-view frame:
  inimg = fraction of sampled body points (in front of camera) that project inside the image
  sup   = a SAM person det (score>=.3) with IoU>=0.3 to X's projected box that is not better explained by another track (IoU with that track higher)
  near  = another track Y with pelvis within 0.8 m (horizontal) of X's pelvis in that frame, Y's cov in that frame >= 0.6
Rules (whole track removed from the window):
  DUP   : median cov(X) <= 0.35, near in >= 50% of X's in-view frames, sup in <= 30%
  NOSUP : median cov(X) <  0.15, sup in <= 10% of in-view frames, median inimg >= 0.8 (body fully in view, so the photo should show it)
Everything else: kept. Output one row per candidate with features + decision."""
import os, sys, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from glib import *; from wscan2 import body_pts, iou, masks
def pbox(F, J, W, H):
    uv, z = cam_proj(F, body_pts(J)); m = z > 0.1
    if m.sum() < 6: return None, 0.0
    u = uv[m]; inn = (u[:, 0] >= 0) & (u[:, 0] < W) & (u[:, 1] >= 0) & (u[:, 1] < H)
    return [max(0, u[:, 0].min()), max(0, u[:, 1].min()), min(W, u[:, 0].max()), min(H, u[:, 1].max())], float(inn.mean())
def judge(w, cand, scene=None):
    sc = scene or site_scene(w)[0]; s = json.load(open(sc)); W, H = s.get("width", 640), s.get("height", 480); F = s["frames"]
    MP, _ = masks(w, W, H); sam = sam_dets(w) or {}; pp = {o["id"]: o for o in people(s)}; out = []
    for cid, cr in cand.items():
        X = pp.get(cid)
        if X is None: continue
        covX = dict(zip(cr["f"], cr["cov"])); fs = cr["f"]; nsup = nnear = 0; inimg = []
        for f in fs:
            JX = np.asarray(X["poses"][str(f)], float); bx, ii = pbox(F[f], JX, W, H); inimg.append(ii)
            if bx is None: continue
            oth = {}
            for yid, Y in pp.items():
                if yid == cid or str(f) not in Y["poses"]: continue
                JY = np.asarray(Y["poses"][str(f)], float); by, _ = pbox(F[f], JY, W, H); oth[yid] = (JY, by)
            for d in sam.get(f, []):
                if d["prompt"] != "person" or d["score"] < 0.3: continue
                v = iou(d["box"], bx)
                if v >= 0.3 and all(by is None or iou(d["box"], by) <= v for _, by in oth.values()): nsup += 1; break
            m = MP.get(f)
            for yid, (JY, by) in oth.items():
                if np.linalg.norm(JY[0, :2] - JX[0, :2]) >= 0.8 or by is None or m is None: continue
                uv, z = cam_proj(F[f], body_pts(JY)); ok = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                if ok.sum() >= 6 and m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)].mean() >= 0.6: nnear += 1; break
        n = len(fs); mc = float(np.median(cr["cov"])); fs_sup = nsup / n; fn = nnear / n; mi = float(np.median(inimg))
        dec = "keep"
        if mc <= 0.35 and fn >= 0.5 and fs_sup <= 0.3: dec = "DUP"
        elif mc < 0.15 and fs_sup <= 0.1 and mi >= 0.8: dec = "NOSUP"
        out.append(dict(win=w, id=cid, n=n, npose=len(X["poses"]), medcov=round(mc, 2), sup=round(fs_sup, 2), near=round(fn, 2), inimg=round(mi, 2),
                        lc=bool(X.get("low_conf")), dec=dec, fmid=fs[n // 2]))
    return out
if __name__ == "__main__":
    D, O = sys.argv[1], sys.argv[2]; only = set(open(sys.argv[3]).read().split()) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    pi, pn = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
    C = {}
    for p in sorted(glob.glob(D + "/part_*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if "err" in r or len(r.get("f") or []) < 8: continue
            if only and r["win"] not in only: continue
            if float(np.median(r["cov"])) < 0.35: C.setdefault(r["win"], {})[r["id"]] = r
    fo = open(O, "w")
    for j, w in enumerate(sorted(C)):
        if j % pn != pi: continue
        try: rows = judge(w, C[w])
        except Exception as e: rows = [dict(win=w, err=repr(e)[:200])]
        for r in rows: fo.write(json.dumps(r) + "\n")
        fo.flush()
    print("candidate windows", len(C))
