#!/usr/bin/env python3
"""minimal validation scorer for the mixed mode against the LABEL files (not the scene scorer): per class recall / precision by 3D centre distance.
Reference = labels made from automated scenes (validation only, NOT citable). Reads val_holdout labels only (asserted).
GT = label rows that are training positives (reason 0; reason 6 for visible-anchor classes) of classes in the segment's annotated_classes.
Pred = boxes of pred.json (raw inference) with score >= thr; predictions of classes not annotated in the segment are dropped (counted as n_unann).
Match: per frame, per class, greedy by score; a prediction matches the nearest unmatched GT whose 3D centre distance <= tol
  (tol = fixed metres, or "half" = max(1 m, half of the GT's longer horizontal side)). Unmatched predictions whose 2D box centre lies inside an ignore box
  (label rows with another reason, same class) are not counted as false positives.
usage: python -B eval/valmix.py <pred_raw_dir> <labels_dir> <ckpt-cfg json or infer_meta.json> <out.json> [thrs=0.25,0.35] [tols=0.5,1,2,half] [workers=24]"""
import sys, os, json, glob
sys.dont_write_bytecode = True
import numpy as np
from multiprocessing import Pool

def one(arg):
    pf, lab, cls, word, vis_names, thrs, tols = arg
    key = os.path.basename(os.path.dirname(pf)); m = json.load(open(os.path.join(lab, key + ".json"))); assert m["split"] in ("val_holdout", "test_holdout"), key
    names = m["cls_names"]; ann = m.get("annotated_classes")
    annn = set(names) if ann is None else set(names[int(x)] if not isinstance(x, str) else x for x in ann)
    d = np.load(os.path.join(lab, key + ".npz")); box = d["box"]; frames = d["frames"]; f2i = {int(f): i for i, f in enumerate(frames)}
    C = len(cls); w2c = {w: i for i, w in enumerate(word)}; n2c = {n: i for i, n in enumerate(cls)}
    by = {}
    for b in box: by.setdefault(int(b[0]), []).append(b)
    R = {(t, tl): np.zeros((C, 4)) for t in thrs for tl in tols}      # per class: n_gt, n_pred (not ignored), tp, n_ignored_pred
    nun = {t: 0 for t in thrs}
    pr = json.load(open(pf))
    for fr in pr["frames"]:
        i = f2i[int(fr["frame"])]; gts = {}; igs = {}
        for b in by.get(i, []):
            cn = names[int(b[1])]
            if cn not in n2c or cn not in annn: continue
            c = n2c[cn]; rs = int(b[2])
            if rs == 0 or (rs == 6 and cn in vis_names): gts.setdefault(c, []).append((b[3:6], max(b[6:9].max(), 0.0)))
            else: igs.setdefault(c, []).append(b[18:22])
        for t in thrs:
            ps = {}
            for p in fr["boxes"]:
                if p["score"] < t: continue
                c = w2c[p["label"]]
                if cls[c] not in annn: nun[t] += 1; continue
                ps.setdefault(c, []).append(p)
            for tl in tols:
                r = R[(t, tl)]
                for c in set(gts) | set(ps):
                    g = gts.get(c, []); r[c, 0] += len(g); used = [False] * len(g)
                    for p in sorted(ps.get(c, []), key=lambda x: -x["score"]):
                        pc = np.array(p["center_cam"]); best = -1; bd = 1e9
                        for j, (gc, gs) in enumerate(g):
                            if used[j]: continue
                            dd = float(np.linalg.norm(pc - gc)); lim = max(1.0, 0.5 * gs) if tl == "half" else float(tl)
                            if dd <= lim and dd < bd: bd = dd; best = j
                        if best >= 0: used[best] = True; r[c, 1] += 1; r[c, 2] += 1; continue
                        x1, y1, x2, y2 = p["box2d_xyxy"]; u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                        if any(a[0] <= u <= a[2] and a[1] <= v <= a[3] for a in igs.get(c, [])): r[c, 3] += 1
                        else: r[c, 1] += 1
    return key, {f"{t}|{tl}": v.tolist() for (t, tl), v in R.items()}, nun, len(pr["frames"])

if __name__ == "__main__":
    pred, lab, cf, out = sys.argv[1:5]
    thrs = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0.25,0.35").split(",")]
    tols = [x if x == "half" else float(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "0.5,1,2,half").split(",")]; nw = int(sys.argv[7]) if len(sys.argv) > 7 else 24
    cfg = json.load(open(cf)); cfg = cfg.get("cfg", cfg); cls, word = cfg["cls"], cfg["word"]; vis = set(cfg["vis_anchor"])
    pfs = sorted(glob.glob(os.path.join(pred, "*", "pred.json"))); assert pfs
    with Pool(nw) as p: res = p.map(one, [(f, lab, cls, word, vis, thrs, tols) for f in pfs])
    tot = {}; nun = {t: 0 for t in thrs}; nfr = 0
    for key, r, nu, nf in res:
        nfr += nf
        for k, v in r.items(): tot[k] = tot.get(k, 0) + np.array(v)
        for t in thrs: nun[t] += nu[t]
    o = dict(pred=os.path.abspath(pred), labels=os.path.abspath(lab), segments=len(res), frames=nfr, cls=cls, note="label-based centre-distance matching, automated-scene labels, validation only, NOT citable",
             dropped_pred_of_unannotated_classes={str(t): nun[t] for t in thrs}, tables={k: v.tolist() for k, v in tot.items()}, per_seg={key: r for key, r, _, _ in res})
    json.dump(o, open(out, "w"))
    print(f"segments {len(res)} frames {nfr} | predictions of unannotated classes dropped: {nun}")
    for t in thrs:
        print(f"\n--- score thr {t}: class | n_gt | n_pred | " + " | ".join(f"recall/precision @{tl}" for tl in tols) + " | pred in ignore")
        for c in range(len(cls)):
            a = tot[f"{t}|{tols[0]}"][c]
            if a[0] == 0 and a[1] == 0: continue
            cells = []
            for tl in tols:
                v = tot[f"{t}|{tl}"][c]; cells.append(f"{v[2] / max(v[0], 1):.3f}/{v[2] / max(v[1], 1):.3f}")
            print(f"{cls[c]:14s} | {int(a[0]):7d} | {int(tot[f'{t}|{tols[-1]}'][c][1]):7d} | " + " | ".join(cells) + f" | {int(a[3])}")
    print("VALMIX_DONE", out)
