"""Object-level comparison against gold (sceneevolve_ab): template objects (static, non-structure, non-building) of a route vs gold.
Hungarian matching on xy-centre distance (< max(1.0 m, 0.5 * gold diag)), then: recall, class-group agreement, mean centre distance (m),
mean axis-aligned 3-D IoU (boxes rotated by their own yaw -> AABB of corners; approximate), extra (unmatched predictions).
  python match_gold.py --gold G --out m.json name=scene.json ..."""
import json, sys, os, argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rel as RL, det_ab as D

CG = [("vehicle", ("car", "truck", "bus", "van", "vehicle", "bicycle", "motor", "scooter")), ("tree", ("tree", "palm", "shrub", "bush", "plant", "hedge")),
      ("pole", ("pole", "lamp", "light", "sign", "bollard", "hydrant", "post", "meter", "traffic")), ("seat", ("chair", "seat", "sofa", "couch", "stool", "bench")),
      ("table", ("table", "desk", "counter")), ("storage", ("cabinet", "shelf", "drawer", "dresser", "wardrobe", "rack", "bookcase", "locker")),
      ("bed", ("bed",)), ("display", ("display", "monitor", "tv", "screen", "computer", "laptop")), ("appliance", ("appliance", "fridge", "oven", "microwave", "washer", "machine", "printer")),
      ("container", ("bin", "trash", "container", "box", "basket", "bucket", "can")), ("barrier", ("fence", "railing", "barrier", "rail", "guard"))]


def cgroup(c):
    c = c.lower()
    for g, ks in CG:
        if any(k in c for k in ks):
            return g
    return "other"


def objs(path):
    s = json.load(open(path)); m = RL.Scene(s, None).m; out = []
    for o in s["objects"]:
        if not o.get("boxes") or o.get("kind") in ("stuff", "human", "dynamic") or D.grp(o) in ("structure", "building"):
            continue
        P = RL.obj_pts(o) / m; lo, hi = P.min(0), P.max(0)
        out.append(dict(id=o["id"], cat=o["category"], g=cgroup(o["category"]), c=(lo + hi) / 2, lo=lo, hi=hi))
    return out


def iou(a, b):
    i = np.clip(np.minimum(a["hi"], b["hi"]) - np.maximum(a["lo"], b["lo"]), 0, None).prod()
    va, vb = np.prod(a["hi"] - a["lo"]), np.prod(b["hi"] - b["lo"])
    return float(i / (va + vb - i)) if va + vb - i > 0 else 0.0


def match(gold, pred):
    if not gold or not pred:
        return dict(gold_n=len(gold), pred_n=len(pred), recall=0, class_ok=0, mean_center_dist=None, mean_iou=None, extra=len(pred))
    C = np.array([[np.linalg.norm((g["c"] - p["c"])[:2]) for p in pred] for g in gold])
    th = np.array([max(1.0, 0.5 * np.linalg.norm(g["hi"] - g["lo"])) for g in gold])[:, None]
    r, c = linear_sum_assignment(np.where(C < th, C, 1e6))
    pairs = [(i, j) for i, j in zip(r, c) if C[i, j] < th[i, 0]]
    d = [float(np.linalg.norm(gold[i]["c"] - pred[j]["c"])) for i, j in pairs]
    return dict(gold_n=len(gold), pred_n=len(pred), recall=len(pairs), class_ok=sum(gold[i]["g"] == pred[j]["g"] for i, j in pairs),
                mean_center_dist=round(float(np.mean(d)), 3) if d else None, mean_iou=round(float(np.mean([iou(gold[i], pred[j]) for i, j in pairs])), 3) if pairs else None,
                extra=len(pred) - len(pairs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gold", required=True); ap.add_argument("--out", required=True); ap.add_argument("scenes", nargs="+"); a = ap.parse_args()
    G = objs(a.gold); out = {}
    for t in a.scenes:
        n, p = t.split("=", 1); out[n] = match(G, objs(p)); print(n, out[n], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
