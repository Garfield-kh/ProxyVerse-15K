#!/usr/bin/env python3
"""m_tree_a.py --key --in --out: merge TREE_KIND + TREE_SLIM + R25_TREE; use answers consistent across two views from ask/treek/K.json; ignore segment name and id:
N: crown -> thin cone (height = 85% of total height, base width = min(original width, 32% of total height)). P: shrink crown to width 3 m and attach to top. L and crown is now a cone: change back to ellipsoid, height no more than 1.4x width, bottom unchanged (e.g. n250 broadleaf forest becomes spikes). U or not asked: unchanged. Write tree_a_log.json."""
import argparse, json, os
import numpy as np
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); f = os.environ.get("ASKROOT", PP + "/r_v34/r26/ask") + f"/treek/{x.key}.json"; R = json.load(open(f)) if os.path.exists(f) else {}; n = dict(cone=0, palm=0, ell=0)
for o in S["objects"]:
    if str(o.get("category")).lower() != "tree": continue
    P = [p for p in o.get("parts") or [] if p.get("role") == "crown" or p.get("shape") == "ell"]
    if not P: continue
    cr = P[0]; c = np.asarray(cr["center"], float); s = cr["size"]; v = R.get(f"{round(c[0])}_{round(c[1])}")
    tk = [p for p in o["parts"] if p.get("role") == "trunk" or p.get("shape") == "cyl"]
    top = c[2] + s[2] / 2; z0 = (tk[0]["center"][2] - tk[0]["size"][2] / 2) if tk else c[2] - s[2]
    if v == "N":
        Ht = top - z0; h = .85 * Ht; w = float(min(max(s[:2]), .32 * Ht)); rest = [p for p in o["parts"] if p is not cr and p not in P]
        q = dict(shape="cone", center=[float(c[0]), float(c[1]), top - h / 2], size=[w, w, h], R=np.eye(3).tolist(), axis=2, role="crown")
        if cr.get("rgb"): q["rgb"] = [float(t) * (1 if cr.get("shape") == "cone" else .8) for t in cr["rgb"]]
        o["parts"] = rest + [q]; n["cone"] += 1
    elif v == "P":
        cr["size"] = [min(s[0], 3.), min(s[1], 3.), min(s[2], 2.6)]; cr["center"] = [float(c[0]), float(c[1]), top - cr["size"][2] / 2]; n["palm"] += 1
    elif v == "L" and cr.get("shape") == "cone":
        zb = c[2] - s[2] / 2; h = min(s[2], 1.4 * max(s[0], s[1])); cr["shape"] = "ell"; cr["size"] = [s[0], s[1], h]; cr["center"] = [float(c[0]), float(c[1]), zb + h / 2]; n["ell"] += 1
os.makedirs(x.out, exist_ok=True); json.dump(n, open(x.out + "/tree_a_log.json", "w"))
if sum(n.values()): json.dump(S, open(x.out + "/scene.json", "w"))
print("TREE_A", n)
