#!/usr/bin/env python3
"""ng13.py KEY OUT.json (scr13: new road gate, single-segment version, = the decision logic of code/r_v37/road/newgate.py + newgate2.py, which are unchanged):
when road step L (PHYSAI_S13_L/KEY/D75L) failed the original gate only because of the area ratio road_ratio, re-judge: bumps (bump), jumps (wjump) and jaggies (teeth) not more than the input,
and no more road objects inside the original road polygons -> PASS (rerun the chain tail with the candidate). Original gate already passed -> ORIG_PASS; failures other than the area ratio -> FAIL. Read-only."""
import sys, os, json, shutil, tempfile
import numpy as np, shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/v12/dd82'))
import dd_tool as T
k, out = sys.argv[1:3]
R = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/runs/PHYSAI_S13_L')
f = f"{R}/{k}/D75L/gate/verdict.json"
def det(path):
    w = tempfile.mkdtemp(prefix="ng13_", dir="/tmp"); shutil.copy(path, w + "/s.json")
    try:
        e = T.slim("edge", T.det(w, k, "edge", "s.json")); h = T.slim("hit", T.det(w, k, "hit", "s.json"))
        return dict(bump=e.get("bump"), wjump=e.get("wjump"), teeth=e.get("teeth"), hit=h)
    finally: shutil.rmtree(w, ignore_errors=True)
def roadU(path):
    P = []
    for o in json.load(open(path))['objects']:
        if o.get('poly') and str(o.get('category', '')).lower() == 'road' and len(o['poly']) >= 3:
            p = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
            if p.area > 0: P.append(p)
    return unary_union(P) if P else None
if not os.path.exists(f): r = dict(key=k, new="NO_VERDICT")
else:
    d = json.load(open(f)); rs = sorted({x.get("item") for x in d.get("reasons_struct", [])})
    if d.get("decision") == "PASS": r = dict(key=k, new="ORIG_PASS")
    elif "road_ratio" not in rs or [x for x in rs if x != "road_ratio"]: r = dict(key=k, new="FAIL", old_reasons=rs, why="other_reasons")
    else:
        cand = d.get("candidate") or f"{R}/{k}/D75L/lane/scene.json"; base = d.get("base"); U = roadU(base)
        a = det(base); b = det(cand)
        def nin(h):
            rd = (h.get('road') or {}) if isinstance(h, dict) else {}
            return len([i for i, v in rd.items() if U is not None and U.contains(shapely.points(v[1][0], v[1][1]))])
        up = [m for m in ("bump", "wjump", "teeth") if (b.get(m) or 0) > (a.get(m) or 0)]
        nb, nc = nin(a['hit']), nin(b['hit'])
        if nc > nb: up.append("n_road_in")
        r = dict(key=k, new="PASS" if not up else "FAIL", up=up, n_road_in=[nb, nc], cand_path=cand, base_path=base,
                 base={m: a.get(m) for m in ("bump", "wjump", "teeth")}, cand={m: b.get(m) for m in ("bump", "wjump", "teeth")})
json.dump(r, open(out, "w"), indent=1); print("NG13", k, r["new"])
