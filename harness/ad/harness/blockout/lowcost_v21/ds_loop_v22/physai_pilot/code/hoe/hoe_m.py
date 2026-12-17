#!/usr/bin/env python
"""hoe_m.py SCENE KEY OUT.json : same scene metrics as code/a10/cmp_final.ms (run with cwd=code/a10). read only."""
import json, os, sys
os.chdir((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a10')); sys.path.insert(0, os.getcwd())
import cmp_final as C, numpy as np, scene_metrics as SM
sc, k, out = sys.argv[1:4]
g = f"{C.PP}/gold/hfinal/{k}/scene.json"; G = SM.road_poly(json.load(open(g))) if os.path.exists(g) else None
z = np.load(f"{C.PP}/a6/pts/{k}.npz"); V = z["X"][z["L"] == 8].astype(np.float64); M = C.ms(sc, k, G, V)
import metrics2 as M2
m = M2.m2(sc, k); M["miss_ped"] = m.get("miss_ped"); M["miss_veh"] = m.get("miss_veh")
for x in ("miss_ped", "miss_veh"):
    if isinstance(M[x], (list, tuple, set)): M[x] = len(M[x])
json.dump(M, open(out, "w"), indent=0, default=float)
