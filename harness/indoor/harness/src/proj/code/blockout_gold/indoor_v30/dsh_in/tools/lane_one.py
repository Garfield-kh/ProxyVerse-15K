"""lane_one.py SID WXXX SCENE OUT  : run ONE local_p1 L6 repair lane (detect -> fix -> depth gate) on SCENE (main env, GPU, cwd = p1snap/lib).
              SID REGEN:id1,id2 SCENE OUT : W225 regeneration of the named estimated objects (no detector, same gate as W225).
Loads the definitions of p1snap/lib/p1_l6.py (everything before its main block, i.e. the detector / fix functions, Pkg, Metric) without
running the chain, then calls lane(). OUT is written only when the lane is adopted (IN); always prints one JSON line."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, copy
LIB = os.environ.get("DSH_SNAP") or (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/p1snap/lib")
sys.path.insert(0, LIB); os.chdir(LIB)
sid, w, sp, op = sys.argv[1:5]
src = open(f"{LIB}/p1_l6.py").read(); cut = src.index('if "--detect" in sys.argv:')
sys.argv = ["p1_l6.py", sid]; G = {"__name__": "p1_l6_defs", "__file__": f"{LIB}/p1_l6.py"}
exec(compile(src[:cut], "p1_l6.py", "exec"), G)
G["sc"] = G["jload"](sp); G["sdir"] = os.path.dirname(os.path.abspath(sp)); G["m_cur"] = G["metric"](G["sc"], G["sdir"])
T = {"W216": ("d216", "f216", None), "W217": ("d217", "f217", None), "W218": ("d218", "f218", None), "W219": ("d219", "f219", None),
     "W220": ("d220", None, None), "W221": ("d221", "f221", None), "W222": ("d222", "f222", None), "W223": ("d223", "f223", None),
     "W224": ("d224", "f224", None), "W225": ("d225", "f225", "gate225")}
before = copy.deepcopy(G["m_cur"])
if w.startswith("REGEN:"):
    ids = w.split(":", 1)[1].split(","); items = [dict(id=i) for i in ids]
    det = lambda s: [it for it in items if any(x["id"] == it["id"] for x in s["objects"])]
    items = G["lane"]("REGEN", det, G["f225"], worse=G["gate225"])
else:
    if w not in T: sys.exit(f"unknown lane {w}; one of {sorted(T)}")
    d, f, g = T[w]
    items = G["lane"](w, G[d], G[f] if f else None, worse=G[g] if g else None)
row = G["chain"][-1] if G["chain"] else None
if row and row[1] == "IN": G["jdump"](G["sc"], op)
print(json.dumps(dict(lane=w, result=row[1] if row else None, n_items=len(items or []), metric_before=before, metric_after=G["m_cur"],
                      note=row[-1] if row else "", out=op if row and row[1] == "IN" else None, items=(items or [])[:12]), default=str))
