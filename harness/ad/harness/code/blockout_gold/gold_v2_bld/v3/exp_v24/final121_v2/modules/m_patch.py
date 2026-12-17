

import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import w2lib as W
import fixlib_v2 as F
PATCH_DIR = os.environ.get("PATCH_DIR", (__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/patches"))

def load_patch(key):
    f = os.path.join(PATCH_DIR, f"{key}.json")
    return json.load(open(f)) if os.path.exists(f) else []

def detect(S, ctx):
    hits = []
    for it in load_patch(ctx["key"]):
        eid = it.get("entity_id")
        exists = F.find(S, eid)[1] is not None
        if it.get("op") == "add_box_from_points":
            exists = not exists
        if exists:
            hits.append(dict(code="PATCH_PENDING", op=it.get("op"), eid=eid))
    return hits

def fix(S, ctx):
    P = load_patch(ctx["key"])
    if not P:
        return S, dict(patch=None, applied=0)
    S, logs = F.apply_patch(S, ctx["key"], P, frozen=ctx.get("frozen", False))
    return S, dict(patch=os.path.join(PATCH_DIR, ctx["key"] + ".json"), applied=sum(1 for l in logs if l["ok"]), skipped=sum(1 for l in logs if not l["ok"]), items=logs)

import copy as _copy
import numpy as _np

def scan(S, key, codes=("BLD_ONE_HEIGHT", "WALL_OVERLONG", "BELOW_GROUND", "ROOF_UNSUPPORTED", "ARM_MISSING")):
    ev = F.Evidence(key, S); hits = []
    for o in S["objects"]:
        c = W.cat(o); eid = o.get("id"); kind = str(o.get("kind", "")).lower()
        if kind in ("dynamic", "human", "stuff") and not ("poly" in o and c in ("wall", "fence", "canopy", "roof", "awning")):
            continue
        tries = []
        isb = any(w in c for w in ("building", "house", "wall", "fence"))
        ax = F._long_axis_prim(o) if isb else None
        if ax is not None and F.is_inferred(o):
            if "BLD_ONE_HEIGHT" in codes and ax[0] == "box" and 2 * ax[3] >= 80:
                tries.append(("BLD_ONE_HEIGHT", F.height_profile_from_lidar, dict(merge_dh=4.0)))
            if "WALL_OVERLONG" in codes and 2 * ax[3] >= 6:
                tries.append(("WALL_OVERLONG", F.trim_to_lidar_extent, dict(min_cut=max(2.0, 0.3 * 2 * ax[3]))))
        if "BELOW_GROUND" in codes and kind == "static" and o.get("parts") and any(w in c for w in ("tree", "palm", "pole", "light", "sign", "lamp", "post")):
            tries.append(("BELOW_GROUND", F.clip_below_ground, dict(tol=2.0)))
        if "ROOF_UNSUPPORTED" in codes and "poly" in o and any(w in c for w in ("canopy", "roof", "awning")):
            tries.append(("ROOF_UNSUPPORTED", F.clip_to_lidar_support, {}))
        if "ARM_MISSING" in codes and any(w in c for w in ("traffic light", "traffic_light", "signal")) and not o.get("parts"):
            tries.append(("ARM_MISSING", F.add_arm_from_lidar, dict(min_pts=20, min_len=4.0)))
        for code, fn, args in tries:
            S2 = dict(S, objects=list(S["objects"]))
            try:
                lg = fn(S2, ev, eid, **args)
            except Exception as e:
                lg = dict(ok=False, why=str(e))
            if lg.get("ok"):
                hits.append(dict(code=code, id=eid, op=fn.__name__, args=args, change=lg.get("change")))
    return hits

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--scan":
        S = json.load(open(sys.argv[2])); h = scan(S, sys.argv[3])
        out = [dict(op=x["op"], entity_id=x["id"], args=x["args"], evidence=f"auto scan {x['code']}: {json.dumps(x['change'])}", by="m_patch.scan") for x in h]
        if len(sys.argv) > 4:
            json.dump(out, open(sys.argv[4], "w"), indent=1)
        print("SCANJSON" + json.dumps([dict(code=x["code"], id=x["id"]) for x in h]))
    else:
        W.cli("m_patch", detect, fix)
