

import argparse, json, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/data/_scout/static_dynamic_v30/code"))
from sd_common import *

PERSONLIKE = PERSON | {"stroller", "pram", "baby_stroller", "wheelchair", "baby_carriage"}
MOVABLE = PERSONLIKE | VEHICLE | {"bag", "backpack", "suitcase", "umbrella", "dog", "animal", "cart", "handcart", "skateboard", "scooter", "luggage"}

def is_dyn(o):
    bx = o.get("boxes") or []
    return o.get("layer") == "dynamic" or o.get("kind") in ("human", "dynamic") or not (len(bx) == 1 and bx[0].get("frame") == -1)

def photo_support(sc, o, ph, mpu, dc):
    b = o["boxes"][0]; X = np.asarray(b["center"], float); W, H = sc["width"], sc["height"]; ok = st = 0
    for g in range(len(sc["frames"])):
        if sc["frames"][g].get("pose_flag"):
            continue
        K, c2w = cam(sc, g); u, v, z = project(K, c2w, X[None], W, H); u, v, z = float(u[0]), float(v[0]), float(z[0])
        if z <= 0 or z * mpu > 40 or not (0.03 * W <= u <= 0.97 * W and 0.03 * H <= v <= 0.97 * H):
            continue
        if g not in dc:
            dc[g] = ph.depth(g)
        d = dc[g]
        if d is None:
            continue
        h, w = d.shape; uu = int(u * w / W); vv = int(v * h / H); win = d[max(0, vv - 1):vv + 2, max(0, uu - 1):uu + 2]
        if not (win > 0).any():
            continue
        dd = float(np.median(win[win > 0]))
        if dd < 0.8 * z:
            continue
        if dd > 1.25 * z:
            st += 1
        elif abs(dd - z) <= 0.25 * z:
            ok += 1
    return ok, st

def run(path):
    sc = json.load(open(path)); mpu = mpu_of(sc); tag = tag_of(sc); ph = Photo(tag) if t_root(tag) else None; dc = {}
    N = len(sc["frames"]); R = dict(person_in_static=[], static_veh_ghost=[], dyn_veh_parked=[], dyn_fixed_class=[], static_veh_checked=0)
    for o in sc["objects"]:
        c = o.get("category"); d = is_dyn(o)
        if not d and c in PERSONLIKE:
            R["person_in_static"].append(o["id"])
        if not d and c in VEHICLE and ph is not None and o.get("boxes"):
            ok, st = photo_support(sc, o, ph, mpu, dc); R["static_veh_checked"] += 1
            if st >= 3 and st > ok:
                R["static_veh_ghost"].append((o["id"], c, ok, st))
        if d and c in VEHICLE:
            bx = [b for b in o.get("boxes", []) if b.get("frame", -1) >= 0]
            if len(bx) >= 0.5 * N:
                C = np.array([b["center"] for b in bx])[:, :2]
                if np.linalg.norm(C.max(0) - C.min(0)) * mpu < 1.0:
                    R["dyn_veh_parked"].append(o["id"])
        if d and c not in MOVABLE and o.get("kind") != "stuff" and "poly" not in o:
            R["dyn_fixed_class"].append((o["id"], c))
    R["summary"] = dict(person_in_static=len(R["person_in_static"]), static_veh_ghost=len(R["static_veh_ghost"]),
                        dyn_veh_parked=len(R["dyn_veh_parked"]), dyn_fixed_class=len(R["dyn_fixed_class"]), static_veh_checked=R["static_veh_checked"])
    R["scene"] = path; R["tag"] = tag
    return R

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--json"); a = ap.parse_args(); R = run(a.scene)
    if a.json:
        json.dump(R, open(a.json, "w"), indent=1)
    print(json.dumps(R["summary"]))
