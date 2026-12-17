#!/usr/bin/env python
"""sv_v25 common helpers (FINAL121_SV): GT-360 objects <-> gold scene objects, box geometry, building solids.
Generic: no scene ids anywhere.  Used by sv_detect.py (detector), sv_addcars.py (fix), sv_vehcheck.py (vehicle interpenetration check)."""
import hashlib, json, os, sys
import numpy as np

P = os.environ["V2B_PROJ"]
MV = f"{P}/labels/_multiview_v24"
G = f"{P}/blockout/gold_seqrun_v20"
VTC = f"{P}/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl"
F16 = f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix"
GCD = f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks"
TRC = f"{P}/code/blockout_gold/gold_v2_bld/v3/checks"
for _d in (VTC, F16, GCD, TRC):
    if _d not in sys.path:
        sys.path.insert(0, _d)

# categories (lower-case) treated as vehicles in a gold scene (VEH_CATS of replace_vehicles_v4 + the raw nuScenes 'vehicle.*' form)
VEH_CATS = {"car", "vehicle", "truck", "bus", "trailer", "motorcycle", "bicycle", "van", "construction_vehicle", "other_vehicle",
            "emergency_vehicle"}
RIDER_CATS = {"rider_vehicle", "cyclist", "bicyclist", "motorcyclist"}
# solids a vehicle must not enter (building-like structures: building / house / facade / wall / fence)
BLOCK_TOK = ("building", "house", "facade", "wall", "fence")
TWO_WHEEL = {"vehicle.bicycle", "vehicle.motorcycle"}
OTHER_CONE = {"movable_object.trafficcone"}
OTHER_BARRIER = {"movable_object.barrier"}


def cat(o):
    return str(o.get("category", "")).lower()


def is_vehicle_obj(o):
    c = cat(o)
    if o.get("kind") in ("stuff", "human"):
        return False
    return c in VEH_CATS or c.startswith("vehicle.")


def is_rider_obj(o):
    return cat(o) in RIDER_CATS


def is_block_obj(o):
    c = cat(o)
    return any(t in c for t in BLOCK_TOK)


def waymo_uid(src_id):
    return "gt_" + hashlib.sha256(("waymo:" + str(src_id)).encode()).hexdigest()[:14]


def gold_id(ds, src_id):
    """id the gold pipeline gives a GT object (nuScenes: bare instance token; Waymo: gt_<sha256('waymo:'+id)[:14]>)"""
    return waymo_uid(src_id) if ds == "waymo" else str(src_id)


def id_aliases(src_id):
    s = str(src_id)
    return {s, "nuscenes:" + s, waymo_uid(s)}


def load_gt360(key, path=None):
    ds, clip = key.split("_", 1)
    path = path or f"{MV}/{ds}/{clip}/objects_gt_360.json"
    return json.load(open(path))["objects"]


def yaw_R(R):
    R = np.asarray(R, float); a = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def is_static_box(o):
    b = o.get("boxes") or []
    return len(b) == 1 and b[0].get("frame", -1) == -1


def frame_boxes(o):
    """{frame: (c, R, size)} for a track object; {-1: ...} for a static one"""
    out = {}
    for b in o.get("boxes") or []:
        out[int(b.get("frame", -1))] = (np.asarray(b["center"], float), np.asarray(b.get("R", np.eye(3)), float), np.abs(np.asarray(b["size"], float)))
    return out


def box_at(fb, f):
    if -1 in fb:
        return fb[-1]
    return fb.get(f)


# ---------------------------------------------------------------- box / solid overlap by sampling (same grid as traj_replay_check)
_U = None


def unit_grid(n=(20, 10, 10)):
    global _U
    if _U is None:
        ax = [(np.arange(k) + 0.5) / k - 0.5 for k in n]
        _U = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return _U


CORN = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])


def box_aabb(c, R, s):
    C = c + (CORN * s) @ R.T
    return C.min(0), C.max(0)


def box_samples(c, R, s):
    return c + (unit_grid() * s) @ R.T


def in_box(X, c, R, s):
    u = (X - c) @ R / np.maximum(s, 1e-6)
    return np.all(np.abs(u) <= 0.5, 1)


def box_box_overlap(a, b):
    """overlap volume (m3) of two oriented boxes a=(c,R,s), b=(c,R,s), sampled in a"""
    lo1, hi1 = box_aabb(*a); lo2, hi2 = box_aabb(*b)
    if np.any(lo1 > hi2) or np.any(lo2 > hi1):
        return 0.0
    X = box_samples(*a)
    return float(np.prod(a[2])) * float(in_box(X, *b).mean())


def block_solids(S):
    """building-like solids of a scene: [(id, category, solids, lo, hi, sbb)] using traj_replay_check.solids (merge_gold3 semantics)"""
    import traj_replay_check as TR
    out = []
    for o in S["objects"]:
        if not is_block_obj(o) or o.get("kind") == "human":
            continue
        if "poly" in o and float(o.get("height") or 0) < 1.0:
            continue
        sl = TR.solids(o)
        if not sl:
            continue
        bbs = [TR.s_aabb(s) for s in sl]
        lo = np.min([b[0] for b in bbs], 0); hi = np.max([b[1] for b in bbs], 0)
        out.append(dict(id=o["id"], category=cat(o), S=sl, sbb=bbs, lo=lo, hi=hi))
    return out


def box_block_overlap(box, blocks):
    """[(block id, category, overlap m3)] for one vehicle box against building-like solids"""
    import traj_replay_check as TR
    c, R, s = box; blo, bhi = box_aabb(c, R, s); res = []
    X = None
    for b in blocks:
        if np.any(b["lo"] > bhi) or np.any(b["hi"] < blo):
            continue
        if X is None:
            X = box_samples(c, R, s)
        m = np.zeros(len(X), bool)
        for sl, (slo, shi) in zip(b["S"], b["sbb"]):
            if np.any(slo > bhi) or np.any(shi < blo):
                continue
            m |= TR.inside(sl, X)
        if m.any():
            res.append((b["id"], b["category"], float(np.prod(s)) * float(m.mean())))
    return res


ABS_M3, REL = 0.05, 0.02       # traj_replay_check violation threshold: overlap > max(ABS_M3, REL * box volume)


def viol(ov, vol):
    return ov > max(ABS_M3, REL * vol)


def jdump(o, f):
    os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
    json.dump(o, open(f + ".tmp", "w"), indent=1, default=lambda x: float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else str(x))
    os.replace(f + ".tmp", f)


if os.environ.get("MV_ROOTS"):   # optional extra multiview roots for non-gold keys (g4/svng2/mv_roots.py)
    sys.path.append(P + "/blockout/lowcost_v21/ds_loop_v22/g4/svng2"); import mv_roots as _mvr; _mvr.common(sys.modules[__name__])
