#!/usr/bin/env python
"""sv_vehcheck (FINAL121_SV) -- generic DETECTOR for vehicle interpenetration in a composed scene, static and per frame:
  VEH_BLD  a vehicle box (every vehicle / rider object of the scene: static frame -1 box, or each per-frame box of a track) inside a
           building / house / facade / wall / fence solid (traj_replay_check solids, > max(0.05 m3, 2 % of the box)) -- counted per
           (frame, vehicle, solid) like traj_replay; static vehicles count once.
  VEH_VEH  two vehicle boxes overlapping (> max(0.05 m3, 2 % of the smaller box)) in a shared frame (a static box exists in every frame):
           counted per pair (and frames).
The check covers what traj_replay (dataset GT tracks only) and merge_gold3 (static pairs at merge time) do not: vehicles added later and
car-car contacts.  No scene ids.
  python sv_vehcheck.py SCENE.json [...] --out DIR [--tag T] [--jobs N]   -> DIR/<tag>/<key>.json {counts, events}
  import: check(scene) -> dict"""
import argparse, collections, json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import sv_addcars as A


def check(scene):
    S = json.load(open(scene)) if isinstance(scene, str) else scene
    blocks = C.block_solids(S)
    V = [o for o in S["objects"] if (C.is_vehicle_obj(o) or C.is_rider_obj(o)) and o.get("boxes")]
    VB = []
    for o in V:
        for h in A.bld_hits(o, blocks):
            VB.append(dict(veh=o["id"], veh_cat=C.cat(o), added=bool(o.get("sv_add")), static=C.is_static_box(o), **h))
    pool = [(o, *A.track_aabb(o)) for o in V]; VV = []
    for i, (o, lo, hi) in enumerate(pool):
        for h in A.veh_hits(o, pool[i + 1:]):
            if h["viol_frames"] > 0:
                q = next(x for x, _, _ in pool if x["id"] == h["other"])
                VV.append(dict(a=o["id"], b=h["other"], a_added=bool(o.get("sv_add")), b_added=bool(q.get("sv_add")), **h))
    return dict(n_vehicles=len(V), n_added=sum(1 for o in V if o.get("sv_add")),
                counts=dict(VEH_BLD_pairs=len(VB), VEH_BLD_frames=sum(x["frames"] for x in VB), VEH_VEH_pairs=len(VV),
                            VEH_VEH_frames=sum(x["viol_frames"] for x in VV),
                            VEH_BLD_pairs_added=sum(1 for x in VB if x["added"]), VEH_VEH_pairs_added=sum(1 for x in VV if x["a_added"] or x["b_added"])),
                veh_bld=VB, veh_veh=VV)


def _job(a):
    p, outj = a
    try:
        r = check(p); r["scene"] = p; C.jdump(r, outj); return p, r["counts"], None
    except Exception:
        import traceback
        return p, None, traceback.format_exc()[-600:]


def key_of(p):
    parts = p.split("/")
    for x in parts[::-1]:
        if x.startswith(("nuscenes_", "waymo_")):
            return x
    return os.path.basename(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="custom"); ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    jobs = [(p, f"{a.out}/{a.tag}/{key_of(p)}.json") for p in a.scenes]
    with Pool(min(a.jobs, len(jobs))) as pool:
        for p, cnt, err in pool.imap_unordered(_job, jobs):
            print(key_of(p), cnt if cnt else "ERR " + err.splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
