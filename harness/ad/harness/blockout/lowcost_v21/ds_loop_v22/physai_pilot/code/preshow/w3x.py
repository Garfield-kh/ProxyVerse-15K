#!/usr/bin/env python
"""w3x.py KEY SCENE -> one json line.  Vehicle-vehicle interpenetration / overturned vehicles / trajectory through buildings (vehicle drives into a building, USER_DEFECTS #34).
Source: the m_veh_interpen + m_traj_bld parts of harness_gold_v3/gate/registry_eval3/detectors.py::w3_vlt (imported unchanged; detectors not modified).
physai adaptation: traj_replay_check.EGO has no physai key (KeyError), so a physai ego rigid body is added: size from the Waymo tier (4.68,1.89,1.56),
camera offset via the nuScenes branch (cam=(1.70,0,cam_h)), cam_h from the JSON file $PV_CAM_HEIGHT; affects only the ego trajectory, not GT vehicle / cyclist trajectories.
TRAJ_BLD counts only strict events of HARD classes (ego/vehicle/cyclist), per building (as in w3_vlt)."""
import sys, json, os
W1 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, W1); os.chdir(W1)
import m_veh_interpen as V, m_traj_bld as T
key, p = sys.argv[1:3]
if key.startswith("physai_"):
    if not os.path.isfile(os.environ.get("PV_CAM_HEIGHT", "")): sys.exit("PV_CAM_HEIGHT must name a JSON file {sequence: front-wide camera height in m}, built from your own copy of the PhysicalAI-AV calibration (see ad/README.md)")
    ch = json.load(open(os.environ["PV_CAM_HEIGHT"]))
    T.TR.EGO["physai"] = dict(size=(4.68, 1.89, 1.56), cx=1.50, cam=(1.70, 0.0, float(ch.get(key[7:], 1.33))))
sc = json.load(open(p)); out = dict(key=key)
try:
    v = V.detect(sc)
    out["VEH_INTERPEN"] = sum(1 for x in v if x["kind"] != "veh_tipped"); out["VEH_TIPPED"] = sum(1 for x in v if x["kind"] == "veh_tipped")
    out["veh_ids"] = [x.get("id") or x.get("a") for x in v][:20]
except Exception as e:
    out["VEH_INTERPEN"] = out["VEH_TIPPED"] = None; out["veh_err"] = repr(e)[:300]
try:
    ev = T.detect(sc, dict(key=key)); hard = [x for x in ev if x["cat"] in T.HARD]
    out["TRAJ_BLD"] = len({x["bld"] for x in hard}); out["TRAJ_BLD_events"] = len(hard)
    out["TRAJ_BLD_nonego"] = len({x["bld"] for x in hard if x["cat"] != "ego"})
    out["traj_items"] = sorted({(x["bld"], x["cat"], x["track"]) for x in hard})[:20]
except Exception as e:
    out["TRAJ_BLD"] = None; out["traj_err"] = repr(e)[:300]
print(json.dumps(out, default=str))
