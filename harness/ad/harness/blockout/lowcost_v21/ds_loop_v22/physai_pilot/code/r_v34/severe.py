"""severe (r_v34): the four severe-defect counts on one scene; forward-only block_ahead, same as gate_audit_v33/vetoraw.py (detectors.py untouched)."""
import inspect, os, sys
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0, PP + "/../harness_gold_v3/gate/registry_eval3")
import reglib as RL, detectors as DT
_src = inspect.getsource(DT.block_ahead); _old = "for e0, e1 in ((C[-4], C[-1]), (C[3], C[0])):"; assert _old in _src
_ns = dict(DT.__dict__); exec(_src.replace("def block_ahead", "def ba_fwd").replace(_old, "for e0, e1 in ((C[-4], C[-1]),):"), _ns); ba_fwd = _ns["ba_fwd"]
def n_nonfinite(o):
    import math
    if isinstance(o, float): return 0 if math.isfinite(o) else 1
    if isinstance(o, dict): return sum(n_nonfinite(v) for v in o.values())
    if isinstance(o, list): return sum(n_nonfinite(v) for v in o)
    return 0
def sev(scene, k):
    import json
    nf = n_nonfinite(json.load(open(scene)))  # NaN/Inf = severe; the other detectors are not meaningful on such a scene
    if nf: return dict(n_block=None, n_ego=None, traj=None, ba_fwd=None, nan_inf=nf)
    c = RL.Ctx(scene, key=k); ri = DT.road_intrusion(c, ref=None); ts = DT.traj_support(c, ref=None); f = ba_fwd(c, ref=None)
    return dict(n_block=ri.get("n_block"), n_ego=ri.get("n_ego"), traj=ts.get("n"), ba_fwd=f["n"], nan_inf=0)

if __name__ == "__main__":
    import json; print(json.dumps(sev(sys.argv[1], sys.argv[2])))
