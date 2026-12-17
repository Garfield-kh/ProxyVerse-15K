"""ad_chk_ds.py KEY SCENE : the scorer's own AD check (eval_h.FE.ad_check, the 'ad' GAP term) on one scene -> one json line (main python).
Checker only (no scene is written)."""
import os
import json, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/lowcost_v21'))
import eval_lc as EL
sys.path.insert(0, EL.C + '/v2far/hd'); sys.path.insert(0, EL.C + '/v2far')
try:
    import eval_h as EH
except ImportError:  # eval_h (gold HD re-evaluation) is not shipped; eval_h.FE is eval_far.FE
    import eval_far as EH
a = EH.FE.ad_check(sys.argv[1], json.load(open(sys.argv[2])))
p = a.get('pass') or {}
print(json.dumps(dict(n_fail=sum(1 for v in p.values() if not v), passf=p, **{k: a.get(k) for k in ('road_iou', 'sidewalk_iou', 'cw_cov', 'line_cov', 'gnd_p50', 'gnd_p90', 'vol_bad')}), default=str))
