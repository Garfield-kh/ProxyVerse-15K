#!/usr/bin/env python3
"""bare_fix.py SCENE_IN SCENE_OUT KEY --chain ROOT [--log LOG.json] (fix_day_v42 category 5: bare trees in winter/snow are still drawn as large green crowns)
Diagnosis: the nine-step 12_ts (physai_tree_v41/ts_fix.py) asks Qwen on 3 frames for the whole segment season; 11 of 16 named segments answer all_bare, but it only passes trees whose single-tree answer is bare to m_v37 tree_bare:
  1) It only asks about the largest TS_MAX=60 trees in the image (and visible >=600 px in a single frame); the rest are not asked. 2) Trees answering unclear are also not passed. So in a fully bare season many green-crown trees remain (e.g. n89bb4078 still has 136 tree objects).
  Shared tool m_v37.py tree_bare already supports replacing trees with branches when whole segment is all_bare, including trees not queried/unclear; ts_fix just did not pass these ids.
Fix: act only when whole-segment season recorded in 12_ts = all_bare; pass remaining broadleaf trees (category tree, not individually answered leafy/conifer/tall_pine/palm/not_tree/bare_narrow) to m_v37 tree_bare (batch 40, vlm= 12_ts answer file; season gate re-checked by m_v37),
  Then run chain_guard tree_move (reject trunks moved >3 m). Season mixed/leafy/unclear, night, gold: copy bytes unchanged. Only trees are changed, not shrubs or other objects. No model query (use existing 12_ts answers)."""
import json, os, sys, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import skip_reason, wjson, parse_args
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
V13 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/v13')
PY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
KEEP = ('leafy', 'conifer', 'tall_pine', 'palm', 'not_tree', 'bare_narrow', 'bare')
def main(sin, sout, key, chain, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, tool='bare_fix'); W0 = os.path.join(os.path.dirname(os.path.abspath(logp or sout)), 'bare_work'); os.makedirs(W0, exist_ok=True)
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    sk = skip_reason(key, photo=True)
    if sk: return same(sk)
    tw = f'{chain}/12_ts/{key}/ts_work'; vj = tw + '/vlm.jsonl'; vf = tw + '/vlm_frames.json'
    if not (os.path.exists(vj) and os.path.exists(vf)): return same('no_12ts_answers')
    season = json.load(open(vf)).get('season'); log['season'] = season
    if season != 'all_bare': return same('season_' + str(season))
    V = {}
    for l in open(vj):
        d = json.loads(l); V[d['id']] = d['ans']
    S = json.load(open(sin))
    ids = [o['id'] for o in S['objects'] if o.get('category') == 'tree' and o.get('kind') != 'dynamic' and V.get(o['id']) not in KEEP]
    log['cand'] = len(ids); log['n_tree'] = sum(o.get('category') == 'tree' for o in S['objects'])
    if not ids: return same('no_leafy_left')
    cur = sin; k = 0; mlog = open(W0 + '/m_v37.log', 'a'); ENV = dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0')
    for j in range(0, len(ids), 40):
        k += 1; o = f'{W0}/s{k}.json'
        rr = subprocess.run([PY, V13 + '/m_v37.py', 'tree_bare', cur, o, key, 'ids=' + ','.join(ids[j:j + 40]), 'vlm=' + vj], env=ENV, cwd=W0, stdout=mlog, stderr=subprocess.STDOUT, timeout=1800)
        if rr.returncode == 0 and os.path.exists(o) and os.path.getsize(o) > 0: cur = o
    mlog.close()
    if cur == sin: return same('no_template_change')
    g = subprocess.run([PY, G4 + '/chain_physai_v40/chain_guard.py', 'tree_move', sin, cur, W0 + '/guard.json'], env=ENV, cwd=W0, capture_output=True, text=True, timeout=600)
    log['guard_rc'] = g.returncode
    if g.returncode != 0: log['guard_err'] = g.stderr[-300:]; return same('guard_fail')
    S1 = json.load(open(cur)); old = {o['id']: json.dumps(o, sort_keys=True) for o in S['objects']}
    ch = [o['id'] for o in S1['objects'] if old.get(o['id']) != json.dumps(o, sort_keys=True)]
    log['changed'] = len(ch); log['changed_ids'] = ch[:200]
    if not ch: return same('no_change_after_guard')
    S1.setdefault('fix_day_v42', {})['bare'] = dict(season=season, cand=len(ids), changed=len(ch))
    wjson(S1, sout); wl(); print(key, 'bare', len(ids), '->', len(ch))
if __name__ == '__main__':
    a, lg, ch = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], ch, lg)
