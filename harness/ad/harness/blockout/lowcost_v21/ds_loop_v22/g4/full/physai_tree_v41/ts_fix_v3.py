#!/usr/bin/env python3
"""ts_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (physai_tree_v41 task 2: tree species)
= logic of the generic chain step 14_treesp with one change: which trees to ask. The original vlm_tree.py takes the 60 nearest to the trajectory (123 of 268 physai segments hit the 60 cap;
  in segment n1298081a only the nearest 60 of 186 trees within 40 m were asked and the large trees in view were missed); here trees are ranked by the area actually visible in the photo cameras (z-buffer every 10 frames,
  max single-frame visible pixels per tree >= TS_MINPX), the top TS_MAX are passed via --ids to the original vlm_tree.py (shared module unchanged, only called).
Season is asked on 3 frames only (no tunnels / distant hills); template swaps still use the shared m_v37.py (palm/bare/bare_narrow/conifer; tall_pine not swapped, as in the physai chain);
finally chain_guard tree_move (trunks moved > 3 m are reverted). Qwen: qwen3.8 gateway, 4 requests inside the QWEN_LOCK file lock.
Gold, night (night_tier or median upper-half brightness < 70), no change: copied byte-identical. Work files go to ts_work/ next to LOG."""
import json, os, sys, shutil, glob, subprocess, numpy as np, cv2
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
V13 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/v13')
PY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
sys.path.insert(0, G4 + '/physai_wall_v40'); import pwall_fix_final as PW
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
FLAT = ('terrain','road','ground','sidewalk','marking','curb','crosswalk','lane','parking','grass')
TMAX = int(os.environ.get('TS_MAX', 60)); MINPX = int(os.environ.get('TS_MINPX', 600))
EP = os.environ.get('VLM_EP', ((__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions')))
ENV = dict(os.environ, VLM_EP2=EP, VLM_MODEL='qwen3.8', VLM_PAR='4', NUMPY_MADVISE_HUGEPAGE='0')
def qlock():
    p = os.environ.get('QWEN_LOCK')
    if not p: return None
    import fcntl; f = open(p, 'a'); fcntl.flock(f, fcntl.LOCK_EX); return f
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key); W0 = os.path.join(os.path.dirname(os.path.abspath(logp or sout)), 'ts_work'); os.makedirs(W0, exist_ok=True)
    def wl():
        if logp: json.dump(log, open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    if key in GOLD: return same('gold')
    if key in NIGHT: return same('night_tier')
    st = f'{PW.ST}/{key}/materials'; fa = sorted(glob.glob(st + '/frames_all/*.jpg')); br = []
    for fp in fa[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    if not br or float(np.median(br)) < 70: return same('night_dark')
    S = json.load(open(sin))
    sys.path.insert(0, V13); import det_v37 as D, vlm_tree as VT
    allo = [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT and o.get('kind') != 'dynamic']
    isT = np.array([D.is_tree(o) for o in allo] + [False])
    if not isT.any(): return same('no_tree')
    best = np.zeros(len(allo) + 1, np.int64)
    for f in range(0, len(S['frames']), 10):
        ID, DZ, _, _, _ = PW.zbuf(S, f, allo, 512, 288)
        idx = np.where(ID >= 0, ID, len(allo)); c = np.bincount(idx.ravel(), minlength=len(allo) + 1)
        best = np.maximum(best, np.where(isT, c, 0))
    order = [i for i in np.argsort(-best) if isT[i] and best[i] >= MINPX][:TMAX]
    ids = [allo[i]['id'] for i in order]; log['asked'] = len(ids); log['trees'] = int(isT.sum()); log['vis_px'] = {allo[i]['id']: int(best[i]) for i in order}
    if not ids: return same('no_visible_tree')
    vj = W0 + '/vlm.jsonl'; vf = W0 + '/vlm_frames.json'
    if os.path.exists(vj): os.replace(vj, vj + '.old')
    L = qlock()
    try:
        n = len(S['frames']); ss = []
        for i in (0, n // 2, n - 1):
            p = S['frames'][i].get('image'); im = cv2.imread(p) if p and os.path.exists(p) else (cv2.imread(fa[min(i, len(fa) - 1)]) if fa else None)
            if im is None or float(im.mean()) < 45: continue
            im = cv2.resize(im, (768, int(im.shape[0] * 768 / im.shape[1])))
            VT.EP = EP; VT.MODEL = 'qwen3.8'; VT.XK = dict(chat_template_kwargs={'enable_thinking': False})
            ss.append(VT.ask1(im, *VT.QS))
        season = max(set(ss), key=ss.count) if ss else 'unclear'
        if any(x in ('mixed', 'all_bare') for x in ss): season = 'mixed' if season != 'all_bare' else season
        json.dump(dict(season=season, season_votes=ss, season_orig=season), open(vf, 'w'))
        r = subprocess.run([PY, V13 + '/vlm_tree.py', sin, key, vj, '--ids', ','.join(ids), '--crops', W0 + '/crops'], env=ENV, cwd=W0, capture_output=True, text=True, timeout=2400)
    finally:
        if L: L.close()
    log['qwen_calls'] = len(ss) + len(ids); log['season'] = season
    if r.returncode != 0 or not os.path.exists(vj): log['vlm_err'] = r.stderr[-300:]; log['fail'] = 'vlm_fail'; wl(); raise SystemExit('ts: vlm request failed (v2)')
    A = {}
    for l in open(vj):
        d = json.loads(l); A[d['id']] = d['ans']
    log['answers'] = A
    cur = sin; k = 0; mlog = open(W0 + '/m_v37.log', 'a')
    for a, op in (('palm', 'tree_palm'), ('bare', 'tree_bare'), ('bare_narrow', 'tree_bare'), ('conifer', 'tree_conifer')):
        sel = [i for i, x in A.items() if x == a]
        for j in range(0, len(sel), 40):
            k += 1; o = f'{W0}/s{k}.json'
            rr = subprocess.run([PY, V13 + '/m_v37.py', op, cur, o, key, 'ids=' + ','.join(sel[j:j + 40]), 'vlm=' + vj], env=ENV, cwd=W0, stdout=mlog, stderr=subprocess.STDOUT, timeout=1800)
            if rr.returncode == 0 and os.path.getsize(o) > 0: cur = o
    mlog.close()
    if cur == sin: return same('no_template_change')
    g = subprocess.run([PY, G4 + '/chain_physai_v40/chain_guard.py', 'tree_move', sin, cur, W0 + '/guard.json'], env=ENV, cwd=W0, capture_output=True, text=True, timeout=600)
    log['guard_rc'] = g.returncode
    if g.returncode != 0: log['guard_err'] = g.stderr[-300:]; log['fail'] = 'guard_fail'; wl(); raise SystemExit('ts: guard failed (v2)')   # if the guard did not run, unprotected results are not published
    import collections; S1 = json.load(open(cur)); S0 = collections.Counter(json.dumps(o, sort_keys=True) for o in S['objects'])
    import math
    def _tk(o): return [p for p in (o.get('parts') or []) if p.get('shape') == 'cyl' and p.get('role') == 'trunk']
    def _tilt(p):
        sz = p['size']; ax = max(range(3), key=lambda i: sz[i]); R = p.get('R') or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        n = math.sqrt(sum(R[i][ax] ** 2 for i in range(3))) or 1; return math.degrees(math.acos(min(1.0, abs(R[2][ax]) / n)))
    O0 = {o.get('id'): o for o in S['objects']}; fixed = []
    for o in S1['objects']:
        b = O0.get(o.get('id')); t1 = _tk(o); t0 = _tk(b) if b else []
        if len(t1) != 1 or len(t0) != 1 or len(o.get('parts') or []) != 2: continue
        if _tilt(t0[0]) <= 1 < _tilt(t1[0]):
            t1[0]['R'] = t0[0].get('R') or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; t1[0]['center'][0] = t0[0]['center'][0]; t1[0]['center'][1] = t0[0]['center'][1]
            for p in o['parts']:
                if p is not t1[0]: p['center'][0] = t0[0]['center'][0]; p['center'][1] = t0[0]['center'][1]
            fixed.append(o['id'])
    log['straightened'] = fixed
    if fixed: cur = W0 + '/straight.json'; json.dump(S1, open(cur + '.new', 'w')); os.replace(cur + '.new', cur)
    ch = [o['id'] for o in S1['objects'] if not S0.get(json.dumps(o, sort_keys=True))]
    log['changed'] = {i: A.get(i) for i in ch}
    if not ch: return same('no_change_after_guard')
    shutil.copyfile(cur, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, 'changed', len(ch))
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], a[1], a[2], lg)
