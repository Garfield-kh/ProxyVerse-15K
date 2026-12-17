# GATE-DS GT2b: = accept_gt2.py with gtlib_gt1b (GROUND-2 GT1b rebuilt-piece fix: only new/changed vs BASE count as rebuilt).
# GATE-DS GT2: DS-evidence gate wrapper. = val64/ng/accept_gt_ng.py (GT1 decision, caps, gt_extra unchanged) with inner gate accept_gt2core
# (registry on own grid/Z + dsev_gt2 replacements of D02/D06/D16/D18/D20/D24, hard with DS mat, DS inputs stub) for EVERY key.
#!/usr/bin/env python
# NG copy (VAL64) of g4/gate_rl/accept_gt.py: inner gate = ds/accept_ng.py (env DS_KEYROOT / DS_MATROOT for keys outside FINAL121). Gold keys -> identical.
"""accept_gt.py  (GATE-RELAND, DS gate wrapper version GT1,; rules in gtlib.py docstring)
  python accept_gt.py KEY CAND_SCENE BASE_SCENE OUTDIR [--ground] [--reuse ACCDIR]   (geomchk python)  -> OUTDIR/verdict_gt.json
  1. harness ds/accept.py runs UNCHANGED (frozen eval: v2_eval / registry / check_all / CHK) into OUTDIR/acc  (or --reuse an existing
     accept.py output dir with the same KEY/CAND/BASE: its verdict.json, chk.json, _eval/g are read, nothing recomputed)
  2. gt_extra.py: touched entities, rebuilt ground ids, ground hit ids, D12b v2 ids (base + cand)
  3. decision (gtlib): regression worse() on the untouched items + GT1 tally / rewritten items.  passed = no reasons."""
import json, os, subprocess, sys
from pathlib import Path
HERE = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_rl'))   # NG copy: caps.json stays the GT1 one
sys.path.insert(0, str(HERE)); import gtlib_gt1b as L
D = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')); H = D / 'harness_gold_v3'
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
sys.path.insert(0, str(H / 'gate/final121_v2')); sys.path.insert(0, str(H / 'gate/final121_v2/modules'))
from v2_eval import worse


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; ground = '--ground' in sys.argv
    reuse = sys.argv[sys.argv.index('--reuse') + 1] if '--reuse' in sys.argv else None
    if reuse: a = [x for x in a if x != reuse]
    key, cand, base, out = a[0], os.path.realpath(a[1]), os.path.realpath(a[2]), Path(os.path.abspath(a[3])); out.mkdir(parents=True, exist_ok=True)
    acc = Path(reuse) if reuse else out / 'acc'
    subprocess.run(['bash', (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/mk_mat_gt2b.sh'), key, base], stdout=open(out / 'mat.log', 'w'), stderr=subprocess.STDOUT)
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    px = None
    if not (out / 'extra.json').exists():
        px = subprocess.Popen([GPY, str(HERE / 'gt_extra.py'), key, base, cand, str(out / 'extra.json')], stdout=open(out / 'extra.log', 'w'), stderr=subprocess.STDOUT, env=env)
    if not reuse and not (acc / 'verdict.json').exists():
        subprocess.run([GPY, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/accept_gt2core.py'), key, cand, base, str(acc)] + (['--ground'] if ground else []), stdout=open(out / 'acc.log', 'w'), stderr=subprocess.STDOUT, env=env)
    if px: px.wait()
    caps = json.load(open(HERE / 'caps.json'))
    v0 = json.load(open(acc / 'verdict.json')); ev = acc / '_eval/g'
    assert os.path.realpath(v0['candidate']) == cand and os.path.realpath(v0['base']) == base, 'reuse dir is for another cand/base'
    x = json.load(open(out / 'extra.json'))
    reasons, info = [], {}
    try:
        m = json.load(open(ev / 'metrics.json'))[key]; mc, mb = dict(m['cand']), dict(m['base'])
        mc['reg'] = {k: v for k, v in (mc.get('reg') or {}).items() if k not in L.TALLY_REG_DROP}
        mb['reg'] = {k: v for k, v in (mb.get('reg') or {}).items() if k not in L.TALLY_REG_DROP}
        reasons += list(worse(mc, mb))
    except Exception as e:
        reasons.append(f'v2_eval metrics missing {e!r}')
    gold = key in caps['keys']; cap = caps['keys'].get(key) or {k: v[0] for k, v in caps['nongold'].items()}
    info['cap_source'] = 'gold_key' if gold else 'gold_distribution'
    try:
        bd, cd = L.reg_det(ev, 'base', key), L.reg_det(ev, 'cand', key)
        wl = caps['whitelist']
        mcd = L.measures(cd, L.ca_viol(ev, 'cand', key), x.get('d12b_cand'), wl, touched=x['touched'], base_det=bd)
        mbd = L.measures(bd, L.ca_viol(ev, 'base', key), x.get('d12b_base'), wl, touched=None)
        info['cand'] = mcd; info['base'] = mbd
        for f in ('D15', 'D32', 'D44'):
            if mcd[f] > cap[f]: reasons.append(f'GT {f} touched={mcd[f]} > cap {cap[f]}')
        for f, fb in (('D02b', 'D02b'), ('D12n', 'D12n'), ('D69b', 'D69b')):
            c, b = mcd[f], mbd[fb]
            if c is None or b is None:      # D12b unavailable (no camera cache for this key) -> the old registry measure, regression
                old = {'D02b': 'D02', 'D12n': 'D12', 'D69b': 'D69'}[f]; c, b = m['cand']['reg'].get(old), m['base']['reg'].get(old); info[f + '_fallback'] = old
            if c is not None and b is not None and c > b: reasons.append(f'{f} {b}->{c}')
    except Exception as e:
        reasons.append(f'GT measures failed {e!r}')
    try:
        reb = set(x['rebuilt']); gc, gb = L.ground_counts(x['g_cand'], reb), L.ground_counts(x['g_base'], set())
        info['ground_cand'] = gc; info['ground_base'] = gb
        for f in L.GROUND:
            r, o = gc[f]; rb, ob = gb[f]
            if r is None: continue
            if r > cap[f]: reasons.append(f'GT {f} rebuilt={r} > cap {cap[f]}')
            if o > (rb or 0) + (ob or 0): reasons.append(f'GT {f} old {(rb or 0) + (ob or 0)}->{o}')
    except Exception as e:
        reasons.append(f'GT ground failed {e!r}')
    v = dict(gate='GT2b', gt1_lib=L.GT_VERSION, key=key, candidate=cand, base=base, ground=ground, passed=not reasons, reasons=reasons, cap=cap, info=info,
             n_touched=len(x.get('touched', [])), n_support_changed=x.get('n_support_changed'), n_rebuilt=len(x.get('rebuilt', [])),
             old_accept=dict(passed=v0['passed'], reasons=v0['reasons'], abs_reasons=v0['abs_reasons']), paint=v0.get('paint'), acc_dir=str(acc))
    json.dump(v, open(out / 'verdict_gt.json', 'w'), indent=1, default=str)
    print(json.dumps(dict(key=key, gate='GT2b', passed=v['passed'], reasons=reasons[:8], old=v0['passed'])))


if __name__ == '__main__':
    main()
