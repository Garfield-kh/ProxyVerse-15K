#!/usr/bin/env python
"""accept_gt2n.py  (GATENET) -- wrapper around accept_gt2b.py (unchanged, called as a subprocess).
  python accept_gt2n.py KEY CAND BASE OUTDIR [--ground] [--reuse ACCDIR]     -> OUTDIR/verdict_gt.json (+ verdict_gt2b.json = the raw GT2b verdict)
  python accept_gt2n.py KEY CAND BASE OUTDIR --rejudge SRCDIR [--mode n|b]   -> re-decide from an existing GT2b OUTDIR (nothing recomputed, SRCDIR untouched)
MODE (by OUTDIR path, override env GT2N_MODE=n|b):
  n = GT2n, ONLY for whole-layer replacement stages (path matches WHOLE_RE: s<i>_GROUND2_LANE*, s<i>_BLD_RB2, tree BEST lanes s<i>_LANE_TREE_RBF_FINAL / LANE_TREE_RB / A / B)
  b = GT2b decision unchanged (+ the LOUD / MISSING_INPUT layer below) for every other stage.
GT2n pass = all of
  (a) weighted defect total cand <= base   (weights: gt2n_weights.json; same items GT2b regression-checks: hard, traj, gates, D02b, every reg Dxx not in the
      gold-tally drop list, D12n, D69b)  -> a single reg item going 0->1 no longer vetoes the whole layer by itself
  (b) absolute items do not increase: traj, hard, D02b (road block + ego sweep), ground GT items (GT <f> rebuilt/old, from GT2b)
  (c) gold-tally items exactly as GT2b: GT D15 / D32 / D44 caps, ground caps; GT2b 'missing'/'failed' reasons stay FAIL.
  GT2b PASS => GT2n PASS by construction (every item in the total is one GT2b requires not to increase) -> never stricter than GT2b, on gold or DS.
LOUD layer (both modes): fallback D02b/D12n/D69b -> old registry item, ground None, dsev/probe detector errors are written to
  verdict['LOUD'] and printed; required input missing (D02b/D12n/D69b None after fallback, dsev FileNotFoundError e.g. map/GR2) -> FAIL 'MISSING_INPUT ...'.
Frozen eval code (EVAL_G3, cmp3d, registry_eval3, v2_eval) untouched."""
import json, os, re, subprocess, sys, shutil
from pathlib import Path
G = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds'))
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_rl')); import gtlib_gt1b as L
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
WHOLE_RE = re.compile(os.environ.get('GT2N_WHOLE_RE', r'/s[0-9]+_(GROUND2_LANE[^/]*|BLD_RB2|LANE_TREE_RBF_FINAL|LANE_TREE_RB|A|B)/'))
W = json.load(open(G / 'gt2n_weights.json'))['weights']
REPLACE = ('road_intrusion', 'road_break_ref', 'tree_carve_ref')   # dsev_gt2.REPLACE keys checked for errors (see below: all det errors are scanned)


def totals(m, f3):
    reg = {k: v for k, v in (m.get('reg') or {}).items() if k not in L.TALLY_REG_DROP}
    return reg, f3


def main():
    av = sys.argv[1:]; opt = {}
    for o in ('--reuse', '--rejudge', '--mode'):
        if o in av: i = av.index(o); opt[o] = av[i + 1]; del av[i:i + 2]
    ground = '--ground' in av; a = [x for x in av if not x.startswith('--')]
    key, cand, base, out = a[0], os.path.realpath(a[1]), os.path.realpath(a[2]), Path(os.path.abspath(a[3])); out.mkdir(parents=True, exist_ok=True)
    mode = opt.get('--mode') or os.environ.get('GT2N_MODE') or ('n' if WHOLE_RE.search(str(out) + '/') else 'b')
    loud, miss = [], []
    if '--rejudge' in opt:
        src = Path(opt['--rejudge']); vp = src / 'verdict_gt2b.json'
        if not vp.exists(): vp = src / 'verdict_gt.json'
    else:
        cmd = [GPY, str(G / 'accept_gt2b.py'), key, cand, base, str(out)] + (['--ground'] if ground else []) + (['--reuse', opt['--reuse']] if '--reuse' in opt else [])
        r = subprocess.run(cmd, stdout=open(out / 'gt2b.log', 'w'), stderr=subprocess.STDOUT)
        vp = out / 'verdict_gt.json'
        if vp.exists(): shutil.copy(vp, out / 'verdict_gt2b.json'); vp = out / 'verdict_gt2b.json'
    try:
        v = json.load(open(vp))
    except Exception as e:
        v = None; loud.append(f'GT2b produced no verdict ({e!r}); see {out}/gt2b.log')
    if v is None:
        res = dict(gate='GT2n' if mode == 'n' else 'GT2bL', key=key, candidate=cand, base=base, passed=False, reasons=['MISSING_INPUT no GT2b verdict'], LOUD=loud)
        json.dump(res, open(out / 'verdict_gt.json', 'w'), indent=1); print('LOUD', json.dumps(res)); return
    assert os.path.realpath(v['candidate']) == cand and os.path.realpath(v['base']) == base, 'GT2b verdict is for another cand/base'
    info = v.get('info') or {}; acc = Path(v['acc_dir']); ev = acc / '_eval/g'
    m = None
    try:
        m = json.load(open(ev / 'metrics.json'))[key]
    except Exception as e:
        miss.append(f'MISSING_INPUT v2_eval metrics {e!r}')
    # ---- LOUD / MISSING_INPUT layer
    f3 = {'cand': {}, 'base': {}}
    for f, old in (('D02b', 'D02'), ('D12n', 'D12'), ('D69b', 'D69')):
        c, b = (info.get('cand') or {}).get(f), (info.get('base') or {}).get(f)
        if c is None or b is None:
            loud.append(f'{f} None (cand={c} base={b}) -> GT2b fell back to registry {old}')
            if m is not None: c, b = m['cand']['reg'].get(old), m['base']['reg'].get(old)
            if c is None or b is None: miss.append(f'MISSING_INPUT {f} None after fallback to {old} (cand={c} base={b})')
        f3['cand'][f], f3['base'][f] = c, b
    for f, (r, o) in (info.get('ground_cand') or {}).items():
        if r is None: loud.append(f'ground {f} None on cand (no official polygon / map copy) -> GT2b skipped it')
    for lab in ('base', 'cand'):
        try:
            det = L.reg_det(ev, lab, key)
            for name, d in det.items():
                if isinstance(d, dict) and d.get('error'):
                    if 'FileNotFoundError' in str(d['error']): miss.append(f'MISSING_INPUT {lab} det {name}: {str(d["error"])[:120]}')
                    else: loud.append(f'{lab} det {name} error {str(d["error"])[:120]}')
        except Exception as e:
            loud.append(f'{lab} registry det unreadable {e!r}')
    # ---- decision
    r2b = list(v.get('reasons') or [])
    tot = None
    if mode == 'b':
        reasons = r2b + miss
    else:
        keep = []
        for x in r2b:
            if re.match(r'^(reg D\d+|gates|D12n|D69b) ', x): continue       # folded into the weighted total (a)
            keep.append(x)                                                      # traj / hard / D02b / GT tally+ground / missing / failed stay
        reasons = keep + miss
        if m is not None:
            def S(lab):
                mm = m[lab]; s = W['hard'] * (mm.get('hard') or 0) + W['traj'] * (mm.get('traj') or 0) + W['gates'] * (mm.get('gates') or 0)
                s += W['D02b'] * (f3[lab]['D02b'] or 0) + W['D12n'] * (f3[lab]['D12n'] or 0) + W['D69b'] * (f3[lab]['D69b'] or 0)
                cr, br = m['cand'].get('reg') or {}, m['base'].get('reg') or {}
                for k in set(cr) | set(br):
                    if k in L.TALLY_REG_DROP or not isinstance(cr.get(k), int) or not isinstance(br.get(k), int): continue
                    s += W.get(k, W['reg_default']) * (mm['reg'][k])
                return s
            tc, tb = S('cand'), S('base'); tot = dict(base=tb, cand=tc)
            if tc > tb: reasons.append(f'GT2n total {tb}->{tc}')
            for f in ('traj', 'hard'):
                c, b = m['cand'].get(f), m['base'].get(f)
                if c is None: reasons.append(f'MISSING_INPUT {f} None')
                elif b is not None and c > b and not any(x.startswith(f'{f} ') for x in reasons): reasons.append(f'{f} {b}->{c}')
    res = dict(gate='GT2n' if mode == 'n' else 'GT2bL', mode=mode, key=key, candidate=cand, base=base, ground=ground, passed=not reasons, reasons=reasons,
               total=tot, weights=W, gt2b_passed=v.get('passed'), gt2b_reasons=r2b, LOUD=loud, gt2b_verdict=str(vp), acc_dir=str(acc),
               info=info, cap=v.get('cap'))
    json.dump(res, open(out / 'verdict_gt.json', 'w'), indent=1, default=str)
    for x in loud: print(f'LOUD GT2n {key} {out}: {x}')
    print(json.dumps(dict(key=key, gate=res['gate'], passed=res['passed'], reasons=reasons[:8], total=tot, gt2b=v.get('passed'), n_loud=len(loud))))


if __name__ == '__main__':
    main()
