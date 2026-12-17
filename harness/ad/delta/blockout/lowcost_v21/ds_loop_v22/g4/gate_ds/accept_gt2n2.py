#!/usr/bin/env python
"""accept_gt2n2.py (FREEZE6; rule "never stricter than gold") -- wrapper around accept_gt2n.py (unchanged, subprocess).
  Same CLI as accept_gt2n.py.  Only change: D12n becomes a gold-tally item instead of a pure base regression:
    cap = max(base D12n, gold D12n of this key)      gold key  (gate_rl/caps.json gold_abs[key]['D12n'], same caps file GT2b uses for D15/D32/D44)
    cap = max(base D12n, p90 of gold D12n over caps.json gold_abs)   non-gold key
    mode b: reason 'D12n b->c' dropped when c <= cap.
    mode n: the D12n increase inside the weighted total is counted only above cap:  total_cand' = total_cand - W_D12n * (min(c, cap) - b) for b < c;
            'GT2n total' dropped when total_cand' <= total_base.
  Only removes reasons -> never stricter than accept_gt2n (GT2n/GT2bL); MISSING_INPUT / traj / hard / D02b / D69b / GT tally / ground unchanged.
  verdict_gt.json = final; verdict_gt2n.json = the untouched accept_gt2n verdict; field 'd12n_tally' records cap/source/changes."""
import json, os, re, subprocess, sys, shutil
from pathlib import Path
G = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds')); GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
CAPS = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_rl/caps.json')


def gold_cap(key):
    ga = json.load(open(CAPS))['gold_abs']
    if key in ga and ga[key].get('D12n') is not None: return ga[key]['D12n'], 'gold_key'
    v = sorted(x['D12n'] for x in ga.values() if isinstance(x.get('D12n'), (int, float)))
    return (v[int(0.9 * (len(v) - 1))] if v else 0), f'gold_p90_n{len(v)}'


def main():
    av = sys.argv[1:]; a = [x for x in av if not x.startswith('--')]
    for o in ('--reuse', '--rejudge', '--mode'):
        if o in av: i = av.index(o); a = [x for x in a if x != av[i + 1]]
    key, out = a[0], Path(os.path.abspath(a[3])); out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([GPY, str(G / 'accept_gt2n.py')] + av, capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr[-3000:])
    vp = out / 'verdict_gt.json'
    if not vp.exists(): return
    v = json.load(open(vp)); shutil.copy(vp, out / 'verdict_gt2n.json')
    gc, src = gold_cap(key); info = v.get('info') or {}
    c = (info.get('cand') or {}).get('D12n'); b = (info.get('base') or {}).get('D12n')
    if info.get('D12n_fallback') or c is None or b is None:
        v['d12n_tally'] = dict(applied=False, why='D12n unavailable / registry fallback (unchanged)'); json.dump(v, open(vp, 'w'), indent=1, default=str); return
    cap = max(b, gc); ch = []; reasons = list(v.get('reasons') or [])
    if v.get('mode') == 'b' or v.get('gate') == 'GT2bL':
        n = [x for x in reasons if not (re.match(r'^D12n \d+->\d+$', x) and c <= cap)]
        if len(n) != len(reasons): ch.append(f'dropped D12n {b}->{c} (cap {cap})')
        reasons = n
    else:
        t = v.get('total') or {}; W = (v.get('weights') or {}).get('D12n', 0)
        if t and c > b:
            tc = t['cand'] - W * (min(c, cap) - b); v['total_d12n_tally'] = dict(base=t['base'], cand=tc)
            if tc <= t['base']:
                n = [x for x in reasons if not x.startswith('GT2n total ')]
                if len(n) != len(reasons): ch.append(f"dropped GT2n total {t['base']}->{t['cand']} (D12n {b}->{c} within cap {cap}; tally total {tc})")
                reasons = n
    v['reasons'] = reasons; v['passed'] = not reasons; v['gate'] = (v.get('gate') or '') + '+D12nTally'
    v['d12n_tally'] = dict(applied=True, cand=c, base=b, gold=gc, cap=cap, source=src, changes=ch, passed_before=json.load(open(out / 'verdict_gt2n.json')).get('passed'))
    json.dump(v, open(vp, 'w'), indent=1, default=str)
    if ch: print(f'D12N_TALLY {key} {out}: ' + '; '.join(ch))


if __name__ == '__main__':
    main()
