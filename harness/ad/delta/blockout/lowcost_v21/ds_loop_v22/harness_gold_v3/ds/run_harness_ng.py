# NG (non-gold key support, VAL64): versioned copy of ds/run_harness.py (calls ds/accept_ng.py). Only change: env path overrides for keys absent from the gold-built dirs
#   (DS_KEYROOT/<k>/inputs.json, DS_MATROOT/<k>/mat). Gold121 keys / overrides unset -> identical behaviour to the original.
"""G14: DS run of the gold harness, gold order + gold acceptance, per-key per-lane fallback.
  python run_harness.py --key K --base BASE_SCENE --out OUTDIR [--lanes GR13,GV,GR4,GS] [--lane_root DIR]
nuScenes order GR13 > GV > GR4 > GS ; Waymo GR5 > GV > GR4 > GS  (README: GR1 > GR5 > GR3 > GV > GR4 > GS; C5 rider/shelter already in BASE).
Each lane: bash <lane_root>/<LANE>.sh K STATE OUT/<LANE> -> variants.txt (preferred first). Each variant: accept.py K CAND BASE ... ;
ground lanes (GR13/GR5) need absolute quick_chk == 0 + strict gate vs BASE; once a ground lane was accepted, later lanes must keep the
absolute checks at 0 too (otherwise the rebuilt ground would be broken again); first passing variant becomes the state; none -> lane skipped
for this key (gold: per-key fallback, never a global drop).  Output OUT/final/scene.json + OUT/HARNESS.json."""
import sys
import argparse, json, os, shutil, subprocess, time
from pathlib import Path
H = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3'))
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
GROUND = {'GR13', 'GR5', 'GR5v3', 'GR5v3H', 'GR13H'}   # GROUND-SYNC: + gold GR5v3 port and the no-old-height variants
def now_local(): return time.strftime('%m-%d %H:%M:%S', time.localtime())
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--base', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--lanes'); ap.add_argument('--lane_root', default=str(H / 'ds/lanes')); ap.add_argument('--lane_timeout', type=int, default=3600); ap.add_argument('--reuse_dev', type=int, default=1); ap.add_argument('--skip', default=''); ap.add_argument('--dev_map', default='', help='G15: L=dirname,... dev dir override, e.g. GV=GV_dev3'); ap.add_argument('--post_lanes', default='', help='G17: lanes appended after the default chain, e.g. SHEET,PAINT (DS harness v1)'); ap.add_argument('--ground_ok', type=int, default=0, help='G17: input already carries an accepted ground lane (post-lane run on a finished chain) -> absolute ground checks on every lane')
    a = ap.parse_args(); k = a.key; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lanes = a.lanes.split(',') if a.lanes else (['GR5'] if k.startswith('waymo') else ['GR13']) + ['BLD', 'GV', 'GR4', 'POLE', 'GS']
    if not a.lanes and a.post_lanes: lanes += [L for L in a.post_lanes.split(',') if L]   # G17
    lanes = [L for L in lanes if L not in a.skip.split(',')]  # G15
    base = os.path.realpath(a.base); state = base; ground_ok = bool(a.ground_ok)
    rec = dict(key=k, base=base, lanes=[], start=now_local(), lane_root=a.lane_root)
    for L in lanes:
        sh = Path(a.lane_root) / f'{L}.sh'; lo = out / L; r = dict(lane=L, input=state)
        if not sh.exists():
            r['status'] = 'lane_missing'; rec['lanes'].append(r); continue
        lo.mkdir(parents=True, exist_ok=True); t0 = time.time()
        dm = dict(x.split('=') for x in a.dev_map.split(',') if x); dev = H / 'ds/runs' / dm.get(L, f'{L}_dev') / k
        if a.reuse_dev and os.path.realpath(state) == base and (dev / 'variants.txt').exists():
            # same lane on the same input (the harness base) already ran in the lane's dev run -> reuse its variants (read-only)
            r['reused_dev'] = str(dev); r['rc'] = 0; r['lane_s'] = 0; src = dev
        else:
            src = lo
        if src is lo:
          with open(lo / 'lane_driver.log', 'a') as f:
            try:
                rc = subprocess.run(['bash', str(sh), k, state, str(lo)], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    timeout=a.lane_timeout, env=dict(os.environ, CUDA_VISIBLE_DEVICES='')).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
          r['rc'] = rc; r['lane_s'] = round(time.time() - t0)
        vs = [v.strip() for v in (src / 'variants.txt').read_text().splitlines() if v.strip()] if (src / 'variants.txt').exists() else []
        r['variants'] = []
        for v in vs:
            cand = src / v / 'scene.json'
            if not cand.exists():
                r['variants'].append(dict(v=v, status='no_scene')); continue
            ad = lo / f'acc_{v}'
            if (ad / 'verdict.json').exists():
                ad.rename(lo / f'acc_{v}.bak_{int(time.time())}')
            g = L in GROUND or ground_ok
            p = subprocess.run([GPY, str(H / 'ds/accept_ng.py'), k, str(cand), base, str(ad)] + (['--ground'] if g else []),
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            try:
                vd = json.load(open(ad / 'verdict.json'))
            except Exception as e:
                vd = dict(passed=False, reasons=[f'accept failed {e!r} {p.stderr[-300:]}'], abs_reasons=[])
            r['variants'].append(dict(v=v, passed=vd['passed'], ground_checked=g, reasons=vd.get('reasons', [])[:10], abs_reasons=vd.get('abs_reasons', [])[:10],
                                      paint=vd.get('paint'), reg_delta=vd.get('metrics_reg_delta')))
            if vd['passed']:
                state = str(cand); r['chosen'] = v; ground_ok = ground_ok or L in GROUND; break
        r['status'] = 'accepted' if r.get('chosen') else ('no_variant' if not vs else 'all_failed')
        rec['lanes'].append(r)
        (out / 'HARNESS.json').write_text(json.dumps(rec, indent=1))
    (out / 'final').mkdir(exist_ok=True)
    if (out / 'final/scene.json').exists():
        (out / 'final/scene.json').rename(out / f'final/scene.json.bak_{int(time.time())}')
    shutil.copy2(state, out / 'final/scene.json'); rec['final_src'] = state; rec['end'] = now_local(); rec['ground_ok'] = ground_ok
    (out / 'HARNESS.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(dict(key=k, final=state, lanes={x['lane']: x.get('chosen') or x['status'] for x in rec['lanes']})))
if __name__ == '__main__':
    main()
