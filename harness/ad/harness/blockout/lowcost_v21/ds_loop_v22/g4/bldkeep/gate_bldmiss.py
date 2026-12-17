#!/usr/bin/env python
"""BLDKEEP gate_bldmiss.py KEY CAND BASE OUTDIR [--ground ...] : gate wrapper layer (frozen gates untouched).
  1. runs the inner gate unchanged: $BLDMISS_INNER (default g4/gate_ds/accept_gt2n.py) with the same argv, cwd = caller's cwd.
  2. on building stages only (OUTDIR path matches $BLDMISS_RE, default '/s[0-9]+_BLD_RB2[^/]*/'): eval_bld on CAND and BASE;
     extra reason 'BLDMISS miss_m2 b->c > base + TOL' when cand miss_m2 > base miss_m2 + TOL (TOL = $BLDMISS_TOL, default 800 m2).
     TOL calibration (BLDKEEP): gold v3.1b building layer grafted on the 2g base (gt2n_goldcheck/*/bld, 31 keys):
     miss_m2 delta max +764 m2 (nuscenes_scene-0016), 19/31 keys > 0 -> 800 = not stricter than gold. Weak by construction (gold itself
     leaves LiDAR building evidence uncovered); the primary protection is lane BLD_RB2k (m_bldkeep_ds hosts).
  inner verdict kept as OUTDIR/verdict_gt_inner.json; OUTDIR/verdict_gt.json = inner + 'bldmiss' block (+ reason, passed=False on fail)."""
import sys, os, json, re, subprocess, shutil
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
PY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
INNER = os.environ.get('BLDMISS_INNER', f'{D}/g4/gate_ds/accept_gt2n.py')
RE_ = re.compile(os.environ.get('BLDMISS_RE', r'/s[0-9]+_BLD_RB2[^/]*/'))
TOL = float(os.environ.get('BLDMISS_TOL', 800))
key, cand, base, out = sys.argv[1:5]
rc = subprocess.call([PY, INNER] + sys.argv[1:])
vj = os.path.join(out, 'verdict_gt.json')
if not RE_.search(os.path.abspath(out) + '/'):
    sys.exit(rc)
if not os.path.exists(vj):
    sys.exit(rc)
shutil.copy(vj, os.path.join(out, 'verdict_gt_inner.json'))
d = json.load(open(vj))

def ev(lab, s):
    p = subprocess.run([PY, f'{D}/g4/bldr/eval_bld.py', key, lab, s], capture_output=True, text=True, cwd='/tmp')
    try: return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception: return None
eb, ec = ev('base', base), ev('cand', cand)
blk = dict(tol=TOL, base=eb, cand=ec)
if eb is None or ec is None:
    d['passed'] = False; d.setdefault('reasons', []).append('BLDMISS MISSING_INPUT eval_bld failed'); d.setdefault('LOUD', []).append('BLDMISS eval_bld failed')
elif ec['miss_m2'] > eb['miss_m2'] + TOL:
    d['passed'] = False; d.setdefault('reasons', []).append(f"BLDMISS miss_m2 {eb['miss_m2']}->{ec['miss_m2']} > base + {TOL:g}")
blk['passed'] = not (eb is None or ec is None or ec['miss_m2'] > eb['miss_m2'] + TOL)
d['bldmiss'] = blk
json.dump(d, open(vj, 'w'), indent=1)
print('gate_bldmiss', key, 'inner', d.get('gate'), 'bldmiss', blk['passed'], None if eb is None else eb['miss_m2'], None if ec is None else ec['miss_m2'])
sys.exit(rc)
