"""Strict gate for one candidate vs the page-current scene (same checks as GM/C7 ab_gate_runner + ab_promote, nothing loosened):
v2_eval worse() (gates/traj/hard/registry), poke EDGE_POKE and EDGE_POKE_AREA not larger, D74 per kind not larger, D77 n/area not larger.
  python gate_one.py KEY CANDIDATE_SCENE OUTDIR   -> OUTDIR/verdict.json  {pass: bool, reasons: [...]}
"""
import json, os, subprocess, sys
from collections import Counter
from pathlib import Path
C7 = Path((os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/C7'))
sys.path.insert(0, str(C7))
from gate_driver import R, C, CODE, GPY
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / 'modules'))
from v2_eval import worse
OPY = os.environ.get("PV_PY_MAIN", sys.executable)
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')

key, cand, out = sys.argv[1], os.path.realpath(sys.argv[2]), Path(sys.argv[3])
base = json.load(open(R / 'CANDIDATE' / key / 'inputs.json'))['new']
lab = 'cand'
# fix: registry run dirs are global (RE_OUT/runs/V2E_<basename(out)>_<name>_<label>) and were reused/overwritten across
# candidates and sessions sharing an OUTDIR basename; use a unique eval name per call and never reuse.
import hashlib, time
UNIQ = 'g' + hashlib.sha1(f'{os.path.realpath(str(out))}|{cand}|{time.time_ns()}|{os.getpid()}'.encode()).hexdigest()[:12]
for l, p in [('base', base), (lab, cand)]:
    d = out / key / l; d.mkdir(parents=True, exist_ok=True)
    if not (d / 'scene.json').exists():
        os.symlink(p, d / 'scene.json')
(out / key / 'inputs.json').write_text((C / key / 'inputs.json').read_text() if (C / key / 'inputs.json').exists()
                                        else (R / 'CANDIDATE' / key / 'inputs.json').read_text())
(out / '_drv').mkdir(exist_ok=True)
(out / '_drv/REG_GATES.json').write_text((C / '_drv/REG_GATES.json').read_text())
(out / 'keys.txt').write_text(key + '\n')
extra = '''import json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,sys.argv[4]);sys.path.insert(0,sys.argv[5])
import m_ground_tri as tri,m_edge_poke as poke,terrain_inside_drivable as d77
out=Path(sys.argv[1]);key=sys.argv[2];res={}
for l in ['base',sys.argv[3]]:
 p=out/key/l/'scene.json';s=json.loads(p.read_text())
 r=d77.run(str(p),key)
 res[l]=dict(D74=dict(Counter(h['kind'] for h in tri.detect(s))),poke=poke.detect(s,keep=None),D77=dict(n=r.get('n'),area_m2=r.get('area_m2'),summed_entity_area_m2=r.get('summed_entity_area_m2')))
json.dump(res,open(out/'extra.json','w'),indent=1)
'''
with open(out / 'extra.log', 'w') as f:
    ex = subprocess.Popen([GPY, '-c', extra, str(out), key, lab, str(CODE / 'modules'), str(C7)], cwd=str(C7), env=ENV, stdout=f, stderr=subprocess.STDOUT)
    with open(out / 'eval.log', 'w') as g:
        ev = subprocess.run([OPY, str(CODE / 'v2_eval.py'), '--rd', str(out), '--labels', 'base,' + lab, '--keys', str(out / 'keys.txt'),
                             '--name', UNIQ, '--outdir', str(out / '_eval/g'), '--no_reuse', '-j', '2', '--jr', '2'], env=ENV, cwd='/tmp', stdout=g, stderr=subprocess.STDOUT)
    erc = ex.wait()
reasons = []
try:
    m = json.load(open(out / '_eval/g/metrics.json'))[key]; reasons += list(worse(m.get(lab), m.get('base')))
except Exception as e:
    m = None; reasons.append(f'v2_eval failed rc={ev.returncode} {e!r}')
try:
    x = json.load(open(out / 'extra.json')); b, c = x['base'], x[lab]
    for f in ('EDGE_POKE', 'EDGE_POKE_AREA'):
        if c['poke'][f] > b['poke'][f]:
            reasons.append(f"{f} {b['poke'][f]}->{c['poke'][f]}")
    for k in set(b['D74']) | set(c['D74']):
        if c['D74'].get(k, 0) > b['D74'].get(k, 0):
            reasons.append(f"D74 {k} {b['D74'].get(k, 0)}->{c['D74'].get(k, 0)}")
    for f in ('n', 'area_m2'):
        if b['D77'][f] is not None and (c['D77'][f] is None or c['D77'][f] > b['D77'][f] + 1e-6):
            reasons.append(f"D77 {f} {b['D77'][f]}->{c['D77'][f]}")
except Exception as e:
    x = None; reasons.append(f'extra checks failed rc={erc} {e!r}')
v = dict(key=key, candidate=cand, base=base, passed=not reasons, reasons=reasons, metrics=m,
         extra={l: dict(D74=x[l]['D74'], poke={k: x[l]['poke'][k] for k in ('EDGE_POKE', 'EDGE_POKE_AREA')}, D77=x[l]['D77']) for l in x} if x else None)
json.dump(v, open(out / 'verdict.json', 'w'), indent=1)
print(json.dumps(dict(key=key, passed=v['passed'], reasons=reasons[:6])))
