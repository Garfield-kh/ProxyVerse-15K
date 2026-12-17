# GATE-DS GT2: versioned copy of ds/accept_ng.py: inputs.json = GT2 DS stub for every key, eval = v2_eval_gt2.
# NG (non-gold key support, VAL64): versioned copy of ds/accept.py (runs gate/final121_v2/v2_eval_ng.py). Only change: env path overrides for keys absent from the gold-built dirs
#   (DS_KEYROOT/<k>/inputs.json, DS_MATROOT/<k>/mat). Gold121 keys / overrides unset -> identical behaviour to the original.
"""G14: DS acceptance = gold acceptance (harness_gold_v3 README, acceptance rules), nothing loosened.
  python accept.py KEY CAND_SCENE BASE_SCENE OUTDIR [--ground]   (geomchk python)  -> OUTDIR/verdict.json
  (1) --ground: absolute quick_chk on CAND must be 0: D42+D74 (m_ground_tri kinds), D45, D46, EDGE_POKE, D77 n  (gold GR3/quick_chk.py)
  (2) strict gate = gold gate/FM/gate_one.py (patched: unique --name, own --outdir, --no_reuse) with base = BASE_SCENE (the DS scene
      before the harness) instead of CANDIDATE new: v2_eval worse() (gates/traj/hard/registry), EDGE_POKE/EDGE_POKE_AREA, D74 per kind, D77 n/area.
  DS input changes vs gold (no gold scene data): D77 GT = DS copy of the official map (g4/g12/mods/ground_inputs/map/<key>.json, same
  source_kind official_dataset_map check), category source = BASE_SCENE (gold used GM/C6/<key>/base = a gold scene), no derived paired-edge
  masks (GM/C7/D77, gold-built) -> keys without an official drivable polygon give D77 n=None (as gold's MISSING_GT_POLYGON).
  inputs.json for v2_eval = FINAL121_expertb/<key>/inputs.json (trajectories only, as every DS chain).
  Also records paint buried/floating (g4/g13/paint_check.py) for both scenes (reported, not gated)."""
import json, os, subprocess, sys, hashlib, time
from collections import Counter
from pathlib import Path
H = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3'))
D = H.parent
CODE = H / 'gate/final121_v2'; C7 = H / 'gate/C7'
MAPD = D / 'g4/g12/mods/ground_inputs/map'
R0 = Path((os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_expertb'))
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable); OPY = os.environ.get("PV_PY_MAIN", sys.executable)
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')

CHK = r'''import json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,sys.argv[5]);sys.path.insert(0,sys.argv[6])
import m_ground_tri as T,m_ground_z as Z,m_edge_poke as P,m_slab_thin as S,terrain_inside_drivable as D77
key,out=sys.argv[1],Path(sys.argv[2]);res={}
mp=Path(sys.argv[7])/(key+'.json')
for lab,p in [('base',sys.argv[3]),('cand',sys.argv[4])]:
  sc=json.load(open(p));o={}
  t=T.detect(sc);o['D74']=dict(Counter(h['kind'] for h in t));o['D42_74']=sum(o['D74'].values());o['ids_D42_74']=[h.get('id') for h in t]
  z=Z.detect(sc,dict(key=key));o['D45']=len(z);o['ids_D45']=[h.get('id') for h in z]
  st=S.steep_plates(sc,S.lidar(key)) if hasattr(S,'steep_plates') else S.steep_ground_grouped(sc,S.lidar(key));o['D46']=len(st);o['ids_D46']=[h.get('id') for h in st]
  pk=P.detect(sc,keep=8);o['poke']={k:pk[k] for k in ('EDGE_POKE','EDGE_POKE_AREA')}
  if mp.exists():
    gt=json.loads(mp.read_text())
    if gt.get('regions',{}).get('drivable_area'):
      d=D77.detect(sc,gt,json.load(open(sys.argv[3])));o['D77']=dict(n=d['n'],area_m2=d['area_m2'],status='official')
    else:o['D77']=dict(n=None,area_m2=None,status='MISSING_GT_POLYGON')
  else:o['D77']=dict(n=None,area_m2=None,status='NO_MAP_COPY')
  res[lab]=o
json.dump(res,open(out,'w'),indent=1)
'''

def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; ground = '--ground' in sys.argv
    key, cand, base, out = a[0], os.path.realpath(a[1]), os.path.realpath(a[2]), Path(os.path.abspath(a[3])); out.mkdir(parents=True, exist_ok=True)
    UNIQ = 'g14' + hashlib.sha1(f'{out.resolve()}|{cand}|{time.time_ns()}|{os.getpid()}'.encode()).hexdigest()[:12]
    for l, p in [('base', base), ('cand', cand)]:
        d = out / key / l; d.mkdir(parents=True, exist_ok=True)
        if not (d / 'scene.json').exists():
            os.symlink(p, d / 'scene.json')
    _inp = Path(os.environ.get('GT2_KEYROOT', (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/keyroot'))) / key / 'inputs.json'   # GT2: DS stub for EVERY key (gold keys too)
    if not _inp.exists():
        _inp.parent.mkdir(parents=True, exist_ok=True); _inp.write_text(json.dumps(dict(key=key, round='GT2 DS stub', new='', bld_ver='DS')))
    if False:   # NG: key outside FINAL121 -> DS stub (traj_replay reads only the key; scenes via --sub)
        _inp = Path(os.environ['DS_KEYROOT']) / key / 'inputs.json'
    (out / key / 'inputs.json').write_text(_inp.read_text())
    (out / '_drv').mkdir(exist_ok=True); (out / '_drv/REG_GATES.json').write_text((C7 / '_drv/REG_GATES.json').read_text())
    (out / 'keys.txt').write_text(key + '\n')
    with open(out / 'chk.log', 'w') as f:
        ex = subprocess.Popen([GPY, '-c', CHK, key, str(out / 'chk.json'), base, cand, str(CODE / 'modules'), str(C7), str(MAPD)], cwd=str(C7), env=ENV, stdout=f, stderr=subprocess.STDOUT)
        with open(out / 'eval.log', 'w') as g:
            ev = subprocess.run([OPY, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/v2_eval_gt2.py'), '--rd', str(out), '--labels', 'base,cand', '--keys', str(out / 'keys.txt'),
                                 '--name', UNIQ, '--outdir', str(out / '_eval/g'), '--no_reuse', '-j', '2', '--jr', '2'], env=ENV, cwd='/tmp', stdout=g, stderr=subprocess.STDOUT)
        erc = ex.wait()
    sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / 'modules'))
    from v2_eval import worse
    reasons, absr = [], []
    try:
        m = json.load(open(out / '_eval/g/metrics.json'))[key]; reasons += list(worse(m.get('cand'), m.get('base')))
    except Exception as e:
        m = None; reasons.append(f'v2_eval failed rc={ev.returncode} {e!r}')
    try:
        x = json.load(open(out / 'chk.json')); b, c = x['base'], x['cand']
        for f in ('EDGE_POKE', 'EDGE_POKE_AREA'):
            if c['poke'][f] > b['poke'][f]: reasons.append(f"{f} {b['poke'][f]}->{c['poke'][f]}")
        for k in set(b['D74']) | set(c['D74']):
            if c['D74'].get(k, 0) > b['D74'].get(k, 0): reasons.append(f"D74 {k} {b['D74'].get(k, 0)}->{c['D74'].get(k, 0)}")
        for f in ('n', 'area_m2'):
            if b['D77'][f] is not None and (c['D77'][f] is None or c['D77'][f] > b['D77'][f] + 1e-6): reasons.append(f"D77 {f} {b['D77'][f]}->{c['D77'][f]}")
        if ground:
            for f in ('D42_74', 'D45', 'D46'):
                if c[f]: absr.append(f'ABS {f}={c[f]}')
            if c['poke']['EDGE_POKE']: absr.append(f"ABS EDGE_POKE={c['poke']['EDGE_POKE']}")
            if c['D77']['n']: absr.append(f"ABS D77={c['D77']['n']}")
            # G18: opt-in ACCEPT_TALLY=gold = gold GR3 tally.py rule ("DS inherits the gold harness"):
            # D42/74, D45, D46 hits on rebuilt pieces (gr1_/gr3_/~t/~rc/~md/~mk ids) must be 0, hits on preserved old pieces must not exceed
            # base, EDGE_POKE and D77 stay absolute 0.  Default (unset) = the stricter all-pieces rule above, unchanged.
            if absr and os.environ.get('ACCEPT_TALLY') == 'gold':
                mine = lambda i: str(i).startswith(('gr1_', 'gr3_')) or any(t in str(i) for t in ('~t', '~rc', '~md', '~mk'))
                gt = []
                for f in ('D42_74', 'D45', 'D46'):
                    ids = c.get('ids_' + f, [])
                    if any(mine(i) for i in ids): gt.append(f'GT {f} rebuilt={sum(mine(i) for i in ids)}')
                    if sum(not mine(i) for i in ids) > b[f]: gt.append(f'GT {f} old {b[f]}->{sum(not mine(i) for i in ids)}')
                if c['poke']['EDGE_POKE']: gt.append(f"GT EDGE_POKE={c['poke']['EDGE_POKE']}")
                if c['D77']['n']: gt.append(f"GT D77={c['D77']['n']}")
                x['gold_tally'] = dict(abs_reasons_all_pieces=list(absr), gold_reasons=gt)
                if not gt: absr = []
    except Exception as e:
        x = None; reasons.append(f'checks failed rc={erc} {e!r}')
    try:
        src = (D / 'g4/g13/paint_check.py').read_text(); head = src[:src.index('    return n, nbur, nflt') + len('    return n, nbur, nflt')]
        ns = {}; exec(compile(head, 'paint_check_head', 'exec'), ns)
        paint = {l: dict(zip(('n', 'buried', 'floating'), ns['check'](p))) for l, p in (('base', base), ('cand', cand))}
    except Exception as e:
        paint = dict(error=repr(e))
    v = dict(key=key, candidate=cand, base=base, ground=ground, passed=not reasons and not absr, gate_pass=not reasons, abs_pass=not absr,
             reasons=reasons, abs_reasons=absr, checks=x, paint=paint, metrics_reg_delta=None)
    try:
        v['metrics_reg_delta'] = {k: [m['base']['reg'].get(k), m['cand']['reg'].get(k)] for k in m['cand']['reg'] if m['cand']['reg'].get(k) != m['base']['reg'].get(k)}
    except Exception:
        pass
    json.dump(v, open(out / 'verdict.json', 'w'), indent=1)
    print(json.dumps(dict(key=key, passed=v['passed'], reasons=(reasons + absr)[:8])))

if __name__ == '__main__':
    main()
