"""GOLD fail-closed poke collection and gm_choose6-compatible selection.

Run on servers only. Each detector writes its own JSON, avoiding shared stdout
interleaving. Missing/incomplete checks reject a candidate; thresholds are unchanged
except that poke area must not increase, without the old rounding allowance.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

R = Path((os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2'))
C = R / 'GM/C6'
OUT = R / 'GM/C7'
CODE = Path((os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2'))
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
LABELS = 'sall2,sall,srmac,sf0,all2,all,rmac,rca,rc,s0'.split(',')

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with tmp.open('x') as f:
        json.dump(value, f, indent=1, allow_nan=False)
    tmp.rename(path)

def signature(path):
    s = Path(path).stat()
    return [str(Path(path).resolve()), s.st_size, s.st_mtime_ns]

def scan_one(job):
    k, lab = job
    p = C / k / lab / 'scene.json'
    dest = OUT / 'poke' / (k + '.' + lab + '.json')
    if dest.exists():
        d = json.loads(dest.read_text())
        assert d['source'] == signature(p), 'scene changed after detector'
        return k, lab, 'cached'
    # g4 was seeded with the individually written g1 records; validate structure.
    prior = C / '_saw_g4' / (k + '.' + lab + '.json')
    if prior.exists() and prior.stat().st_mtime_ns >= p.stat().st_mtime_ns:
        try:
            d = json.loads(prior.read_text())
            poke = d['poke']
            assert d['key'] == k and d['lab'] == lab
            assert isinstance(poke['EDGE_POKE_AREA'], (int, float))
            assert math.isfinite(poke['EDGE_POKE_AREA'])
            save(dest, dict(key=k, lab=lab, poke=poke, source=signature(p), reused=str(prior)))
            return k, lab, 'validated cache'
        except (ValueError, KeyError, TypeError, AssertionError):
            pass
    before = signature(p)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    result = subprocess.run([GPY, str(CODE / 'modules/m_edge_poke.py'), '--in', str(p), '--key', k],
                            cwd='/tmp', env=env, capture_output=True, text=True, check=True)
    poke = json.loads(result.stdout.strip().splitlines()[-1])
    assert math.isfinite(poke['EDGE_POKE_AREA']) and poke['EDGE_POKE_AREA'] >= 0
    assert before == signature(p), 'scene changed during detector'
    save(dest, dict(key=k, lab=lab, poke=poke, source=before))
    return k, lab, 'computed'

def scan(part, parts, workers):
    keys = (C / 'keys_g4.txt').read_text().split()
    jobs = [(k, lab) for k in keys for lab in ['base'] + LABELS if (C / k / lab / 'scene.json').exists()]
    jobs = jobs[part::parts]
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        pending = set()
        for job in jobs:
            while os.getloadavg()[0] > 110 or len(pending) >= workers:
                done = {f for f in pending if f.done()}
                for f in done:
                    print(json.dumps(f.result()), flush=True)
                pending -= done
                if os.getloadavg()[0] <= 110 and len(pending) < workers:
                    break
                time.sleep(5)
            pending.add(ex.submit(scan_one, job))
        for f in concurrent.futures.as_completed(pending):
            print(json.dumps(f.result()), flush=True)
    save(OUT / ('poke_part_%s.DONE.json' % part), dict(jobs=len(jobs), parts=parts))

def choose():
    sys.path.insert(0, str(CODE))
    from v2_eval import worse
    mf = C / '_eval/g4/metrics.json'
    metrics = json.loads(mf.read_text())
    keys = (C / 'keys_g4.txt').read_text().split()
    assert set(metrics) == set(keys), 'metric key coverage mismatch'
    out = {}
    for k in keys:
        v = metrics[k]
        b = v.get('base')
        why = {}
        p = {}
        for lab in ['base'] + LABELS:
            src = C / k / lab / 'scene.json'
            if not src.exists():
                continue
            record = json.loads((OUT / 'poke' / (k + '.' + lab + '.json')).read_text())
            assert record['source'] == signature(src), 'stale poke result'
            p[lab] = record['poke']['EDGE_POKE_AREA']
        pick = 'base'
        for lab in LABELS:
            if not (C / k / lab / 'scene.json').exists():
                continue
            candidate = v.get(lab)
            reasons = list(worse(candidate, b))
            for title, m in [('base', b), ('candidate', candidate)]:
                if not m or any(m.get(x) is None for x in ('gates', 'traj', 'hard', 'reg')):
                    reasons.append(title + ' incomplete metrics')
            if b and candidate and b.get('reg') is not None and candidate.get('reg') is not None:
                if set(b['reg']) != set(candidate['reg']):
                    reasons.append('registry coverage differs')
            if p[lab] > p['base']:
                reasons.append('poke_area %s->%s' % (p['base'], p[lab]))
            why[lab] = reasons
            if not reasons and pick == 'base':
                pick = lab
        out[k] = dict(pick=pick, scene=str((C / k / pick / 'scene.json').resolve()), why=why,
                      poke=[p['base'], p[pick]], source=signature(C / k / pick / 'scene.json'))
    save(OUT / 'CHOICE_g4_checked.json', out)
    save(OUT / 'selection_provenance.json', dict(metrics=str(mf), metrics_sha256=hashlib.sha256(mf.read_bytes()).hexdigest(),
         algorithm='gm_choose6 label ordering + v2_eval.worse; complete metrics required; poke area increase forbidden', labels=LABELS))
    from collections import Counter
    print(json.dumps(dict(scenes=len(out), picks=Counter(x['pick'] for x in out.values()))))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['scan', 'choose'])
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=2)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    scan(a.part, a.parts, a.workers) if a.mode == 'scan' else choose()
