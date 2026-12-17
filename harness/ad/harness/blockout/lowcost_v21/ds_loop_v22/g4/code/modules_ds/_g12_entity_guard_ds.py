

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter

D = Path((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22'))
CODE = D / 'g4/code'
GOLD_CODE = Path((__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24'))
PY = ((__import__("os").environ.get("PV_PY_MAIN") or "python"))
GPY = ((__import__("os").environ.get("PV_PY_GEOMCHK") or "python"))
CASES = {
    'D02': ['road_intrusion'],
    'D03': ['ground_gap', 'ground_holes'],
    'D13': ['ground_holes', 'traj_support', 'gfrag'],
    'D15': ['lamp_float'],
    'D17': ['sky_below_horizon', 'ground_holes'],
    'D16': ['arm_miss_ref'],
    'D32': ['f16_classes:STATIC_FLOAT'],
}

def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, default=lambda v: v.tolist())

def index(scene):
    sys.path.insert(0, str(CODE))
    from reg_ds.io_ds import objects
    result = {str(key): obj for key, obj in objects(scene).items()}
    if len(result) != len(scene['objects']):
        raise ValueError('missing entity identity')
    return result

def replacement_groups(log):
    groups = []
    for row in log.get('fence', {}).get('runs', []):
        groups.append([row['id'], *row.get('replaced', []),
                       *([row['scaffold']['id']] if row.get('scaffold') else [])])
    for row in log.get('shelter', {}).get('built', []):
        groups.append([row['id'], *row.get('trees_replaced', []), *row.get('walls_absorbed', [])])
    return groups

def transactions(base, candidate, groups):
    b, c = index(base), index(candidate)
    raw_groups = {}
    for mapping in (b, c):
        for identity, obj in mapping.items():
            raw_groups.setdefault(str(obj['id']), set()).add(identity)
    groups = list(groups) + [list(ids) for ids in raw_groups.values() if len(ids) > 1]
    changed = [i for i in dict.fromkeys([*b, *c]) if b.get(i) != c.get(i)]
    parent = {i: i for i in changed}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for group in groups:
        ids = [str(i) for i in group if str(i) in parent]
        for i in ids[1:]:
            parent[root(i)] = root(ids[0])
    out = {}
    for i in changed:
        out.setdefault(root(i), []).append(i)
    return list(out.values())

def assemble(base, candidate, selected):
    b, c = index(base), index(candidate)

    objects = [c[i] if i in selected else o for i, o in b.items()
               if i not in selected or i in c]
    objects += [o for i, o in c.items() if i not in b and i in selected]
    out = copy.deepcopy(base)
    out['objects'] = copy.deepcopy(objects)
    return out

def arm_regressions(before, after, arm):

    if all(p[2] >= arm for p in after):
        return []
    if [p[:2] for p in before] != [p[:2] for p in after]:
        old = {str(p[3]): p for p in before}
        new = {str(p[3]): p for p in after}
        ids = [i for i in dict.fromkeys([*old, *new]) if old.get(i) != new.get(i)]
        return [dict(case='D16', entities=ids, reason='matching_population_changed')]
    return [dict(case='D16', entities=[str(q[3])], reason='measurable_arm_lost')
            for p, q in zip(before, after) if p[2] >= arm and q[2] < arm]

def regressions(base, cand):
    bad = []
    for cid in CASES:
        if not isinstance(base['counts'].get(cid), int) or not isinstance(cand['counts'].get(cid), int):
            raise ValueError('incomplete registry measurement: ' + cid)
        if cand['counts'][cid] > base['counts'][cid]:
            bad.append(dict(case=cid, reason='count_increased', entities=[],
                            before=base['counts'][cid], after=cand['counts'][cid]))

    def incidence(view):
        cnt = Counter()
        for row in view['rows']:
            for oid in row['entities']:
                cnt[(row['case'], str(oid))] += row.get('count', 1)
        return cnt
    b, c = incidence(base), incidence(cand)
    for (cid, oid), n in c.items():
        if n > b[(cid, oid)]:
            bad.append(dict(case=cid, entities=[oid], reason='entity_incidence_increased'))
    bad.extend(arm_regressions(base['poles'], cand['poles'], base['arm_threshold']))
    return bad

def filter_entities(base, candidate, groups, evaluate):

    tx = transactions(base, candidate, groups)
    initial = evaluate(base)
    proposed = evaluate(candidate) if tx else initial
    bad = regressions(initial, proposed)
    report = dict(before=initial['counts'], proposed=proposed['counts'],
                  d16_scope='DS input reference + reference-independent matching invariant',
                  transactions=len(tx), events=[], evaluations=1 + bool(tx))
    if not bad:
        final, measured = copy.deepcopy(candidate), proposed
    else:
        accepted = set()
        measured = initial
        def visit(batch):
            nonlocal measured
            ids = {i for group in batch for i in group}
            trial = assemble(base, candidate, accepted | ids)
            view = evaluate(trial)
            report['evaluations'] += 1
            failures = regressions(initial, view)
            if not failures:
                accepted.update(ids)
                measured = view
            elif len(batch) > 1:
                mid = len(batch) // 2
                visit(batch[:mid])
                visit(batch[mid:])
            else:
                report['events'].append(dict(entities=batch[0], reasons=failures))
        if tx:
            visit(tx)
        final = assemble(base, candidate, accepted)

        measured = evaluate(final)
        report['evaluations'] += 1
        if regressions(initial, measured):
            raise RuntimeError('final entity guard verification failed')
    b, c, f = index(base), index(candidate), index(final)
    report.update(after=measured['counts'], status='verified',
                  entities_removed=sorted(set(c) - set(f)),
                  entities_restored=sorted(i for i in b if f.get(i) == b[i] and c.get(i) != b[i]),
                  entities_kept=sorted(i for i in f if f[i] == c.get(i) and c.get(i) != b.get(i)))
    return final, report

def cpu_env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMBA_NUM_THREADS='2',
                PYTHONDONTWRITEBYTECODE='1')

def guard(base, candidate, key, out, groups=()):
    if not transactions(base, candidate, groups):
        return copy.deepcopy(candidate), dict(status='unchanged', entities_removed=[], entities_restored=[], entities_kept=[])

    root = Path(out) if out else CODE.parent / 'g9'
    root.mkdir(parents=True, exist_ok=True)
    import tempfile
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    audit = Path(tempfile.mkdtemp(prefix='registry_guard_' + stamp + '_', dir=root))
    write(audit / 'base.json', base)
    write(audit / 'candidate.json', candidate)
    write(audit / 'groups.json', groups)
    with (audit / 'worker.log').open('x') as log:
        proc = subprocess.run([PY, str(Path(__file__).resolve()), '--worker', str(audit), '--key', key],
                              stdout=log, stderr=subprocess.STDOUT, env=cpu_env())
    if proc.returncode:

        raise RuntimeError('registry self-check failed; see ' + str(audit / 'worker.log'))
    result = json.loads((audit / 'result.json').read_text())
    report = json.loads((audit / 'report.json').read_text())
    report['audit'] = str(audit)
    return result, report

def static_float(scene):

    sys.path.insert(0, str(GOLD_CODE / 'final16_fix'))
    sys.path.insert(0, str(GOLD_CODE / 'final121_v2/modules'))
    import w7lib
    import f16_ground as FG
    G = FG.G
    sup = FG.Support(scene)
    items = []
    for obj in scene['objects']:
        if G.is_flat_poly(obj) or str(obj.get('kind', '')).lower() == 'stuff' or FG.is_bld(obj) or FG.track(obj):
            continue
        ps = FG._static_prims(obj)
        if ps:
            items.append((obj, ps))
    hits = []
    for cluster in FG.clusters(items):
        mem = [items[i] for i in cluster]
        skip = {o['id'] for o, _ in mem}
        gaps = [FG.entity_gap(ps, sup, skip) for _, ps in mem]
        finite = [g for g, _ in gaps if g is not None]
        if not finite or min(finite) <= FG.GAP:
            continue
        if any(FG.mounted(o) for o, _ in mem) and FG.touches_other([p for _, ps in mem for p in ps], sup, skip):
            continue
        hits.append(dict(entities=[str(o['id']) for o, _ in mem], case='D32', count=1))
    return hits

def geometry_worker(scene):
    hits = static_float(scene)
    import check_all as CA
    import gclib as G
    r = G.Raster(scene, res=0.25)
    violations, stats = [], {}
    ents = CA.entity_list(scene)
    CA.sup_checks(scene, r, violations, stats, ents)
    CA.road_checks(scene, r, violations, stats, ents)
    gates = [dict(case='gate:' + v['check'], entities=[str(v['id'])], count=1)
             for v in violations if v['severity'] == 'gate']
    return dict(static_float=hits, gates=gates)

class Registry:
    def __init__(self, base, audit, key):
        sys.path.insert(0, str(CODE))
        sys.path.insert(0, str(GOLD_CODE / 'registry_eval3'))
        import reglib as RL
        import detectors as DT
        import regcore as RC
        from reg_ds.telemetry_ds import install
        from reg_ds.regcore_ds import case_view
        install(DT, RL)
        self.RL, self.DT, self.RC, self.case_view = RL, DT, RC, case_view
        self.audit, self.key, self.serial = audit, key, 0

        self.base = RL.Ctx(str(audit / 'base.json'), sc=copy.deepcopy(base), key=key, lidar=False)
        from _g12_ds_evidence import bind_evidence
        self.lidar_pair, evidence = bind_evidence(self.base, audit, key, RL)
        write(audit / 'ds_evidence.json', evidence)
        from ev2_score import arm_missing_matched
        import inspect
        self.arm = inspect.signature(arm_missing_matched).parameters['arm'].default

    def __call__(self, scene):
        self.serial += 1
        path = self.audit / ('check_%05d.json' % self.serial)
        write(path, scene)
        ctx = self.RL.Ctx(str(path), sc=copy.deepcopy(scene), key=self.key, frames=self.base.frames,
                          grid=self.base.grid, Z=self.base.Z, lidar=False)
        ctx._lidar = self.lidar_pair

        ctx.zsrc = getattr(self.base, 'zsrc', '')
        names = sorted({n.split(':')[0] for v in CASES.values() for n in v} - {'f16_classes'})
        raw = {n: self.DT.DETECTORS[n](ctx, ref=self.base if n == 'arm_miss_ref' else None) for n in names}
        geo_path = path.with_suffix('.geometry.json')
        with path.with_suffix('.log').open('x') as log:
            subprocess.run([GPY, str(Path(__file__).resolve()), '--geometry', str(path), '--result', str(geo_path)],
                           stdout=log, stderr=subprocess.STDOUT, env=cpu_env(), check=True)
        geo = json.loads(geo_path.read_text())
        raw['f16_classes'] = dict(n=len(geo['static_float']), STATIC_FLOAT=len(geo['static_float']),
                                 items=[dict(cls='STATIC_FLOAT', entity_ids=r['entities']) for r in geo['static_float']])
        counts, rows = {}, []
        for cid, specs in CASES.items():
            view = self.case_view(dict(id=cid, detector=specs, severity='gate'), raw, scene, self.RC.case_count)
            if view['missing_detectors'] or view['count'] is None:
                raise RuntimeError('registry detector unavailable: ' + cid)
            counts[cid] = view['count']
            rows.extend(view['items'])
        rows.extend(geo['gates'])
        poles = [list(p) for p in ctx.geo()['poles']]
        self.DT._crown_zero(ctx, poles)
        result = dict(counts=counts, rows=rows, poles=poles, arm_threshold=self.arm)
        write(path.with_suffix('.measure.json'), result)
        return result

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=Path)
    p.add_argument('--key')
    p.add_argument('--geometry', type=Path)
    p.add_argument('--result', type=Path)
    a = p.parse_args()
    if a.geometry:
        write(a.result, geometry_worker(json.loads(a.geometry.read_text())))
    else:
        base = json.loads((a.worker / 'base.json').read_text())
        candidate = json.loads((a.worker / 'candidate.json').read_text())
        groups = json.loads((a.worker / 'groups.json').read_text())
        scene, report = filter_entities(base, candidate, groups, Registry(base, a.worker, a.key))
        write(a.worker / 'result.json', scene)
        write(a.worker / 'report.json', report)

if __name__ == '__main__':
    main()
