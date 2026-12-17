#!/usr/bin/env python
"""m_gdebris_rollback.py (GDEBRIS): per-object rollback of the GDEBRIS edits that carry a ground-gate hit (same idea as
m_gate_rollback, never loosens a gate).  The GT1 ground measures (D42_74 / D45 / D46 / EDGE_POKE / D77) count hits on TOUCHED pieces; moving a
far-apron slab that already sat in a GT drivable polygon (D77) or draping a marking over a kerb (D46) makes the old hit count as ours.
Detect = the frozen gate's own gt_extra.py (BASE=IN, CAND=edited).  Every edited object whose id (or D46 unit id) is in a cand hit list is
restored to its IN version (dropped objects are not re-added unless their id is hit-free in IN... they are absent from CAND, so they stay
dropped).  Repeated <= ROUNDS until no edited object carries a hit.
CLI: python m_gdebris_rollback.py KEY IN/scene.json CAND/scene.json OUTDIR   -> OUTDIR/scene.json, OUTDIR/rollback_log.json"""
import json, os, re, subprocess, sys
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
GTX = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_rl/gt_extra.py')
TILE = re.compile(r"(~t-?\d+_-?\d+(_\d+)?|_pc\d+(g\d+)?)+$")
ROUNDS = 3
sig = lambda o: json.dumps(o, sort_keys=True, default=str)


def flat(v):
    out = set()
    for x in v or []:
        if isinstance(x, (list, tuple)): out |= {str(y) for y in x}
        elif isinstance(x, dict): out.add(str(x.get('id')))
        else: out.add(str(x))
    return out


def main():
    key, inp, cand, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
    B = json.load(open(inp)); C = json.load(open(cand)); bd = {str(o.get('id')): o for o in B['objects']}
    log = dict(key=key, rounds=[]); cur = os.path.join(out, 'scene.json'); json.dump(C, open(cur, 'w'))
    for r in range(ROUNDS):
        ex = os.path.join(out, f'extra_r{r}.json')
        subprocess.run([GPY, GTX, key, os.path.realpath(inp), os.path.realpath(cur), ex, '--no_d12b'], stdout=open(ex + '.log', 'w'), stderr=subprocess.STDOUT,
                       env=dict(os.environ, OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES=''))
        x = json.load(open(ex)); g = x.get('g_cand') or {}
        hit = set()
        for f in ('D42_74', 'D45', 'D46', 'EDGE_POKE_pairs', 'D77'):
            hit |= flat(g.get(f))
        C = json.load(open(cur)); n = 0
        for i, o in enumerate(C['objects']):
            oid = str(o.get('id')); b = bd.get(oid)
            if b is None or sig(b) == sig(o): continue                     # not edited by GDEBRIS
            if oid in hit or TILE.sub('', oid) in hit:
                C['objects'][i] = b; n += 1
        log['rounds'].append(dict(round=r, hits=len(hit), reverted=n))
        json.dump(C, open(cur, 'w'))
        if n == 0: break
    edited = sum(1 for o in C['objects'] if str(o.get('id')) in bd and sig(bd[str(o.get('id'))]) != sig(o)) + (len(bd) - len({str(o.get('id')) for o in C['objects']} & set(bd)))
    log['edited_left'] = edited; log['n_fix'] = edited
    json.dump(log, open(os.path.join(out, 'rollback_log.json'), 'w'), indent=1); print('GDEBRIS_RB', log)


if __name__ == '__main__':
    main()
