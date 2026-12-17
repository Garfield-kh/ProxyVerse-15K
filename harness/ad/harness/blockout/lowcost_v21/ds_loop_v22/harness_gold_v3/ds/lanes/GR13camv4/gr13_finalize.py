"""gr13_finalize.py KEY IN OUTDIR (G14-gr13): per variant pick the mark_drape2 version (abs checks, then paint buried+floating; gold first
on ties), copy to OUTDIR/<variant>/scene.json, write variants.txt (abs-zero variants first, gold preference order) and lane.json."""
import json, os, shutil, sys, time
K, IN, O = sys.argv[1:4]
BASEV = ['v14k_p2', 'v14ng_p2', 'v14k', 'v14ng', 'v10_p2', 'v10', 'v14_p2', 'v14']
ORDER = [w for v in BASEV for w in (v + '_f3', v)]   # dev2: fix3 chain first, then the other chain


def absn(q):
    if not q:
        return None, {}
    c = dict(D42_74=sum((q.get('D42_74') or {}).values()), D45=q.get('D45'), D46=q.get('D46'), EDGE_POKE=q.get('poke'), D77=q.get('D77'))
    if any(v is None for v in c.values()):
        return None, c
    return sum(c.values()), c


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


lane = dict(lane='GR13', key=K, in_scene=IN, at=(time.strftime('%m-%d %H:%M') if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), variants={}, steps=open(f'{O}/logs/steps.txt').read().splitlines() if os.path.exists(f'{O}/logs/steps.txt') else [])
for V in ORDER:
    P = f'{O}/st/md2u_{V[:-3]}' if V.endswith('_f3') else f'{O}/st/md2t_{V}'; cands = []
    for w in ('gold', 'g13'):
        if not os.path.exists(f'{P}/{w}/scene.json'):
            continue
        q = jl(f'{P}/{w}/quick.json'); pc = jl(f'{P}/{w}/paint.json') or {}
        n, c = absn(q)
        res = jl(f'{P}/res/residue_log.json') or {}; res['fix3'] = jl(f'{P}/fix3/fix3_log.json'); res['lidar_fix_res'] = {k: (jl(f'{P}/res2/m_ground_lidar_fix_log.json') or {}).get(k) for k in ('final_d45', 'final_d46')}
        cands.append(dict(residue={k: res.get(k) for k in ('tri', 'slab', 'd46_left', 'extra', 'lidar_fix_res', 'fix3')}, md2=w, abs=n, checks=c, paint_buried=pc.get('n_buried'), paint_floating=pc.get('n_floating'),
                          buried_m2=pc.get('buried_m2'), paint_lost_m2=pc.get('paint_lost_m2'), D42_ids=(q or {}).get('D42_ids', [])[:10],
                          D46_hits=(q or {}).get('D46_hits', [])[:5], D77_items=(q or {}).get('D77_items', [])[:5], poke_hits=(q or {}).get('poke_hits', [])[:5]))
    if not cands:
        continue
    key = lambda c: (c['abs'] if c['abs'] is not None else 1e9, (c['paint_buried'] or 0) + (c['paint_floating'] or 0), c['md2'] != 'gold')
    best = min(cands, key=key)
    os.makedirs(f'{O}/{V}', exist_ok=True)
    shutil.copy(f'{P}/{best["md2"]}/scene.json', f'{O}/{V}/scene.json')
    for f in ('quick.json', 'paint.json'):
        shutil.copy(f'{P}/{best["md2"]}/{f}', f'{O}/{V}/{f}')
    S = f'{O}/st/{V.split("_")[0]}'
    rb = jl(f'{S}/raw/m_ground_rebuild_log.json') or {}
    g3 = rb.get('guard_G3_cwgap') or {}
    lane['variants'][V] = dict(chosen_md2=best['md2'], abs=best['abs'], checks=best['checks'], candidates=cands,
                               gf=(open(f'{S}/gf/which').read().strip() if '_p2' in V and os.path.exists(f'{S}/gf/which') else None),
                               cwgap=dict(n=g3.get('n'), kerbs=g3.get('kerbs'), kerb_m2=g3.get('kerb_m2'),
                                          items=[dict((k, it.get(k)) for k in ('xy', 'area', 'paved', 'step', 'raised_width_m', 'verdict')) for it in g3.get('items', [])]))
ok = [V for V in ORDER if V in lane['variants'] and lane['variants'][V]['abs'] == 0]
rest = [V for V in ORDER if V in lane['variants'] and V not in ok]
open(f'{O}/variants.txt', 'w').write(''.join(v + '\n' for v in ok + rest))
lane['variants_order'] = ok + rest; lane['abs_zero'] = ok
t0 = int(open(f'{O}/logs/t0').read()) if os.path.exists(f'{O}/logs/t0') else None
lane['secs'] = int(time.time()) - t0 if t0 else None
json.dump(lane, open(f'{O}/lane.json', 'w'), indent=1, default=str)
print(json.dumps(dict(key=K, order=ok + rest, abs={v: lane['variants'][v]['abs'] for v in lane['variants']})))
