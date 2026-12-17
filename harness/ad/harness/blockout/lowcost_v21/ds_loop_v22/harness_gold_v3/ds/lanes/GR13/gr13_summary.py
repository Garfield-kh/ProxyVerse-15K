
import json, os, sys, glob
R, C = sys.argv[1], sys.argv[2]
def jl(p):
    try: return json.load(open(p))
    except Exception: return None
def ab(q):
    if not q: return None, '-'
    c = [sum((q.get('D42_74') or {}).values()), q.get('D45'), q.get('D46'), q.get('poke'), q.get('D77')]
    return (None if None in c else sum(c)), '/'.join(str(x) for x in c)
print('| clip | variants (preferred first) | absolute checks D42+74/D45/D46/POKE/D77 | md2 | paint buried / floating | G12FS2 ground same items | G12FS2 paint buried / floating | accept |')
print('|---|---|---|---|---|---|---|---|')
for k in sorted(d for d in os.listdir(R) if d.startswith('nuscenes_scene-') and os.path.isdir(f'{R}/{d}')):
    L = jl(f'{R}/{k}/lane.json') or {}; cq = jl(f'{C}/{k}.quick.json'); cp = jl(f'{C}/{k}.paint.json') or {}
    _, cs = ab(cq)
    for V in L.get('variants_order', []):
        v = L['variants'][V]; ch = [c for c in v['candidates'] if c['md2'] == v['chosen_md2']][0]
        acc = jl(f'{R}/{k}/accept_{V}/verdict.json')
        a = '-' if not acc else ('PASS' if acc.get('passed') else 'FAIL: ' + '; '.join(map(str, (acc.get('reasons') or []) + (acc.get('abs_reasons') or [])))[:200])
        c = v['checks']; s = '/'.join(str(x) for x in (c.get('D42_74'), c.get('D45'), c.get('D46'), c.get('EDGE_POKE'), c.get('D77')))
        print(f"| {k[-4:]} | {V} | {s} (={v['abs']}) | {v['chosen_md2']} | {ch['paint_buried']}/{ch['paint_floating']} | {cs} | {cp.get('n_buried')}/{cp.get('n_floating')} | {a} |")
