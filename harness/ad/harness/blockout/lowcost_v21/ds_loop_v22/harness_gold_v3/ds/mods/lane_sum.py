
import sys, json, os, time, glob
lane, key, inp, out, t0 = sys.argv[1:6]; vs = sys.argv[6:]
base = json.load(open(inp)); bo = {o.get('id'): json.dumps(o, sort_keys=True) for o in base['objects']}
def nchg(sc):
    ids = {o.get('id') for o in sc['objects']}
    return sum(1 for o in sc['objects'] if bo.get(o.get('id')) != json.dumps(o, sort_keys=True)) + len(set(bo) - ids)
if lane == 'GR4' and 'isl_noshrub' in vs and os.path.exists(f'{out}/isl/scene.json'):
    os.makedirs(f'{out}/isl_noshrub', exist_ok=True)
    s = json.load(open(f'{out}/isl/scene.json'))
    s['objects'] = [o for o in s['objects'] if not str(o.get('id', '')).startswith('gr4_shrub')]
    json.dump(s, open(f'{out}/isl_noshrub/scene.json', 'w'), separators=(',', ':'))
rows = []; ok = []; seen = set()
for v in vs:
    p = f'{out}/{v}/scene.json'; r = dict(variant=v)
    tl = f'{out}/{"isl" if v == "isl_noshrub" else v}/tail_log.json'
    if os.path.exists(tl):
        L = json.load(open(tl)); r['counts'] = L.get('counts'); r['result'] = L.get('result'); r['secs'] = L.get('secs')
        if lane == 'GR4': r['exclude'] = L.get('exclude')
    rl = f'{out}/{"isl" if v == "isl_noshrub" else v}/run.log'
    if os.path.exists(rl): r['run_tail'] = open(rl).read()[-600:]
    if os.path.exists(p) and os.path.exists(tl):
        txt = open(p).read(); n = nchg(json.loads(txt)); r['objects_changed'] = n
        if n and txt not in seen:
            ok.append(v); seen.add(txt)
        elif n:
            r['note'] = 'duplicate of an earlier variant'
    else:
        r['objects_changed'] = None; r['note'] = 'no output'
    rows.append(r)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in ok))
json.dump(dict(lane=lane, key=key, inp=inp, variants=ok, rows=rows, secs=round(time.time() - float(t0), 1),
               written=time.strftime('%m-%d %H:%M')), open(f'{out}/lane.json', 'w'), indent=1)
print(lane, key, 'variants=', ok)
