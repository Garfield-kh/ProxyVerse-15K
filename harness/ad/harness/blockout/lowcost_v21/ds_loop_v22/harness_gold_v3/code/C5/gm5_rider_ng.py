

import json, os, subprocess, sys
k, base, out = sys.argv[1:4]
SV = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25')
PY = ((__import__('os').environ.get('PV_PY_GEOMCHK') or 'python'))
os.makedirs(out, exist_ok=True)
r = subprocess.run([PY, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/code/C5/sv_addriders_ng_run.py'), '--key', k, '--base', base, '--out', out, '--select', 'all'], capture_output=True, text=True)
lg = json.load(open(f'{out}/added_riders.json'))
add = {a['id'] for a in lg.get('added', [])}
S = json.load(open(f'{out}/scene.json'))
if add:
    S['objects'] = [o for o in S['objects'] if o['id'] not in add]
    json.dump(S, open(f'{out}/scene.json', 'w'))
rec = dict(key=k, converted=len(lg.get('converted', [])), dropped_added=len(add), rc=r.returncode, summary=lg.get('summary'))
json.dump(rec, open(f'{out}/gm5_rider.json', 'w')); print(json.dumps(rec))
