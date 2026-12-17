

import argparse, json, os, subprocess, sys
F16 = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
C5 = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/code/C5/gm5_rider_ng.py')
sys.path.insert(0, F16)
import f16_more as FM
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
a = ap.parse_args(); a.out = os.path.abspath(a.out); a.inp = os.path.abspath(a.inp); os.makedirs(a.out + '/s1', exist_ok=True)
S = json.load(open(a.inp)); lg = []
import copy
OLD = {o['id']: {b.get('frame'): copy.deepcopy(b) for b in o.get('boxes') or []} for o in S['objects'] if FM.cat(o) in FM.RIDER}
SVD = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25'); sys.path.insert(0, SVD)
import sv_common as _SC; _SC.MV = os.environ.get('MV_ROOT') or _SC.MV
import sv_bldyield as BY
BY.TIERS = []
BY.CACHE = os.environ.get('RIDER_OCC_CACHE') or (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/val64/rider_occ_cache')
def bld_hits(S_):
    cwd = os.getcwd(); os.chdir(SVD)
    try:
        h, _ = BY.hard_set(a.key, S_)
    finally:
        os.chdir(cwd)
    return {(x['hid'], y['frame']) for x in h for y in x['boxes']}
h0 = bld_hits(S)
n1 = FM.rider_fix(S, a.key, lg)

reverted = []
for (hid, f) in sorted(bld_hits(S) - h0, key=str):
    if hid in OLD and f in OLD[hid]:
        o = next(o for o in S['objects'] if o['id'] == hid)
        for b in o['boxes']:
            if b.get('frame') == f:
                b.update(copy.deepcopy(OLD[hid][f])); reverted.append([hid, f])

A0 = {o['id']: o for o in json.load(open(a.inp))['objects']}
import numpy as np
for o in S['objects']:
    if o.get('f16_rider') and o['id'] in A0:
        o['boxes'] = A0[o['id']]['boxes']
        ref = np.median(np.abs(np.asarray([b['size'] for b in o['boxes']], float)), 0)
        moto = o['vehicle_tmpl']['template'] == 'motorcyclist'
        o['lparts'] = FM.cyclist_parts(float(ref[0]), float(ref[1]), float(ref[2]), o['id'], moto=moto); o['lparts_size'] = ref.tolist()
        o['vehicle_tmpl']['size_ref'] = ref.tolist(); o['vehicle_tmpl']['how'] += '; DS boxes kept (FURN)'

rid = {r['id'] for r in lg if r.get('action') == 'rider_template'}; ty = []
if rid:
    hide = [o for o in S['objects'] if FM.dyn(o) and FM.cat(o) in FM.VEH and o['id'] not in rid]
    hid = {id(o) for o in hide}; S['objects'] = [o for o in S['objects'] if id(o) not in hid]
    FM.track_yield(S, ty); S['objects'] += hide
json.dump(S, open(a.out + '/s1/scene.json', 'w'))
r = subprocess.run([sys.executable, C5, a.key, a.out + '/s1/scene.json', a.out + '/s2'], capture_output=True, text=True, cwd=os.path.dirname(C5))
cur = a.out + '/s2/scene.json' if r.returncode == 0 and os.path.exists(a.out + '/s2/scene.json') else a.out + '/s1/scene.json'
S2 = json.load(open(cur)); A = {o['id']: json.dumps(o, sort_keys=True) for o in json.load(open(a.inp))['objects']}
ch = [o['id'] for o in S2['objects'] if A.get(o['id']) != json.dumps(o, sort_keys=True)]
json.dump(S2, open(a.out + '/scene.json', 'w'))
c5 = json.load(open(a.out + '/s2/gm5_rider.json')) if os.path.exists(a.out + '/s2/gm5_rider.json') else dict(err=r.stderr[-400:])
json.dump(dict(module='m_rider_ds', f16_rider=n1, f16_log=lg, track_yield=ty, reverted_boxes=reverted, c5=c5, changed=ch), open(a.out + '/m_rider_log.json', 'w'), indent=1)
print(json.dumps(dict(key=a.key, f16_rider=n1, c5_converted=c5.get('converted'), changed=len(ch))))
