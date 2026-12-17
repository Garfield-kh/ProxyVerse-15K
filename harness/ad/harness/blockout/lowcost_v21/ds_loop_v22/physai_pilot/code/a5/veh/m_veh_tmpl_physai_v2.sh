#!/bin/bash
set -u
K=$1; IN=$2; O=$3; mkdir -p $O/s1 $O/s2 $O/s3
P=$V2B_PROJ; M=$P/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules
GPY=${PV_PY_GEOMCHK:-python}; OPY=${PV_PY_MAIN:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
bash $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a5/veh/vt_post_physai.sh $K $IN $O/s1 v4 > $O/s1/run.log 2>&1 || { echo "vt_post rc=$?"; cp $IN $O/s1/scene.json; }
cur=$O/s1/scene.json
mkdir -p $O/s1b
$GPY - <<EOF2 && cur=$O/s1b/scene.json
import json, numpy as np
def zmin(o):
    P = o.get('parts') or [b for b in o.get('boxes') or [] if b.get('frame', -1) == -1]
    z = []
    for p in P:
        R = np.asarray(p.get('R', np.eye(3)), float); h = (np.abs(R) @ np.abs(np.asarray(p['size'], float)))[2]; z.append(float(p['center'][2]) - h / 2)
    return min(z) if z else None
A = {o['id']: o for o in json.load(open('$IN'))['objects']}; S = json.load(open('$O/s1/scene.json')); n = 0
for o in S['objects']:
    a = A.get(o['id'])
    if a is None or not o.get('vehicle_tmpl') or not (len(o.get('boxes') or []) == 1 and o['boxes'][0].get('frame', -1) == -1):
        continue
    za, zb = zmin(a), zmin(o)
    if za is None or zb is None or abs(za - zb) < 0.01:
        continue
    dz = za - zb; n += 1
    for p in (o.get('parts') or []) + o['boxes']:
        p['center'][2] = float(p['center'][2]) + dz
json.dump(S, open('$O/s1b/scene.json', 'w')); print('reanchor', n)
EOF2
mkdir -p $O/s1c
$GPY - <<EOF3 && cur=$O/s1c/scene.json
import json, numpy as np
A = {o['id']: o for o in json.load(open('$IN'))['objects']}; S = json.load(open('$cur')); n = 0
for o in S['objects']:
    a = A.get(o['id'])
    if a is None or not o.get('vehicle_tmpl') or not o.get('parts') or not (len(o.get('boxes') or []) == 1 and o['boxes'][0].get('frame', -1) == -1):
        continue
    ab = [b for b in a.get('boxes') or [] if b.get('frame', -1) == -1]
    if len(ab) != 1: continue
    bt, bd = o['boxes'][0], ab[0]
    Rt = np.asarray(bt.get('R', np.eye(3)), float); ct = np.asarray(bt['center'], float); st = np.abs(np.asarray(bt['size'], float))
    Rd = np.asarray(bd.get('R', np.eye(3)), float); cd = np.asarray(bd['center'], float); sd = np.abs(np.asarray(bd['size'], float))
    k = sd / np.maximum(st, 1e-6)
    for p in o['parts']:
        Rp = np.asarray(p.get('R', np.eye(3)), float); loc = Rt.T @ (np.asarray(p['center'], float) - ct)
        M = Rt.T @ Rp; ks = np.sqrt((M ** 2 * (k ** 2)[:, None]).sum(0))
        p['center'] = (cd + Rd @ (loc * k)).tolist(); p['R'] = (Rd @ M).tolist(); p['size'] = (np.asarray(p['size'], float) * ks).tolist()
    o['boxes'] = [dict(bd)]; o['vehicle_tmpl']['how'] = str(o['vehicle_tmpl'].get('how', '')) + '; DS box kept (a5 physai)'; n += 1
json.dump(S, open('$O/s1c/scene.json', 'w')); print('dsbox', n)
EOF3
for st in "s2 $OPY m_veh_interpen" "s3 $GPY m_vehtmpl"; do
  set -- $st
  [ -f $O/$1/scene.json ] && mv $O/$1 $O/$1.bak_furn_$(date +%H%M%S) && mkdir -p $O/$1
  $2 $M/$3.py --in $cur --out $O/$1 --key $K > $O/$1/run.log 2>&1 && [ -f $O/$1/scene.json ] && cur=$O/$1/scene.json
done
cp $cur $O/scene.json
$GPY - <<EOF
import json
r = json.load(open('$O/s1/vehicle_report.json')) if __import__('os').path.exists('$O/s1/vehicle_report.json') else {}
log = dict(module='m_veh_tmpl_ds', vt_summary=r.get('summary'), final='$cur')
for s, n in (('s2', 'm_veh_interpen'), ('s3', 'm_vehtmpl')):
    try:
        d = json.load(open(f'$O/{s}/{n}_log.json')); log[n] = dict(before=d.get('detect_before'), after=d.get('detect_after'))
    except Exception as e:
        log[n] = str(e)
a = json.load(open('$IN')); b = json.load(open('$O/scene.json'))
A = {o['id']: o for o in a['objects']}; ch = []
for o in b['objects']:
    p = A.get(o['id'])
    if p is None or json.dumps(p, sort_keys=True) != json.dumps(o, sort_keys=True):
        ch.append(o['id'])
log['changed'] = ch; log['removed'] = sorted(set(A) - {o['id'] for o in b['objects']})
json.dump(log, open('$O/m_veh_tmpl_log.json', 'w'), indent=1)
print('VEH_TMPL changed', len(ch), 'removed', len(log['removed']))
EOF
