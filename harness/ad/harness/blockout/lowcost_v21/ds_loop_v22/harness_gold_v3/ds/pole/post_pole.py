

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import json, os, sys, shutil
H = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3')
sys.path.insert(0, H + '/gate/final121_v2/modules')
import m_lamp_attach as LA
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
from _ds_input_policy import default_ds_staging
LAMP_TL_R, LAMP_TL_N = 2.0, 5

def tl_tree(key):
    d = np.load(f'{default_ds_staging()}/{key}/materials/points_static_sem.npz'); lab = [str(x) for x in d['seg_classes']]
    if 'traffic_light' not in lab:
        return None
    tl = d['xyz'][d['sem'] == lab.index('traffic_light')]
    return cKDTree(tl[:, :2]) if len(tl) else None

def signal_as_lamp(S, tt):

    out = []
    if tt is None:
        return out
    for o in S['objects']:
        if not any(e.get('step') == 'lamp' for e in o.get(NAME, [])):
            continue
        pts = [np.asarray(p['center'], float)[:2] for p in o.get('parts') or [] if 'center' in p]
        if any(len(tt.query_ball_point(q, LAMP_TL_R)) >= LAMP_TL_N for q in pts):
            out.append(o['id'])
    return out
NAME = 'm_pole_ds'

def floats(S):
    h, a = LA.detect(S)
    ids = {x['id'] for x in h}
    for v in a['viol']:
        if v['kind'].startswith('floating') or v['kind'] == 'pole_base_gap':
            ids.add(v['id'])
    return ids

def main():
    base, vd = sys.argv[1], sys.argv[2]
    B = json.load(open(base)); bo = {o['id']: o for o in B['objects']}
    p = os.path.join(vd, 'scene.json'); pre = os.path.join(vd, 'scene_pre_post.json')
    if not os.path.exists(pre):
        shutil.copyfile(p, pre)
    S = json.load(open(pre)); f0 = floats(B); log = dict(base_float=sorted(f0), reverted=[], rounds=0)
    tt = tl_tree(sys.argv[3]) if len(sys.argv) > 3 else None
    sal = set(signal_as_lamp(S, tt)); log['signal_as_lamp'] = sorted(sal)
    for r in range(3):
        f1 = floats(S); bad = [o['id'] for o in S['objects'] if NAME in o and ((o['id'] in f1 and o['id'] not in f0) or o['id'] in sal)]
        log['rounds'] = r + 1
        if not bad:
            break
        new = []
        for o in S['objects']:
            if o['id'] in bad:
                log['reverted'].append(dict(id=o['id'], steps=[x.get('step') for x in o.get(NAME, [])], why='signal_as_lamp' if o['id'] in sal else 'new_float',
                                            to='base' if o['id'] in bo else 'dropped'))
                if o['id'] in bo:
                    new.append(bo[o['id']])
                continue
            new.append(o)
        S['objects'] = new
    log['cand_float_new'] = sorted(floats(S) - f0)
    S.setdefault('converted_from', {})['post_pole'] = dict(reverted=len(log['reverted']))
    json.dump(S, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
    json.dump(log, open(os.path.join(vd, 'post_log.json'), 'w'), indent=1)
    print(json.dumps(dict(vd=vd, reverted=len(log['reverted']), still_new_float=len(log['cand_float_new']))))

if __name__ == '__main__':
    main()
