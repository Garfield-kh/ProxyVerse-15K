

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
import m_open_shelter_ds as OS
from _ds_input_policy import default_ds_staging
from _class_io_ds import ds_file, tag_changes

NAME = 'm_shelter_fill_ds'
OVL, MIN_VEG, VEG_M2, TOP_TOL = 0.6, 40, 1.5, 1.0

def is_tree(o):
    c = OS.category(o)
    return (('tree' in c and 'street' not in c) or 'palm' in c) and 'poly' not in o

def veg_in(ev, fp, z0, z1):
    vi = [i for i, c in enumerate(ev.classes) if c == 'vegetation']
    if not vi:
        return 0
    X = ev.xyz; b = fp.bounds
    m = (ev.sem == vi[0]) & (X[:, 0] >= b[0]) & (X[:, 0] <= b[2]) & (X[:, 1] >= b[1]) & (X[:, 1] <= b[3]) & (X[:, 2] >= z0) & (X[:, 2] <= z1)
    if not m.any():
        return 0
    from shapely import contains_xy
    return int(contains_xy(fp, X[m, 0], X[m, 1]).sum())

def misread_trees(scene, ev, hit):
    fp = Polygon(hit['footprint']); z = hit['z']; out = []
    for o in scene['objects']:
        if not is_tree(o):
            continue
        pr = OS.primitives(o)
        if not pr:
            continue
        blocks = any(not (p['hi'] <= z - .08 or p['lo'] >= z + .08) and p['fp'].intersection(fp).area > 1e-6 for p in pr)
        if not blocks:
            continue
        top = max(p['hi'] for p in pr); lo = min(p['lo'] for p in pr)
        from shapely.ops import unary_union
        U = unary_union([p['fp'] for p in pr])
        ovl = U.intersection(fp).area / max(min(U.area, fp.area), 1e-9)
        nv = veg_in(ev, U, lo, top + 0.5)
        rec = dict(id=o.get('id'), overlap=round(ovl, 2), veg=nv, veg_m2=round(nv / max(U.area, 1e-9), 2), top=round(top, 2), roof_z=round(z, 2))
        if ovl >= OVL and (nv < MIN_VEG or nv < VEG_M2 * U.area) and top <= z + TOP_TOL:
            out.append(rec)
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--staging', default=default_ds_staging()); ap.add_argument('--out', required=True); a = ap.parse_args()
    source = ds_file(a.inp).read_bytes().decode('utf-8'); scene = json.loads(source)
    ev = OS.load_evidence(a.staging, a.key)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, 'scene.json')):
        raise FileExistsError('refuse to overwrite ' + a.out)
    hits = OS.detect(scene, ev)
    log = dict(module=NAME, key=a.key, detect_before=len(hits), hits_before=hits, misread=[], restored=[], changes=[], skipped=[])
    rm_by_hit = {}
    for j, h in enumerate(hits):
        if h['reason'] == 'missing_horizontal_roof':
            mt = misread_trees(scene, ev, h)
            if mt:
                rm_by_hit[j] = mt; log['misread'].append(dict(roof=[round(h['xy'][0], 2), round(h['xy'][1], 2)], trees=mt))
    rm_ids = {t['id'] for v in rm_by_hit.values() for t in v}
    byid = {o.get('id'): o for o in scene['objects']}
    work = dict(scene, objects=[o for o in scene['objects'] if o.get('id') not in rm_ids])
    result, changes, skipped = OS.fix(work, ev, False, hits)
    placed = [c['evidence']['roof']['xy'] for c in changes if c.get('action') == 'add_open_shelter']
    back = []
    for j, mt in rm_by_hit.items():
        if not any(np.allclose(hits[j]['xy'], p) for p in placed):
            back += [t['id'] for t in mt]
    if back:
        result = dict(result, objects=result['objects'] + [byid[i] for i in back]); log['restored'] = back
    for i in rm_ids - set(back):
        changes.append(dict(id=i, action='replace_misread_tree_by_canopy', why='tree entity on a measured open roof without vegetation returns'))
    log.update(changes=changes, skipped=skipped)

    keep = {o.get('id') for o in result['objects']}
    res_by = {o.get('id'): o for o in result['objects']}
    ordered = [res_by[o.get('id')] for o in scene['objects'] if o.get('id') in keep]
    ordered += [o for o in result['objects'] if o.get('id') not in byid]
    result = dict(result, objects=ordered)
    result = tag_changes(scene, result, NAME)
    guard = OS.D44Guard(scene); ok, guard_log = guard.check(result)
    if not ok:
        raise ValueError('refuse to write scene with new D44 hit: ' + json.dumps(guard_log))
    log['d44'] = guard_log
    after = OS.detect(result, ev); log.update(detect_after=len(after), hits_after=after)
    with open(os.path.join(a.out, NAME + '_log.json'), 'x') as f:
        json.dump(log, f, indent=1, ensure_ascii=False, default=float)
    if changes:
        with open(os.path.join(a.out, 'scene.json'), 'x') as f:
            f.write(json.dumps(result, separators=(',', ':'), ensure_ascii=False, allow_nan=False))
    print(json.dumps(dict(key=a.key, detect_before=len(hits), detect_after=len(after), changes=len(changes), misread=len(rm_ids),
                          restored=len(back), skipped=len(skipped))))

if __name__ == '__main__':
    main()
