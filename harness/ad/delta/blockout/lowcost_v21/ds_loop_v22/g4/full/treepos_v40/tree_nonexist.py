#!/usr/bin/env python3
"""tree_nonexist.py SCENE_IN VLM.jsonl SCENE_OUT KEY [--dry] (treepos_v40, rules + Qwen, no checker model)
"tree placed where there is no tree" (checker class tree_where_none, 147 segments):
 deletion conditions (delete only if all hold; prefer keeping):
 1) Qwen answers not_tree on two different photos (output of vlm_tree.py; inconsistent views already recorded as unclear);
 2) sensors also show no vegetation: within the crown horizontal extent (radius = max(crown half width, 1.5 m)) and height in [tree base+0.5, crown top+1],
    fewer than 5 vegetation (sem=8) points in points_static_sem, and (Waymo) fewer than 3 real LiDAR lidar_seg vegetation (15) / trunk (16) points;
 3) no vehicle box within 3 m of the crown (any frame) -- when occluded by a vehicle Qwen answers not_tree;
    sensor file missing -> do not delete.
 real tree occluded by a truck: moving objects are removed from the static point cloud, the tree's vegetation points remain -> do not delete (the nus 0001 case).
 output provenance records the deletion reason; write .new then mv; rejected output = input."""
import json, sys, os, numpy as np
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')

def ext(p):
    R = np.asarray(p.get('R') or np.eye(3), float); return np.abs(R) @ (np.asarray(p['size'], float) / 2)

def main(sin, vlm, sout, key, dry=False):
    S = json.load(open(sin))
    if os.path.realpath(sout) == os.path.realpath(sin): raise SystemExit('refuse: output == input')
    A = {}
    for l in open(vlm):
        if l.strip(): r = json.loads(l); A[r['id']] = r
    ps = ST + key + '/materials/points_static_sem.npz'; pl = ST + key + '/materials/points.npz'
    if not os.path.exists(ps): print(key, 'skip: no static_sem'); V = None
    else: d = np.load(ps); V = d['xyz'][d['sem'] == 8].astype(float)
    L = None
    if key.startswith('waymo') and os.path.exists(pl):
        d = np.load(pl); m = np.isin(d['lidar_seg'], (15, 16)); L = d['P'][m].astype(float)
    # vehicle (any-frame box) centers: Qwen answers not_tree when occluded by a vehicle (0268 two trucks); a vehicle box near the tree means do not delete
    import ast
    VEH = ('car', 'truck', 'bus', 'van', 'vehicle', 'trailer', 'pickup', 'suv', 'construction')
    VC = []
    for o in S['objects']:
        if not any(w in str(o.get('category', '')).lower() for w in VEH): continue
        b = o.get('boxes')
        try: b = ast.literal_eval(b) if isinstance(b, str) else b
        except Exception: b = None
        for x in (b or []):
            if isinstance(x, dict) and x.get('center') is not None: VC.append(np.asarray(x['center'], float)[:2])
        for p in (o.get('parts') or []):
            if p.get('center') is not None: VC.append(np.asarray(p['center'], float)[:2])
    VC = np.array(VC) if VC else np.zeros((0, 2))
    out = []; kept = []; stat = dict(not_tree=0, deleted=0, kept_veg=0, kept_vehicle=0)
    for o in S['objects']:
        r = A.get(o.get('id'))
        if not r or r.get('ans') != 'not_tree' or len(set(r.get('frames') or [])) < 2 or not o.get('parts') or V is None:
            out.append(o); continue
        stat['not_tree'] += 1
        cr = [p for p in o['parts'] if p.get('shape') in ('ell', 'sph', 'cone')] or o['parts']
        c = np.mean([np.asarray(p['center'], float) for p in cr], 0)
        rad = max(max(ext(p)[:2].max() for p in cr), 1.5)
        z0 = min(np.asarray(p['center'], float)[2] - ext(p)[2] for p in o['parts']) + 0.5
        z1 = max(np.asarray(p['center'], float)[2] + ext(p)[2] for p in o['parts']) + 1.0
        def cnt(X):
            if X is None or len(X) == 0: return 0
            m = (np.linalg.norm(X[:, :2] - c[:2], axis=1) <= rad) & (X[:, 2] >= z0) & (X[:, 2] <= z1); return int(m.sum())
        nv, nl = cnt(V), cnt(L)
        if len(VC) and np.linalg.norm(VC - c[:2], axis=1).min() < rad + 3.0:
            stat['kept_vehicle'] += 1; kept.append((o['id'], 'keep_veh', nv, nl)); out.append(o); continue
        if nv < 5 and nl < 3:
            stat['deleted'] += 1; kept.append((o['id'], 'DEL', nv, nl))
            continue
        stat['kept_veg'] += 1; kept.append((o['id'], 'keep', nv, nl)); out.append(o)
    print(key, stat, kept)
    if dry: return
    S['objects'] = out
    S.setdefault('notes_v40', []).append(f"tree_nonexist: deleted {[k for k, a, *_ in kept if a == 'DEL']} (Qwen 2-view not_tree + no vegetation points)")
    json.dump(S, open(sout + '.new', 'w'), allow_nan=False); os.replace(sout + '.new', sout)

if __name__ == '__main__':
    a = sys.argv[1:]; dry = '--dry' in a; a = [x for x in a if x != '--dry']
    main(a[0], a[1], a[2], a[3], dry)
