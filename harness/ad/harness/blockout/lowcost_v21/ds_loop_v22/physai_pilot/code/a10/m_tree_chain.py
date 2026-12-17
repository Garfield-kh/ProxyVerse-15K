

import argparse, copy, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import nearest_points
PP = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); sys.path.insert(0, PP + '/code/gate9b'); import scene_metrics as SM
NPTS, PAD, MIN_SEP, CELL = 30, 0.5, 4.5, 1.0
ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--scene', required=True); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.scene)); z = np.load(f'{PP}/a6/pts/{a.key}.npz'); V = z['X'][z['L'] == 8].astype(np.float64)
T = []
for i, o in enumerate(S['objects']):
    if o.get('category') not in ('tree', 'palm tree', 'palm'): continue
    cr = [p for p in o.get('parts') or [] if p.get('role') == 'crown' or p.get('shape') in ('ell', 'sphere', 'cone')]
    if not cr: continue
    p = cr[0]; c = np.array(p['center'], float); s = np.abs(np.array(p['size'], float)); R = np.array(p.get('R', np.eye(3)), float)
    d = V - c; near = (np.abs(d[:, 0]) < s[:2].max() / 2 + PAD) & (np.abs(d[:, 1]) < s[:2].max() / 2 + PAD) & (np.abs(d[:, 2]) < s[2] / 2); Q = d[near]; n = 0
    if len(Q): l = Q @ R; n = int(((l[:, 0] / (s[0] / 2 + PAD)) ** 2 + (l[:, 1] / (s[1] / 2 + PAD)) ** 2 <= 1).sum())
    foot = min(float(q['center'][2]) - abs(float(q['size'][2])) / 2 for q in o['parts'] if 'center' in q)
    T.append(dict(i=i, c=c, s=s, n=n, foot=foot, id=str(o.get('id'))))
log = dict(key=a.key, n_in=len(T), noev=sum(t['n'] < NPTS for t in T), chains=0, chain_members=0, new=0, dropped_peak=0, trunk_moved=0, trunk_none=0)
drop = {t['i'] for t in T if t['n'] < NPTS}
K = [t for t in T if t['i'] not in drop]; new = []
if K:
    xy = np.array([t['c'][:2] for t in K]); rad = np.array([t['s'][:2].mean() / 2 for t in K]); Dm = np.linalg.norm(xy[:, None] - xy[None], axis=2); Adj = (Dm < rad[:, None] + rad[None]) & (Dm > 0)
    lab = -np.ones(len(K), int); nc = 0
    for i in range(len(K)):
        if lab[i] >= 0: continue
        st = [i]; lab[i] = nc
        while st:
            u = st.pop()
            for v in np.where(Adj[u])[0]:
                if lab[v] < 0: lab[v] = nc; st.append(v)
        nc += 1
    road = SM.road_poly(S).buffer(0.3); cams = np.array([np.array(f['c2w'])[:3, 3] for f in S['frames']]); forb = road.union(LineString(cams[:, :2]).buffer(2.5))
    from scipy.ndimage import maximum_filter
    tpl = None
    for j in range(nc):
        mem = np.where(lab == j)[0]
        if len(mem) < 4: continue
        log['chains'] += 1; log['chain_members'] += len(mem)
        M = [K[m] for m in mem]; xm = xy[mem]; rm = rad[mem]; tr = cKDTree(V[:, :2]); idx = sorted({q for x, r in zip(xm, rm) for q in tr.query_ball_point(x, r + PAD)})
        P = V[idx]; ft = cKDTree(xm); foots = np.array([t['foot'] for t in M]); P = P[P[:, 2] > foots[ft.query(P[:, :2])[1]] + 1.0]
        drop |= {t['i'] for t in M}
        if len(P) < NPTS: continue
        lo = P[:, :2].min(0); ij = ((P[:, :2] - lo) / CELL).astype(int); H = np.full(ij.max(0) + 1, -1e9); np.maximum.at(H, (ij[:, 0], ij[:, 1]), P[:, 2])
        w = int(round(MIN_SEP / CELL)); pk = np.argwhere((H == maximum_filter(H, size=w | 1)) & (H > -1e8)); pk = pk[np.argsort(-H[pk[:, 0], pk[:, 1]])]; chosen = []
        for q in pk:
            if all(np.linalg.norm(q - c_) * CELL >= MIN_SEP for c_ in chosen): chosen.append(q)
        cen = np.array(chosen, float) * CELL + lo + CELL / 2; asg = cKDTree(cen).query(P[:, :2])[1]
        for b in range(len(cen)):
            Q = P[asg == b]
            if len(Q) < NPTS: log['dropped_peak'] += 1; continue
            c2 = np.median(Q[:, :2], axis=0); hx, hy = np.percentile(np.abs(Q[:, :2] - c2), 95, axis=0) + PAD; zt = float(np.percentile(Q[:, 2], 97)); zb = float(np.percentile(Q[:, 2], 5)); zb = min(zb, zt - 0.5)
            foot = float(foots[ft.query(c2)[1]]); tp = Point(c2)
            if forb.contains(tp):
                crown = Point(c2).buffer(1).buffer(0); out = nearest_points(forb.boundary, tp)[0]
                if np.hypot(out.x - c2[0], out.y - c2[1]) > min(hx, hy): log['trunk_none'] += 1; continue
                tp = Point(out.x, out.y); log['trunk_moved'] += 1
            o0 = S['objects'][M[0]['i']]; rgb = next((q.get('rgb') for q in o0['parts'] if q.get('role') == 'crown' or q.get('shape') == 'ell'), [0.34, 0.51, 0.29])
            I3 = np.eye(3).tolist(); tw = 0.4; zmid = (zb + zt) / 2
            parts = [dict(shape='cyl', center=[tp.x, tp.y, (foot + zmid) / 2], size=[tw, tw, max(zmid - foot, 0.5)], R=I3, rgb=[0.32, 0.27, 0.22], role='trunk', axis=2),
                     dict(shape='ell', center=[float(c2[0]), float(c2[1]), zmid], size=[2 * float(hx), 2 * float(hy), zt - zb], R=I3, rgb=rgb, role='crown')]
            bx = dict(frame=-1, center=[float(c2[0]), float(c2[1]), (foot + zt) / 2], size=[2 * float(hx), 2 * float(hy), zt - foot], R=I3)
            new.append(dict(id=f'tc_{j}_{b}', category='tree', kind='static', parts=parts, boxes=[bx], provenance=dict(module='m_tree_chain', pts=int(len(Q)), members=[t['id'] for t in M][:30]), obj_tmpl=dict(version='a10_tree_chain', family='tree', items=[dict(item=f'tc_{j}_{b}', template='tree.broadleaf', how='canopy peak of photo-vegetation LiDAR', n_pts=int(len(Q)))]))); log['new'] += 1
S['objects'] = [o for i, o in enumerate(S['objects']) if i not in drop] + new; log['n_out'] = sum(o.get('category') in ('tree', 'palm tree', 'palm') for o in S['objects'])
json.dump(S, open(a.out + '/scene.json', 'w')); json.dump(log, open(a.out + '/tree_chain.json', 'w'), indent=1); print(log)
