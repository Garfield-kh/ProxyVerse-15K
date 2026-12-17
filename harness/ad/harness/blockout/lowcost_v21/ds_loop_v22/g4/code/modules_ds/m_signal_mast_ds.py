

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _g13_sys, os as _g13_os
for _p in ((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods')):
    if _p not in _g13_sys.path:
        _g13_sys.path.insert(1, _p)

import argparse, copy, json, math, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_trunk_setback_ds import SceneGround, drivable_of
from shapely.geometry import Point, LineString
from shapely.prepared import prep

from _ds_input_policy import default_ds_staging
ST = default_ds_staging()
H_LO, H_HI = 4.0, 8.5
MIN_TL = 12
ARM_MIN = 1.8
ARM_MAX = 13.0
POLE_R = 1.2
COVER = 0.45
NEAR = 1.0
POLE_RGB = [0.3, 0.3, 0.32]; HEAD_RGB = [0.2, 0.2, 0.22]
SUPPORT = ('pole', 'lamp', 'light', 'signal', 'sign')
NOT_MEMBER = ('building', 'wall', 'house', 'tree', 'palm', 'veg', 'shrub', 'hedge', 'bush', 'canopy', 'roof', 'shelter', 'car', 'truck', 'bus', 'van', 'trailer', 'vehicle', 'person', 'barrier', 'fence')

def cat(o):
    return str(o.get('category', '')).lower().replace('_', ' ')

def prims(o):
    ps = o.get('parts') or []
    if ps:
        return [p for p in ps if 'center' in p and 'size' in p]
    return [b for b in (o.get('boxes') or []) if b.get('frame', -1) == -1]

def pgeom(p):
    c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
    if p.get('shape') == 'cyl' and p.get('axis') is not None and int(p['axis']) != 2:
        ax = int(p['axis']); s = s.copy(); s[[ax, 2]] = s[[2, ax]]
        P = np.eye(3)[:, [0, 1, 2]]; P[:, [ax, 2]] = P[:, [2, ax]]; R = R @ P
    return c, s, R

def horizontal_members(scene):
    out = []
    for o in scene['objects']:

        if o.get('kind') in ('stuff', 'dynamic', 'human') or any(w in cat(o) for w in NOT_MEMBER):
            continue
        for p in prims(o):
            c, s, R = pgeom(p)
            ext = np.abs(R) @ s
            L = max(ext[0], ext[1]); dz = ext[2]
            if L >= 1.5 and L >= 3 * dz:
                ax = R[:, int(np.argmax(s))]; ax = ax[:2] / (np.linalg.norm(ax[:2]) + 1e-9)
                hl = float(np.max(s)) / 2
                out.append(dict(id=o['id'], a=c[:2] - ax * hl, b=c[:2] + ax * hl, z=c[2]))
    return out

def seg_dist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))

def supports(scene, zg):
    out = []
    for o in scene['objects']:
        if o.get('kind') == 'stuff' or not any(w in cat(o) for w in SUPPORT):
            continue
        if any(w in cat(o) for w in ('arm', 'head', 'housing')):
            continue
        b = [b for b in (o.get('boxes') or []) if b.get('frame', -1) == -1]
        if not b:
            continue

        best = None
        for p in prims(o):
            c, s, R = pgeom(p)
            ext = np.abs(R) @ s
            if ext[2] >= 2.0 and ext[2] >= 3 * max(ext[0], ext[1]) * 0.5:
                if best is None or ext[2] > best[1][2]:
                    best = (c, ext, p.get('shape', 'box'))
        if best is None:
            c, s, R = pgeom(b[0]); best = (c, np.abs(R) @ s, 'box')
            if best[1][2] < 2.0 or max(best[1][:2]) > 1.5:
                continue
        c, ext, shp = best
        g = zg(c[:2])
        top = c[2] + ext[2] / 2 - g
        if top < 3.5:
            continue
        out.append(dict(id=o['id'], cat=cat(o), xy=c[:2].copy(), top=float(top), d=float(min(max(ext[0], ext[1]), 0.5)), g=float(g),
                        vm=(c.tolist(), ext.tolist(), shp)))
    return out

def lidar_poles(xyz, sem, lab, zg):

    m = np.isin(sem, [lab.index(c) for c in ('pole', 'traffic_light', 'traffic_sign')]); P = xyz[m]
    if len(P) < 10:
        return []
    h = P[:, 2] - zg(P[:, :2]); low = P[(h > .5) & (h < 3.5)]
    if len(low) < 6:
        return []
    cell = np.floor(low[:, :2] / .6).astype(int)
    keys, inv, cnt = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    out = []
    el = P[h > 4.0]; et = cKDTree(el[:, :2]) if len(el) else None
    for k, c in zip(keys, cnt):
        if c < 5:
            continue
        q = low[(cell == k).all(1)]
        hz = q[:, 2] - zg(q[:, :2])
        if np.ptp(hz) < 1.2:
            continue
        xy = q[:, :2].mean(0)
        if et is None or not et.query_ball_point(xy, .6):
            continue
        if any(np.linalg.norm(xy - o['xy']) < .8 for o in out):
            continue
        out.append(dict(id=None, cat='lidar pole', xy=xy, top=6.0, d=0.3, g=float(zg(xy))))
    return out

def run(sp, key, outp, detect_only=False):
    s = json.load(open(sp))
    d = np.load(f'{ST}/{key}/materials/points_static_sem.npz'); xyz, sem = d['xyz'], d['sem']; lab = [str(x) for x in d['seg_classes']]
    gm = np.isin(sem, [lab.index(c) for c in ('road', 'sidewalk', 'terrain')]); gp = xyz[gm]; gt = cKDTree(gp[:, :2])
    def zg(xy):
        _, i = gt.query(np.atleast_2d(xy)[:, :2], k=16); return np.percentile(gp[i, 2], 10, axis=-1).squeeze()
    el = np.isin(sem, [lab.index(c) for c in ('pole', 'traffic_light', 'traffic_sign')])
    P = xyz[el]; S = sem[el]; h = P[:, 2] - zg(P[:, :2])
    E = P[(h > 3.5) & (h < H_HI)]; et = cKDTree(E[:, :2]) if len(E) else None
    tl = (S == lab.index('traffic_light')) & (h > H_LO) & (h < H_HI); T = P[tl]
    rep = dict(key=key, scene=sp, hits=[], ok=[], n_head_clusters=0)
    drv, _ = drivable_of(key); pdrv = prep(drv.buffer(-0.5)) if drv is not None else None
    def in_road(xy):
        return pdrv is not None and pdrv.covers(Point(float(xy[0]), float(xy[1])))
    sup0 = supports(s, zg)
    rep['support_in_road'] = [q['id'] for q in sup0 if in_road(q['xy'])]
    sup = [q for q in sup0 if not in_road(q['xy'])]
    lp = [q for q in lidar_poles(xyz, sem, lab, zg) if not in_road(q['xy']) and all(np.linalg.norm(q['xy'] - m['xy']) > 1.0 for m in sup0)]
    for i, q in enumerate(lp):
        q['id'] = f'gs_lidar_pole_{i}'
    sup = sup + lp; rep['n_lidar_poles'] = len(lp)
    hm = horizontal_members(s)
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in s['frames']])
    if len(T) >= MIN_TL and sup:
        pr = cKDTree(T).query_pairs(0.7, output_type='ndarray'); n = len(T)
        A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
        nc, lb = connected_components(A, directed=False)
        groups = [T[lb == c] for c in range(nc) if (lb == c).sum() >= MIN_TL]
        rep['n_head_clusters'] = len(groups)
        SX = np.array([q['xy'] for q in sup])
        for g in groups:
            ctr = g[:, :2].mean(0)
            dd = np.linalg.norm(SX - ctr, axis=1)
            near = np.argsort(dd)
            if dd[near[0]] < ARM_MIN:
                rep['ok'].append(dict(ctr=ctr.round(2).tolist(), how='pole_mounted', support=sup[near[0]]['id'])); continue
            best = None
            for j in near:
                if dd[j] > ARM_MAX:
                    break
                q = sup[j]

                u = (ctr - q['xy']); L0 = np.linalg.norm(u); u = u / L0
                along = (g[:, :2] - q['xy']) @ u
                Lf = float(np.percentile(along, 95))
                bins = np.arange(0.6, max(Lf, 0.7), 0.5)
                if et is None or not len(bins):
                    continue
                cov = np.mean([len(et.query_ball_point(q['xy'] + u * t, 0.45)) > 0 for t in bins])
                if cov >= COVER and (best is None or cov - 0.02 * dd[j] > best[0]):
                    best = (cov - 0.02 * dd[j] - (0.15 if q['cat'] == 'lidar pole' else 0), j, cov, u, Lf)
            if best is None:
                rep['ok'].append(dict(ctr=ctr.round(2).tolist(), how='no_supported_arm')); continue
            _, j, cov, u, Lf = best; q = sup[j]
            covered = [m['id'] for m in hm if seg_dist(ctr, m['a'], m['b']) < NEAR and abs(m['z'] - (q['g'] + np.median(g[:, 2] - zg(g[:, :2])))) < 3]
            item = dict(ctr=ctr.round(2).tolist(), support=q['id'], support_cat=q['cat'], dist=round(float(dd[j]), 2), arm_len=round(Lf, 2), cover=round(float(cov), 2), n_tl=int(len(g)))
            if covered:
                item['how'] = 'arm_modelled'; item['by'] = covered; rep['ok'].append(item); continue
            item['cls'] = 'lamp_as_signal' if 'lamp' in q['cat'] or 'street light' in q['cat'] else 'arm_missing'
            item['_g'] = g; item['_u'] = u; item['_q'] = q
            rep['hits'].append(item)

    by = {}
    for it in rep['hits']:
        by.setdefault(it['support'], []).append(it)
    fixed = []
    if not detect_only:
        ids = {o['id']: o for o in s['objects']}
        sg = SceneGround(s)
        for sid, its in by.items():
            q = its[0]['_q']
            if sid in ids:
                o = ids[sid]
            else:
                o = dict(id=sid, category='pole', kind='static', boxes=[dict(frame=-1, center=[0, 0, 0], size=[.3, .3, 6], R=np.eye(3).tolist())])
                s['objects'].append(o); ids[sid] = o
            G = np.vstack([it['_g'] for it in its])
            u = np.mean([it['_u'] for it in its], 0); u /= np.linalg.norm(u)
            along = (G[:, :2] - q['xy']) @ u
            gz = sg.z(*q['xy']); gz = q['g'] if gz is None else gz
            hz = G[:, 2]
            arm_z = float(np.percentile(hz, 90)) + 0.15
            Lf = float(np.percentile(along, 97)) + 0.4

            a_sorted = np.sort(along[along > 0.8])
            cuts = [0] + [i + 1 for i in range(len(a_sorted) - 1) if a_sorted[i + 1] - a_sorted[i] > 1.2] + [len(a_sorted)]
            hg = [a_sorted[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] >= 3]
            hg = sorted(hg, key=len, reverse=True)[:3] or [a_sorted]

            nrm = np.array([-u[1], u[0]])
            side = np.sign(np.median((cams[:, :2] - q['xy']) @ nrm)) or 1.0
            face = nrm * side
            yaw = math.atan2(face[1], face[0]); Rh = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
            ya = math.atan2(u[1], u[0]); Ra = [[math.cos(ya), -math.sin(ya), 0], [math.sin(ya), math.cos(ya), 0], [0, 0, 1]]
            if q.get('vm'):

                vc, ve = np.asarray(q['vm'][0]), np.asarray(q['vm'][1])
                z0 = float(vc[2] - ve[2] / 2); z1 = max(float(vc[2] + ve[2] / 2), arm_z + 0.3)
                pdx, pdy = float(max(ve[0], 0.2)), float(max(ve[1], 0.2)); pshape = 'cyl' if q['vm'][2] == 'cyl' else 'box'
            else:
                z0 = gz - 0.05; z1 = arm_z + 0.3; pdx = pdy = 0.3; pshape = 'cyl'
            parts = [dict(shape=pshape, axis=2, center=[float(q['xy'][0]), float(q['xy'][1]), (z0 + z1) / 2], size=[pdx, pdy, z1 - z0], R=np.eye(3).tolist(), rgb=POLE_RGB, role='pole'),
                     dict(shape='box', center=[*(q['xy'] + u * Lf / 2).tolist(), arm_z], size=[Lf, 0.18, 0.18], R=Ra, rgb=POLE_RGB, role='arm')]
            heads = []
            for a in hg:
                t = float(np.median(a)); hh = 1.0
                c = q['xy'] + u * t
                parts.append(dict(shape='box', center=[float(c[0]), float(c[1]), arm_z - 0.09 - hh / 2], size=[0.35, 0.35, hh], R=Rh, rgb=HEAD_RGB, role='head'))
                heads.append(round(t, 2))
            b = o['boxes'][0]
            allv = []
            for p in parts:
                c = np.asarray(p['center']); sz = np.asarray(p['size']); Rm = np.asarray(p['R'])
                for sx in (-.5, .5):
                    for sy in (-.5, .5):
                        for sz_ in (-.5, .5):
                            allv.append(c + Rm @ (np.array([sx, sy, sz_]) * sz))
            allv = np.array(allv); lo, hi = allv.min(0), allv.max(0)
            old = dict(category=o.get('category'), boxes=copy.deepcopy(o.get('boxes')), parts=copy.deepcopy(o.get('parts')))
            o['category'] = 'traffic light'
            o['boxes'] = [dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())]
            o['parts'] = parts
            o['provenance'] = f"m_signal_mast: LiDAR traffic_light head groups + elevated arm returns (cover {max(it['cover'] for it in its):.2f}); was {old['category']}"
            o.setdefault('gs_fix', []).append(dict(module='m_signal_mast', was=old['category'], arm_len=round(Lf, 2), arm_z_above_ground=round(arm_z - gz, 2), heads_along=heads))

            A0 = q['xy']; A1 = q['xy'] + u * Lf; newseg = LineString([A0, A1])
            gone = []
            for m in hm:
                if m['id'] == sid or m['id'] not in ids:
                    continue
                v = m['b'] - m['a']; v = v / (np.linalg.norm(v) + 1e-9)
                if abs(float(v @ u)) > 0.85 and LineString([m['a'], m['b']]).distance(newseg) < 2.5 and abs(m['z'] - arm_z) < 2.0\
                        and any(w in cat(ids[m['id']]) for w in ('arm', 'crossarm', 'mast')):
                    gone.append(m['id'])
            for oo in s['objects']:
                if oo['id'] in gone or oo['id'] == sid or 'head' not in cat(oo):
                    continue
                c = np.asarray(oo['boxes'][0]['center'], float)
                if newseg.distance(Point(*c[:2])) < 1.5 and abs(c[2] - arm_z) < 2.5:
                    gone.append(oo['id'])
            garm = [m for m in hm if m['id'] in gone]
            for rid in rep['support_in_road']:
                if rid in ids and rid != sid and any(LineString([m['a'], m['b']]).distance(Point(*ids[rid]['boxes'][0]['center'][:2])) < 2.5 for m in garm):
                    gone.append(rid)
            gone = sorted(set(gone))
            rep.setdefault('absorbed', []).extend(copy.deepcopy([ids[g] for g in gone]))
            s['objects'] = [oo for oo in s['objects'] if oo['id'] not in gone]
            for g_ in gone:
                ids.pop(g_, None)
            hm = [m for m in hm if m['id'] not in gone]
            fixed.append(dict(absorbed=gone, support=sid, was=old['category'], arm_len=round(Lf, 2), arm_h=round(arm_z - gz, 2), heads=len(heads), cls=its[0]['cls'],
                              mark=[[float(v) for v in (q['xy'] + u * Lf / 2)] + [arm_z]]))
    for it in rep['hits']:
        for k in ('_g', '_u', '_q'):
            it.pop(k, None)
    rep['fixed'] = fixed; rep['n_hits'] = len(rep['hits']); rep['n_assemblies'] = len(by)
    json.dump(rep, open(outp + '.report.json', 'w'), indent=1)
    if not detect_only:
        json.dump(s, open(outp, 'w'))
    return rep

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp'); ap.add_argument('--key'); ap.add_argument('--out'); ap.add_argument('--detect', action='store_true')
    a, _unk = ap.parse_known_args(); import os; os.makedirs(a.out, exist_ok=True)
    r = run(a.inp, a.key, a.out + "/scene.json", a.detect)
    print(json.dumps({k: v for k, v in r.items() if k not in ('hits', 'ok', 'fixed')}), json.dumps([(h['support'], h['cls'], h['dist'], h['cover']) for h in r['hits']]))
