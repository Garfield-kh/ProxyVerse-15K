

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, json, os, re, sys
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/pole'))
import m_pole_ds as MP
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/fill'))
import m_fill_ds as F
from shapely.geometry import Point, box
from shapely import affinity
VEG = re.compile(r'shrub|bush|hedge|veg|plant|grass|flower', re.I)
TREE = re.compile(r'tree|palm', re.I)
FLAT_HW, HW_FIX, ROAD_D, MIN_A, MIN_W = 0.3, 0.45, 0.3, 0.5, 0.6

def fp(c, s, R, shape):
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    e = box(-s[0] / 2, -s[1] / 2, s[0] / 2, s[1] / 2) if shape == 'box' else affinity.scale(Point(0, 0).buffer(1.0, 24), s[0] / 2, s[1] / 2)
    return affinity.translate(affinity.rotate(e, yaw, use_radians=True), c[0], c[1])

def depth(g, DR):
    if DR is None or not g.intersects(DR):
        return 0.0
    ov = g.intersection(DR); off = g.difference(DR)
    if ov.area <= 0.05:
        return 0.0
    return float(ov.hausdorff_distance(off.boundary)) if not off.is_empty else 99.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args()
    S = json.load(open(a.inp)); C = MP.Ctx(S, a.key); DR = C.drive
    log = dict(module='m_shrub_fit_ds', key=a.key, fixed=[], removed=[])
    keep = []
    for o in S['objects']:
        cat = str(o.get('category', ''))
        if str(o.get('kind', '')).lower() == 'dynamic' or not VEG.search(cat) or TREE.search(cat) or 'poly' in o:
            keep.append(o); continue
        drop = False; o2 = copy.deepcopy(o); ch = []
        for p in o2.get('parts') or []:
            if p.get('shape') not in ('ell', 'box'):
                continue
            c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
            g = fp(c, s, R, p.get('shape')); d0 = depth(g, DR)
            if d0 > ROAD_D:
                off = g.difference(DR)
                if off.area < MIN_A:
                    drop = True; ch.append(dict(part=p.get('name'), why=f'on the carriageway (off-road {off.area:.2f} m2)')); break
                g0 = float(C.ground(c[None, :2])[0]); b0 = min(c[2] - s[2] / 2 - g0, 0.0)
                q = off.centroid; c[:2] = [q.x, q.y]; k = 1.0
                c[2] = float(C.ground(c[None, :2])[0]) + b0 - 0.05 + s[2] / 2
                while k > 0.2 and depth(fp(c, s * [k, k, 1], R, p.get('shape')), DR) > ROAD_D:
                    k *= 0.9
                if k <= 0.2 or max(s[0], s[1]) * k < MIN_W:
                    drop = True; ch.append(dict(part=p.get('name'), why='no room off the carriageway')); break
                s = s * [k, k, 1]; ch.append(dict(part=p.get('name'), road_depth=round(d0, 2), scale=round(k, 2)))
            w = max(s[0], s[1])
            if s[2] / max(w, 1e-6) < FLAT_HW:
                k = max(s[2] / HW_FIX / w, MIN_W / w); s = s * [k, k, 1]; ch.append(dict(part=p.get('name'), flat_hw=round(s[2] / w / k, 2), scale=round(k, 2)))
            if ch:
                gz = F.ground_slab(S, C, c[:2])
                if gz is not None:
                    c[2] = float(gz) - 0.05 + s[2] / 2
                p['center'] = c.tolist(); p['size'] = s.tolist()
        if drop:
            log['removed'].append(dict(id=o.get('id'), ch=ch)); continue
        if ch:
            if o2.get('boxes'):
                allc = np.array([MP.corners(p) for p in o2['parts']]).reshape(-1, 3); lo, hi = allc.min(0), allc.max(0)
                for b in o2['boxes']:
                    b['center'] = ((lo + hi) / 2).tolist(); b['size'] = (hi - lo).tolist(); b['R'] = np.eye(3).tolist()
            o2.setdefault('provenance', {})
            if isinstance(o2['provenance'], dict):
                o2['provenance']['shrub_fit'] = 'm_shrub_fit_ds: kept off the carriageway / template h/w'
            log['fixed'].append(dict(id=o.get('id'), ch=ch))
        keep.append(o2 if ch else o)

    old = {}
    for o in S['objects']:
        if o.get('id') in {x['id'] for x in log['fixed']} | {x['id'] for x in log['removed']}:
            allc = np.array([MP.corners(p) for p in o['parts']]).reshape(-1, 3); old[o['id']] = (allc.min(0), allc.max(0))
    for o in keep:
        c = str(o.get('category', ''))
        if o.get('id') in old or str(o.get('kind', '')).lower() == 'dynamic' or VEG.search(c) or TREE.search(c) or 'poly' in o or not o.get('parts'):
            continue
        allc = np.array([MP.corners(p) for p in o['parts']]).reshape(-1, 3); lo, hi = allc.min(0), allc.max(0)
        if not any((lo <= h2 + 0.1).all() and (hi >= l2 - 0.1).all() for l2, h2 in old.values()):
            continue
        xy = (lo[:2] + hi[:2]) / 2; gz = F.ground_slab(S, C, xy)
        if gz is None or lo[2] - gz <= 0.2:
            continue
        pl = min(o['parts'], key=lambda p: float(np.asarray(MP.corners(p))[:, 2].min()))
        if pl.get('shape') not in ('box', 'cyl', 'cylinder'):
            continue
        z0 = float(np.asarray(MP.corners(pl))[:, 2].min()); z1 = float(np.asarray(MP.corners(pl))[:, 2].max()); nz0 = float(gz) - 0.05
        cc = list(map(float, pl['center'])); ss = list(map(float, pl['size'])); cc[2] = (nz0 + z1) / 2; ss[2] = z1 - nz0
        pl['center'] = cc; pl['size'] = ss
        if o.get('boxes'):
            allc = np.array([MP.corners(p) for p in o['parts']]).reshape(-1, 3); l3, h3 = allc.min(0), allc.max(0)
            for bx in o['boxes']:
                bx['center'] = ((l3 + h3) / 2).tolist(); bx['size'] = (h3 - l3).tolist(); bx['R'] = np.eye(3).tolist()
        log.setdefault('grounded', []).append(dict(id=o.get('id'), lift=round(z0 - float(gz), 2)))
    S['objects'] = keep
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(a.out + '/scene.json.tmp', 'w')); os.replace(a.out + '/scene.json.tmp', a.out + '/scene.json')
    json.dump(log, open(a.out + '/shrub_log.json', 'w'), indent=1)
    print(json.dumps(dict(key=a.key, fixed=len(log['fixed']), removed=len(log['removed']))))

if __name__ == '__main__':
    main()
