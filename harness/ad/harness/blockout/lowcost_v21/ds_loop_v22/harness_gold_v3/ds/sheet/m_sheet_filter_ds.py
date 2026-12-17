

import argparse, json, os, sys, numpy as np
sys.path.insert(1, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds"))
import m_ground_rebuild_ds as RB
from shapely.geometry import MultiPoint, Polygon
from shapely import STRtree
ADJ = 1.0; SUP = 0.3; FAT = 1.0; SMALL = 1.0; LOW = 1.5; MOUNT = {'sign', 'sign board', 'traffic light', 'traffic_light', 'street lamp', 'lamp head', 'signal head', 'other_object', 'metal arm', 'cabinet', 'utility cabinet'}; RAIL_MAX = 2.0; RAIL_LO, RAIL_HI = 1.0, 1.2; POST = 2.0; PW = 0.08; RW = 0.06
def fp(o):
    if o.get('poly'):
        P = np.asarray(o['poly'], float); return Polygon(P[:, :2]).buffer(0)
    pts = []
    for b in (o.get('parts') or o.get('boxes') or []):
        c = np.array(b['center']); s = np.array(b['size']) / 2; R = np.array(b.get('R', np.eye(3)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append((c + R @ (s * [sx, sy, 0]))[:2])
    return MultiPoint([tuple(p) for p in pts]).convex_hull if len(pts) >= 3 else None
def minw(o):
    g = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0); q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]
    return float(min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])))
GZ = [None]
def ground_z(x, y, fallback):

    import shapely
    if GZ[0] is None: return fallback
    caps, tree, zf = GZ[0]; best = -np.inf
    for j in tree.query(shapely.Point(x, y)):
        if caps[j][1].contains(shapely.Point(x, y)):
            if j not in zf: zf[j] = RB.zfun_orig(caps[j][0])
            best = max(best, float(zf[j](np.array([[x, y]]))[0]))
    return best if np.isfinite(best) else fallback
def bot(o):
    zs = [b['center'][2] - b['size'][2] / 2 for b in (o.get('parts') or o.get('boxes') or [])]
    return float(min(zs)) if zs else 0.0
def shift(o, dz):
    q = json.loads(json.dumps(o))
    for k in ('parts', 'boxes'):
        for b in q.get(k) or []: b['center'][2] = round(b['center'][2] + dz, 4)
    q.setdefault('provenance', None); q['g17_landed_dz'] = round(dz, 3); return q
def box(c, size, yaw):
    ca, sa = np.cos(yaw), np.sin(yaw)
    return dict(shape='box', center=[round(float(x), 4) for x in c], size=[round(float(x), 4) for x in size], R=[[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
def railing(o):
    P = np.asarray(o['poly'], float); g = Polygon(P[:, :2]).buffer(0)
    q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = q[1] - q[0], q[2] - q[1]
    if np.linalg.norm(e1) >= np.linalg.norm(e2): a, b = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
    else: a, b = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2
    L = float(np.linalg.norm(b - a)); yaw = float(np.arctan2(*(b - a)[::-1])); z0 = float(np.median(P[:, 2]))
    h = float(np.clip(o.get('height') or RAIL_HI, RAIL_LO, RAIL_HI)); n = max(1, int(np.ceil(L / POST)))
    parts = []; zs = []
    for i in range(n + 1):
        p = a + (b - a) * i / n; zp = ground_z(p[0], p[1], z0); zs.append(zp); parts.append(box([p[0], p[1], zp + h / 2], [PW, PW, h], yaw))
    m = (a + b) / 2; z0 = float(np.median(zs))
    for zr in (h - RW / 2, h * 0.5):
        parts.append(box([m[0], m[1], z0 + zr], [L, RW, RW], yaw))
    return dict(id=f"{o['id']}~rail", category='railing', kind='static',
                boxes=[dict(frame=-1, **{k: v for k, v in box([m[0], m[1], z0 + h / 2], [L, PW, h], yaw).items() if k != 'shape'})],
                parts=parts, provenance=dict(src='m_sheet_filter_ds: depth-less sheet not against a building -> railing template', from_id=o['id'],
                                             from_prov=str(o.get('provenance'))[:120], height_measured=o.get('height'), height_used=h))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='rail'); a = ap.parse_args()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    GB = {'road', 'sidewalk', 'terrain', 'curb', 'parking', 'ground', 'walkway'}
    caps = [(np.asarray(o['poly'], float), Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)) for o in s['objects']
            if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and str(o.get('category', '')).lower() in GB and len(o['poly']) >= 3]
    if caps: GZ[0] = (caps, STRtree([c[1] for c in caps]), {})
    B = [g for g in (fp(o) for o in s['objects'] if o.get('category') == 'building') if g is not None and not g.is_empty]
    T = STRtree(B) if B else None; out = []; rem = []; conv = []
    MO = [o for o in s['objects'] if str(o.get('category', '')).lower() in MOUNT and fp(o) is not None and not fp(o).is_empty]
    MF = [fp(o) for o in MO]; land = {}
    M = STRtree(MF) if MF else None; nsup = [0]
    for o in s['objects']:
        fat = o.get('category') == 'wall' and o.get('poly') and 'stop-plane' in str(o.get('provenance', '')) and minw(o) > FAT
        if o.get('category') == 'wall' and o.get('poly') and ('sheet' in str(o.get('depth_src', '')) or fat):
            g = fp(o)
            near = T is not None and g is not None and any(B[j].distance(g) <= ADJ for j in T.query(g.buffer(ADJ)))
            if not near and g is not None and M is not None and any(MF[j].distance(g) <= SUP for j in M.query(g.buffer(SUP))):
                carried = [j for j in M.query(g.buffer(SUP)) if MF[j].distance(g) <= SUP]

                if fat and all(MF[j].area < SMALL and bot(MO[j]) - ground_z(*MF[j].centroid.coords[0], bot(MO[j])) < LOW for j in carried):
                    for j in carried: land[id(MO[j])] = ground_z(*MF[j].centroid.coords[0], bot(MO[j])) - bot(MO[j])
                else:
                    near = True; nsup[0] += 1
            if not near:
                if a.mode == 'rail' and not fat and (o.get('height') or 0) <= RAIL_MAX:
                    out.append(railing(o)); conv.append(o['id'])
                else:
                    rem.append(dict(id=o['id'], h=o.get('height')))
                continue
        out.append(o)
    out = [shift(o, land[id(o)]) if id(o) in land else o for o in out]
    s['objects'] = out
    log = dict(landed=len(land), module='m_sheet_filter_ds', mode=a.mode, kept_supporting=nsup[0], removed=len(rem), to_railing=len(conv), rem=rem, conv=conv)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_sheet_filter_log.json', 'w'), indent=1)
    print(json.dumps(dict(module='m_sheet_filter_ds', mode=a.mode, removed=len(rem), to_railing=len(conv))))
if __name__ == '__main__':
    main()
