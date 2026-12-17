#!/usr/bin/env python
"""SMALLOBJ lane module (defect class 'missing small objects': cones / water barriers drawn as white boxes / signs).
DS inputs only: the DS scene + dataset GT annotation boxes (objects_gt_360.json from the DS mv cache, same file the RIDER lane reads).
Templates = gold template TYPES (object_tmpl/obj_templates.py furniture_parts / sign_parts); no gold scene data is read.
 R  re-template: barrier objects drawn as one plain box (static parts or dynamic lparts) -> furniture.barrier_water template
    (same geometry rule as gold replace_objects: template +x = box long axis, foot = box bottom).
 C  add: static GT traffic cones not in the scene (side-camera-only GT, in_orig_gt False) -> furniture.cone template.
 B  add: static GT barriers not in the scene -> furniture.barrier_water template.
 S  add (Waymo): static GT sign boxes with no scene sign / pole / light within 0.8 m -> rect sign panel (gold sign_parts) facing the
    GT box thin axis; a post down to the ground for the lowest panel of a stack when it hangs > 0.3 m and no pole is within 0.6 m.
Dedupe: id match (nuScenes token) or any scene object of the same family within 0.5 m (cone/barrier) / 0.8 m (sign).
Foot: GT box bottom, snapped to the scene ground (tree_check._Ground) when within 0.6 m; skipped if no ground and |dz| unknown.
  python m_smallobj_ds.py --in SCENE --key KEY --out DIR [--mv MVROOT] [--only R,C,B,S] -> DIR/scene.json, DIR/m_smallobj_log.json"""
import argparse, copy, json, math, os, sys
import numpy as np
P_ = os.environ["V2B_PROJ"]
sys.path.insert(0, f'{P_}/code/blockout_gold/gold_seqrun_v20/object_tmpl')
sys.path.insert(0, f'{P_}/code/blockout_gold/gold_seqrun_v20/v2far/hd')
import obj_templates as OT
import tree_check as TCK
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
MV_DEF = [f'{D}/g4/val64/mvcache', f'{P_}/labels/_multiview_v24']


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def yaw_of(R):
    R = np.asarray(R, float); return math.atan2(R[1, 0], R[0, 0])


def world(parts, c, R):
    out = []
    for p in parts:
        q = dict(p); q['center'] = (np.asarray(c, float) + R @ np.asarray(p['center'], float)).tolist()
        q['R'] = (R @ np.asarray(p['R'], float)).tolist(); out.append(q)
    return out


def furn(sub, size, R):
    """template parts in the box frame (origin = box centre); +x of the template = longest horizontal box axis"""
    s = np.asarray(size, float); L, W, H = s
    yaw = 0.0
    if W > L:
        L, W = W, L; yaw = math.pi / 2
    P = OT.furniture_parts(sub, float(L), float(W), float(H))
    P = [dict(p, center=[p['center'][0], p['center'][1], p['center'][2] - H / 2]) for p in P]
    return world(P, np.zeros(3), Rz(yaw))


def mid(track):
    t = track[len(track) // 2]; return np.asarray(t['center'], float), np.asarray(t['size'], float), np.asarray(t['R'], float)


def static_center(o):
    """median centre over the track (static objects jitter a few cm)"""
    C = np.array([t['center'] for t in o['track']], float); c, s, R = mid(o['track'])
    return np.median(C, 0), s, R


def obj_center(o):
    b = o['boxes'][len(o['boxes']) // 2]; return np.asarray(b['center'], float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--mv', default=None); ap.add_argument('--only', default='R,C,B,S'); a = ap.parse_args()
    only = set(a.only.split(','))
    sc = json.load(open(a.inp)); orig = copy.deepcopy(sc); objs = sc['objects']
    ds, clip = a.key.split('_', 1)
    gp = None
    for r in ([a.mv] if a.mv else []) + [os.environ.get('MV_ROOT')] + MV_DEF:
        if r and os.path.exists(f'{r}/{ds}/{clip}/objects_gt_360.json'):
            gp = f'{r}/{ds}/{clip}/objects_gt_360.json'; break
    gt = json.load(open(gp))['objects'] if gp else []
    G = TCK._Ground(sc)
    log = dict(key=a.key, inp=a.inp, gt=gp, rule=__doc__, fixes=[])
    cat = lambda o: str(o.get('category', '')).lower()
    # ---- R: plain-box barriers -> water barrier template
    if 'R' in only:
        for o in objs:
            if cat(o) != 'barrier' or 'obj_tmpl' in o:
                continue
            if o.get('lparts') is not None:
                lp = o['lparts']
                if len(lp) != 1 or lp[0].get('shape', 'box') != 'box':
                    continue
                o['lparts'] = furn('barrier_water', o['lparts_size'], None)
                o['obj_tmpl'] = dict(version='smallobj_v27', family='furniture', items=[dict(item=o['id'], template='furniture.barrier_water', how='class_gt')])
                log['fixes'].append(dict(id=o['id'], action='R', mode='lparts'))
            else:
                ps = o.get('parts') or []
                if len(ps) > 1 or (ps and ps[0].get('shape', 'box') != 'box') or len(o['boxes']) != 1 or o['boxes'][0]['frame'] != -1:
                    continue
                b = o['boxes'][0]; c = np.asarray(b['center'], float); R = np.asarray(b['R'], float); s = b['size']
                if ps:
                    c = np.asarray(ps[0]['center'], float); R = np.asarray(ps[0]['R'], float); s = ps[0]['size']
                o['parts'] = world(furn('barrier_water', s, None), c, Rz(yaw_of(R)))
                o['obj_tmpl'] = dict(version='smallobj_v27', family='furniture', items=[dict(item=o['id'], template='furniture.barrier_water', how='class_gt')])
                log['fixes'].append(dict(id=o['id'], action='R', mode='parts'))
        # cones drawn without the template colour / base (one bare cone part, no rgb) -> gold cone template at the same box
        for o in objs:
            if cat(o) not in ('traffic_cone', 'traffic cone', 'cone') or 'obj_tmpl' in o or o.get('lparts') is not None:
                continue
            ps = o.get('parts') or []
            if len(ps) > 1 or (ps and ps[0].get('rgb')) or len(o['boxes']) != 1 or o['boxes'][0]['frame'] != -1:
                continue
            b = o['boxes'][0]; c = np.asarray(b['center'], float); s = np.asarray(b['size'], float)
            P = world(furn('cone', s, None), c, Rz(yaw_of(ps[0]['R'] if ps else b['R'])))
            th, vol, nr = OT.check_parts(P)
            if vol < 2.0 or th < OT.MIN_T - 1e-6:
                continue
            o['parts'] = P
            o['obj_tmpl'] = dict(version='smallobj_v27', family='furniture', items=[dict(item=o['id'], template='furniture.cone', how='class_gt')])
            log['fixes'].append(dict(id=o['id'], action='R', mode='cone'))
    # ---- P: short pole entities (bollards: 0.5..1.6 m tall, <= 0.6 m across, foot on the ground) drawn as a plain box / glyph -> gold
    #      furniture.bollard template;  V: a small residual shrub (veg_residual*, <= 1.6 m) whose centre lies within 0.8 m of such a
    #      bollard is the bollard's own returns read as vegetation -> removed (it hides the bollards)
    boll = []
    if 'P' in only:
        for o in objs:
            if cat(o) not in ('pole', 'bollard') or 'obj_tmpl' in o or o.get('lparts') is not None or len(o.get('boxes', [])) != 1 or o['boxes'][0]['frame'] != -1:
                continue
            ps = o.get('parts') or []
            if len(ps) > 1:
                continue
            b = o['boxes'][0]; c = np.asarray(b['center'], float); s = np.asarray(b['size'], float)
            if not (0.5 <= s[2] <= 1.6 and max(s[0], s[1]) <= 0.6):
                continue
            zg = G.z(float(c[0]), float(c[1])); zb = c[2] - s[2] / 2
            if zg is None or abs(zb - zg) > 0.3:
                continue
            dd = float(np.clip(min(s[0], s[1]), 0.2, 0.3)); H_ = float(c[2] + s[2] / 2 - zg)   # dd >= 0.2: template cap >= 2 L (gold fragment guard); H_ = float(c[2] + s[2] / 2 - zg)
            P = world(OT.furniture_parts('bollard', dd, dd, H_), np.array([c[0], c[1], zg]), np.eye(3))
            th, vol, nr = OT.check_parts(P)
            if vol < 2.0 or th < OT.MIN_T - 1e-6:
                continue
            o['parts'] = P
            o['obj_tmpl'] = dict(version='smallobj_v27', family='furniture', items=[dict(item=o['id'], template='furniture.bollard', how='size_class')])
            boll.append(c); log['fixes'].append(dict(id=o['id'], action='P', h=round(H_, 2), d=round(dd, 2)))
    drop = set()
    if 'V' in only and boll:
        Bc = np.array(boll)
        for i, o in enumerate(objs):
            if cat(o) != 'shrub' or not str(o.get('id', '')).startswith('veg_residual') or len(o.get('boxes', [])) != 1:
                continue
            b = o['boxes'][0]; c = np.asarray(b['center'], float)
            if b['size'][2] <= 1.6 and float(np.hypot(Bc[:, 0] - c[0], Bc[:, 1] - c[1]).min()) < 0.8:
                drop.add(i); log['fixes'].append(dict(id=o['id'], action='V'))
    # ---- existing ids / positions
    ids = set()
    for o in objs:
        ids.add(str(o['id']).split(':', 1)[-1]); ids.add(str(o.get('v03_entity', '')).split(':', 1)[-1])
    fam_pos = {'cone': [], 'barrier': [], 'sign': [], 'pole': []}
    for o in objs:
        if 'boxes' not in o:
            continue
        c = cat(o)
        f = {'traffic_cone': 'cone', 'traffic cone': 'cone', 'barrier': 'barrier', 'sign': 'sign', 'traffic sign': 'sign',
             'pole': 'pole', 'traffic light': 'pole', 'street light': 'pole', 'streetlight': 'pole'}.get(c)
        if f:
            fam_pos[f].append(obj_center(o))
    fam_pos = {k: (np.array(v) if v else np.zeros((0, 3))) for k, v in fam_pos.items()}

    def near(f, c, r):
        A = fam_pos[f]
        return len(A) and float(np.hypot(A[:, 0] - c[0], A[:, 1] - c[1]).min()) < r

    def foot(c, s):
        zb = c[2] - s[2] / 2; zg = G.z(float(c[0]), float(c[1]))
        if zg is not None and abs(zg - zb) < 0.6:
            return zg, 'ground'
        return zb, 'gt_box'
    added = []
    MAP = {'movable_object.trafficcone': ('C', 'traffic_cone', 'cone'), 'movable_object.barrier': ('B', 'barrier', 'barrier_water')}
    for g in gt:
        cl = g.get('cls'); st = g.get('static')
        if cl in MAP and st and MAP[cl][0] in only:
            act, cat_out, sub = MAP[cl]
            if str(g.get('src_id')) in ids:
                continue
            c, s, R = static_center(g)
            fk = 'cone' if act == 'C' else 'barrier'
            if near(fk, c, 0.5):
                continue
            zf, how = foot(c, s)
            cc = np.array([c[0], c[1], zf + s[2] / 2])
            P = world(furn(sub, s, None), cc, Rz(yaw_of(R)))
            th, vol, nr = OT.check_parts(P)
            if vol < 2.0 or th < OT.MIN_T - 1e-6:
                log['fixes'].append(dict(id=g.get('src_id'), action=act, skipped='template_too_small')); continue
            o = dict(id=f'smallobj:{g.get("src_id")}', category=cat_out, kind='static',
                     boxes=[dict(frame=-1, center=cc.tolist(), size=s.tolist(), R=Rz(yaw_of(R)).tolist())], parts=P, src='smallobj_gt',
                     provenance=f'observed: dataset GT annotation box ({cl}, side-camera-only track, {len(g["track"])} frames); foot {how}; gold template furniture.{sub}',
                     obj_tmpl=dict(version='smallobj_v27', family='furniture', items=[dict(item=str(g.get('src_id')), template=f'furniture.{sub}', how='class_gt')]))
            added.append(o); fam_pos[fk] = np.vstack([fam_pos[fk], cc[None]])
            log['fixes'].append(dict(id=o['id'], action=act, center=np.round(cc, 2).tolist(), foot=how))
    # ---- S: Waymo GT signs
    if 'S' in only:
        sg = []
        for g in gt:
            if g.get('cls') != 'sign' or not g.get('static'):
                continue
            c, s, R = static_center(g)
            if near('sign', c, 0.8):
                continue
            sg.append((g, c, s, R))
        # stacks: same xy within 0.4 m -> one post (lowest panel)
        used = set()
        for i, (g, c, s, R) in enumerate(sg):
            if near('pole', c, 0.6):           # mounted on an existing pole / light / sign post -> panel only
                post = None
            else:
                stack = [j for j, (_, c2, _, _) in enumerate(sg) if np.hypot(*(c2[:2] - c[:2])) < 0.4]
                low = min(stack, key=lambda j: sg[j][1][2])
                post = 'own' if low == i else None
            Rs = np.asarray(R, float)
            # thin axis of the GT box -> panel normal (Waymo sign box: x = thin)
            ax = int(np.argmin(s)); nrm = Rs[:, ax]; nh = np.array([nrm[0], nrm[1], 0.0])
            if np.linalg.norm(nh) < 1e-6:
                continue
            nh /= np.linalg.norm(nh); Rw = np.stack([nh, np.cross([0, 0, 1.0], nh), [0, 0, 1.0]], 1)
            other = [k for k in range(3) if k != ax]; w, h = float(s[other[0]]), float(s[other[1]])
            if abs(Rs[2, other[0]]) > abs(Rs[2, other[1]]):
                w, h = h, w
            pole = None; how = 'panel_only'
            if post:
                zg = G.z(float(c[0]), float(c[1]))
                if zg is None:
                    log['fixes'].append(dict(id=g.get('src_id'), action='S', skipped='no_ground_for_post')); continue
                down = float(c[2] - zg)
                if down - h / 2 > 0.3:
                    top = max(sg[j][1][2] for j in stack)          # the post carries every panel of the stack
                    pole = dict(down=down, d=0.08, up=float(top - c[2])); how = 'panel+post'
            P = world(OT.sign_parts('rect', max(w, 0.2), max(h, 0.2), float(np.clip(s[ax], OT.MIN_T, 0.15)), 'white', pole=pole), c, Rw)
            th, vol, nr = OT.check_parts(P)
            if vol < 2.0 or th < OT.MIN_T - 1e-6:
                log['fixes'].append(dict(id=g.get('src_id'), action='S', skipped='template_too_small')); continue
            Cn = np.vstack([OT.part_corners(p) for p in P]); lo, hi = Cn.min(0), Cn.max(0)
            o = dict(id=f'smallobj:{g.get("src_id")}', category='sign', kind='static',
                     boxes=[dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())], parts=P, src='smallobj_gt',
                     provenance=f'observed: dataset GT sign box (side-camera-only); {how}; gold template sign.rect',
                     obj_tmpl=dict(version='smallobj_v27', family='sign', items=[dict(item=str(g.get('src_id')), template='sign.rect', how='class_gt')]))
            added.append(o); used.add(i)
            log['fixes'].append(dict(id=o['id'], action='S', center=np.round(c, 2).tolist(), how=how))
        for i in used:
            fam_pos['sign'] = np.vstack([fam_pos['sign'], sg[i][1][None]])
    keep = [o for i, o in enumerate(objs) if i not in drop]; o0s = [o for i, o in enumerate(orig['objects']) if i not in drop]
    objs[:] = keep; objs.extend(added)
    # guards: untouched objects byte-identical
    for o0, o1 in zip(o0s, objs):
        if 'obj_tmpl' not in o1 or 'obj_tmpl' in o0:
            assert o0 == o1, o0.get('id')
        else:
            assert o0['boxes'] == o1['boxes']
    sc.setdefault('converted_from', {})['smallobj'] = f'smallobj_v27 (m_smallobj_ds.py; base {a.inp})'
    os.makedirs(a.out, exist_ok=True)
    json.dump(sc, open(f'{a.out}/scene.json.tmp', 'w')); os.replace(f'{a.out}/scene.json.tmp', f'{a.out}/scene.json')
    from collections import Counter
    log['n_fix'] = sum(1 for f in log['fixes'] if 'skipped' not in f)
    log['by_action'] = dict(Counter(f['action'] for f in log['fixes'] if 'skipped' not in f))
    json.dump(log, open(f'{a.out}/m_smallobj_log.json', 'w'), indent=1, default=float)
    print(a.key, 'n_fix', log['n_fix'], log['by_action'])


if __name__ == '__main__':
    main()
