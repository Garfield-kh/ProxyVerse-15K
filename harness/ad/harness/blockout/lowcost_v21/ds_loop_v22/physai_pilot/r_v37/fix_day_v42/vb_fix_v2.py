#!/usr/bin/env python3
"""vb_fix_v2.py: v1 + per-frame photo car protection. v1 used the car-category fraction over the whole segment, so nearby large white vehicles (RV/truck) recognized by photo segmentation as building/wall were wrongly deleted (n5f5804e6 RV, nd21f5271 truck).
 v2: check per frame before deleting: sampled frames where the car category at the same photo position >= VB_KF(0.5) with cumulative pixels >= VB_KEEPPX(1000) -> the car really appeared in the photos, do not delete: class B becomes a no-op (keep_photo_car); class A goes to "move out, leave unchanged if it cannot move".)
vb_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (driving fix, class 1: cars intersecting buildings / cars behind walls showing through)
Diagnosis (checked 555 segments): of 83 cars intersecting a building block by >=20%, 82 already intersected in their boxes before 7_veh -- not caused by 7_veh, the annotated car and the building block simply overlap (building block drawn too large or the car is behind the building / in a yard),
  so "revert to the box before 7_veh" is useless and not done.
Detection (stationary cars with a box and parts; dynamic cars are not checked):
 A intersecting building: the horizontal projection of the car box intersects the building block footprint by >= VB_OV(0.2) (vertical ranges must also intersect).
 B showing behind a wall (only when VB_B=1): not intersecting, but visible in the image (z-buffer nearest face, cumulative >= VB_BPX pixels, >=2 frames), while the same position in the photo is almost never a car (car category <10%) and >=60% building/wall/fence -> in reality this car is hidden behind a wall.
Photo evidence pv: project the car box alone into the photo camera (every 5 frames, 2-60 m); the fraction of projected pixels where photo segmentation is the car category.
Fix:
 A and pv >= VB_PV(0.3) (the car is visible in the photos) -> translate the whole car out of the building block: 16 directions x 0.25 m steps, take the shortest shift after which intersection with all building blocks is <=1% and no other stationary car is overlapped (<=5%), cap VB_MAXD(3 m); if none found -> leave unchanged, log keep_seen.
 A with low pv (not visible in the photos) -> delete (in reality it is behind or inside the building; drawing it only pokes out of the wall). Too few projected pixels (<VB_MINPX, basically out of frame) -> leave unchanged.
 B -> delete.
Re-check: after the fix recompute the intersection rate of all stationary cars and log the remaining count for class A. Gold segments, nighttime (photo evidence unreliable): byte-identical copy. Write .new then mv; reject output = input."""
import json, os, sys, shutil, math, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import *
OV = float(os.environ.get('VB_OV', 0.2)); PV = float(os.environ.get('VB_PV', 0.3)); MAXD = float(os.environ.get('VB_MAXD', 3.0)); MINPX = int(os.environ.get('VB_MINPX', 300))
BON = os.environ.get('VB_B', '1') == '1'; BPX = int(os.environ.get('VB_BPX', 800))
KF = float(os.environ.get('VB_KF', 0.5)); KEEPPX = int(os.environ.get('VB_KEEPPX', 1000))
W, H = 512, 288
def ov_of(o, B):
    b = o['boxes'][0]; zc = b['center'][2]; return bld_overlap(box_fp(b), zc - 1, zc + 1, B)
def box_corners(b):
    c = np.asarray(b['center'], float); s = np.asarray(b['size'], float) / 2; R = np.asarray(b.get('R') or np.eye(3), float)
    return np.array([c + R @ (np.array([x, y, z]) * s) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
def photo_pv(S, key, o, frames):
    """Project the car box alone (ignoring what occludes it in the scene): photo car-category pixels / projected pixels; return (pv, total pixels, best frame)"""
    import cv2; C = box_corners(o['boxes'][0]); tot = veh = conf = 0; best = (0, None)
    for f in frames:
        Fr = S['frames'][f]; K = np.asarray(Fr['K'], float).copy(); K[:2] *= W / float(S['width']); w2c = np.linalg.inv(np.asarray(Fr['c2w'], float))
        Y = C @ w2c[:3, :3].T + w2c[:3, 3]
        if Y[:, 2].min() < 2 or Y[:, 2].mean() > 60: continue
        uv = np.c_[K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2], K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]]
        if uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H: continue
        sg = load_seg(key, f, W, H)
        if sg is None: continue
        m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(np.round(np.clip(uv, -2000, 3000)).astype(np.int32)), 1); mm = m > 0; n = int(mm.sum())
        if n < 20: continue
        tot += n; nvf = int(np.isin(sg[mm], SEG_VEH).sum()); veh += nvf; conf += n if (nvf >= KF * n and n >= 150) else 0
        if n > best[0]: best = (n, f)
    return (veh / tot if tot else 0.0), tot, best[1], conf
def move_out(o, B, others):
    """Shortest translation that moves the car box out of all building blocks; return (dx, dy) or None"""
    b = o['boxes'][0]; fp0 = box_fp(b); zc = b['center'][2]; cand = []
    from shapely.affinity import translate
    for d in np.arange(0.25, MAXD + 1e-6, 0.25):
        for t in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            dx, dy = d * math.cos(t), d * math.sin(t); fp = translate(fp0, dx, dy)
            if bld_overlap(fp, zc - 1, zc + 1, B)[0] > 0.01: continue
            if any(fp.intersection(q).area > 0.05 * fp.area for q in others): continue
            cand.append((dx, dy))
        if cand: break
    if not cand: return None
    # When several directions work at the same distance, take the one farthest from the building (not hugging the wall)
    def clear(v):
        fp = translate(fp0, *v); return min([fp.distance(p) for _, p, z0, z1 in B if not (zc + 1 < z0 or zc - 1 > z1)] or [9])
    return max(cand, key=clear)
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, tool='vb_fix_v2', params=dict(ov=OV, pv=PV, maxd=MAXD, minpx=MINPX, B=BON, bpx=BPX, kf=KF, keeppx=KEEPPX))
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    S = json.load(open(sin)); B = buildings(S); V = [o for o in S['objects'] if is_static_vehicle(o)]
    if not V: return same('no_static_vehicle')
    ovs = {o['id']: ov_of(o, B) for o in V}; A = [o for o in V if ovs[o['id']][0] >= OV]
    log['n_static'] = len(V); log['n_A'] = len(A)
    if not A and not BON: return same('none')
    sk = skip_reason(key, photo=True)
    if sk: log['A_unfixed'] = [o['id'] for o in A]; return same(sk)
    NF = len(S['frames']); frames = list(range(0, NF, 5)); rows = []; dele = set(); mv = {}; show = []
    for o in A:
        pv, npx, bf, cf = photo_pv(S, key, o, frames); r = dict(id=o['id'], cls='A', ov=round(ovs[o['id']][0], 2), bld=ovs[o['id']][1], pv=round(pv, 2), px=npx, frame=bf, conf=cf)
        if npx < MINPX: r['act'] = 'unseen_keep'
        elif pv >= PV or cf >= KEEPPX:
            others = [box_fp(q['boxes'][0]) for q in V if q is not o and q['id'] not in dele]
            d = move_out(o, B, others)
            if d is None: r['act'] = 'keep_seen'
            else: r['act'] = 'move'; r['d'] = [round(d[0], 2), round(d[1], 2)]; mv[o['id']] = d
        else: r['act'] = 'delete'; dele.add(o['id'])
        if r['act'] in ('move', 'delete') and bf is not None: show.append(bf)
        rows.append(r)
    if BON:
        allo = solid_objs(S); P = prims(allo); vi = {i: o for i, o in enumerate(allo) if is_static_vehicle(o) and ovs.get(o['id'], (0,))[0] < OV}
        acc = {i: np.zeros(5, np.int64) for i in vi}; bestf = {i: (0, None) for i in vi}; isv = np.zeros(len(allo) + 1, bool); isv[list(vi)] = True
        for f in frames:
            sg = load_seg(key, f, W, H)
            if sg is None: continue
            ID, DZ = zbuf2(S, f, P, W, H); idx = np.where(ID >= 0, ID, len(allo)); mt = isv[idx] & (DZ < 60)
            if not mt.any(): continue
            for i in np.unique(idx[mt]):
                m = mt & (idx == i); n = int(m.sum()); s = sg[m]
                nvf = int(np.isin(s, SEG_VEH).sum()); acc[i] += [n, nvf, int(np.isin(s, SEG_BWF).sum()), int(n >= 150), n if (nvf >= KF * n and n >= 150) else 0]
                if n > bestf[i][0]: bestf[i] = (n, f)
        for i, o in vi.items():
            n, nv, nb, nfr, cf = acc[i]
            if n < BPX or nfr < 2: continue
            fv, fb = nv / n, nb / n
            if fv < 0.10 and fb >= 0.60:
                if cf >= KEEPPX: rows.append(dict(id=o['id'], cls='B', px=int(n), veh=round(fv, 2), bwf=round(fb, 2), frame=bestf[i][1], conf=int(cf), act='keep_photo_car')); continue
                rows.append(dict(id=o['id'], cls='B', px=int(n), veh=round(fv, 2), bwf=round(fb, 2), frame=bestf[i][1], conf=int(cf), act='delete')); dele.add(o['id']); show.append(bestf[i][1])
    log['cars'] = rows; log['show_frames'] = show
    if not dele and not mv: return same('none_actionable')
    out = []
    for o in S['objects']:
        if o.get('id') in dele: continue
        if o.get('id') in mv:
            o = copy.deepcopy(o); dx, dy = mv[o['id']]
            for p in o['parts']:
                if p.get('center') is not None: p['center'] = [p['center'][0] + dx, p['center'][1] + dy] + list(p['center'][2:])
            for b in o['boxes']: b['center'] = [b['center'][0] + dx, b['center'][1] + dy] + list(b['center'][2:])
            add_prov(o, 'vb_fix_v42', 'static car overlapped building block (seen in photo): shifted out by (%.2f, %.2f) m' % (dx, dy))
        out.append(o)
    S['objects'] = out; B2 = buildings(S); V2 = [o for o in S['objects'] if is_static_vehicle(o)]
    left = [(o['id'], round(ov_of(o, B2)[0], 2)) for o in V2 if ov_of(o, B2)[0] >= OV]
    log['recheck'] = dict(A_before=len(A), A_after=len(left), left=left, deleted=sorted(dele), moved=sorted(mv))
    S.setdefault('fix_day_v42', {})['vb'] = dict(deleted=len(dele), moved=len(mv), A_before=len(A), A_after=len(left))
    wjson(S, sout); wl(); print(key, 'vb', log['recheck'])
if __name__ == '__main__':
    a, lg, _ = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], lg)
