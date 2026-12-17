

import argparse, copy, json, math, os, sys, glob
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/pole'))
import m_pole_ds as MP
import cv2
from teacher_lib.common import beam, part, refresh_envelope
ARM_R, ARM_MARGIN, POLE_ID, SKY_ID, LAMP_PH, LAMP_PHMAX = 0.35, 0.15, 5, 10, 7.0, 10.5
CURVE = np.array([[0, 0], [.5, .5], [1.3, .8], [2.5, .85]])
HEAD = (0.7, 0.28, 0.18)
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
ap.add_argument('--detect_only', action='store_true'); ap.add_argument('--fstep', type=int, default=2)
a = ap.parse_args(); S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); C = MP.Ctx(S, a.key)
M = f'{MP.STG}/{a.key}/materials'; cam = json.load(open(f'{M}/cameras.json'))
W0, H0 = cam['width'], cam['height']
FR = []
for fr in cam['frames'][::a.fstep]:
    p = f'{M}/labels/seg/{int(fr["frame"]):05d}.png'
    if os.path.exists(p):
        FR.append((np.asarray(fr['K'], float), np.asarray(fr['c2w'], float), p))
SEG = {}
def seg(p):
    if p not in SEG:
        SEG[p] = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return SEG[p]
def votes(Xw, axis=None):

    Xw = np.atleast_2d(Xw); pv = np.zeros(len(Xw), int); sv = np.zeros(len(Xw), int)
    for K, c2w, p in FR:
        Rc, tc = c2w[:3, :3], c2w[:3, 3]
        Xc = (Xw - tc) @ Rc
        z = Xc[:, 2]; ok = (z > 5) & (z < 60)
        if not ok.any():
            continue
        uv = (Xc[:, :2] / np.maximum(z[:, None], 1e-6)) @ K[:2, :2].T + K[:2, 2]
        L = seg(p); sh, sw = L.shape[:2]; sx, sy = sw / W0, sh / H0
        u = np.round(uv[:, 0] * sx).astype(int); v = np.round(uv[:, 1] * sy).astype(int)
        ok &= (u >= 1) & (u < sw - 1) & (v >= 1) & (v < sh - 1)
        if axis is not None:
            A = np.array([[axis[0], axis[1], axis[2]], [axis[0], axis[1], axis[3]]]); Ac = (A - tc) @ Rc
            if (Ac[:, 2] > .5).all():
                au = (Ac[:, :2] / Ac[:, 2:3]) @ K[:2, :2].T + K[:2, 2]; au = au * [sx, sy]
                q = np.c_[u, v].astype(float); ab = au[1] - au[0]; tt = np.clip(((q - au[0]) @ ab) / max(ab @ ab, 1e-9), 0, 1)
                dpx = np.linalg.norm(q - (au[0] + tt[:, None] * ab), axis=1)
                wpx = 2 * 0.3 * K[0, 0] * sx / np.maximum(z, 1e-6)
                ok &= dpx > np.maximum(4.0, wpx)
        for i in np.nonzero(ok)[0]:
            w = L[v[i] - 1:v[i] + 2, u[i] - 1:u[i] + 2]
            if (w == POLE_ID).any():
                pv[i] += 1
            elif (w == SKY_ID).all():
                sv[i] += 1
    return pv, sv
def arm_pts(xy, top, d, scale=1.0):
    d = np.asarray(d, float); pts = []
    for (x0, z0), (x1, z1) in zip(CURVE[:-1], CURVE[1:]):
        for t in np.linspace(0, 1, max(2, int(np.hypot(x1 - x0, z1 - z0) / .1))):
            x = (x0 + (x1 - x0) * t) * scale; z = z0 + (z1 - z0) * t
            if x >= .6:
                pts.append(np.r_[xy + d * x, top + z])
    return np.array(pts)
def ratio(pv, sv):
    n = pv.sum() + sv.sum(); return (float(pv.sum() / n) if n else None), int(n)
def build_arm(o, xy, top, d, scale, basis):
    d = np.asarray(d, float); d = d / np.linalg.norm(d); P3 = [np.r_[xy + d * x * scale, top + z] for x, z in CURVE]
    new = [dict(beam(P3[i], P3[i + 1], 0.14), role='lamp_arm_seg%d (m_lamp_cobra_ds)' % i) for i in range(3)]
    yaw = math.atan2(d[1], d[0]); c, s = math.cos(yaw), math.sin(yaw)
    new.append(part(P3[-1], HEAD, 'box', [[c, -s, 0], [s, c, 0], [0, 0, 1]], role='lamp_head (m_lamp_cobra_ds)'))
    o['parts'] = list(o['parts']) + new; o['category'] = 'street lamp'
    o['provenance'] = str(o.get('provenance', '')) + f'; cobra arm (gold template) {basis}'; o['arm_basis'] = basis
    refresh_envelope(o)
CAMXY = np.array([np.asarray(f['c2w'], float)[:3, 3][:2] for f in S['frames'] if 'c2w' in f])
log = dict(module='m_lamp_cobra_ds', frames=len(FR), lamps=[], skip=[])
kP = C.kP()
for i, o in enumerate(S['objects']):
    c = MP.cat(o)
    if 'poly' in o or str(o.get('kind', '')).lower() in ('dynamic', 'human') or c not in MP.LAMP_CATS + ('street lamp',) or any(w in c for w in MP.NOT_LAMP):
        continue
    sh = MP.shaft(o)
    if sh is None:
        continue
    x, y, zl, zh, r, si = sh; xy = np.array([x, y]); rec = dict(id=o.get('id'), cat=c, xy=[round(x, 2), round(y, 2)], h0=round(zh - zl, 2))

    old_arm = None
    for j, p in enumerate(o.get('parts') or []):
        if j == si or 'size' not in p:
            continue
        R = np.asarray(p.get('R', np.eye(3)), float); hext = np.abs(R) @ np.abs(np.asarray(p['size'], float)); cc = np.asarray(p['center'], float)
        if max(hext[0], hext[1]) >= .8 and hext[2] < max(hext[0], hext[1]) and np.linalg.norm(cc[:2] - xy) > .3:
            v = cc[:2] - xy; old_arm = (v / np.linalg.norm(v), float(np.linalg.norm(v)) * 2, j, cc[:2] + v)
            break
    if old_arm is None and MP.has_arm(o):
        log['skip'].append(dict(rec, why='has a non-straight arm already')); continue
    if old_arm is None and any(j != si and 'size' in p and float(p['center'][2]) > zh - 1.5 and np.linalg.norm(np.asarray(p['center'][:2], float) - xy) > .3
                               for j, p in enumerate(o.get('parts') or [])):
        log['skip'].append(dict(rec, why='other parts already at the top (arm / head of another form) -> left as is')); continue
    if C.tl_near(xy, zh - 3.0, zh + 1.0) >= MP.TL_N or MP.head_mounted(S, o.get('id'), xy, zh) or MP.signal_near(S, o.get('id'), xy, zh):
        log['skip'].append(dict(rec, why='signal / sign at the top (GS lane)')); continue

    hs = np.arange(zl + 1.0, zl + 14.01, .25); pv, sv = votes(np.c_[np.full(len(hs), x), np.full(len(hs), y), hs])
    top = zh
    for h, p_, s_ in zip(hs, pv, sv):
        if h <= zh:
            continue
        if s_ >= 3 and p_ < s_:
            break
        if p_ >= 1 and p_ >= s_:
            top = h
    top = min(top, zl + 13.0)
    acc = [h for h, p_, s_ in zip(hs, pv, sv) if h > zh and p_ + s_ >= 1]
    rec['top_photo'] = round(top, 2); rec['n_top_votes'] = len(acc)

    la, why_l = MP.lidar_arm(C, kP, xy, top, None) if top - zl >= MP.ARM_MINH else (None, 'short')
    dr, br = C.toward_road(xy)

    j = int(np.argmin(np.linalg.norm(CAMXY - xy, axis=1))); dp = CAMXY[j] - xy; dpn = float(np.linalg.norm(dp)); dp = dp / max(dpn, 1e-9)
    if dpn <= 15 and (dr is None or float(dr @ dp) < math.cos(math.radians(45))):
        dr, br = dp, f'toward the driven road ({dpn:.1f} m)'
    if old_arm is not None:
        d = old_arm[0]; scale = float(np.clip(old_arm[1] / 2.5, .6, 1.2)); basis = f'replaces straight arm (dir kept, reach {old_arm[1]:.1f} m)'
    elif la is not None:
        d = la['u']; scale = float(np.clip(la['reach'] / 2.5, .6, 1.2)); basis = f'LiDAR head/arm line {la["pts"]} returns'
    else:
        if dr is None:
            log['skip'].append(dict(rec, why=br)); continue
        d = dr; scale = 1.0
        be = (hs > top - 3) & (hs <= top); ab = (hs > top + .25) & (hs < top + 2.5)
        nvb = int((pv[be] + sv[be]).sum()); frb = pv[be].sum() / max(1, nvb); skyA = int(sv[ab].sum()); poleA = int(pv[ab].sum())
        rec.update(nvb=nvb, frb=round(float(frb), 2), skyA=skyA, poleA=poleA)
        if not (LAMP_PH <= top - zl <= LAMP_PHMAX and ((nvb >= 30 and frb >= .9 and skyA >= 5 and poleA <= .1 * skyA) or (nvb >= 150 and frb >= .95 and poleA == 0))):
            log['skip'].append(dict(rec, why=f'photo evidence too weak (top {top - zl:.1f} m, votes {nvb}, pole frac {frb:.2f}, sky above {skyA}, pole above {poleA}) and no LiDAR arm')); continue
        basis = f'photo shaft top {top - zl:.1f} m above the foot (seg pole votes; LiDAR top {zh - zl:.1f} m) -> street lamp, arm {br}'
    if top - zl < MP.CLEAR + 3.1 and old_arm is None:
        log['skip'].append(dict(rec, why=f'top {top - zl:.1f} m above foot < 5.6 m')); continue
    smp = arm_pts(xy, top, d, scale)
    bk = MP.blocked(MP.solid_blockers(S, o.get('id')), smp) if len(smp) else None
    if bk:
        log['skip'].append(dict(rec, why=f'arm would enter {bk}')); continue
    o2 = copy.deepcopy(o)
    if not o2.get('parts'):
        b = MP.prim_list(o2)[0]; o2['parts'] = [dict(shape='cyl', center=list(b['center']), size=list(b['size']), R=np.eye(3).tolist(), axis=2, role='pole')]; si = 0
    keep = []
    for j, p in enumerate(o2['parts']):
        if j == si:
            keep.append(p); continue
        R = np.asarray(p.get('R', np.eye(3)), float); hext = np.abs(R) @ np.abs(np.asarray(p['size'], float)); cc = np.asarray(p['center'], float)
        if old_arm is not None and (j == old_arm[2] or ('lamp_head' in str(p.get('role', '')) or (p.get('shape') == 'box' and max(hext) <= 1.0))
                                    and np.linalg.norm(cc[:2] - old_arm[3]) <= .5 and abs(cc[2] - zh) <= 1.0):
            continue
        keep.append(p)
    o2['parts'] = keep; sp = o2['parts'][[k for k, p in enumerate(keep) if p is (o2['parts'][0] if si >= len(keep) else keep[min(si, len(keep) - 1)])][0]]
    sp = keep[0] if si != 0 and keep[0].get('shape') == 'cyl' else keep[min(si, len(keep) - 1)]
    for p in keep:
        Rm = np.asarray(p.get('R', np.eye(3)), float)
        if p.get('shape') == 'cyl' and abs(abs(Rm[2, 2]) - 1) < 1e-3 and abs(float(p['center'][0]) - x) < 1e-3 and abs(float(p['center'][1]) - y) < 1e-3:
            sp = p; break
    if top > zh + .05:
        s_ = list(sp['size']); s_[2] = float(top - zl); sp['size'] = s_; sp['center'] = [x, y, float((zl + top) / 2)]
    build_arm(o2, xy, top, d, scale, basis)
    S['objects'][i] = o2
    log['lamps'].append(dict(rec, top=round(top, 2), deg=round(math.degrees(math.atan2(d[1], d[0])) % 360, 1), scale=round(scale, 2), basis=basis, converted=old_arm is not None))
if not a.detect_only:
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
json.dump(log, open(f'{a.out}/m_lamp_cobra_log.json', 'w'), indent=1, default=float)
print(json.dumps(dict(key=a.key, frames=len(FR), lamps=len(log['lamps']), converted=sum(1 for l in log['lamps'] if l['converted']), skipped=len(log['skip']))))
