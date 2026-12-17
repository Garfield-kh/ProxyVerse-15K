#!/usr/bin/env python3
"""fixlib.py (fix_day_v42): shared geometry helpers for three post-processing fix classes. Reads scene only, calls no model."""
import json, os, math, numpy as np
from shapely.geometry import Polygon
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
ROOTS = dict(p100=G4 + '/physai_p100_v41/out', p167=G4 + '/physai_p100_v41/out167', p288=G4 + '/physai_fix555_v41/out288',
             new20=G4 + '/physai_new20_v41/out', add605=G4 + '/physai_add605_v41/out')
TREE = ('tree', 'palm tree')
def is_crown(p): return p.get('role') == 'crown' or (p.get('shape') in ('ell', 'cone', 'sph') and p.get('role') not in ('trunk', 'tree_trunk'))
def is_trunk(p): return p.get('role') in ('trunk', 'tree_trunk') or (p.get('shape') == 'cyl' and not is_crown(p))
def pbox(p):
    c = np.asarray(p['center'], float); e = np.abs(np.asarray(p.get('R') or np.eye(3), float)) @ (np.asarray(p['size'], float) / 2); return c - e, c + e
def crown_parts(o): return [p for p in o.get('parts') or [] if is_crown(p) and p.get('center') is not None]
def crown_box(o):
    B = [pbox(p) for p in crown_parts(o)]
    if not B: return None
    return np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0)
def obj_box(o):
    B = [pbox(p) for p in o.get('parts') or [] if p.get('center') is not None]
    if not B: return None
    return np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0)
def part_fp(p, n=16):
    """Horizontal footprint of a part: ellipse for ellipsoid/cone/cylinder, rectangle for others"""
    c = np.asarray(p['center'], float)[:2]; s = np.asarray(p['size'], float); R = np.asarray(p.get('R') or np.eye(3), float)[:2, :2]
    if p.get('shape') in ('ell', 'cone', 'sph', 'cyl'):
        pts = [c + R @ np.array([s[0] / 2 * math.cos(t), s[1] / 2 * math.sin(t)]) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    else: pts = [c + R @ np.array([sx * s[0] / 2, sy * s[1] / 2]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return Polygon(pts).buffer(0)
def box_fp(b):
    c = np.array(b['center'][:2], float); s = b['size']; R = np.array(b.get('R') or np.eye(3), float)[:2, :2]
    return Polygon([c + R @ np.array([sx * s[0] / 2, sy * s[1] / 2]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
def buildings(S):
    """[(id, planar polygon, z0, z1)]"""
    B = []
    for o in S['objects']:
        if o.get('category') == 'building' and o.get('poly'):
            try:
                p = Polygon([q[:2] for q in o['poly']]).buffer(0); z0 = min(q[2] for q in o['poly'])
                if p.area > 0: B.append((o['id'], p, z0, z0 + (o.get('height') or 0)))
            except Exception: pass
    return B
def bld_overlap(fp, zlo, zhi, B, pad=0.0):
    """Fraction of fp area intersecting building footprints in plan (take largest building; z ranges must intersect)"""
    a = fp.area or 1; best = 0.0; bid = None
    for i, p, z0, z1 in B:
        if zhi < z0 - pad or zlo > z1 + pad: continue
        if not fp.intersects(p): continue
        x = fp.intersection(p).area / a
        if x > best: best, bid = x, i
    return best, bid
def cam_xyz(S): return np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames']])
def final_path(root, k):
    return open(f'{root}/final/{k}').read().strip()
def keys(root): return sorted(x for x in os.listdir(root + '/final') if not x.endswith('.new'))
def wjson(obj, path, **kw):
    json.dump(obj, open(path + '.new', 'w'), ensure_ascii=False, **kw); os.replace(path + '.new', path)

# ---------- photo evidence: fast z-buffer + photo segmentation ----------
import glob, sys
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
FLAT = ('terrain', 'road', 'ground', 'sidewalk', 'marking', 'curb', 'crosswalk', 'lane', 'parking', 'grass')
VEHC = ('car', 'vehicle', 'truck', 'bus', 'van', 'trailer')
SEG_VEG = (8,); SEG_VEH = (13, 14, 15, 16); SEG_BWF = (2, 3, 4); SEG_NONVEG = (10, 2, 3, 0, 1)   # cityscapes 19 classes: 0 road 1 sidewalk 2 building 3 wall 4 fence 8 vegetation 10 sky 13-16 vehicle
def gold_set(): return set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
def night_set(): return set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
def is_day(key):
    import cv2; br = []
    for fp in sorted(glob.glob(f'{ST}/{key}/materials/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    return bool(br) and float(np.median(br)) >= 70
def skip_reason(key, photo=True):
    """gold segments are never changed; photo-based fixes do not run at night (same convention as tc_fix/veh_fix)"""
    if key in gold_set(): return 'gold'
    if photo:
        if key in night_set(): return 'night_tier'
        if not is_day(key): return 'night_dark'
    return None
def load_seg(key, f, W, H):
    import cv2; sp = f'{ST}/{key}/materials/labels/seg/{f:05d}.png'
    if not os.path.exists(sp): return None
    return cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST)
_SPH = None
def _local_pts(p):
    """Surface sample points of convex parts (local coordinates, already scaled by half size)"""
    global _SPH
    s = np.asarray(p['size'], float) / 2; sh = p.get('shape')
    if sh in ('ell', 'sph'):
        if _SPH is None:
            n = 96; i = np.arange(n) + 0.5; ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
            _SPH = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
        return _SPH * s
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False); c = np.c_[np.cos(t), np.sin(t)]
    if sh == 'cone': return np.vstack([np.c_[c * s[:2], np.full(16, -s[2])], [[0, 0, s[2]]]])
    if sh == 'cyl': return np.vstack([np.c_[c * s[:2], np.full(16, -s[2])], np.c_[c * s[:2], np.full(16, s[2])]])
    return None
def _box_faces(p):
    c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R') or np.eye(3), float); F = []
    V = {(x, y, z): c + R @ (np.array([x, y, z]) * s) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)}
    for ax in range(3):
        for sg in (-1, 1):
            cs = []
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                k = [0, 0, 0]; k[ax] = sg; o2 = [i for i in range(3) if i != ax]; k[o2[0]] = u; k[o2[1]] = v; cs.append(V[tuple(k)])
            F.append(np.array(cs))
    return F
def _clip_near(P, zn=0.3):
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; ina, inb = a[2] >= zn, b[2] >= zn
        if ina: out.append(a)
        if ina != inb: t = (zn - a[2]) / (b[2] - a[2]); out.append(a + t * (b - a))
    return np.array(out)
def prims(objs):
    """Preprocess: each object -> [('q', 4x3 world quad)] or [('c', Nx3 world surface points)]; computed once, reused per frame"""
    P = []
    for oi, o in enumerate(objs):
        if o.get('poly'):
            q = np.asarray(o['poly'], float); h = float(o.get('height') or 0)
            if q.ndim != 2 or len(q) < 2: continue
            for i in range(len(q)):
                a, b = q[i], q[(i + 1) % len(q)]; P.append((oi, 'q', np.array([a, b, b + [0, 0, h], a + [0, 0, h]])))
            if len(q) >= 3: P.append((oi, 'q', q + [0, 0, h]))   # roof (as planar polygon)
            continue
        for p in o.get('parts') or []:
            if p.get('center') is None or p.get('size') is None: continue
            L = _local_pts(p)
            if L is not None:
                c = np.asarray(p['center'], float); R = np.asarray(p.get('R') or np.eye(3), float); P.append((oi, 'c', c + L @ R.T))
            else:
                for q in _box_faces(p): P.append((oi, 'q', q))
    return P
def zbuf2(S, f, P, W, H, zmax=150.0):
    """ID (object index, -1 empty), DZ. Quads get per-pixel depth from plane; convex parts (ellipsoid/cone/cylinder) draw projected convex hull and use front constant depth. Fill only inside bounding box."""
    import cv2
    Fr = S['frames'][f]; K = np.asarray(Fr['K'], float).copy(); K[:2] *= W / float(S['width'])
    w2c = np.linalg.inv(np.asarray(Fr['c2w'], float)); Rw = w2c[:3, :3].T; tw = w2c[:3, 3]
    ID = np.full((H, W), -1, np.int32); DZ = np.full((H, W), np.inf, np.float32)
    for oi, kind, q in P:
        Y = q @ Rw + tw; zz = Y[:, 2]
        if zz.max() < 0.3 or zz.min() > zmax: continue
        if kind == 'c':
            Yk = Y[zz >= 0.3]
            if len(Yk) < 3: continue
            uv = np.c_[K[0, 0] * Yk[:, 0] / Yk[:, 2] + K[0, 2], K[1, 1] * Yk[:, 1] / Yk[:, 2] + K[1, 2]]
            if uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H: continue
            uv = cv2.convexHull(np.clip(uv, -4 * W, 5 * W).astype(np.float32))[:, 0]
            zc = float(zz.mean()); zf = max(0.3, zc - 0.6 * (zc - float(zz.min()))); plane = None
        else:
            n = np.cross(Y[1] - Y[0], Y[2] - Y[0]); nn = np.linalg.norm(n)
            if nn < 1e-6: continue
            n /= nn; c0 = float(n @ Y[0]); Yc = _clip_near(Y)
            if len(Yc) < 3: continue
            uv = np.c_[K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2], K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]]
            if uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H: continue
            uv = np.clip(uv, -4 * W, 5 * W); plane = (n, c0)
        x0 = int(max(0, np.floor(uv[:, 0].min()))); x1 = int(min(W, np.ceil(uv[:, 0].max()) + 1)); y0 = int(max(0, np.floor(uv[:, 1].min()))); y1 = int(min(H, np.ceil(uv[:, 1].max()) + 1))
        if x1 <= x0 or y1 <= y0: continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(m, [np.round((uv - [x0, y0]) * 8).astype(np.int32)], 1, shift=3); mm = m > 0
        if not mm.any(): continue
        ys, xs = np.nonzero(mm)
        if plane is None: z = np.full(len(ys), zf, np.float32)
        else:
            n, c0 = plane; den = n[0] * ((xs + x0) - K[0, 2]) / K[0, 0] + n[1] * ((ys + y0) - K[1, 2]) / K[1, 1] + n[2]
            z = np.where(np.abs(den) > 1e-4, c0 / np.where(np.abs(den) > 1e-4, den, 1), np.inf).astype(np.float32)
        ok = (z > 0.3) & (z < DZ[ys + y0, xs + x0])
        ID[ys[ok] + y0, xs[ok] + x0] = oi; DZ[ys[ok] + y0, xs[ok] + x0] = z[ok]
    return ID, DZ
def solid_objs(S): return [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT and o.get('kind') != 'dynamic']
def is_static_vehicle(o):
    return o.get('kind') == 'static' and bool(o.get('boxes')) and bool(o.get('parts')) and (str(o.get('category')).lower() in VEHC or isinstance(o.get('vehicle_tmpl'), dict))
def add_prov(o, k, v):
    if not isinstance(o.get('provenance'), dict): o['provenance'] = {'orig': o['provenance']} if o.get('provenance') is not None else {}
    o['provenance'][k] = v
def parse_args(a):
    lg = None; chain = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    if '--chain' in a: i = a.index('--chain'); chain = a[i + 1]; a = a[:i] + a[i + 2:]
    return a, lg, chain
