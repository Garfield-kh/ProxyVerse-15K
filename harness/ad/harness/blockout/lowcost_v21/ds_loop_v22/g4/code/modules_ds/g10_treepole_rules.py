
import copy
import math
import re
from collections import Counter
import numpy as np

CONIFER_FRAMES = 2
CONIFER_SHARE = 0.60
POLE_MIN_POINTS = 12
POLE_MIN_HEIGHT = 2.5
DUP_RADIUS = 0.5
HEIGHT_EPS = 0.05
PHOTO_MIN_FRAMES = 2

def normalized_votes(views):

    frames = {}
    for v in views or []:
        if isinstance(v, dict):
            f, label = v.get('frame'), v.get('label')
        elif isinstance(v, (list, tuple)) and len(v) >= 2:
            f, label = v[:2]
        else:
            continue
        if f is None or not isinstance(label, str):
            continue
        f = str(f)
        if f in frames and frames[f] != label:
            frames[f] = 'unclear'
        else:
            frames[f] = label
    return [dict(frame=f, label=l) for f, l in frames.items()]

def conifer_evidence(views, dims):
    vv = normalized_votes(views)
    n = sum(v['label'] == 'conifer' for v in vv)
    share = n / max(len(vv), 1)
    w = (dims or {}).get('crown_width')
    h = (dims or {}).get('crown_height')
    reasons = []
    if n < CONIFER_FRAMES:
        reasons.append('photo_frames')
    if share < CONIFER_SHARE:
        reasons.append('photo_share')
    if w is None or h is None or not np.isfinite([w, h]).all() or h <= 0:
        reasons.append('crown_unknown')
    elif w >= h:
        reasons.append('crown_not_tall')
    return dict(accepted=not reasons, reasons=reasons, conifer_frames=n, total_frames=len(vv),
                share=share, crown_width=w, crown_height=h)

def broadleaf_fallback(views, season_bare=False):
    c = Counter(v['label'] for v in normalized_votes(views) if v['label'] in ('broadleaf', 'bare'))
    if c['broadleaf'] > c['bare']:
        return 'broadleaf'
    if c['bare'] > c['broadleaf']:
        return 'bare'
    return 'bare' if season_bare else 'broadleaf'

def is_ds_pole(o):
    return str(o.get('id', '')).startswith('objds_pole') or (
        o.get('src') == 'm_objects_ds' and o.get('category') == 'pole')

def shaft(o):
    candidates = []
    for p in o.get('parts') or o.get('boxes') or []:
        if 'center' not in p or 'size' not in p or p.get('frame', -1) != -1:
            continue
        r = np.asarray(p.get('R', np.eye(3)), float)
        s = np.abs(np.asarray(p['size'], float))
        if abs(r[2, 2]) < .99 or s[2] <= max(s[:2]):
            continue
        candidates.append(p)
    return max(candidates, key=lambda p: p['size'][2], default=None)

def bounds(p):
    c = np.asarray(p['center'], float)
    e = np.abs(np.asarray(p.get('R', np.eye(3)), float)) @ np.abs(np.asarray(p['size'], float)) / 2
    return c - e, c + e

def measured_column(o, points, ground):
    p = shaft(o)
    if p is None:
        return dict(n=0, top=None, ground=None)
    xy = np.asarray(p['center'][:2], float)
    gz = float(ground(xy[None])[0])
    q = points[np.linalg.norm(points[:, :2] - xy, axis=1) <= .4]
    z = np.sort(q[:, 2][(q[:, 2] > gz + .1) & (q[:, 2] < gz + 25)])
    if not len(z) or z[0] > gz + 1.5:
        return dict(n=0, top=None, ground=gz)
    gaps = np.where(np.diff(z) > 2.5)[0]
    if len(gaps):
        z = z[:gaps[0] + 1]
    return dict(n=len(z), top=float(np.percentile(z, 98)), ground=gz)

def photo_top(o):
    ev = o.get('g10_photo_top') or {}
    p = shaft(o)
    if (p is not None and ev.get('id') == o.get('id') and ev.get('measured') is True
            and ev.get('xy') is not None and np.linalg.norm(np.asarray(ev['xy']) - p['center'][:2]) <= .05):
        z = ev.get('z')
        if isinstance(z, (float, int)) and math.isfinite(z):
            return float(z)

    zs = [r['top'] for r in o.get('m_polearm_ds', []) if r.get('top_src') == 'photo'
          and isinstance(r.get('top'), (float, int)) and math.isfinite(r['top'])]
    return max(zs) if zs else None

def explained_by(o, objects, columns=None):
    p = shaft(o)
    if p is None:
        return None
    xy = np.asarray(p['center'][:2], float); lo, hi = bounds(p)
    columns = columns or {}
    def rank(q):
        return (-columns.get(str(q.get('id')), {}).get('n', 0), str(q.get('id')))
    for other in objects:
        if other is o or other.get('id') == o.get('id') or str(other.get('kind', '')).lower() in ('dynamic', 'human'):
            continue
        if is_ds_pole(other) and rank(other) >= rank(o):
            continue
        cat = str(other.get('category', '')).lower()
        if not any(w in cat for w in ('pole', 'lamp', 'light', 'sign', 'tree', 'palm', 'vegetation',
                                      'shelter', 'canopy', 'fence', 'rail', 'hoarding')):
            continue
        for q in other.get('parts') or other.get('boxes') or []:
            if 'size' not in q or 'center' not in q or q.get('frame', -1) != -1:
                continue
            a, b = bounds(q); ext = b - a

            if ext[2] <= max(ext[:2]) or max(ext[:2]) > 1.2:
                continue
            if min(hi[2], b[2]) <= max(lo[2], a[2]):
                continue
            if np.linalg.norm(np.maximum(np.maximum(a[:2] - xy, xy - b[:2]), 0)) <= DUP_RADIUS:
                return other.get('id')
    return None

class PhotoSupport:

    def __init__(self, scene, points, seg, labels=(5, 6, 7)):
        self.scene, self.points, self.seg, self.labels = scene, points, seg, labels
        self.cache = {}

    def camera(self, i, f):
        if i in self.cache:
            return self.cache[i]
        from scipy.ndimage import minimum_filter
        sg = self.seg(int(f.get('frame', i)))
        if sg is None or sg.ndim != 2 or 'K' not in f or 'c2w' not in f or not self.scene.get('width'):
            self.cache[i] = None
            return None
        K = np.asarray(f['K'], float).copy(); K[:2] *= sg.shape[1] / float(self.scene['width'])
        T = np.asarray(f['c2w'], float)
        pc = (self.points - T[:3, 3]) @ T[:3, :3]
        pc = pc[(pc[:, 2] > .5) & (pc[:, 2] <= 60.3) & np.isfinite(pc).all(axis=1)]
        uv = (pc @ K.T); uv = np.rint(uv[:, :2] / uv[:, 2:3]).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < sg.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < sg.shape[0])
        uv, pc = uv[inside], pc[inside]
        depth = np.full(sg.shape, np.inf, dtype=np.float32)
        if len(uv):
            np.minimum.at(depth, (uv[:, 1], uv[:, 0]), pc[:, 2])
        yy, xx = np.ogrid[-2:3, -2:3]
        depth = minimum_filter(depth, footprint=xx * xx + yy * yy <= 4, mode='constant', cval=np.inf)
        data = sg, K, T, depth
        self.cache[i] = data
        return data

    def check(self, o):
        p = shaft(o)
        if p is None:
            return dict(status='unknown', visible_frames=0, support_frames=0)
        lo, hi = bounds(p); xy = np.asarray(p['center'][:2], float)
        zs = np.linspace(lo[2] + .1, hi[2], max(3, int((hi[2] - lo[2]) / .25) + 1))
        radius = max(p['size'][:2]) / 2
        offsets = [(0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius)]
        samples = np.array([[xy[0] + dx, xy[1] + dy, z] for z in zs for dx, dy in offsets])
        seen, supported = set(), set()
        for i, f in enumerate(self.scene.get('frames', [])):
            cam = self.camera(i, f)
            if cam is None:
                continue
            sg, K, T, depth = cam
            q = (samples - T[:3, 3]) @ T[:3, :3]
            q = q[(q[:, 2] > .5) & (q[:, 2] <= 60)]
            if not len(q):
                continue
            uv = q @ K.T; uv = np.rint(uv[:, :2] / uv[:, 2:3]).astype(int)
            ok = (uv[:, 0] >= 1) & (uv[:, 0] < sg.shape[1] - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < sg.shape[0] - 1)
            uv, q = uv[ok], q[ok]
            if len(q):
                visible = depth[uv[:, 1], uv[:, 0]] >= q[:, 2] - .3
                uv = uv[visible]
            if not len(uv):
                continue

            labs = np.concatenate([sg[uv[:, 1] + dy, uv[:, 0] + dx] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
            labs = labs[labs != 255]
            if not len(labs):
                continue
            fid = str(f.get('frame', i)); seen.add(fid)
            if np.isin(labs, self.labels).any():
                supported.add(fid)
        status = 'supported' if supported else ('unsupported' if len(seen) >= PHOTO_MIN_FRAMES else 'unknown')
        return dict(status=status, visible_frames=len(seen), support_frames=len(supported))

def pole_audit(o, objects, column, photo=None, columns=None):
    reasons = []; p = shaft(o)
    top = column.get('top'); gz = column.get('ground'); n = column.get('n', 0)
    if n < POLE_MIN_POINTS or top is None or gz is None or top - gz < POLE_MIN_HEIGHT:
        reasons.append('weak_column')
    explanation = explained_by(o, objects, columns)
    if explanation is not None:
        reasons.append('explained_column')
    ph = photo or dict(status='unknown')
    if ph['status'] == 'unsupported':
        reasons.append('no_photo_support')
    measured = photo_top(o)
    limit = max(x for x in (top, measured) if x is not None) if top is not None or measured is not None else None
    emitted = max((bounds(q)[1][2] for q in o.get('parts') or o.get('boxes') or [] if 'size' in q and 'center' in q), default=None)
    if emitted is not None and limit is not None and emitted > limit + HEIGHT_EPS:
        reasons.append('height_only')
    return dict(code='POLE_UNSUPPORTED', id=o.get('id'), reasons=reasons, column=column, photo=ph,
                explained_by=explanation, photo_top=measured, emitted_top=emitted, limit=limit)

def clamp_pole(o, limit):

    q = copy.deepcopy(o); kept = []
    for p in q.get('parts') or q.get('boxes') or []:
        if 'center' not in p or 'size' not in p:
            continue
        lo, hi = bounds(p)
        if lo[2] >= limit:
            continue
        if hi[2] > limit:
            R = np.asarray(p.get('R', np.eye(3)), float)
            if abs(R[2, 2]) < .99 or p['size'][2] <= max(p['size'][:2]):
                continue
            p['size'][2] = float(limit - lo[2]); p['center'][2] = float((limit + lo[2]) / 2)
        kept.append(p)
    q['parts'] = kept
    return q
