#!/usr/bin/env python
"""m_sign_support_ds (SIGN-SUPPORT, defect "floating road sign": nuScenes 0175 f116, red STOP plate floating with no post).
Class: a sign / traffic-sign / plate entity whose panel has no support.
  supported  = panel bottom <= TOUCH m above the ground surface under it (rests on the ground)
             | own post part (vertical thin shaft) touching the panel (lateral gap <= TOUCH) that reaches the ground (foot <= ground+TOUCH)
             | panel touches (lateral gap <= TOUCH, vertical overlap) a part of a pole / post / lamp / traffic-light / gantry / bridge entity
               or the post of another sign  (mounted on a pole, mast arm or gantry)
             | panel touches a building / wall / fence / shelter (wall-mounted; counted separately as 'wall')
  0-part glyph signs: the renderer draws a post from the box bottom -> floating only if the box bottom is above the ground.
  Moving / dynamic objects and post-only 'sign' entities (no panel part) are skipped.
Fix (--fix), per floating sign, in this order:
  A  attach: a pole-like entity shaft (pole/lamp/light/post, not tree) within ATTACH_R m of the panel centre, tall enough to carry the
     panel (shaft top >= panel bottom - TOUCH, foot on the ground) -> sign moved horizontally onto the shaft (panel centre at
     shaft axis + (shaft r + t/2) on the panel's side), panel height kept (lowered only if its top is above the shaft top).
  L  LiDAR post: sensor LiDAR thin vertical column (0.2 m cell, >= COL_FILL of 0.1 m slices filled from ground+0.3 to panel bottom,
     ring 0.5..0.9 m mostly empty, not on an existing shaft) within COL_R m of the panel centre -> gold sign-pole template
     (obj_templates.sign_parts pole: cyl d 0.10, POLE rgb, role 'pole', foot on the ground surface, top = panel centre) at the column;
     panel moved over the column if it is > 0.35 m away.
  T  template post: no column, but the panel stands over sidewalk / terrain / curb (not carriageway) at 0.3..4 m -> template post
     behind the panel centre, foot on the ground surface.
  X  drop: no evidence and no plausible mount (over the carriageway, or > 4 m without a gantry) -> sign removed.
Inputs: DS scene + key staging LiDAR (points.npz).  No gold scene data, no scene ids, no per-scene constants.
  python m_sign_support_ds.py --in scene.json --key K [--out DIR --fix]   (detect-only without --fix: prints JSON)"""
import argparse, copy, json, math, os, re, sys, time
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(1, D + '/g4/code/modules_ds')
import m_ground_rebuild_ds as RB
from _ds_input_policy import default_ds_staging
from shapely.geometry import Polygon, Point
from shapely import STRtree
from scipy.spatial import cKDTree

TOUCH = 0.3; ATTACH_R = 1.5; COL_R = 1.0; COL_FILL = 0.6; MAX_H = 4.0
POST_D = 0.10; POLE_RGB = [0.3, 0.3, 0.32]
GB = {'road', 'sidewalk', 'terrain', 'curb', 'parking', 'ground', 'walkway', 'crosswalk', 'marking'}
DRIVE = {'road', 'crosswalk', 'marking', 'parking', 'lane', 'drivable_area'}
SIGN_W = {'sign', 'signs', 'signboard', 'board', 'plate'}
SUPP_W = {'pole', 'post', 'lamp', 'streetlight', 'light', 'signal', 'gantry', 'bridge', 'column', 'pillar', 'utility', 'mast', 'arm'}
WALL_W = {'building', 'wall', 'fence', 'shelter', 'railing', 'canopy', 'house'}
POLEISH_W = {'pole', 'post', 'lamp', 'streetlight', 'light', 'signal', 'utility', 'column'}


def toks(c):
    return set(t for t in re.split(r'[^a-z]+', str(c).lower()) if t)


def is_sign(o):
    t = toks(o.get('category', ''))
    return bool(t & SIGN_W) and 'signal' not in t and 'light' not in t


def corners(p):
    c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R', np.eye(3)), float)
    g = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float) * s
    return c + g @ R.T


def aabb(p):
    C = corners(p); return C.min(0), C.max(0)


def is_post(p):
    if str(p.get('role', '')).lower() in ('pole', 'post', 'shaft', 'mast'):
        return True
    lo, hi = aabb(p); d = hi - lo
    return d[2] >= 0.8 and max(d[0], d[1]) <= 0.35 and d[2] > 3 * max(d[0], d[1])


def gap_xy(a, b):
    gx = max(0.0, a[0][0] - b[1][0], b[0][0] - a[1][0]); gy = max(0.0, a[0][1] - b[1][1], b[0][1] - a[1][1])
    return math.hypot(gx, gy)


def touch(e, lo, hi):
    """support entry e touches the panel AABB (lo, hi): vertical overlap (+-TOUCH) and lateral gap <= TOUCH measured in the
    support part's own frame (oriented box) or to its footprint polygon"""
    a, g = e[3], e[5]
    if not (a[1][2] >= lo[2] - TOUCH and a[0][2] <= hi[2] + TOUCH) or gap_xy(a, (lo, hi)) > TOUCH:
        return False
    if isinstance(g, Polygon):
        from shapely.geometry import box as _box
        return g.distance(_box(lo[0], lo[1], hi[0], hi[1])) <= TOUCH
    if isinstance(g, dict):
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        R = np.asarray(g.get('R', np.eye(3)), float); L = (C - np.asarray(g['center'], float)) @ R; h = np.asarray(g['size'], float) / 2
        gx = max(0.0, L[:, 0].min() - h[0], -h[0] - L[:, 0].max()); gy = max(0.0, L[:, 1].min() - h[1], -h[1] - L[:, 1].max())
        return math.hypot(gx, gy) <= TOUCH
    return True


def static(o):
    if o.get('kind') in ('dynamic', 'human', 'moving') or o.get('lparts'):
        return False
    bx = o.get('boxes') or []
    return all(b.get('frame', -1) == -1 for b in bx)


class Ground:
    def __init__(self, s):
        self.caps = []
        for o in s['objects']:
            if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and str(o.get('category', '')).lower() in GB and len(o['poly']) >= 3:
                P = np.asarray(o['poly'], float)
                try:
                    g = Polygon(P[:, :2]).buffer(0)
                except Exception:
                    continue
                if not g.is_empty:
                    self.caps.append((P, g, str(o['category']).lower()))
        self.tree = STRtree([c[1] for c in self.caps]) if self.caps else None; self.zf = {}
        V = np.concatenate([c[0] for c in self.caps]) if self.caps else np.zeros((0, 3))
        self.kv = cKDTree(V[:, :2]) if len(V) else None; self.V = V

    def at(self, x, y):
        """(ground z, set of ground categories containing xy)"""
        best = -np.inf; cats = set()
        if self.tree is not None:
            pt = Point(x, y)
            for j in self.tree.query(pt):
                if self.caps[j][1].contains(pt):
                    cats.add(self.caps[j][2])
                    if j not in self.zf:
                        self.zf[j] = RB.zfun_orig(self.caps[j][0])
                    z = float(self.zf[j](np.array([[x, y]]))[0])
                    if np.isfinite(z):
                        best = max(best, z)
        if not np.isfinite(best) and self.kv is not None:
            d, i = self.kv.query([x, y], k=min(8, len(self.V)))
            i = np.atleast_1d(i)[np.atleast_1d(d) < 3.0]
            if len(i):
                best = float(np.median(self.V[i, 2]))
        return (best if np.isfinite(best) else None), cats


def supports(s, skip_id):
    """list of (kind, cat, id, part aabb, is_shaft, obj) for every support part"""
    out = []
    for o in s['objects']:
        if o.get('id') == skip_id or not static(o):
            continue
        t = toks(o.get('category', ''))
        if 'tree' in t or 'palm' in t or 'vegetation' in t:
            continue
        parts = o.get('parts') or []
        if is_sign(o):                                  # other signs: resolved by propagation in detect()
            continue
        if t & SUPP_W:
            for p in (parts or o.get('boxes') or []):
                out.append(('mount', o['category'], o['id'], aabb(p), is_post(p) or (not parts), p))
        elif t & WALL_W:
            if parts:
                for p in parts:
                    out.append(('wall', o['category'], o['id'], aabb(p), False, p))
            elif o.get('poly') and o.get('height'):
                P = np.asarray(o['poly'], float); z0 = float(P[:, 2].min())
                out.append(('wall', o['category'], o['id'], (np.r_[P[:, :2].min(0), z0], np.r_[P[:, :2].max(0), z0 + float(o['height'])]), False, Polygon(P[:, :2]).buffer(0)))
            else:
                for b in o.get('boxes') or []:
                    out.append(('wall', o['category'], o['id'], aabb(b), False, b))
    return out


def analyse(s, o, G, SUP=None):
    """returns dict(status floating|supported|skip, why, ...)"""
    if not static(o):
        return dict(status='skip', why='dynamic')
    parts = o.get('parts') or []
    bx = (o.get('boxes') or [None])[0]
    if not parts:
        if bx is None:
            return dict(status='skip', why='no geometry')
        lo, hi = aabb(bx); c = (lo + hi) / 2; gz, cats = G.at(c[0], c[1])
        if gz is None:
            return dict(status='skip', why='no ground')
        h = float(lo[2] - gz); info = dict(h=round(h, 2), panel_c=[round(float(x), 2) for x in c], ground=sorted(cats), glyph=True)
        if h <= TOUCH:
            return dict(status='supported', why='glyph (renderer post) on ground', **info)
        SUP = supports(s, o.get('id')) if SUP is None else [x for x in SUP if x[2] != o.get('id')]
        for e in SUP:
            if touch(e, lo, hi):
                return dict(status='supported', why='%s:%s:%s' % e[:3], **info)
        return dict(status='floating', why='glyph box bottom %.2f m above ground, no mount' % h, **info)
    posts = [p for p in parts if is_post(p)]; panels = [p for p in parts if not is_post(p)]
    if not panels:
        return dict(status='skip', why='post-only entity')
    A = [aabb(p) for p in panels]; lo = np.min([a[0] for a in A], 0); hi = np.max([a[1] for a in A], 0); c = (lo + hi) / 2
    gz, cats = G.at(c[0], c[1])
    if gz is None:
        return dict(status='skip', why='no ground')
    h = float(lo[2] - gz); P = (lo, hi)
    info = dict(h=round(h, 2), panel_c=[round(float(x), 2) for x in c], ground=sorted(cats))
    if h <= TOUCH:
        return dict(status='supported', why='rests on ground', **info)
    short = False
    for p in posts:
        a = aabb(p)
        if gap_xy(a, P) <= TOUCH and a[1][2] >= lo[2] - TOUCH:
            if a[0][2] <= gz + TOUCH:
                return dict(status='supported', why='own post', **info)
            short = True
    SUP = supports(s, o.get('id')) if SUP is None else [x for x in SUP if x[2] != o.get('id')]
    for e in SUP:
        if touch(e, lo, hi):
            return dict(status='supported', why='%s:%s:%s' % e[:3], **info)
    return dict(status='floating', why=('own post does not reach the ground' if short else 'no post / mount / ground contact') + ' (panel bottom %.2f m above ground)' % h, **info)


def sign_geoms(o):
    parts = o.get('parts') or []
    return [aabb(p) for p in parts] if parts else [aabb(b) for b in (o.get('boxes') or [])[:1]]


def detect(s):
    """per sign: ground / own post / pole-gantry-light / wall support; then propagation: a sign touching a SUPPORTED sign (its post,
    glyph post or plate: stacked plates) is supported too (no mutual support between two floating plates)."""
    G = Ground(s); SUP = supports(s, None); out = []; signs = []
    for o in s['objects']:
        if is_sign(o):
            r = analyse(s, o, G, SUP); r['id'] = o.get('id'); r['category'] = o.get('category'); out.append(r); signs.append(o)
    ch = True
    while ch:
        ch = False
        okg = [(o.get('id'), a) for o, r in zip(signs, out) if r['status'] == 'supported' for a in sign_geoms(o)]
        for o, r in zip(signs, out):
            if r['status'] != 'floating':
                continue
            mine = sign_geoms(o)
            for oid, a in okg:
                if oid == o.get('id'):
                    continue
                if any(gap_xy(a, m) <= TOUCH and a[1][2] >= m[0][2] - TOUCH and a[0][2] <= m[1][2] + TOUCH for m in mine):
                    r['status'] = 'supported'; r['why'] = 'sign-stack:%s' % oid; ch = True; break
    return out, G, SUP


# ------------------------------------------------------------------ fix
def move_xy(o, dxy):
    for k in ('parts', 'boxes'):
        for p in o.get(k) or []:
            p['center'] = [p['center'][0] + float(dxy[0]), p['center'][1] + float(dxy[1]), p['center'][2]]


def move_z(o, dz):
    for k in ('parts', 'boxes'):
        for p in o.get(k) or []:
            p['center'] = [p['center'][0], p['center'][1], p['center'][2] + float(dz)]


def panel_normal(panels):
    for p in panels:
        R = np.asarray(p.get('R', np.eye(3)), float); s = np.asarray(p['size'], float)
        ax = int(np.argmin(s)); n = R[:, ax].copy(); n[2] = 0
        if np.linalg.norm(n) > 0.5:
            return n / np.linalg.norm(n), float(s[ax])
    return np.array([1.0, 0, 0]), 0.06


def refit_box(o):
    A = [aabb(p) for p in o.get('parts') or []]
    if not A or not o.get('boxes'):
        return
    lo = np.min([a[0] for a in A], 0); hi = np.max([a[1] for a in A], 0)
    b = o['boxes'][0]; b['center'] = [float(x) for x in (lo + hi) / 2]; b['size'] = [float(x) for x in (hi - lo)]; b['R'] = np.eye(3).tolist()


class Lidar:
    def __init__(self, key):
        r = np.load(f'{default_ds_staging()}/{key}/materials/points.npz'); self.P = r['P'].astype(float)
        self.k = cKDTree(self.P[:, :2])

    def column(self, c, gz, zb, shafts):
        """best thin vertical column cell within COL_R of c: returns xy or None"""
        idx = self.k.query_ball_point(c[:2], COL_R + 1.0)
        if not idx:
            return None
        Q = self.P[idx]; z0, z1 = gz + 0.3, zb - 0.1
        if z1 - z0 < 0.6:
            return None
        nsl = max(1, int(round((z1 - z0) / 0.1)))
        cell = np.floor(Q[:, :2] / 0.2).astype(int); key = {}
        for (i, j), z in zip(map(tuple, cell), Q[:, 2]):
            key.setdefault((i, j), []).append(z)
        def fill(k):
            z = np.asarray(key.get(k, []))
            z = z[(z >= z0) & (z < z1)]
            return len(np.unique(np.floor((z - z0) / 0.1))) / nsl if len(z) else 0.0
        best = None
        for k in key:
            xy = (np.array(k) + 0.5) * 0.2
            d = float(np.linalg.norm(xy - c[:2]))
            if d > COL_R or any(np.linalg.norm(xy - sxy) < 0.25 for sxy in shafts):
                continue
            f = fill(k)
            if f < COL_FILL:
                continue
            ring = [(k[0] + a, k[1] + b) for a in range(-4, 5) for b in range(-4, 5) if 2.5 <= math.hypot(a, b) <= 4.5]
            rf = np.mean([fill(r) >= 0.5 for r in ring])
            if rf > 0.35:
                continue
            sc = (f - 0.3 * d)
            if best is None or sc > best[0]:
                best = (sc, xy, f, d, rf)
        return None if best is None else dict(xy=best[1], fill=round(best[2], 2), dist=round(best[3], 2), ring=round(float(best[4]), 2))


def fix(s, key):
    rows, G, SUP = detect(s); L = None; log = []; drop = set()
    byid = {o.get('id'): o for o in s['objects']}
    shafts_all = [((x[3][0][:2] + x[3][1][:2]) / 2) for x in SUP if x[4]]
    done = 0
    for r in rows:
        if r['status'] != 'floating':
            continue
        if done:                                        # an earlier fix (shared post / stacked plate) may already carry this one
            cur = {x['id']: x for x in detect(s)[0]}
            if cur.get(r['id'], {}).get('status') == 'supported':
                log.append(dict(id=r['id'], action='S', why='supported after earlier fix: ' + cur[r['id']]['why'])); continue
        done += 1
        o = byid[r['id']]; parts = o.get('parts') or []
        if not parts:                                   # floating glyph -> give it explicit geometry? keep simple: lower box bottom to ground
            bx = o['boxes'][0]; lo, hi = aabb(bx); c = (lo + hi) / 2; gz, _ = G.at(c[0], c[1])
            bx['size'] = [bx['size'][0], bx['size'][1], float(hi[2] - gz)]; bx['center'] = [bx['center'][0], bx['center'][1], float((hi[2] + gz) / 2)]
            log.append(dict(id=r['id'], action='G', why='glyph box extended to the ground (renderer post)')); continue
        panels = [p for p in parts if not is_post(p)]
        A = [aabb(p) for p in panels]; lo = np.min([a[0] for a in A], 0); hi = np.max([a[1] for a in A], 0); c = (lo + hi) / 2
        gz, cats = G.at(c[0], c[1]); n, t = panel_normal(panels)
        # A: attach to a tall pole-like shaft
        cand = []
        for kind, cat, oid, a, shaft, so in SUP:
            if not shaft or kind != 'mount' or not (toks(cat) & POLEISH_W):
                continue
            axy = (a[0][:2] + a[1][:2]) / 2; d = float(np.linalg.norm(axy - c[:2]))
            sgz, _ = G.at(axy[0], axy[1])
            if d <= ATTACH_R and a[1][2] >= lo[2] - TOUCH and (sgz is None or a[0][2] <= sgz + 0.5):
                cand.append((d, axy, a, oid, cat))
        if cand:
            d, axy, a, oid, cat = min(cand, key=lambda x: x[0])
            u = c[:2] - axy; u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else n[:2]
            r_ = float(max(a[1][0] - a[0][0], a[1][1] - a[0][1])) / 2
            tgt = axy + u * (r_ + t / 2 + 0.02); move_xy(o, tgt - c[:2])
            dz = min(0.0, float(a[1][2] - hi[2]))
            if dz < 0:
                move_z(o, dz)
            refit_box(o)
            log.append(dict(id=r['id'], action='A', why=f'attached to {cat} {oid} (shaft {d:.2f} m away, top {a[1][2]:.2f})', moved=round(d, 2), dz=round(dz, 2)))
            continue
        drive_only = bool(cats) and cats <= DRIVE
        if L is None:
            L = Lidar(key)
        col = L.column(c, gz, lo[2], shafts_all)
        if col is not None:
            pxy = np.asarray(col['xy'], float)
            if np.linalg.norm(pxy - c[:2]) > 0.35:
                move_xy(o, pxy + n[:2] * (t / 2 + POST_D / 2) - c[:2]); c = c.copy(); c[:2] = pxy + n[:2] * (t / 2 + POST_D / 2)
            gz2, cats2 = G.at(pxy[0], pxy[1]); gz2 = gz if gz2 is None else gz2
            if bool(cats2) and cats2 <= DRIVE:
                pass
            else:
                top = float(c[2]); o['parts'].append(dict(shape='cyl', axis=2, center=[float(pxy[0]), float(pxy[1]), (top + gz2) / 2], size=[POST_D, POST_D, top - gz2],
                                                         R=np.eye(3).tolist(), rgb=POLE_RGB, role='pole'))
                refit_box(o); o['sign_support'] = dict(src='m_sign_support_ds', action='L', lidar={k: (v if k != 'xy' else [float(x) for x in v]) for k, v in col.items()})
                log.append(dict(id=r['id'], action='L', why='LiDAR thin column -> gold sign-pole template post', **{k: v for k, v in col.items() if k != 'xy'}, post_xy=[round(float(x), 2) for x in pxy]))
                continue
        if not drive_only and r['h'] <= MAX_H:
            pxy = c[:2] - n[:2] * (t / 2 + POST_D / 2); gz2, _ = G.at(pxy[0], pxy[1]); gz2 = gz if gz2 is None else gz2; top = float(c[2])
            o['parts'].append(dict(shape='cyl', axis=2, center=[float(pxy[0]), float(pxy[1]), (top + gz2) / 2], size=[POST_D, POST_D, top - gz2],
                                   R=np.eye(3).tolist(), rgb=POLE_RGB, role='pole'))
            refit_box(o); o['sign_support'] = dict(src='m_sign_support_ds', action='T')
            log.append(dict(id=r['id'], action='T', why='template post behind panel (ground %s)' % sorted(cats)))
            continue
        drop.add(r['id']); done -= 1; log.append(dict(id=r['id'], action='X', why='no LiDAR post, no pole within %.1f m, %s' % (ATTACH_R, 'over carriageway' if drive_only else 'panel > %.0f m' % MAX_H)))
    s['objects'] = [o for o in s['objects'] if o.get('id') not in drop]
    return log, rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out'); ap.add_argument('--fix', action='store_true'); a = ap.parse_args()
    s = json.load(open(a.inp)); t0 = time.time()
    if not a.fix:
        rows, _, _ = detect(s)
        fl = [r for r in rows if r['status'] == 'floating']
        print(json.dumps(dict(key=a.key, n_sign=sum(r['status'] != 'skip' for r in rows), n_floating=len(fl), floating=fl, wall=sum(1 for r in rows if r.get('why', '').startswith('wall:')))))
        sys.exit(0)
    log, rows = fix(s, a.key)
    os.makedirs(a.out, exist_ok=True)
    s2, _, _ = detect(s); nf = sum(r['status'] == 'floating' for r in s2)
    json.dump(dict(key=a.key, n_fix=len(log), fixes=log, n_floating_before=sum(r['status'] == 'floating' for r in rows), n_floating_after=nf, secs=round(time.time() - t0, 1)),
              open(f'{a.out}/m_sign_support_log.json', 'w'), indent=1)
    if log:
        json.dump(s, open(f'{a.out}/scene.json', 'w'))
    print('SIGN_SUPPORT', a.key, len(log), [(x['id'], x['action']) for x in log], 'after', nf)
