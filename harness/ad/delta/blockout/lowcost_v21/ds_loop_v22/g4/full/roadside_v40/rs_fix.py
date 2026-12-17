# -*- coding: utf-8 -*-
"""roadside_v40 roadside object repair (v2b driving), v3.
R1 ground-truth box alignment: nuScenes ground-truth guardrail; v6 templates barrier_jersey / barrier_sawhorse (how=photo) treat ground-truth "length" as "width",
   creating a 3.4x3.0 m square board -> rotate the whole part to the ground-truth long axis and horizontally scale it into the ground-truth box (height, z unchanged); if there is shear (oblique part), do not change.
R1b cone type swap: for nuScenes trafficcone ground truth, those classified by Qwen as drum/panel are replaced with striped construction drum/lane divider panel (do nothing without Qwen result).
R2 Waymo construction cone/drum/panel infill: cluster LiDAR semantic 11 (construction_cone); if no entity near v6 -> place template according to Qwen type.
Usage: python rs_fix.py KEY IN_SCENE OUT_SCENE [--types T.json] [--no-r1] [--no-r2] [--report X.json] [--dry]
"""
import json, sys, os, math, argparse, ast, hashlib
import numpy as np

ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
R1_TMPL = ('furniture.barrier_jersey', 'furniture.barrier_sawhorse')
ALGO = 'rs_v4c_v40'


def _L(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def corners(p):
    c = np.array(p['center'], float); s = np.array(p['size'], float) / 2; R = np.array(p['R'], float)
    return np.array([c + R @ (s * [a, b, d]) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)])


def aabb_box(parts):
    P = np.vstack([corners(p) for p in parts])
    lo, hi = P.min(0), P.max(0)
    return {'frame': -1, 'center': ((lo + hi) / 2).tolist(), 'size': (hi - lo).tolist(), 'R': np.eye(3).tolist()}


def tmpl_of(o):
    it = ((o.get('obj_tmpl') or {}).get('items') or [{}])[0]
    return it.get('template'), it.get('how')


def gt_index(key):
    mp = f'{ST}/{key}/materials/labels/objects_merged.json'
    gt = {}
    if not os.path.exists(mp):
        return gt
    for o in json.load(open(mp))['objects']:
        if o.get('box_src') == 'gt' and o.get('track') and o.get('src_cls') in ('movable_object.barrier', 'movable_object.trafficcone'):
            gt[o['phys_id']] = o
            gt['smallobj:' + str(o.get('src_id'))] = o
    return gt


def gt_mid(g):
    tr = g['track'][len(g['track']) // 2]
    return np.array(tr['center'], float), np.array(tr['size'], float), np.array(tr['R'], float)


def horiz_frame(R):
    """Ground-truth horizontal frame: use only the horizontal component of column 0; y is x rotated by 90 degrees; return None if tilt >8 degrees"""
    if abs(R[2, 2]) < math.cos(math.radians(8)):
        return None
    x = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-12)
    y = np.array([-x[1], x[0]])
    if y @ R[:2, 1] < 0:      # same direction as ground-truth column 1 (always true when ground truth itself is right-handed)
        return None
    Rg = np.array([[x[0], y[0], 0], [x[1], y[1], 0], [0, 0, 1.0]])
    return Rg


# ---------------- templates ----------------
def cone_parts(c, ground, h, d):
    base_h = 0.05
    return [{'shape': 'box', 'center': [c[0], c[1], ground + base_h / 2], 'size': [d * 1.25, d * 1.25, base_h],
             'R': np.eye(3).tolist(), 'rgb': [0.15, 0.15, 0.15], 'role': 'base'},
            {'shape': 'cone', 'center': [c[0], c[1], ground + base_h + (h - base_h) / 2], 'size': [d, d, h - base_h],
             'R': np.eye(3).tolist(), 'rgb': [0.95, 0.42, 0.12], 'role': 'body'}]


def drum_parts(c, ground, h, d, base_d=None):
    """Construction drum: black base + 4 orange-white alternating cylindrical sections"""
    base_h = 0.08
    if h <= base_h + 0.3:
        return None
    base_d = d * 1.3 if base_d is None else base_d
    out = [{'shape': 'cyl', 'center': [c[0], c[1], ground + base_h / 2], 'size': [base_d, base_d, base_h],
            'R': np.eye(3).tolist(), 'rgb': [0.12, 0.12, 0.12], 'role': 'base'}]
    nb = 4; bh = (h - base_h) / nb
    for i in range(nb):
        out.append({'shape': 'cyl', 'center': [c[0], c[1], ground + base_h + bh * (i + 0.5)], 'size': [d, d, bh],
                    'R': np.eye(3).tolist(), 'rgb': [0.95, 0.42, 0.12] if i % 2 == 0 else [0.95, 0.95, 0.92], 'role': 'band'})
    return out


def panel_parts(c, ground, h, tang, width=0.36, lamp=True):
    """Lane divider panel: black base + orange-white alternating vertical panel (panel faces oncoming traffic) + top light; total height = h (light included)"""
    t = np.array([tang[0], tang[1], 0.0]); nt = np.linalg.norm(t)
    if nt < 1e-6:
        return None
    t /= nt
    nrm = np.array([t[1], -t[0], 0.0])        # ensure det(R)=+1
    R = np.c_[nrm, t, [0, 0, 1.0]]
    assert abs(np.linalg.det(R) - 1) < 1e-6
    base_h = 0.08; lamp_h = 0.16 if (lamp and h >= 1.05) else 0.0
    board_h = h - base_h - lamp_h
    if board_h < 0.5:
        return None
    nb = 4; bh = board_h / nb
    out = [{'shape': 'box', 'center': [c[0], c[1], ground + base_h / 2], 'size': [min(0.55, width + 0.2), 0.45, base_h],
            'R': R.tolist(), 'rgb': [0.12, 0.12, 0.12], 'role': 'base'}]
    for i in range(nb):
        out.append({'shape': 'box', 'center': [c[0], c[1], ground + base_h + bh * (i + 0.5)], 'size': [width, 0.05, bh],
                    'R': R.tolist(), 'rgb': [0.95, 0.42, 0.12] if i % 2 == 0 else [0.95, 0.95, 0.92], 'role': 'board'})
    if lamp_h:
        out.append({'shape': 'sph', 'center': [c[0], c[1], ground + base_h + board_h + lamp_h / 2], 'size': [lamp_h] * 3,
                    'R': R.tolist(), 'rgb': [0.98, 0.75, 0.15], 'role': 'light'})
    return out


# ---------------- geometric occupancy ----------------
def occupancy(scene):
    """OBBs of all non-stuff entities (parts; use static boxes if no parts)"""
    out = []
    for o in scene['objects']:
        if o.get('kind') in ('stuff', 'dynamic') or 'poly' in o:
            continue
        ps = _L(o.get('parts') or [])
        if not ps:
            bx = _L(o.get('boxes') or [])
            ps = [b for b in (bx or []) if isinstance(b, dict) and b.get('frame', -1) in (-1, None)]
        for p in ps:
            try:
                out.append((o['id'], np.array(p['center'], float), np.array(p['size'], float),
                            np.array(p.get('R') or np.eye(3), float)))
            except Exception:
                pass
    return out


def _pt_poly_dist(xy, poly):
    """Distance from a point to a convex polygon (CW/CCW), 0 inside"""
    n = len(poly); inside = True; sgn = None; best = 1e9
    for i in range(n):
        a = poly[i]; b = poly[(i + 1) % n]; ab = b - a
        cr = ab[0] * (xy[1] - a[1]) - ab[1] * (xy[0] - a[0])
        if sgn is None and abs(cr) > 1e-12:
            sgn = cr > 0
        elif abs(cr) > 1e-12 and (cr > 0) != sgn:
            inside = False
        L = ab @ ab; t = 0 if L < 1e-12 else np.clip((xy - a) @ ab / L, 0, 1)
        best = min(best, float(np.linalg.norm(xy - (a + t * ab))))
    return 0.0 if inside else best


def hdist_obb(xy, z0, z1, occ):
    """Horizontal distance from point (xy) to each OBB (only those overlapping height [z0,z1]). Pure-yaw boxes use the rectangle formula, others use the XY convex hull of the 8 corners"""
    from scipy.spatial import ConvexHull
    best = (1e9, None)
    for oid, c, s, R in occ:
        pure_yaw = abs(R[2, 2]) > 1 - 1e-6
        if pure_yaw:
            zlo, zhi = c[2] - s[2] / 2, c[2] + s[2] / 2
            if zhi < z0 or zlo > z1:
                continue
            loc = R[:2, :2].T @ (xy - c[:2])
            d = float(np.linalg.norm(np.maximum(np.abs(loc) - s[:2] / 2, 0)))
        else:
            P = np.array([c + R @ (s / 2 * [a, b_, d_]) for a in (-1, 1) for b_ in (-1, 1) for d_ in (-1, 1)])
            if P[:, 2].max() < z0 or P[:, 2].min() > z1:
                continue
            try:
                hv = ConvexHull(P[:, :2]).vertices
                d = _pt_poly_dist(xy, P[hv, :2])
            except Exception:
                d = max(0.0, float(np.linalg.norm(xy - c[:2]) - np.linalg.norm(s) / 2))
        if d < best[0]:
            best = (d, oid)
    return best


def footprint(parts):
    """Final template geometry: z range and horizontal bounding radius (relative to the first part center)"""
    P = np.vstack([corners(p) for p in parts]); c = np.array(parts[0]['center'][:2])
    return float(P[:, 2].min()), float(P[:, 2].max()), float(np.max(np.linalg.norm(P[:, :2] - c, axis=1)))


# ---------------- R1 ----------------
def common_yaw_fix(parts, Rg, tol_deg=12.0, agree_deg=2.0):
    """How many degrees the whole template yaw differs from the ground-truth axis (all parts agree) -> return the unified correction angle (deg); parts tilted or deviations inconsistent -> None"""
    devs = []
    for p in parts:
        Rl = Rg.T @ np.array(p['R'], float)
        if abs(abs(Rl[2, 2]) - 1) > 1e-4:          # part local z must be vertical (yaw only)
            return None
        yaw = math.degrees(math.atan2(Rl[1, 0], Rl[0, 0]))
        dv = yaw - 90 * round(yaw / 90.0)
        if abs(dv) > tol_deg:
            return None
        devs.append(dv)
    devs = np.array(devs); m = float(np.median(devs))
    if np.max(np.abs(devs - m)) > agree_deg:
        return None
    return m


def rot_parts_about(parts, pivot_xy, deg):
    """Rotate all parts about the vertical axis (through pivot) by deg: centers and R rotate together"""
    t = math.radians(deg); Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
    out = []
    for p in parts:
        c = np.array(p['center'], float); q = dict(p)
        v = Rz[:2, :2] @ (c[:2] - pivot_xy)
        q['center'] = [float(pivot_xy[0] + v[0]), float(pivot_xy[1] + v[1]), float(c[2])]
        q['R'] = (Rz @ np.array(p['R'], float)).tolist()
        out.append(q)
    return out


def r1_fix(scene, key, rep, gt):
    if not key.startswith('nuscenes_'):
        return 0
    n = 0
    for o in scene['objects']:
        if o.get('kind') != 'static' or not o.get('parts') or o.get('lparts'):
            continue
        tn, how = tmpl_of(o)
        if tn not in R1_TMPL or how != 'photo':          # only fix template sources known to be problematic
            continue
        g = gt.get(o.get('id')) or gt.get(o.get('v03_entity'))
        if g is None or g.get('src_cls') != 'movable_object.barrier':
            continue
        parts = _L(o['parts'])
        gc, gs, R = gt_mid(g)
        Rg = horiz_frame(R)
        if Rg is None:
            rep.setdefault('r1_reject', []).append([o['id'], 'gt_tilt']); continue
        ax0, ax1 = Rg[:2, 0], Rg[:2, 1]
        dv = common_yaw_fix(parts, Rg)
        if dv is None:
            rep.setdefault('r1_reject', []).append([o['id'], 'parts_yaw_inconsistent']); continue
        if abs(dv) > 1e-6:
            P0 = np.vstack([corners(p) for p in parts]); piv = (P0[:, :2].min(0) + P0[:, :2].max(0)) / 2
            parts = rot_parts_about(parts, piv, -dv)     # first align the whole to the ground-truth axis (center and axis rotate together), then measure the footprint
        P = np.vstack([corners(p) for p in parts])
        loc = np.stack([(P[:, :2] - gc[:2]) @ ax0, (P[:, :2] - gc[:2]) @ ax1], 1)
        ext = loc.max(0) - loc.min(0)
        gsh = gs[:2]; sg = int(np.argmin(gsh))
        if not (ext[sg] - gsh[sg] > 0.5 and ext[sg] > 1.6 * gsh[sg]):
            continue
        mid = (loc.max(0) + loc.min(0)) / 2
        if np.linalg.norm(mid) > 0.5:                    # if the footprint center is too far from the ground-truth center, do not move it
            rep.setdefault('r1_reject', []).append([o['id'], 'mid_far', mid.round(2).tolist()]); continue
        rot = 0.0 if int(np.argmax(ext)) == int(np.argmax(gsh)) else math.pi / 2
        Rrot = np.array([[math.cos(rot), -math.sin(rot), 0], [math.sin(rot), math.cos(rot), 0], [0, 0, 1.0]])
        e_after = ext[::-1] if rot else ext
        D = np.diag([gsh[0] / e_after[0], gsh[1] / e_after[1], 1.0])
        new = []; bad = None
        for p in parts:
            c = np.array(p['center'], float)
            cl = np.array([(c[:2] - gc[:2]) @ ax0 - mid[0], (c[:2] - gc[:2]) @ ax1 - mid[1], 0.0])
            cl = D @ (Rrot @ cl)
            cw = gc[:2] + Rg[:2, :2] @ cl[:2]
            Rl = Rrot @ (Rg.T @ np.array(p['R'], float))
            B = D @ Rl                                    # compute part axes with the real affine transform
            f = np.linalg.norm(B, axis=0)
            Bn = B / f
            if np.max(np.abs(Bn.T @ Bn - np.eye(3))) > 1e-3:
                bad = 'shear'; break
            q = dict(p)
            q['center'] = [float(cw[0]), float(cw[1]), float(c[2])]
            q['R'] = (Rg @ Bn).tolist()
            q['size'] = (np.array(p['size'], float) * f).tolist()
            new.append(q)
        if bad:
            rep.setdefault('r1_reject', []).append([o['id'], bad]); continue
        P2 = np.vstack([corners(p) for p in new])
        loc2 = np.stack([(P2[:, :2] - gc[:2]) @ ax0, (P2[:, :2] - gc[:2]) @ ax1], 1)
        lo2, hi2 = loc2.min(0), loc2.max(0)
        if (np.any(lo2 < -gsh / 2 - 0.15) or np.any(hi2 > gsh / 2 + 0.15) or not np.all(np.isfinite(P2))
                or abs((P2[:, 2].max() - P2[:, 2].min()) - (P[:, 2].max() - P[:, 2].min())) > 0.02):
            rep.setdefault('r1_reject', []).append([o['id'], 'out_of_gt', lo2.round(2).tolist(), hi2.round(2).tolist()]); continue
        o['parts'] = new
        o['boxes'] = [aabb_box(new)]
        o.setdefault('roadside_v40', {})['r1'] = {
            'algo': ALGO, 'why': 'template footprint vs GT box mismatch', 'gt_size': gsh.round(3).tolist(),
            'old_ext': ext.round(3).tolist(), 'new_ext': (hi2 - lo2).round(3).tolist(), 'rot90': bool(rot)}
        rep.setdefault('r1', []).append([o['id'], tn, ext.round(2).tolist(), (hi2 - lo2).round(2).tolist()])
        n += 1
    return n


def r1b_candidates(scene, key, gt):
    """nuScenes ground-truth cone (v6 cone template, static, GT height >=0.9 m) -> Qwen candidates"""
    out = []
    if not key.startswith('nuscenes_'):
        return out
    T = np.array([np.array(f['c2w'])[:2, 3] for f in scene['frames']])
    for o in scene['objects']:
        if o.get('kind') != 'static' or not o.get('parts') or o.get('lparts'):
            continue
        tn, _ = tmpl_of(o)
        if tn not in ('furniture.cone', None):
            continue
        g = gt.get(o.get('id')) or gt.get(o.get('v03_entity'))
        if g is None or g.get('src_cls') != 'movable_object.trafficcone':
            continue
        gc, gs, R = gt_mid(g)
        if gs[2] < 0.9 or abs(R[2, 2]) < math.cos(math.radians(10)):
            continue
        P = np.vstack([corners(p) for p in _L(o['parts'])])
        out.append(dict(oid=o['id'], m=gc.tolist(), ground=float(gc[2] - gs[2] / 2), h=float(gs[2]), R=R.tolist(),
                        gs=gs.tolist(), old_bottom=float(P[:, 2].min()), tang=traj_tangent(gc[:2], T).tolist()))
    return out


def r1b_fix(scene, key, rep, gt, types):
    if types is None:
        return 0
    n = 0
    byid = {o['id']: o for o in scene['objects']}
    for q in r1b_candidates(scene, key, gt):
        t = types.get(q['oid'])
        if t is None or not geo_ok(t, q):
            continue
        kind = t['type']
        # v4b looking at crops: in nuScenes Qwen mostly answers panel for fence posts / A-frame signs (0472), single-view drum is also unstable -> R1b only replaces those where both views answer drum
        if kind != 'drum' or t.get('why') != 'agree':
            continue
        o = byid[q['oid']]; gs = np.array(q['gs']); m = np.array(q['m'])
        ground = q['ground']
        if abs(ground - q['old_bottom']) > 0.3:          # GT bottom and old model bottom do not match -> ground untrustworthy, do not change
            rep.setdefault('r1b_reject', []).append([q['oid'], 'ground_mismatch', round(ground - q['old_bottom'], 2)]); continue
        short = float(min(gs[0], gs[1]))
        if kind == 'drum':
            base_d = short; d = base_d / 1.3                # base does not exceed the GT short side
            if d < 0.25:
                rep.setdefault('r1b_reject', []).append([q['oid'], 'too_narrow', round(short, 2)]); continue
            new = drum_parts(m, ground, float(gs[2]), d, base_d)
            tmpl = 'furniture.drum'
        else:
            Rg = horiz_frame(np.array(q['R'], float))
            if Rg is None:
                continue
            longax = Rg[:2, 1] if gs[1] >= gs[0] else Rg[:2, 0]   # plate width along the GT long edge -> tangent takes the GT short-edge direction
            tang = np.array([-longax[1], longax[0]])
            new = panel_parts(m, ground, float(min(gs[2], 1.4)), tang, width=float(min(0.36, max(gs[0], gs[1]) - 0.2)))
            tmpl = 'furniture.channelizer_panel'
        if new is None:
            continue
        # project all corners into the GT frame and accept per side
        Rg = horiz_frame(np.array(q['R'], float))
        if Rg is None:
            continue
        P2 = np.vstack([corners(p) for p in new])
        loc = np.stack([(P2[:, :2] - m[:2]) @ Rg[:2, 0], (P2[:, :2] - m[:2]) @ Rg[:2, 1]], 1)
        if kind == 'drum':   # cylinder: diameter <= GT short side already guarantees it is inside the box (the corner method treats a cylinder as a box and misjudges at 45 deg)
            inb = True
        else:
            inb = not (np.any(loc.min(0) < -gs[:2] / 2 - 0.1) or np.any(loc.max(0) > gs[:2] / 2 + 0.1))
        if not inb or P2[:, 2].max() > ground + gs[2] + 0.05:
            rep.setdefault('r1b_reject', []).append([q['oid'], 'out_of_gt', kind]); continue
        o['parts'] = new
        o['boxes'] = [aabb_box(new)]
        o['obj_tmpl'] = {'version': 'roadside_v40', 'family': 'furniture',
                         'items': [{'item': o['id'], 'template': tmpl, 'how': 'gt_cone+qwen'}]}
        o.setdefault('roadside_v40', {})['r1b'] = {'algo': ALGO, 'why': f'qwen {t.get("per")} -> {kind}', 'gt_size': gs.round(3).tolist()}
        rep.setdefault('r1b', []).append([q['oid'], kind, gs.round(2).tolist(), t.get('per')])
        n += 1
    return n


# ---------------- R2 ----------------
def _cluster(P, r):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(P) == 0:
        return np.zeros(0, int), 0
    pr = cKDTree(P[:, :2]).query_pairs(r, output_type='ndarray')
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P)))
    return connected_components(A, directed=False)[::-1]


def traj_dist(xy, T):
    if len(T) == 0:
        return -1.0
    if len(T) == 1:
        return float(np.linalg.norm(xy - T[0]))           # checker #14
    best = 1e9
    for a, b in zip(T[:-1], T[1:]):
        ab = b - a; L = ab @ ab
        t = 0 if L < 1e-9 else np.clip((xy - a) @ ab / L, 0, 1)
        best = min(best, float(np.linalg.norm(xy - (a + t * ab))))
    return best


def traj_tangent(xy, T):
    best = (1e9, np.array([1.0, 0.0]))
    for a, b in zip(T[:-1], T[1:]):
        ab = b - a; L = ab @ ab
        if L < 1e-6:
            continue
        t = np.clip((xy - a) @ ab / L, 0, 1)
        d = float(np.linalg.norm(xy - (a + t * ab)))
        if d < best[0]:
            best = (d, ab / math.sqrt(L))
    return best[1]


def _quadrants(Q, xy):
    ang = np.arctan2(Q[:, 1] - xy[1], Q[:, 0] - xy[0])
    return len(np.unique(np.floor((ang + np.pi) / (np.pi / 2)).astype(int) % 4))


def _inside_hull(Q2, xy, margin=0.05):
    """xy inside the XY convex hull of a point set (and >=margin from the edge)"""
    from scipy.spatial import Delaunay, ConvexHull
    try:
        if Delaunay(Q2).find_simplex(xy[None])[0] < 0:
            return False
        hv = ConvexHull(Q2).vertices
        return _pt_poly_dist_edge(xy, Q2[hv]) >= margin
    except Exception:
        return False


def _pt_poly_dist_edge(xy, poly):
    best = 1e9
    for i in range(len(poly)):
        a = poly[i]; b = poly[(i + 1) % len(poly)]; ab = b - a; L = ab @ ab
        t = 0 if L < 1e-12 else np.clip((xy - a) @ ab / L, 0, 1)
        best = min(best, float(np.linalg.norm(xy - (a + t * ab))))
    return best


def _plane(Q, xy):
    """Robust plane fit -> (z@xy, slope, inliers) or None (full rank, condition number, residual, inlier hull contains xy)"""
    if len(Q) < 8:
        return None
    A = np.c_[Q[:, 0] - xy[0], Q[:, 1] - xy[1], np.ones(len(Q))]
    if np.linalg.matrix_rank(A) < 3 or np.linalg.cond(A) > 1e3:
        return None
    keep = np.ones(len(Q), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], Q[keep, 2], rcond=None)[0]
        r = Q[:, 2] - A @ coef
        mad = float(np.median(np.abs(r[keep]))) + 1e-6
        keep = np.abs(r) < max(3 * mad, 0.05)
    if keep.sum() < 8 or np.linalg.matrix_rank(A[keep]) < 3 or np.linalg.cond(A[keep]) > 1e3:
        return None
    coef = np.linalg.lstsq(A[keep], Q[keep, 2], rcond=None)[0]
    r = Q[keep, 2] - A[keep] @ coef
    if float(np.median(np.abs(r))) > 0.06 or not _inside_hull(Q[keep, :2], xy):
        return None
    return float(coef[2]), float(np.hypot(coef[0], coef[1]))


def local_ground(Gp, xy):
    """Local ground -> (z, slope) or None (both branches fit a plane to get the slope, and xy must be inside the inlier hull).
    First within 0.7 m of the foot (>=8 points), otherwise within 2.5 m."""
    d = np.linalg.norm(Gp[:, :2] - xy, axis=1)
    r = _plane(Gp[d < 0.7], xy)
    if r is not None:
        return r
    Q = Gp[d < 2.5]
    if len(Q) < 15:
        return None
    return _plane(Q, xy)


def r2_candidates(scene, key, rep):
    """Waymo LiDAR semantic 11 clustering -> candidates after rule filtering (does not modify the scene)"""
    if not key.startswith('waymo_'):
        return []
    pp = f'{ST}/{key}/materials/points.npz'
    if not os.path.exists(pp):
        return []
    T = np.array([np.array(f['c2w'])[:2, 3] for f in scene['frames']])
    if len(T) < 2:
        return []
    d = np.load(pp); P = d['P'].astype(np.float64); L = d['lidar_seg']
    C = P[L == 11]
    if len(C) < 10:
        return []
    G = P[np.isin(L, (17, 18, 19, 20, 21, 22))]
    from scipy.spatial import cKDTree
    gt_tree = cKDTree(G[:, :2]) if len(G) else None
    lab, n = _cluster(C, 0.35)
    out = []
    for i in range(n):
        c = C[lab == i]
        if len(c) < 15:
            continue
        m = np.array([float(v) for v in np.median(c, 0)])
        xy = c[:, :2] - m[:2]
        ev = np.linalg.eigh(np.cov(xy.T))[1]
        pl = xy @ ev
        span = pl.max(0) - pl.min(0)                       # main direction span
        if span.max() > 1.0:
            rep.setdefault('r2_skip', []).append(['long', np.round(m, 1).tolist(), span.round(2).tolist()]); continue
        # ground: median of ground-class LiDAR within 1.5 m, must be dense enough and flat enough; if no reliable ground, do not add
        if gt_tree is None:
            rep.setdefault('r2_skip', []).append(['no_ground', np.round(m, 1).tolist()]); continue
        idx = gt_tree.query_ball_point(m[:2], 1.5)
        if len(idx) < 15:
            idx = gt_tree.query_ball_point(m[:2], 2.5)
        if len(idx) < 15:
            rep.setdefault('r2_skip', []).append(['no_ground', np.round(m, 1).tolist(), len(idx)]); continue
        lg = local_ground(G[idx], m[:2])
        if lg is None:
            rep.setdefault('r2_skip', []).append(['ground_uneven', np.round(m, 1).tolist()]); continue
        ground, slope = lg
        zc = np.sort(c[:, 2])
        lo_z = float(zc[min(2, len(zc) - 1)]); hi_z = float(zc[max(len(zc) - 3, 0)])   # drop 2 outliers at each end
        if lo_z - ground > 0.5 or ground - lo_z > 0.3:
            rep.setdefault('r2_skip', []).append(['ground_conflict', np.round(m, 1).tolist(), round(lo_z - ground, 2)]); continue
        h = hi_z - ground
        if h < 0.3 or h > 2.2:
            rep.setdefault('r2_skip', []).append(['height', np.round(m, 1).tolist(), round(h, 2)]); continue
        oid = 'rs_wcone_' + hashlib.sha1(f'{key}:{m[0]:.2f}:{m[1]:.2f}:{h:.2f}:{ground:.2f}'.encode()).hexdigest()[:10]
        out.append(dict(oid=oid, m=m.tolist(), ground=ground, slope=slope, h=h, n=int(len(c)), span=span.round(2).tolist(),
                        tang=traj_tangent(m[:2], T).tolist(), traj_d=traj_dist(m[:2], T)))
    return out


def size_type(h):
    """Height rule when no Qwen result (r1 image look: accumulated LiDAR stretches a 0.7 m cone to 0.75-0.95 m)"""
    if h < 1.0:
        return 'cone'
    if h < 1.6:
        return 'drum'
    return None


def geo_of(q):
    return [q['m'][0], q['m'][1], q['m'][2] if len(q['m']) > 2 else 0.0, q['h'], q['ground']] + list(q.get('gs') or [])


def geo_ok(t, q):
    g = t.get('geo'); h = geo_of(q)
    return g is not None and len(g) == len(h) and all(abs(a - b) < 0.005 for a, b in zip(g, h))


def r2_fix(scene, key, rep, types=None):
    cands = r2_candidates(scene, key, rep)
    occ = occupancy(scene)
    ids = set(o['id'] for o in scene['objects']); added = 0
    for q in cands:
        if q['oid'] in ids:
            continue
        m = np.array(q['m']); ground = q['ground']; h = q['h']
        how = 'lidar_seg11_size'; kind = size_type(h)
        if types is not None:
            t = types.get(q['oid'])
            if t is None or not geo_ok(t, q):
                rep.setdefault('r2_skip', []).append(['no_type', np.round(m, 1).tolist()]); continue
            if t['type'] in ('cone', 'drum', 'panel'):
                kind = t['type']; how = 'lidar_seg11_qwen:' + t.get('why', '')
            elif t['type'] == 'skip':
                kind = None
            elif t['type'] != 'size_rule':
                rep.setdefault('r2_skip', []).append(['bad_type', t['type']]); continue
        if kind == 'cone' and h >= 1.3:
            kind = None
        if kind is None:
            rep.setdefault('r2_skip', []).append(['type', np.round(m, 1).tolist(), round(h, 2)]); continue
        if kind == 'drum':
            hh = float(np.clip(h, 0.9, 1.1)); parts = drum_parts(m, ground, hh, 0.58)
            cat = 'construction_barrel'; tmpl = 'furniture.drum'
        elif kind == 'panel':
            hh = float(np.clip(h, 0.95, 1.3)); parts = panel_parts(m, ground, hh, q['tang'])
            cat = 'barrier'; tmpl = 'furniture.channelizer_panel'
        else:
            hh = float(np.clip(h - 0.05, 0.45, 0.8)); dcone = float(np.clip(0.42 * hh, 0.25, 0.36))
            parts = cone_parts(m, ground, hh, dcone); cat = 'traffic_cone'; tmpl = 'furniture.cone'
        if parts is None:
            continue
        z0, z1, rad = footprint(parts)                    # use the final geometry
        if q['slope'] * rad > 0.05:                       # on a slope, if one side of the base floats/is buried >5 cm, do not add
            rep.setdefault('r2_skip', []).append(['slope', np.round(m, 1).tolist(), round(q['slope'], 3)]); continue
        if q['traj_d'] < 1.0 + rad:
            rep.setdefault('r2_skip', []).append(['on_traj', np.round(m, 1).tolist(), round(q['traj_d'], 2)]); continue
        dd, oid_near = hdist_obb(m[:2], z0, z1, occ)
        if dd < rad + 0.1:
            rep.setdefault('r2_skip', []).append(['occupied', np.round(m, 1).tolist(), oid_near]); continue
        ids.add(q['oid'])
        Pz = np.vstack([corners(p) for p in parts])
        scene['objects'].append({
            'id': q['oid'], 'category': cat, 'kind': 'static', 'parts': parts, 'boxes': [aabb_box(parts)],
            'src': 'roadside_v40_r2',
            'provenance': f"observed: Waymo lidar_segmentation class 11 (construction_cone) cluster n={q['n']}, "
                          f"span={q['span']}, h={h:.2f}; template {tmpl} ({how}); ground=local LiDAR ground (median under foot / robust plane); "
                          f"static over the whole segment (no per-point time in points.npz)",
            'obj_tmpl': {'version': 'roadside_v40', 'family': 'furniture',
                         'items': [{'item': q['oid'], 'template': tmpl, 'how': how}]}})
        for p in parts:
            occ.append((q['oid'], np.array(p['center'], float), np.array(p['size'], float), np.array(p['R'], float)))
        rep.setdefault('r2', []).append([q['oid'], kind, np.round(m, 2).tolist(), round(float(Pz[:, 2].max() - Pz[:, 2].min()), 2), q['n'], how])
        added += 1
    return added


def src_hashes(key):
    """Data versions used by the candidates"""
    out = {}
    for nm in ('points.npz', 'labels/objects_merged.json'):
        p = f'{ST}/{key}/materials/{nm}'
        out[nm] = sha1_file(p) if os.path.exists(p) else None
    return out


def load_types(path, key, scene_sha1):
    tj = json.load(open(path))
    if tj.get('key') != key or tj.get('scene_sha1') != scene_sha1 or tj.get('algo') != ALGO or tj.get('src') != src_hashes(key):
        sys.exit(f'refuse: types file mismatch (key/scene_sha1/algo/src) {path}')
    return tj['res']


def same(a, b):
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('key'); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--no-r1', action='store_true'); ap.add_argument('--no-r2', action='store_true')
    ap.add_argument('--report'); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--types', help='rs_wvlm.py output (Qwen types); if given it must exist and match')
    a = ap.parse_args()
    allp = [x for x in (a.inp, a.out, a.out + '.new', a.report, a.types) if x]
    for i in range(len(allp)):                             # covers out.new, hard links
        for j in range(i + 1, len(allp)):
            if same(allp[i], allp[j]):
                sys.exit(f'refuse: path collision {allp[i]} ~ {allp[j]}')
    raw = open(a.inp, 'rb').read()                         # read once, hash and parse use the same bytes
    s = json.loads(raw); scene_sha1 = hashlib.sha1(raw).hexdigest()
    types = load_types(a.types, a.key, scene_sha1) if a.types else None
    rep = {'key': a.key, 'inp': a.inp, 'algo': ALGO, 'scene_sha1': scene_sha1}
    gt = gt_index(a.key)
    rep['n_r1'] = 0 if a.no_r1 else r1_fix(s, a.key, rep, gt)
    rep['n_r1b'] = 0 if a.no_r1 else r1b_fix(s, a.key, rep, gt, types)
    rep['n_r2'] = 0 if a.no_r2 else r2_fix(s, a.key, rep, types)
    if not a.dry:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        tmp = a.out + '.new'
        if os.path.lexists(tmp):                           # do not auto-delete (may be another concurrent process), exit if exclusive create fails
            sys.exit(f'refuse: {tmp} exists (another run or a crashed run; check and remove by hand)')
        with open(tmp, 'x') as f:
            json.dump(s, f)
        os.replace(tmp, a.out)
    if a.report:
        with open(a.report, 'w') as f:
            json.dump(rep, f, ensure_ascii=False, indent=1, default=str)
    print(a.key, 'r1', rep['n_r1'], 'r1b', rep['n_r1b'], 'r2', rep['n_r2'], 'r2_skip', len(rep.get('r2_skip', [])),
          'r1_reject', len(rep.get('r1_reject', [])), 'r1b_reject', len(rep.get('r1b_reject', [])))


if __name__ == '__main__':
    main()
