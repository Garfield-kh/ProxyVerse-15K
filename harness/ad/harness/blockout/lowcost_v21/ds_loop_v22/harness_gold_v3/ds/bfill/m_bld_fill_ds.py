

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, collections, copy, glob, json, math, os, sys
import numpy as np
from shapely.geometry import Polygon, Point, LineString, MultiPoint
from shapely.ops import unary_union
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/bld'))
import m_bld_lidar_ds as B
_D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, _D + '/g4/code/modules_ds'); sys.path.insert(0, _D + '/harness_gold_v3/ds/pole')
import m_veg_ds as MV

NAME = 'm_bld_fill_ds'
COV_MAX, NEAR_M, MIN_PTS, H_MIN = 0.3, 60.0, 60, 3.0
MIN_AREA, MIN_HALFW, FREE_MAX, RECT_FILL = 20.0, 1.5, 0.5, 0.85
NOBUILD_CATS = ('sidewalk', 'curb', 'island', 'median', 'marking', 'ped_crossing', 'walkway')
TRUNK_PAD, TREE_BLD, TREE_VEG = 0.8, 0.6, 0.3
DEPTH_MIN_ABS, HD_MAX = 3.5, 3.0
OCC_GAP, ROAD_PAD = 0.6, 0.6

def crown_trunk(o):

    prims = [b for f in ('parts', 'boxes') for b in B.L(o.get(f)) if isinstance(b, dict) and 'center' in b]
    t = o.get('obj_tmpl')
    if isinstance(t, dict):
        for it in t.get('items') or []:
            for f in ('parts', 'boxes'):
                prims += [b for b in B.L(it.get(f)) if isinstance(b, dict) and 'center' in b]
    tr = [b for b in prims if (b.get('role') or b.get('sub')) == 'trunk']
    cr = [b for b in prims if (b.get('role') or b.get('sub')) == 'crown' or b.get('shape') == 'ell']
    txy = np.asarray(tr[0]['center'], float)[:2] if tr else (np.asarray(cr[0]['center'], float)[:2] if cr else None)
    ce = (np.asarray(cr[0]['center'], float), np.abs(np.asarray(cr[0]['size'], float)) / 2) if cr else None
    return txy, ce

def rectify(F, u):

    from shapely import affinity
    from shapely.geometry import box as sbox
    from scipy import ndimage
    th = math.degrees(math.atan2(u[1], u[0])); c0 = F.centroid
    G = affinity.rotate(F, -th, origin=c0)
    x0, y0, x1, y1 = G.bounds; nx, ny = int(math.ceil(x1 - x0)) + 1, int(math.ceil(y1 - y0)) + 1
    M = np.zeros((nx, ny), bool)
    for i in range(nx):
        for j in range(ny):
            b = sbox(x0 + i, y0 + j, x0 + i + 1, y0 + j + 1)
            M[i, j] = G.intersection(b).area >= 0.95
    M = ndimage.binary_opening(M, iterations=1)
    lab, n = ndimage.label(M)
    if n == 0:
        return Polygon()
    k = 1 + int(np.argmax(ndimage.sum(M, lab, range(1, n + 1))))
    I, J = np.nonzero(lab == k)
    R = unary_union([sbox(x0 + i, y0 + j, x0 + i + 1, y0 + j + 1) for i, j in zip(I, J)]).buffer(0).simplify(0.01)
    return B.largest(affinity.rotate(R, th, origin=c0))

def max_rect(M):

    nx, ny = M.shape; h = np.zeros(ny, int); best = (0, None)
    for i in range(nx):
        h = np.where(M[i], h + 1, 0)
        st = []
        for j in range(ny + 1):
            cur = h[j] if j < ny else 0
            s0 = j
            while st and st[-1][1] >= cur:
                s0, hh = st.pop()
                a = hh * (j - s0)
                if a > best[0]:
                    best = (a, (i - hh + 1, s0, i, j - 1))
            st.append((s0, cur))
    return best[1]

def rects_in(F, u, min_area, nmax=3):

    from shapely import affinity
    from shapely.geometry import box as sbox
    from shapely import contains_xy
    th = math.degrees(math.atan2(u[1], u[0])); c0 = F.centroid; c = 0.5
    G = affinity.rotate(F, -th, origin=c0)
    x0, y0, x1, y1 = G.bounds; nx, ny = int(math.ceil((x1 - x0) / c)), int(math.ceil((y1 - y0) / c))
    if nx < 2 or ny < 2:
        return []
    Gi = G.buffer(-0.01)
    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    ok = np.ones((nx, ny), bool)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1), (.5, .5)):
        ok &= contains_xy(Gi, x0 + (I + dx) * c, y0 + (J + dy) * c)
    out = []
    for _ in range(nmax):
        r = max_rect(ok)
        if r is None:
            break
        i0, j0, i1, j1 = r
        w, l = (i1 - i0 + 1) * c, (j1 - j0 + 1) * c
        if w * l < min_area or min(w, l) < 2 * MIN_HALFW:
            break
        bx = sbox(x0 + i0 * c, y0 + j0 * c, x0 + (i1 + 1) * c, y0 + (j1 + 1) * c)
        out.append(affinity.rotate(bx, th, origin=c0))
        g = int(math.ceil(0.6 / c))
        ok[max(i0 - g, 0):i1 + g + 1, max(j0 - g, 0):j1 + g + 1] = False
    return out

def chunks(r, max_len=40.0):

    ax = B.footprint_axes(r)
    if ax is None or ax[3] < 80:
        return [r]
    mr, P, u, ln, wd = ax
    n = int(math.ceil(ln / max_len)); v = np.array([-u[1], u[0]]); ctr = P.mean(0)
    out = []
    for k in range(n):
        a0, a1 = -ln / 2 + k * ln / n, -ln / 2 + (k + 1) * ln / n
        q = [ctr + u * a0 + v * wd / 2, ctr + u * a1 + v * wd / 2, ctr + u * a1 - v * wd / 2, ctr + u * a0 - v * wd / 2]
        out.append(Polygon([tuple(x) for x in q]).intersection(r).buffer(0))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--retree', type=int, default=1)
    a = ap.parse_args()
    S = json.load(open(a.inp)); S0n = len(S['objects'])
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
    Ld = B.Lidar(a.key, cams)
    path = LineString(cams[:, :2]) if len(cams) > 1 else None
    corridor = path.buffer(B.CORRIDOR_M) if path is not None else Polygon()
    road = []
    for o in S['objects']:
        if (str(o.get('category', '')).lower() in B.ROAD_CATS or any(w in str(o.get('category', '')).lower() for w in NOBUILD_CATS)) and o.get('poly'):
            try:
                road.append(Polygon(np.asarray(B.L(o['poly']), float)[:, :2]).buffer(0))
            except Exception:
                pass
    forbid = unary_union(road).buffer(ROAD_PAD).union(corridor.buffer(0.3))
    occ = []; bfp = []
    for o in S['objects']:
        c = str(o.get('category', '')).lower()
        if c in ('building', 'wall'):
            g = B.geom(o)
            if g is not None:
                occ.append(g[0].buffer(OCC_GAP))
                if c == 'building':
                    bfp.append(g[0])
    obs = []
    trees = []
    for i, o in enumerate(S['objects']):
        c = str(o.get('category', '')).lower()
        if c in ('tree', 'palm', 'vegetation') or 'tree' in c:
            txy, ce = crown_trunk(o)
            if txy is not None:
                trees.append((i, txy, ce))
            continue
        if B.is_bld(o) or o.get('kind') not in ('static', 'dynamic', 'human') or o.get('poly'):
            continue
        bs = [b for b in B.L(o.get('boxes')) if isinstance(b, dict) and 'center' in b] or [p for p in B.L(o.get('parts')) if isinstance(p, dict) and 'center' in p]
        rs = []
        for b in bs:
            try:
                rs.append(B.rect(b)[0])
            except Exception:
                pass
        if rs:
            obs.append(unary_union(rs).buffer(0.8 if o.get('kind') in ('dynamic', 'human') else 0.3))
    for f in sorted(glob.glob(f'{B.STG}/{a.key}/materials/labels/*_seq/objects_gt.json')):
        try:
            for t in json.load(open(f)):
                rs = []
                for b in t.get('track', []):
                    try:
                        rs.append(B.rect(b)[0])
                    except Exception:
                        pass
                if rs:
                    obs.append(unary_union(rs).buffer(0.5))
        except Exception:
            pass
    forbid = unary_union([forbid] + obs).buffer(0)
    U = unary_union([g.buffer(1.0) for g in bfp]) if bfp else Polygon()
    free = Ld.free_poly()
    RG = MV.raster(S, a.key)

    d = np.load(f'{B.STG}/{a.key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
    Xall = d['xyz'].astype(float); isb = np.isin(d['sem'], [cls.index(c) for c in B.STRUCT_CLS if c in cls]); isv = d['sem'] == (cls.index('vegetation') if 'vegetation' in cls else -1)
    log = dict(key=a.key, module=NAME, retree=a.retree, clusters=0, cand=[], added=[], dropped_trees=[])
    cl = Ld.clusters(); log['clusters'] = len(cl)
    added = []; drop_trees = set()
    from shapely import contains_xy
    pieces = []
    for c in sorted(cl, key=lambda c: -len(c['idx'])):
        for r in chunks(c['rect']):
            idx = c['idx'][contains_xy(r.buffer(0.01), Ld.Xs[c['idx'], 0], Ld.Xs[c['idx'], 1])]
            if len(idx):
                ax = B.footprint_axes(r)
                pieces.append(dict(rect=r, idx=idx, len=ax[3] if ax else 0.0, wid=ax[4] if ax else 0.0))
    for c in pieces:
        r = c['rect']; P = Ld.Xs[c['idx']]; hs = Ld.hs[c['idx']]
        rec = dict(cx=round(r.centroid.x, 1), cy=round(r.centroid.y, 1), len=round(c['len'], 1), wid=round(c['wid'], 1), npts=int(len(P)))
        cov = r.intersection(U).area / max(r.area, 1e-6); rec['cov'] = round(cov, 2)
        dp = r.distance(path) if path is not None else 0.0; rec['dpath'] = round(dp, 1)
        if cov >= COV_MAX:
            rec['skip'] = 'covered'; log['cand'].append(rec); continue
        if dp > NEAR_M or len(P) < MIN_PTS or float(np.percentile(hs, 95)) < H_MIN:
            rec['skip'] = 'far/weak'; log['cand'].append(rec); continue
        ax = B.footprint_axes(r)
        if ax is None:
            rec['skip'] = 'axes'; log['cand'].append(rec); continue
        mr, Pq, u, ln, wd = ax
        F0 = r
        if wd < B.THIN_W:
            depth = min(max(B.DEPTH_K * ln, B.DEPTH_MIN), B.DEPTH_MAX)
            F0 = B.extrude(r, cams, depth)

        tpad = []
        retree_here = []
        for (ti, txy, ce) in trees:
            if ti in drop_trees:
                continue
            inside = F0.contains(Point(*txy))
            bfrac = vfrac = 0.0
            if inside and ce is not None:
                m = (((Xall - ce[0]) / (ce[1] + 0.3)) ** 2).sum(1) <= 1
                bfrac = float(isb[m].mean()) if m.any() else 0.0
                vfrac = float(isv[m].mean()) if m.any() else 1.0
            if a.retree and inside and bfrac >= TREE_BLD and vfrac < TREE_VEG:
                retree_here.append((ti, round(bfrac, 2)))
            else:
                tpad.append(Point(*txy).buffer(TRUNK_PAD))
        occA = unary_union(occ + [g.buffer(0.3) for g in added] + tpad) if (occ or added or tpad) else Polygon()
        F = F0.difference(free.difference(r.buffer(1.5))).difference(forbid).difference(occA).buffer(0)
        F = B.largest(F)
        F = B.largest(F.buffer(-0.4, join_style=2).buffer(0.4, join_style=2)) if not F.is_empty else F
        if F.is_empty:
            rec['skip'] = 'clipped empty'; log['cand'].append(rec); continue
        boxes = rects_in(F, u, MIN_AREA)
        if not boxes:
            rec['skip'] = f'no box (clipped area {F.area:.1f})'; log['cand'].append(rec); continue
        for bi, F in enumerate(boxes):
            rb = dict(rec, box=bi, area=round(F.area, 1))
            sup = B.struct_support(Ld, F, 1.0)
            if len(sup) < MIN_PTS:
                rb['skip'] = f'support {len(sup)}'; log['cand'].append(rb); continue
            cells = Ld.cells_in(F.buffer(-1.0) if not F.buffer(-1.0).is_empty else F)
            ff = float(Ld.free1[cells[:, 0], cells[:, 1]].mean()) if len(cells) else 0.0
            if ff >= FREE_MAX:
                rb['skip'] = f'free {ff:.2f}'; log['cand'].append(rb); continue
            top = float(np.percentile(Ld.Xs[sup, 2], 95))

            x0_, y0_, x1_, y1_ = F.bounds
            gx, gy = np.meshgrid(np.arange(x0_, x1_ + 1e-6, 1.0), np.arange(y0_, y1_ + 1e-6, 1.0))
            from shapely import contains_xy as _cxy
            q = np.c_[gx.ravel(), gy.ravel()]; q = q[_cxy(F.buffer(0.3), q[:, 0], q[:, 1])]
            q = np.vstack([q, np.array(F.exterior.coords)[:, :2]])
            zs = RG.ground_z(q); zs = zs[np.isfinite(zs)]
            zl = Ld.gz(q)
            z0 = float(min(np.min(zs) if len(zs) else np.inf, np.percentile(zl, 5))) - 0.3
            h = top - z0
            if h < H_MIN:
                rb['skip'] = 'low'; log['cand'].append(rb); continue
            fl = B.bld_flags(F, h)
            if fl:
                rb['skip'] = 'self-gate ' + ','.join(sorted(fl)); log['cand'].append(rb); continue
            axb = B.footprint_axes(F)
            if axb is None:
                rb['skip'] = 'axes'; log['cand'].append(rb); continue
            _, Pb, ub, lb, wb = axb
            if wb < max(DEPTH_MIN_ABS, h / HD_MAX):
                rb['skip'] = f'thin box w={wb:.1f} h={h:.1f}'; log['cand'].append(rb); continue
            n = len(added); bid = f'bfill_{n:03d}'
            ctr = [float(Pb.mean(0)[0]), float(Pb.mean(0)[1]), float(z0 + h / 2)]
            Rm = [[float(ub[0]), float(-ub[1]), 0.0], [float(ub[1]), float(ub[0]), 0.0], [0.0, 0.0, 1.0]]
            size = [float(lb), float(wb), float(h)]
            part = dict(center=ctr, size=size, R=Rm, shape='box', role='body', name=bid + '_box', provenance='fitted',
                        evidence=dict(kind='bfill_lidar_box', footprint='largest closed box inside the LiDAR structure cluster', height=f'LiDAR structure p95 ({len(sup)} pts)'))
            S['objects'].append(dict(id=bid, category='building', kind='static', parts=[part], boxes=[dict(frame=-1, center=ctr, size=size, R=Rm)],
                                     provenance=str(dict(tool=NAME + ' (BLD_FILL lane)', footprint='largest closed box inside the LiDAR structure cluster'
                                                     + (' (facade extruded away from the path)' if wd < B.THIN_W else '') + ', clipped by LiDAR free space / road / sidewalk / solids / tracks',
                                                     height='LiDAR structure p95', base='min(scene ground, LiDAR ground) - 0.3', n_support=int(len(sup)), free_frac=round(ff, 2)))))
            added.append(F)
            for ti, bf in retree_here:
                if F.buffer(0.5).contains(Point(*[t for t in trees if t[0] == ti][0][1])):
                    drop_trees.add(ti); log['dropped_trees'].append(dict(id=S['objects'][ti]['id'], bld_frac=bf, into=bid))
            rb.update(id=bid, h=round(h, 1), support=int(len(sup)), free=round(ff, 2)); log['added'].append(rb); log['cand'].append(rb)
    S['objects'] = [o for i, o in enumerate(S['objects']) if i not in drop_trees]
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, 'scene.json'), 'w'))
    log['n_added'] = len(added); log['n_dropped_trees'] = len(drop_trees); log['area_added'] = round(sum(g.area for g in added), 1)
    json.dump(log, open(os.path.join(a.out, 'fill_log.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k.startswith('n_') or k == 'area_added'}))

if __name__ == '__main__':
    main()
