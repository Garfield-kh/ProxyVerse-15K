#!/usr/bin/env python3
"""tree_miss.py SCENE_IN SCENE_OUT KEY [--crops DIR] [--top PNG] [--dry] (treepos_v40/miss, rules + sensors + Qwen, no checker model)
"Missing tree" second version (follows tree_add.py). The current version has two misses:
  (a) only looks at <=40 m from the trajectory: Waymo 4447 vehicle barely moves, trees ahead/beside are 50 m+ from the trajectory -> 0 candidates. Change to: <=45 m from any camera and projects into the image.
  (b) 1 m cells connected into clusters, span >14 m discarded: rows of street trees have crowns connected (nus 1053 one cluster 84x67 m) -> the whole patch is dropped.
      Change to "find local maxima on the canopy height map (CHM) -> one tree per peak, cells assigned to the nearest peak", split tree by tree by real spacing.
Steps:
 1) vegetation points = points_static_sem sem=8 (pseudo depth) ∪ Waymo LiDAR lidar_seg 15/16 (real LiDAR, nus has no semantics).
    Only 2.0-25 m above the scene ground (Ctx.sz, or Ctx.gz LiDAR ground if absent) counts as crown/trunk point.
 2) 1 m grid CHM (max height per cell, point count), Gaussian smoothing; local maxima (radius 2 m window), height >=3 m, 3x3 neighborhood point count >=N ->
    peak; greedy dedup by height (spacing >=4.5 m). Cells assigned to the nearest peak within 6 m in the same connected component -> the crown footprint of each tree.
 3) coverage check: peak inside any existing tree/shrub/palm part footprint (dilated 1 m), or <2.5 m from an existing trunk -> already exists, do not add.
 4) safety: trunk foot not on the road surface poly, not inside vehicles/buildings/poles etc., >=3 m from the trajectory; crown does not cut into buildings; crown bottom 0.8 m above the nearby camera (does not block the lens).
 5) Qwen: project the crown+trunk bounding box into 2 different frames (<=45 m, fully in the image), red box, 5-choice question: broadleaf/palm/conifer/no_tree/unclear;
    only add if both answer tree (type from the first image, if the two types differ -> broadleaf). At night/dark images Qwen often answers unclear -> do not add (rather skip).
 6) templates: broadleaf = same as v6 trunk cyl + crown ell; palm = palm2 drooping-leaf template; conifer = same as m_v37 cone.
    Tree height: vegetation point height p90 (pseudo depth breaks at the treetop, only ever too short -> rather short than tall), clamped to [3.5, 15] m; crown width = footprint equivalent diameter, clamped to [2.4, 9] m,
    and not more than 1.1x the distance to the nearest peak (street trees do not merge into a blob). id = tmiss_v40_###.
 Rather skip: untrustworthy ground, cannot project into the image, two images disagree -> do not add. Write .new then mv; reject output = input."""
import json, sys, os, math, argparse, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor as E
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import shapely
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
sys.path.insert(0, G4 + '/pole_v39'); import pole_vlm as PV
sys.path.insert(0, G4 + '/tree_v39'); import palm2
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37')); import det_v37 as D
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
VEGW = ('tree', 'shrub', 'palm', 'bush', 'hedge', 'conifer', 'pine', 'vegetation')
Q = ("Look at the red box. Is there a TREE in it (a trunk with a crown, taller than a person)? "
     "A low bush, a hedge, grass, a building, a wall, a pole, a sign, a car, or only sky does NOT count. "
     "If it is a tree, say which kind. One word: broadleaf, palm, conifer, no_tree, or unclear.")
OPT = ('broadleaf', 'palm', 'conifer', 'no_tree', 'unclear')
# r5: asking only "is there a tree" also answers tree when the box is a building corner with the tree far behind (0574 c-76_-61) -> ask again whether the box is mainly filled by a tree
Q2 = ("Is the red box mainly filled by a tree (its crown and trunk), rather than by a building, wall, fence, sign, car, road or empty sky? "
      "One word: yes or no.")
OPT2 = ('yes', 'no')
DARK = 65   # mean gray of the whole frame < 65 -> night, do not ask, directly dark (1053 night Qwen answers wall as tree; daytime tree-shade crop can reach 52, so use the whole frame not the crop)
I3 = np.eye(3).tolist()
CELL = 1.0

def ext(p):
    R = np.asarray(p.get('R') if p.get('R') is not None else np.eye(3), float)
    return np.abs(R) @ (np.asarray(p['size'], float) / 2)

def veg_points(key):
    out = []
    pf = ST + key + '/materials/points_static_sem.npz'
    if os.path.exists(pf):
        d = np.load(pf); out.append(d['xyz'][d['sem'] == 8].astype(float))
    pl = ST + key + '/materials/points.npz'
    if key.startswith('waymo') and os.path.exists(pl):
        d = np.load(pl); m = d['lidar_seg'] == 15   # crown support uses only vegetation 15; trunk 16 is only used to locate the trunk
        if m.any():
            P = d['P'][m].astype(float); _, i = np.unique(np.floor(P / 0.3).astype(np.int64), axis=0, return_index=True)
            out.append(P[i])
    return np.vstack(out) if out else np.zeros((0, 3))

def trunk_points(key):
    pl = ST + key + '/materials/points.npz'
    if not (key.startswith('waymo') and os.path.exists(pl)): return np.zeros((0, 3))
    d = np.load(pl); m = d['lidar_seg'] == 16
    return d['P'][m].astype(float)

def ground_fn(c):
    cache = {}
    def g(x, y):
        k = (int(math.floor(x / 2)), int(math.floor(y / 2)))
        if k not in cache:
            z = c.sz(k[0] * 2 + 1, k[1] * 2 + 1)
            if z is None: z = c.gz(k[0] * 2 + 1, k[1] * 2 + 1)[0]
            cache[k] = z if (z is not None and np.isfinite(z)) else None
        return cache[k]
    return g

ROADW = ('road', 'lane', 'drivable', 'driveway', 'crosswalk', 'parking')
def road_hit(c, x, y, r=0.0):
    """No ground poly -> treat as unknown, handle as hit (reject); check the trunk foot center + 6 points around radius r."""
    if c.GTR is None: return True
    pts = [(x, y)] + ([(x + r * math.cos(q), y + r * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 6, endpoint=False)] if r > 0 else [])
    return any(_road1(c, px, py) for px, py in pts)

def _road1(c, x, y):
    for i in c.GTR.query(shapely.points(x, y), predicate='intersects'):
        cat = ''
        oid = c.GID[i]
        for o in c.S['objects']:
            if o.get('id') == oid: cat = str(o.get('category', '')).lower(); break
        if any(w in cat for w in ROADW): return True
    return False

def frames_for(S, X, k=2, dmax=45):
    W, H = S['width'], S['height']; cand = []
    for i, Fr in enumerate(S['frames']):
        r = PV.project(Fr, X, W, H)
        if r is None: continue
        u, v, d = r
        # v2: tall trees nearby often have the treetop out of the top edge -> allow the top out of frame (bottom and left/right must be in frame, in-frame height >=70 px)
        if d > dmax or u.min() < 0.02 * W or u.max() > 0.98 * W or v.max() > H or v.max() < 0.25 * H: continue
        hp = v.max() - max(v.min(), 0)
        if hp < 70: continue
        cand.append((hp, i, (u, v)))
    cand.sort(reverse=True, key=lambda t: t[0]); out = []
    for s, i, uv in cand:
        if all(abs(i - j) >= 5 for _, j, _ in out): out.append((s, i, uv))
        if len(out) == k: break
    return out

def crop(img, uv):
    u, v = uv; H, W = img.shape[:2]
    x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max(); pw, ph = (x1 - x0) * 0.6, (y1 - y0) * 0.3
    im = img.copy(); cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
    im = im[int(max(y0 - ph, 0)):int(min(y1 + ph, H)), int(max(x0 - pw, 0)):int(min(x1 + pw, W))]
    if im.size == 0: return None
    s = 512 / max(im.shape[:2]); return cv2.resize(im, (max(int(im.shape[1] * s), 8), max(int(im.shape[0] * s), 8)))

def find_trees(c, V, gfun, args):
    """Return the candidate tree list (coverage/safety/Qwen not done yet)."""
    if not len(V): return [], None
    camT = cKDTree(c.X[:, :2])
    near = camT.query(V[:, :2])[0] <= args.dcam
    V = V[near]
    if not len(V): return [], None
    gz = np.array([gfun(x, y) for x, y in V[:, :2]], dtype=object)
    ok = np.array([g is not None for g in gz], dtype=bool); V = V[ok]; gz = gz[ok].astype(float)
    h = V[:, 2] - gz; m = (h >= 2.0) & (h <= 25); V, h, gz = V[m], h[m], gz[m]
    if len(V) < 30: return [], None
    lo = V[:, :2].min(0) - 3; ij = np.floor((V[:, :2] - lo) / CELL).astype(int); nx, ny = ij.max(0) + 4
    CH = np.zeros((nx, ny)); CN = np.zeros((nx, ny))
    np.maximum.at(CH, (ij[:, 0], ij[:, 1]), h); np.add.at(CN, (ij[:, 0], ij[:, 1]), 1)
    occ = CN >= args.mincell
    CHs = ndi.gaussian_filter(np.where(occ, CH, 0), 1.0)
    sup = ndi.uniform_filter(CN, 3) * 9
    mx = ndi.maximum_filter(CHs, footprint=np.hypot(*np.mgrid[-2:3, -2:3]) <= 2.0)
    pk = np.argwhere((CHs >= mx - 1e-9) & (CHs >= 2.4) & occ & (sup >= args.minsup))
    pk = sorted(pk.tolist(), key=lambda t: -CHs[t[0], t[1]]); keep = []
    for a in pk:
        if all(math.hypot(a[0] - b[0], a[1] - b[1]) * CELL >= args.sep for b in keep): keep.append(a)
    if not keep: return [], (CH, CN, lo, [])
    lab, _ = ndi.label(occ, structure=np.ones((3, 3)))
    K = np.array(keep); KT = cKDTree(K)
    cells = np.argwhere(occ); d, nn = KT.query(cells, k=min(4, len(K)))
    d = np.atleast_2d(d.reshape(len(cells), -1)); nn = np.atleast_2d(nn.reshape(len(cells), -1))
    own = np.full(len(cells), -1)
    for r in range(len(cells)):
        for dd, j in zip(d[r], nn[r]):
            if dd * CELL > 6: break
            if lab[tuple(cells[r])] == lab[tuple(K[j])]: own[r] = j; break
    pt_cell = {}
    for n, (a, b) in enumerate(ij): pt_cell.setdefault((a, b), []).append(n)
    out = []
    nnd = KT.query(K, k=2)[0][:, 1] * CELL if len(K) > 1 else np.full(len(K), 99.)
    for j, (a, b) in enumerate(keep):
        cs = cells[own == j]
        if len(cs) < 3: continue
        idx = [n for q in cs for n in pt_cell.get(tuple(q), [])]
        P = V[idx]; hh = h[idx]
        wts = CH[cs[:, 0], cs[:, 1]] ** 2
        cen = ((cs + 0.5) * CELL + lo)
        near = np.hypot(*(cs - [a, b]).T) * CELL <= 2.5
        xy = (cen[near] * wts[near, None]).sum(0) / wts[near].sum()
        dia = 2 * math.sqrt(len(cs) * CELL * CELL / math.pi)
        dia = float(min(np.clip(dia, 2.4, 9.0), 1.1 * nnd[j]))
        if dia < 2.0: dia = 2.0
        out.append(dict(xy=xy, dia=dia, htop=float(np.percentile(hh, 90)), npts=len(idx), ncell=int(len(cs)), nnd=float(nnd[j]),
                        hmed=float(np.median(hh))))
    return out, (CH, CN, lo, keep)

def trunk_cands(c, V, gfun, out, args):
    """Trunk evidence candidates (Waymo LiDAR lidar_seg 16 vertical trunk + existing trunk stubs in the scene). The trunk is hard evidence, so relax to <=dfar from the camera.
    If a trunk is within 2.5 m of an existing CHM high point -> move the high point to the trunk; otherwise a candidate needs >=10 high vegetation points within 3 m of the trunk."""
    camT = cKDTree(c.X[:, :2])
    V = V[camT.query(V[:, :2])[0] <= args.dfar] if len(V) else V
    gz = np.array([gfun(x, y) for x, y in V[:, :2]], dtype=object) if len(V) else np.zeros(0)
    okv = np.array([g is not None for g in gz], bool); V = V[okv]; h = V[:, 2] - gz[okv].astype(float) if len(V) else np.zeros(0)
    m = (h >= 2.0) & (h <= 25); V, h = V[m], h[m]
    if not len(V): return out
    # Waymo LiDAR trunk points (lidar_seg 16): a trunk with vertical extent >=2 m -> better trunk position (palm crowns are sparse, CHM often has no peak)
    TR = args._trunks
    if len(TR):
        TR = TR[camT.query(TR[:, :2])[0] <= args.dfar]
    cl = []
    if len(TR):
        tg = np.array([gfun(x, y) for x, y in TR[:, :2]], dtype=object); okk = np.array([g is not None for g in tg])
        TR = TR[okk]; th = TR[:, 2] - tg[okk].astype(float)
        if len(TR):
            tij = np.floor(TR[:, :2] / 0.75).astype(int); lab2 = {}
            for n, k in enumerate(map(tuple, tij)): lab2.setdefault(k, []).append(n)
            seen = set()
            for k in lab2:
                if k in seen: continue
                st = [k]; seen.add(k); idx = []
                while st:
                    q = st.pop(); idx += lab2[q]
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            b2 = (q[0] + dx, q[1] + dy)
                            if b2 in lab2 and b2 not in seen: seen.add(b2); st.append(b2)
                idx = np.array(idx)
                if len(idx) < 15 or th[idx].min() > 3.0 or th[idx].max() < 3.0 or np.ptp(th[idx]) < 2.5: continue
                sp = np.ptp(TR[idx, :2], 0)
                if sp.max() > 2.0: continue   # too wide: not a single trunk (mislabeled wall/fence)
                cl.append(np.median(TR[idx, :2], 0))
    else:
        cl = []
    # existing "LiDAR trunk stubs" in the scene (v03 lidar_tree_trunk_*, pole/other_structure, trunk only with no crown; in a Waymo sample 47% have no crown within 2 m)
    cl = [(p, None) for p in cl] + [(np.asarray(p, float), sid) for sid, p in args._stubs]
    if cl:
        XY = np.array([t['xy'] for t in out]) if out else np.zeros((0, 2))
        VT = cKDTree(V[:, :2])
        for p, sid in cl:
            src = 'legacy_stub' if sid else 'lidar_trunk'
            if len(XY) and np.hypot(*(XY - p).T).min() < 2.5:
                j = int(np.argmin(np.hypot(*(XY - p).T)))
                if sid and out[j].get('stub_id'): continue          # one candidate binds only one stub
                if sid: out[j]['stub_id'] = sid
                if not out[j].get('trunk'): out[j]['xy'] = p; XY[j] = p   # keep XY in sync
                out[j]['trunk'] = True; out[j].setdefault('src', set()).add(src); continue
            ii = VT.query_ball_point(p, 3.0)
            if len(ii) < 10: continue
            hh = h[ii]; out.append(dict(xy=p, dia=float(np.clip(2 * np.percentile(np.hypot(*(V[ii, :2] - p).T), 90), 2.4, 6.0)),
                                        htop=float(np.percentile(hh, 90)), npts=len(ii), ncell=0, nnd=99., hmed=float(np.median(hh)), trunk=True, src={src}, stub_id=sid))
            XY = np.array([t['xy'] for t in out])
    return out

def covered(c, xy):
    """Return (id, crown top z): the highest cover; if there is no cover return (None, None)."""
    best = (None, None, '')
    for o in c.S['objects']:
        if not any(w in str(o.get('category', '')).lower() for w in VEGW): continue
        for p in o.get('parts') or []:
            if p.get('center') is None or p.get('size') is None: continue
            cc = np.asarray(p['center'], float)[:2]; e = ext(p)[:2]
            hit = (np.hypot(*(xy - cc)) < 2.5) if (p.get('shape') == 'cyl' or p.get('role') == 'trunk') else bool(np.all(np.abs(xy - cc) <= e + 1.0))
            if hit:
                top = max(float(np.asarray(q['center'])[2] + ext(q)[2]) for q in o['parts'] if q.get('center') is not None and q.get('size') is not None)
                if best[1] is None or top > best[1]: best = (o.get('id'), top, str(o.get('category', '')).lower())
    return best

def blockers(c):
    """Non-vegetation static entities (building prism + parts) and all vehicle boxes: trunk base/crown must not go into them."""
    L = []
    for o, p, k in c.solids():
        if any(w in str(o.get('category', '')).lower() for w in VEGW): continue
        L.append((o, p, k))   # stubs are still obstacles; only the stub bound to this candidate is excluded during the check
    for o in c.S['objects']:
        if o.get('kind') == 'dynamic' or any(v in str(o.get('category', '')).lower() for v in ('car', 'truck', 'bus', 'vehicle', 'trailer')):
            for b in (o.get('boxes') or []):
                if b.get('center') is not None and b.get('size') is not None: L.append((o, b, 'part'))
    return L

def hit_any(X, L, thick=0.3):
    for it in L:
        if D.in_solid(X, it, thick).any(): return str(it[0].get('id'))
    return None

def part_samples(P, n=5):
    """Sample points inside each part (local [-1,1]^3 grid; cyl/ell/sph/cone clip out the outside by shape)."""
    g = np.linspace(-0.9, 0.9, n); U = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T; out = []
    for p in P:
        sh = p.get('shape'); u = U
        if sh in ('ell', 'sph'): u = U[(U ** 2).sum(1) <= 1]
        elif sh == 'cyl': u = U[(U[:, :2] ** 2).sum(1) <= 1]
        elif sh == 'cone': u = U[np.hypot(U[:, 0], U[:, 1]) <= (1 - U[:, 2]) / 2]
        Rm = np.asarray(p.get('R') if p.get('R') is not None else np.eye(3), float)
        out.append(np.asarray(p['center'], float) + (u * np.asarray(p['size'], float) / 2) @ Rm.T)
    return np.vstack(out) if out else np.zeros((0, 3))

def make_tree(kind, xy, gz, top, dia, n, prov):
    H = top - gz; x, y = float(xy[0]), float(xy[1])
    if kind == 'palm':
        P = palm2.palm_parts([x, y, gz], top, xy); cat = 'palm tree'; tm = 'tree.palm'
    elif kind == 'conifer':
        base = gz + max(0.12 * H, 0.8); w = float(min(dia, 0.45 * H, (top - base) / 2.0))
        P = [dict(shape='cyl', center=[x, y, (gz + base + 0.3) / 2], size=[float(np.clip(.025 * H + .1, .15, .35))] * 2 + [base + 0.3 - gz], R=I3, rgb=[0.32, 0.27, 0.22], role='trunk', axis=2),
             dict(shape='cone', center=[x, y, (base + top) / 2], size=[w, w, top - base], R=I3, role='crown', rgb=[.25, .42, .25])]
        cat = 'tree'; tm = 'tree.conifer'
    else:
        ch = float(np.clip(0.55 * H, 2.0, max(min(1.2 * dia, H - 1.8), 2.0)))
        cz = top - ch / 2; tl = cz - gz; td = float(np.clip(0.04 * H + 0.15, 0.2, 0.5))
        P = [dict(shape='cyl', center=[x, y, gz + tl / 2], size=[td, td, tl], R=I3, rgb=[0.32, 0.27, 0.22], role='trunk', axis=2),
             dict(shape='ell', center=[x, y, cz], size=[dia, dia, ch], R=I3, rgb=[0.31432, 0.4779, 0.27074], role='crown')]
        cat = 'tree'; tm = 'tree.broadleaf'
    lo = np.min([np.asarray(p['center']) - ext(p) for p in P], 0); hi = np.max([np.asarray(p['center']) + ext(p) for p in P], 0)
    return dict(id=f'tmiss_v40_{n:03d}', category=cat, kind='static',
                boxes=[dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=I3)], parts=P,
                obj_tmpl=dict(version='object_tmpl_v23d', family='tree', items=[dict(item=f'tmiss_v40_{n:03d}', template=tm, how='tree_miss_v40', confidence=0.5, frames=[])]),
                provenance=prov)

def main():
    a = argparse.ArgumentParser(); a.add_argument('sin'); a.add_argument('sout'); a.add_argument('key')
    a.add_argument('--crops', default=''); a.add_argument('--top', default=''); a.add_argument('--dry', action='store_true')
    a.add_argument('--dcam', type=float, default=45.); a.add_argument('--dfar', type=float, default=70.); a.add_argument('--sep', type=float, default=4.5)
    a.add_argument('--mincell', type=int, default=2); a.add_argument('--minsup', type=int, default=25)
    a.add_argument('--maxask', type=int, default=60); A = a.parse_args()
    if os.path.realpath(A.sout) == os.path.realpath(A.sin): raise SystemExit('refuse: output == input')
    c = D.Ctx(A.sin, A.key); S = c.S; gfun = ground_fn(c)
    V = veg_points(A.key); A._trunks = trunk_points(A.key)
    STUB = [o for o in S['objects'] if 'tree_trunk' in str(o.get('id')) and o.get('boxes') and not any(q.get('shape') in ('ell', 'cone', 'sph') or q.get('role') == 'crown' for q in o.get('parts') or [])]
    A._stubs = [(o['id'], o['boxes'][0]['center'][:2]) for o in STUB if o['boxes'][0].get('size') and o['boxes'][0]['size'][2] >= 1.0]
    T, dbg = find_trees(c, V, gfun, A)
    T = trunk_cands(c, V, gfun, T, A)
    L = blockers(c); cands = []; why = {}
    for t in T:
        xy = t['xy']; gz = gfun(*xy)
        def rej(r): why[r] = why.get(r, 0) + 1; t['rej'] = r
        if gz is None: rej('no_ground'); continue
        cv, ctop, ccat = covered(c, xy)
        # cover clearly shorter than the vegetation (a tall tree/palm under a low shrub; the palms in 13944/4447 were all drawn as 2.5 m shrubs) -> not counted as cover
        # cover is a tree -> always counts as cover (avoid adding the same tree twice); only shrub-like cover that is clearly shorter is let through
        if cv and (('shrub' not in ccat and 'bush' not in ccat and 'hedge' not in ccat) or (ctop - gz) >= max(0.6 * t['htop'], t['htop'] - 3.0)): rej('covered'); continue
        if t['htop'] < 3.5: rej('too_low'); continue   # do not use the lower bound to turn low vegetation into a tree
        t['over'] = cv
        top = gz + float(np.clip(t['htop'], 3.5, 15.0)); t['gz'] = gz; t['top'] = top
        if c.dtraj(xy) < 3.0: rej('near_traj'); continue
        if road_hit(c, xy[0], xy[1], 0.6): rej('on_road'); continue
        Lc = [it for it in L if it[0].get('id') != t.get('stub_id')]; t['_L'] = Lc
        r = t['dia'] / 2
        foot = np.array([[xy[0], xy[1], gz + 0.3], [xy[0], xy[1], gz + 1.5]])
        hs = hit_any(foot, Lc, 0.4)
        if hs: rej('trunk_in_solid'); t['hit'] = hs; continue
        cb = top - float(np.clip(0.55 * (top - gz), 2.0, max(min(1.2 * t['dia'], top - gz - 1.8), 2.0)))
        ring = np.array([[xy[0] + r * 0.9 * math.cos(q), xy[1] + r * 0.9 * math.sin(q), z] for q in np.linspace(0, 2 * math.pi, 8, endpoint=False) for z in (cb + 0.3, (cb + top) / 2)] + [[xy[0], xy[1], top - 0.3]])
        hb = hit_any(ring, [it for it in L if it[2] == 'prism' or 'build' in str(it[0].get('category', '')).lower()], 0.0)
        if hb: rej('crown_in_building'); continue
        dc = np.hypot(*(c.X[:, :2] - xy).T); nc = dc < r + 0.8
        if nc.any() and cb < c.X[nc, 2].max() + 0.8: rej('blocks_camera'); continue
        cands.append(t)
    cands.sort(key=lambda t: (not t.get('trunk'), -t['npts'])); cands = cands[:max(A.maxask, 0)]
    for n, t in enumerate(cands): t['cid'] = n
    def job(t):
        xy, gz, top, r = t['xy'], t['gz'], t['top'], t['dia'] / 2
        X = np.array([[xy[0] + sx * r, xy[1] + sy * r, z] for sx in (-1, 1) for sy in (-1, 1) for z in (gz, top)])
        F = frames_for(S, X, dmax=A.dfar if t.get('trunk') else A.dcam)
        if len(F) < 2: return dict(t, ans='no_view', per=[], frames=[])
        ims = []; lum = []
        for _, i, uv in F:
            img = cv2.imread(S['frames'][i]['image']); cc = crop(img, uv) if img is not None else None
            if cc is not None: ims.append((i, cc)); lum.append(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()))
        if len(ims) < 2: return dict(t, ans='no_view', per=[], frames=[])
        if min(lum) < DARK:
            return dict(t, ans='dark', per=[], frames=[i for i, _ in ims])
        try: per = [PV.call([cc], Q, OPT)[0] for _, cc in ims]
        except Exception as e: return dict(t, ans='vlm_err', per=[str(e)[:80]], frames=[i for i, _ in ims])
        tr = [p for p in per if p in ('broadleaf', 'palm', 'conifer')]
        ans = (per[0] if len(set(per)) == 1 else 'type_conflict') if len(tr) == len(per) else ('no_tree' if all(p == 'no_tree' for p in per) else 'unclear')
        if ans in ('broadleaf', 'palm', 'conifer'):
            try: p2 = [PV.call([cc], Q2, OPT2)[0] for _, cc in ims]
            except Exception: p2 = ['err']
            per = per + p2
            if not all(p == 'yes' for p in p2): ans = 'not_main'
        if A.crops:
            os.makedirs(A.crops, exist_ok=True)
            cv2.imwrite(f"{A.crops}/c{t['cid']:03d}_{int(xy[0])}_{int(xy[1])}_{ans}.jpg", np.hstack([cv2.resize(x, (int(x.shape[1] * 300 / x.shape[0]), 300)) for _, x in ims]))
        return dict(t, ans=ans, per=per, frames=[i for i, _ in ims])
    with E(PV.PAR) as ex: R = list(ex.map(job, cands))
    add = [r for r in R if r['ans'] in ('broadleaf', 'palm', 'conifer')]
    # 1/2/3/12/14: build real parts by final species; sample points inside parts are checked against all obstacles (building/pole/sign/vehicle, stubs other than the bound one) + camera guard volume;
    # keep only one tree within 3 m among the additions of the same batch (densely packed palms get merged: better to add fewer)
    final = []; fin_why = {}
    for r in sorted(add, key=lambda r: (not r.get('trunk'), -r['npts'])):
        def frej(k): fin_why[k] = fin_why.get(k, 0) + 1; r['ans'] = 'final_' + k
        if any(np.hypot(*(np.asarray(f['xy']) - r['xy'])) < 3.0 for f in final): frej('dup'); continue
        ob = make_tree(r['ans'], r['xy'], r['gz'], r['top'], r['dia'], 0, '')
        X = part_samples(ob['parts'])
        if hit_any(X, r['_L'], 0.15): frej('part_in_solid'); continue
        dc = np.linalg.norm(c.X[:, None, :] - X[None, :, :], axis=2).min() if len(X) else 99
        if dc < 1.0: frej('near_camera'); continue
        final.append(r)
    add = final
    cnt = {k: sum(r['ans'] == k for r in R) for k in OPT + ('no_view', 'dark', 'not_main', 'type_conflict', 'vlm_err')}
    cnt['final_rej'] = fin_why
    print('trunk_hits', [(t['hit'], [round(float(v), 1) for v in t['xy']]) for t in T if t.get('hit')])
    print(A.key, 'veg', len(V), 'peaks', len(T), 'rej', why, 'asked', len(R), cnt, 'add', len(add), flush=True)
    if A.top and dbg is not None:
        CH, CN, lo, keep = dbg; s = 4
        im = cv2.applyColorMap(np.clip(CH.T[::-1] * 12, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        def pix(p): return int((p[0] - lo[0]) / CELL * s), int((CH.shape[1] - (p[1] - lo[1]) / CELL) * s)
        for p in c.X[:, :2]: cv2.circle(im, pix(p), 1, (255, 255, 255), -1)
        for o in S['objects']:
            if any(w in str(o.get('category', '')).lower() for w in VEGW):
                for p in o.get('parts') or []:
                    if p.get('role') == 'crown' or p.get('shape') in ('ell', 'cone', 'sph'):
                        cv2.circle(im, pix(p['center']), max(int(ext(p)[0] * s), 2), (0, 140, 255), 1)
        for t in T:
            col = (0, 0, 255) if t.get('rej') else (255, 0, 255)
            for r in R:
                if r['xy'] is t['xy']: col = (0, 255, 0) if r['ans'] in ('broadleaf', 'palm', 'conifer') else (255, 255, 0)
            cv2.circle(im, pix(t['xy']), max(int(t['dia'] / 2 * s), 2), col, 1)
        cv2.imwrite(A.top, im)
    if A.dry: return
    rm = {r['stub_id'] for r in add if r.get('stub_id')}
    for r in add:
        if r.get('stub_id'): r['stub'] = [r['stub_id']]
    S['objects'] = [o for o in S['objects'] if o.get('id') not in rm]
    used = {str(o.get('id')) for o in S['objects']}; n0 = 0   # numbering does not collide with existing ids
    for r in add:
        while f'tmiss_v40_{n0:03d}' in used: n0 += 1
        r['_n'] = n0; used.add(f'tmiss_v40_{n0:03d}')
    for r in add:
        n = r['_n']
        S['objects'].append(make_tree(r['ans'], r['xy'], r['gz'], r['top'], r['dia'], n,
            f"treepos_v40 tree_miss: CHM peak of {r['npts']} vegetation pts (static_sem sem8 + waymo lidar veg), h90 {r['htop']:.1f} m, "
            f"{'over low ' + str(r.get('over')) if r.get('over') else 'not covered by any tree/shrub'}{'; trunk evidence ' + ','.join(sorted(r.get('src') or [])) if r.get('trunk') else ''}{'; replaces trunk stub ' + ','.join(r['stub']) if r.get('stub') else ''}; Qwen 2-view {r['per']} frames {r['frames']}"))
    ids = [o.get('id') for o in S['objects'] if str(o.get('id')).startswith('tmiss_v40_')]; assert len(ids) == len(set(ids)), 'dup tmiss id'
    tmp = A.sout + f'.new{os.getpid()}'
    if os.path.realpath(tmp) == os.path.realpath(A.sin): raise SystemExit('refuse: tmp == input')
    with open(tmp, 'w') as f: json.dump(S, f, allow_nan=False)
    os.replace(tmp, A.sout)
    json.dump([dict(xy=[float(v) for v in r['xy']], dia=r['dia'], htop=r['htop'], gz=r.get('gz'), top=r.get('top'), npts=r['npts'], over=r.get('over'), trunk=bool(r.get('trunk')), src=sorted(r.get('src') or []), stub=r.get('stub'), ans=r['ans'], per=r['per'], frames=r['frames']) for r in R],
              open(A.sout + '.cands.json', 'w'))

if __name__ == '__main__': main()
