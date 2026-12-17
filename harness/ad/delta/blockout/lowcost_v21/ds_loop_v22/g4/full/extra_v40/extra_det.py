#!/usr/bin/env python3
"""extra_det.py SCENE KEY OUT.json (extra_v40, read-only detection, does not modify the scene)
For each static entity object (excluding vehicle/tree/pole/sign/person/ground poly) compute evidence:
 - photo + fused depth (fp_lib.Frames.classify, same convention as bldg_v40): SUP / THRU / OTH / FRONT, and the segmentation class histogram of the projected pixels;
 - true LiDAR (sensor_depth, per frame 512x288, 0.001 m): nearest LiDAR return r within 3x3 of a facade pixel vs facade depth d:
   LH hit |r-d|<0.15d+1.5; LT pass-through r>1.25d+2 (the LiDAR hit something behind on a line of sight the building should block); LO closer (blocked by something else, not counted);
 - line-of-sight occlusion: 0.5 m max-height map of all building classes (except this object);
 - vehicle box coverage: coverage of the object footprint by dataset ground-truth vehicle boxes (objects_merged box_src=gt vehicle classes, any frame + vehicle object boxes in the scene) (counted only when z overlaps)."""
import json, sys, os, re, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/lib')
import fp_lib as F
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
ST = F.ST
VEH = re.compile(r'car|truck|bus|trailer|van|vehicle|motorcycle|bicycle|pickup|suv', re.I)
SKIPC = re.compile(r'tree|shrub|veget|palm|pole|lamp|light|sign|person|pedestrian|human|rider|terrain|road|sidewalk|curb|marking|crosswalk|lane|ground|grass|cone|beam|fixture|hydrant|parking', re.I)
SEGN = {0:'road',1:'sidewalk',2:'building',3:'wall',4:'fence',5:'pole',6:'tlight',7:'tsign',8:'veg',9:'terrain',10:'sky',11:'person',12:'rider',13:'car',14:'truck',15:'bus',16:'train',17:'moto',18:'bike'}

def parts_of(o):
    ps = [p for p in (o.get('parts') or []) if p.get('shape', 'box') == 'box' and p.get('center') is not None and p.get('size') is not None]
    if not ps and not o.get('parts'):
        bs = o.get('boxes') if isinstance(o.get('boxes'), list) else []
        ps = [dict(shape='box', center=b['center'], size=b['size'], R=b.get('R')) for b in bs if isinstance(b, dict) and b.get('frame') == -1 and b.get('center') is not None]
    return ps

def samples_of(o):
    """(X, N, footprint, zb, zt): the four faces of a box part (approximation for vertical R: rect + z range); poly prism outer outline."""
    if o.get('poly') and len(o['poly']) >= 3:
        q = np.asarray(o['poly'], float)
        if q.ndim != 2 or q.shape[1] < 3: return None
        g = Polygon(q[:, :2]).buffer(0)
        if g.is_empty: return None
        zb = float(q[:, 2].min()); zt = float(q[:, 2].max() + float(o.get('height') or 0))
        if zt - zb < 0.5: return None
        P, N = F.boundary_samples(g, 1.0); zs = np.arange(zb + 0.25, zt, 0.5)
        X = np.vstack([np.c_[P, np.full(len(P), z)] for z in zs]); NN = np.vstack([N] * len(zs))
        return X, NN, g, zb, zt
    ps = parts_of(o)
    if not ps: return None
    X, N = F.face_samples(ps, 1.0)
    if not len(X): return None
    g = unary_union([F.rect(p) for p in ps]).buffer(0)
    return X, N, g, min(F.zbot(p) for p in ps), max(F.ztop(p) for p in ps)

def gt_vehicle_boxes(S, key):
    """Ground-truth vehicle boxes (all frames, with frame numbers; no sampling, coverage computed per frame). Only objects_merged box_src=gt is accepted; scene vehicle objects (v6 cars all come from ground truth) carry boxes frame numbers."""
    out = []
    p = ST + key + '/materials/labels/objects_merged.json'
    try:
        ob = json.load(open(p)); ob = ob['objects'] if isinstance(ob, dict) else ob
    except Exception: ob = []
    for x in ob:
        if x.get('box_src') != 'gt': continue
        c = str(x.get('cls_v02') or '') + ' ' + str(x.get('src_cls') or '')
        if not VEH.search(c) or 'rack' in c: continue
        for b in (x.get('track') or []):
            if b.get('center') is None or b.get('size') is None: continue
            out.append((F.rect(b), F.zbot(b), F.ztop(b), str(x.get('cls_v02')), b.get('frame', -1)))
    for o in S['objects']:
        if not VEH.search(str(o.get('category', ''))): continue
        for b in (o.get('boxes') or []):
            if isinstance(b, dict) and b.get('center') is not None and b.get('size') is not None:
                out.append((F.rect(b), F.zbot(b), F.ztop(b), str(o.get('category')), b.get('frame', -1)))
    return out

def load_lidar(FR, key):
    st = ST + key + '/materials/sensor_depth/'
    for Fd in FR.F:
        s = cv2.imread(f"{st}{Fd['f']:05d}.png", -1)
        if s is None or s.shape != Fd['q'].shape: Fd['lid'] = None; continue
        r = s.astype(np.float32) * 0.001; r[s == 0] = np.inf
        Fd['lid'] = -cv2.dilate(-r, np.ones((3, 3), np.uint8))   # 3x3 nearest return

def evidence(FR, X, N, VIS):
    n = len(X); LH = np.zeros(n, np.int32); LT = np.zeros(n, np.int32); LO = np.zeros(n, np.int32); seg = np.zeros((n, 20), np.int32)
    nfr = np.zeros(n, np.int32)
    for fi, Fd in enumerate(FR.F):
        Y = X @ Fd['w2c'][:3, :3].T + Fd['w2c'][:3, 3]; d = Y[:, 2]
        face = ((Fd['cam'][:2] - X[:, :2]) * N).sum(1) > 0
        m = face & (d > 1) & (d < 80) & VIS[:, fi]
        if not m.any(): continue
        idx = np.flatnonzero(m); dd = d[idx]
        u = np.floor(Fd['K'][0, 0] * Y[idx, 0] / dd + Fd['K'][0, 2]).astype(int); v = np.floor(Fd['K'][1, 1] * Y[idx, 1] / dd + Fd['K'][1, 2]).astype(int)
        ok = (u >= 0) & (u < Fd['W']) & (v >= 0) & (v < Fd['H']); idx, dd, u, v = idx[ok], dd[ok], u[ok], v[ok]
        nfr[idx] += 1
        sg = np.clip(Fd['seg'][v, u].astype(int), 0, 19); np.add.at(seg, (idx, sg), 1)
        if Fd.get('lid') is None: continue
        r = Fd['lid'][v, u]; has = np.isfinite(r)
        h = has & (np.abs(r - dd) < 0.15 * dd + 1.5); t = has & (r > 1.25 * dd + 2); o_ = has & (r < dd - (0.15 * dd + 1.5))
        np.add.at(LH, idx[h], 1); np.add.at(LT, idx[t], 1); np.add.at(LO, idx[o_], 1)
    return LH, LT, LO, seg, nfr

def is_target(o):
    c = str(o.get('category', ''))
    if VEH.search(c) or SKIPC.search(c): return False
    if o.get('kind') in ('dynamic', 'human'): return False
    return True

def bcat(o): return str(o.get('category', '')).lower() in ('building', 'house')

def units_of(o):
    """Detection units: objects with multiple box parts are split per part (uid=id#j), single-part/poly objects stay whole."""
    ps = [p for p in (o.get('parts') or [])]
    bp = [j for j, p in enumerate(ps) if p.get('shape', 'box') == 'box' and p.get('center') is not None and p.get('size') is not None]
    if len(ps) > 1 and len(bp) == len(ps):
        out = []
        for j in bp:
            X, N = F.face_samples([ps[j]], 1.0)
            if len(X): out.append((f"{o['id']}#{j}", X, N, F.rect(ps[j]).buffer(0), F.zbot(ps[j]), F.ztop(ps[j])))
        return out
    r = samples_of(o)
    return [(o['id'],) + tuple(r)] if r is not None else []

def run(sin, key, nf=24):
    c = F.D.Ctx(sin, key); S = c.S
    FR = F.Frames(S, key, nf=nf); load_lidar(FR, key)
    objs = [o for o in S['objects'] if is_target(o)]
    U = []
    for o in objs:
        for u in units_of(o): U.append((o,) + u)
    VB = gt_vehicle_boxes(S, key)
    VT = shapely.STRtree([g for g, *_ in VB]) if VB else None
    TL = c.X[:, :2]
    rows = []
    for ui, (o, uid, X, N, g, zb, zt) in enumerate(U):
        others = F.HeightMap([(U[k][4], U[k][6]) for k in range(len(U)) if k != ui])
        Xs = X + np.c_[N * 0.05, np.zeros(len(N))]
        VIS = FR.visibility(Xs, [others])
        LH, LT, LO, seg, nfr = evidence(FR, X, N, VIS)
        sup, thru, oth, frt, _ = FR.classify(X, N, VIS)
        vc = 0.0; vcls = ''
        if VT is not None and g.area > 0:
            per = {}
            for i in VT.query(g):
                pg, a, b, cl, fr = VB[i]
                if b > zb + 0.3 and a < zt - 0.3: per.setdefault(fr, []).append((pg, cl))
            for fr, hit in per.items():   # per-frame coverage takes the max (static frame=-1 computed separately)
                v = unary_union([h for h, _ in hit]).intersection(g).area / g.area
                if v > vc: vc = v; vcls = ','.join(sorted({cl for _, cl in hit}))
        sh = seg.sum(0)
        dtr = float(np.min(np.linalg.norm(TL - X[:, :2].mean(0), axis=1)))
        lay = np.maximum(((X[:, 2] - zb) // 1.0).astype(int), 0); nl = int(lay.max()) + 1
        Ls = np.bincount(lay, sup, nl).astype(int).tolist(); Lt = np.bincount(lay, thru, nl).astype(int).tolist(); Lk = np.bincount(lay, seg[:, 10], nl).astype(int).tolist()
        rows.append(dict(uid=uid, pidx=(int(uid.rsplit('#', 1)[1]) if uid != o['id'] else None), id=o['id'], cat=o.get('category'), src=o.get('src', ''), npart=len(o.get('parts') or []), area=round(g.area, 1), zb=round(zb, 2), h=round(zt - zb, 2),
                         dtraj=round(dtr, 1), ns=int(len(X)), nvis=int((nfr > 0).sum()),
                         sup=int(sup.sum()), thru=int(thru.sum()), oth=int(oth.sum()), frt=int(frt.sum()),
                         LH=int(LH.sum()), LT=int(LT.sum()), LO=int(LO.sum()), Lsup=Ls, Lthru=Lt, Lsky=Lk,
                         seg={SEGN.get(i, str(i)): int(sh[i]) for i in np.flatnonzero(sh)}, vcov=round(vc, 2), vcls=vcls,
                         msem=(o.get('meta') or {}).get('sem')))
    return rows

if __name__ == '__main__':
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    sin, key, out = sys.argv[1:4]
    if os.path.realpath(out) == os.path.realpath(sin): raise SystemExit('refuse: output == input')
    import hashlib
    R = run(sin, key); sha = hashlib.sha256(open(sin, 'rb').read()).hexdigest()
    json.dump(dict(scene_sha=sha, key=key, rules='extra_v40 det r6', rows=R), open(out + '.new', 'w'), indent=0); os.replace(out + '.new', out); print(key, len(R))
