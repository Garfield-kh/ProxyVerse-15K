

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, json, math, os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy import ndimage
from shapely.geometry import Point
from shapely.strtree import STRtree
D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
import m_fill_ds as FD
MP, MV, LV = FD.MP, FD.MV, FD.LV
NAME = 'm_tree_cam_ds'
VEG_SEG = 8; ZLO, ZHI = 0.5, 3.0; MINP = 25; COVER_PAD = 1.0; MAX_PATH = 35.0
H_MIN, MIN_FR, VEG_FRAC = 4.5, 3, 0.6; DMIN, DMAX = 4.0, 90.0; MAX_PATH = 90.0

def low_veg(C, Xs, sem, cls):
    P = Xs[sem == cls.index('vegetation')]
    if C.has_seg:
        P = np.r_[P, C.P[np.isin(C.seg, [15, 16])]]
    g = C.ground(P[:, :2]); h = P[:, 2] - g
    return P[(h > ZLO) & (h < ZHI)]

def candidates(S, C, P, log):
    cover = []
    for o in S['objects']:
        if FD.is_tree_ent(o) and 'poly' not in o:
            for p in LV.crowns_of(o):
                cover.append(FD.ell_fp(p, COVER_PAD)[0])
            for p in o.get('parts') or []:
                cover.append(Point(*np.asarray(p['center'], float)[:2]).buffer(2.5))
    sol = FD.solid_fps(S); allf = cover + sol; tr = STRtree(allf) if allf else None
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3][:2] for f in S['frames']]); kc = cKDTree(cams)
    keep = np.array([kc.query(p[:2])[0] < MAX_PATH and not FD.in_any(allf, tr, p[0], p[1]) for p in P], bool) if len(P) else np.zeros(0, bool)
    P = P[keep]; log['n_lowveg'] = int(len(P))
    if not len(P):
        return []
    o0 = P[:, :2].min(0); ij = np.floor((P[:, :2] - o0)).astype(int); G = np.zeros(ij.max(0) + 1, int)
    np.add.at(G, (ij[:, 0], ij[:, 1]), 1)
    lab, n = ndimage.label(G >= 3, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k); m = lab[ij[:, 0], ij[:, 1]] == k; Q = P[m]
        if len(Q) < MINP:
            continue

        c0 = Q[:, :2].mean(0); A = Q[:, :2] - c0; ev, evv = np.linalg.eigh(np.cov(A.T)); ax = evv[:, -1]; s = A @ ax
        nseg = max(1, int(round((s.max() - s.min()) / 5.0)))
        edges = np.linspace(s.min(), s.max() + 1e-6, nseg + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            q = Q[(s >= a) & (s < b)]
            if len(q) >= MINP:

                u, cnt = np.unique(np.floor(q[:, :2] * 2).astype(int), axis=0, return_counts=True)
                out.append(dict(xy=(u[cnt.argmax()] + 0.5) / 2.0, n=int(len(q)), ext=float(b - a)))
    return out

class Cams:
    def __init__(self, S, key):
        self.M = f'{MP.STG}/{key}/materials'; cj = json.load(open(self.M + '/cameras.json')); self.W0 = cj['width']
        self.F = [f for f in S['frames'] if 'c2w' in f][::2]; self.cache = {}

    def get(self, g):
        if g not in self.cache:
            sg = cv2.imread(f'{self.M}/labels/seg/{g:05d}.png', -1); dp = (cv2.imread(f'{self.M}/labels/depth/{g:05d}.png', -1) if os.path.exists(f'{self.M}/labels/depth/{g:05d}.png') else None)
            self.cache[g] = (sg, dp)
        return self.cache[g]

def probe(cam, f, pts):

    g = int(f['frame']); sg, dp = cam.get(g)
    if sg is None:
        return None
    c2w = np.asarray(f['c2w'], float); K = np.asarray(f['K'], float); w2c = np.linalg.inv(c2w)
    Xc = (w2c[:3, :3] @ pts.T + w2c[:3, 3:4]).T; z = Xc[:, 2]
    uv = (K @ Xc.T).T; uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    sx = sg.shape[1] / cam.W0; u = uv[:, 0] * sx; v = uv[:, 1] * sx
    H_, W_ = sg.shape
    val = (z > 1.0) & (u >= 1) & (u < W_ - 1) & (v >= 1) & (v < H_ - 1)
    veg = np.zeros(len(pts), bool)
    for i in np.where(val)[0]:
        ui, vi = int(u[i]), int(v[i]); win = sg[vi - 1:vi + 2, ui - 1:ui + 2]
        if (win == VEG_SEG).mean() < 0.5:
            continue
        if dp is not None:
            dx = int(ui * dp.shape[1] / W_); dy = int(vi * dp.shape[0] / H_); d = float(dp[min(dy, dp.shape[0] - 1), min(dx, dp.shape[1] - 1)])
            if 0 < d < 65000:
                d *= 0.004
                if not (z[i] - max(6.0, 0.3 * z[i]) <= d <= z[i] + max(3.0, 0.3 * z[i])):
                    continue
        veg[i] = True
    return val, veg

def measure(S, C, cam, c):
    xy = np.asarray(c['xy'], float); g = float(C.ground(xy[None])[0]); zs = np.arange(0.5, 20.01, 0.25)
    tops, bases, wid, used = [], [], [], 0; rs = {}
    for f in cam.F:
        cp = np.asarray(f['c2w'], float)[:3, 3]; dd = math.hypot(*(xy - cp[:2]))
        if dd < DMIN or dd > DMAX:
            continue
        col = np.c_[np.tile(xy, (len(zs), 1)), g + zs]; r = probe(cam, f, col)
        if r is None:
            continue
        val, veg = r
        if val[(zs >= ZLO) & (zs <= 5.0)].mean() < 0.8:
            continue
        used += 1
        lo = np.where((zs >= ZLO) & (zs <= 5.0) & veg)[0]
        if not len(lo):
            rs['no_low_veg'] = rs.get('no_low_veg', 0) + 1; continue

        i0 = lo[0]; top = i0; gap = 0
        for i in range(i0, len(zs)):
            if veg[i]:
                top = i; gap = 0
            else:
                gap += 1
                if gap > 4:
                    break
        vtop = np.where(val)[0].max()
        if veg[i0:top + 1].mean() < VEG_FRAC or zs[top] >= zs[-1] - 0.01 or top >= vtop - 2:
            rs['run'] = rs.get('run', 0) + 1; continue
        tops.append(zs[top])

        b = top
        while b > i0 and veg[max(b - 4, i0):b].mean() >= 0.5:
            b -= 1
        bases.append(zs[b])

        right = np.asarray(f['c2w'], float)[:3, 0]; right[2] = 0; right /= max(np.linalg.norm(right), 1e-6)
        zm = g + 0.5 * (zs[b] + zs[top]); offs = np.arange(-6, 6.01, 0.5)
        lat = np.c_[xy[0] + offs * right[0], xy[1] + offs * right[1], np.full(len(offs), zm)]
        rr = probe(cam, f, lat)
        if rr is not None:
            vv = rr[1]; ic = len(offs) // 2
            if vv[ic]:
                a = ic; b2 = ic
                while a > 0 and vv[a - 1]:
                    a -= 1
                while b2 < len(offs) - 1 and vv[b2 + 1]:
                    b2 += 1
                wid.append(offs[b2] - offs[a] + 0.5)
    return dict(g=g, used=used, nf=len(tops), top=float(np.median(tops)) if tops else None,
                base=float(np.median(bases)) if bases else None, W=float(np.median(wid)) if wid else None, rs=rs, tops=[round(t, 2) for t in tops])

def d12_caps(C, xy, crown):

    idx = C.kP().query_ball_point(xy, crown / 2 + 1.0)
    if len(idx) < 30:
        return None, None
    z = C.P[np.asarray(idx), 2]; g = float(C.ground(np.asarray(xy, float)[None])[0])
    if (z > g + 2.0).sum() < 30:
        return None, None
    e97 = float(np.percentile(z, 97)); pts = C.P[np.asarray(idx)][z > g + 2.0, :2]
    lw = float(max(np.ptp(np.percentile(pts[:, 0], [3, 97])), np.ptp(np.percentile(pts[:, 1], [3, 97]))))
    return e97 + max(3.0, 0.5 * max(e97 - g, 0.0)) - 1.0 - 0.3, 1.6 * max(lw, 0.5) - 0.2

def step(S, C, Xs, sem, cls, key, log):
    cam = Cams(S, key); P = low_veg(C, Xs, sem, cls); cands = candidates(S, C, P, log); log['n_cand'] = len(cands)
    ax = MP.existing_axes(S); kax = cKDTree(np.array(ax)) if ax else None
    try:
        SC = FD.L7.Scene(S, C.key); from shapely.ops import unary_union
        BZ = unary_union([gg for gg in (SC.road, SC.camz) if gg is not None and not gg.is_empty])
    except Exception:
        BZ = C.drive
    vpts = LV.load_pts(C.key); new, placed = [], []
    for i, c in enumerate(sorted(cands, key=lambda q: -q['n'])):
        m = measure(S, C, cam, c); xy = np.asarray(c['xy'], float)
        rec = dict(xy=[round(float(xy[0]), 2), round(float(xy[1]), 2)], n=c['n'], **{k: m[k] for k in ('used', 'nf', 'top', 'base', 'W', 'rs', 'tops')})
        why = None
        if m['nf'] < MIN_FR or m['nf'] < 0.4 * max(m['used'], 1):
            why = 'camera seg does not confirm a canopy column'
        elif m['top'] < H_MIN:
            why = 'camera canopy too low (shrub / hedge)'
        elif np.std(m['tops']) > 0.35 * m['top']:
            why = 'camera canopy top inconsistent across frames'
        elif kax is not None and kax.query(xy)[0] < FD.MATCH_R:
            why = 'existing trunk / pole axis'
        elif any(np.linalg.norm(xy - q) < 4.0 for q in placed):
            why = 'duplicate of a new tree'
        elif C.drive_er is not None and C.drive_er.contains(Point(*map(float, xy))):
            why = 'trunk on the carriageway'
        if why:
            log['rej'].append(dict(rec, why=why)); continue
        Wc = float(np.clip(m['W'] if m['W'] else 0.6 * m['top'], 2.5, 9.0)); topc = m['top']
        hcap, wcap = d12_caps(C, xy, Wc)
        if hcap is not None:
            topc = min(topc, hcap - m['g']); Wc = min(Wc, wcap)
        rec.update(top_cam=round(m['top'], 2), top_used=round(topc, 2), W_used=round(Wc, 2))
        if topc < H_MIN - 0.5 or Wc < 1.5:
            log['rej'].append(dict(rec, why='D12 env cap leaves no tree')); continue
        zb = float(np.clip(m['base'] if m['base'] else 0.4 * topc, 0.35 * topc, topc - 1.0)); zb = max(zb, FD.CLEAR + 0.1)
        if topc - zb < 1.0:
            log['rej'].append(dict(rec, why='crown too thin after caps')); continue
        foot = FD.ground_slab(S, C, xy)
        f = dict(g=m['g'], foot=foot, top=m['g'] + topc, zb=m['g'] + zb, L=Wc, W=Wc, yaw=0.0, cxy=xy.copy(), txy=xy.copy(), n=c['n'],
                 why=f'camera canopy top {m["top"]:.1f} m in {m["nf"]}/{m["used"]} frames')
        o = FD.build_tree('broadleaf', f, f'cam_tree_{i:03d}')
        o['obj_tmpl']['version'] = NAME; o['obj_tmpl']['items'][0]['how'] = 'cam_seg_canopy+lidar_trunk_base'
        o['provenance'] = dict(position=f'observed: LiDAR trunk-base vegetation returns 0.5-3 m (n={c["n"]}) ({NAME})',
                               crown=f'fitted: camera seg vegetation + depth along the trunk column, top {m["top"]:.1f} m (median of {m["nf"]} frames), '
                                     f'used {topc:.1f} m (D12 cap), width {Wc:.1f} m', subtype='broadleaf (template)', foot='scene ground slab under the trunk')
        blk = any(FD.ell_fp(p)[1] - foot < FD.CLEAR and BZ is not None and FD.ell_fp(p)[0].intersection(BZ).area > FD.BLOCK_A for p in LV.crowns_of(o))
        if blk:
            log['rej'].append(dict(rec, why='crown blocks the carriageway / ego corridor')); continue
        pg = FD.pregate_tree(S, C, o, vpts)
        if pg:
            log['rej'].append(dict(rec, why=pg)); continue
        e = FD.env_over(C, o)
        if e and not e.startswith('no sensor'):
            log['rej'].append(dict(rec, why='D12 env ' + e)); continue
        rec['id'] = o['id']; log['trees'].append(rec); new.append(o); placed.append(xy)
    base_f = set(FD.env_flags(S, C)); nid = {o['id'] for o in new}
    for _ in range(4):
        bad = {i for ids in FD.env_flags(dict(S, objects=S['objects'] + new), C) if ids not in base_f for i in ids if i in nid}
        if not bad:
            break
        log['rej'] += [dict(r, why='eval env (scene instance)') for r in log['trees'] if r.get('id') in bad]
        log['trees'] = [r for r in log['trees'] if r.get('id') not in bad]; new = [o for o in new if o['id'] not in bad]; nid -= bad
    return new

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); C = MP.Ctx(S0, a.key); Xs, sem, cls = FD.sem_cloud(a.key)
    log = dict(module=NAME, key=a.key, inp=a.inp, trees=[], rej=[], before=FD.counts(S0))
    new = step(S0, C, Xs, sem, cls, a.key, log)
    S1 = copy.deepcopy(S0); S1['objects'] = S1['objects'] + new
    S2 = FD.gate_filter(S0, S1, {o['id'] for o in new}, log) if new else S1
    kept = {str(o.get('id')) for o in S2['objects']}
    log['n_added'] = sum(1 for o in new if o['id'] in kept); log['after'] = FD.counts(S2); log['secs'] = round(time.time() - t0, 1)
    od = os.path.join(a.outdir, 'treecam'); os.makedirs(od, exist_ok=True)
    S2.setdefault('converted_from', {})[f'{NAME}'] = dict(src=a.inp, n_added=log['n_added'])
    json.dump(S2, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/fill_log.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(key=a.key, before=log['before'], after=log['after'], n_added=log['n_added'], n_cand=log.get('n_cand'),
                          drop=log.get('gate_drop'), secs=log['secs'])))

if __name__ == '__main__':
    main()
