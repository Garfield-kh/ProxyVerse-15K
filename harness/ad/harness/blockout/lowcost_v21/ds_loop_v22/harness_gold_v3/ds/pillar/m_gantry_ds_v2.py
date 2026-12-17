

import argparse, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/pole'))
import m_pole_ds as MP
from shapely.geometry import LineString, Point, Polygon, MultiPoint
from shapely.ops import unary_union
EXT, BIN, WIN, HLO, HHI, COV = 70.0, 1.0, 1.5, 4.8, 9.5, 0.70
THICK_MAX, HSP_MAX, VEG_MAX, BLD_MAX, CLEAR, COL_FILL = 4.0, 2.5, 0.25, 0.30, 5.0, 0.6
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
ap.add_argument('--detect_only', action='store_true')
a = ap.parse_args(); S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); C = MP.Ctx(S, a.key)
log = dict(module='m_gantry_ds_v2', cands=[], added=[])
cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames'] if 'c2w' in f])[:, :2]
def head(i0, i1):
    v = cams[i1] - cams[i0]; return v / (np.linalg.norm(v) + 1e-9)
k0 = min(len(cams) - 1, 10); te = head(-1 - k0, -1); ts = head(k0, 0)
poly = np.r_[[cams[0] + ts * EXT], cams, [cams[-1] + te * EXT]]
path = LineString(poly); L = path.length
smp = np.array([np.asarray(path.interpolate(s).coords[0]) for s in np.arange(0, L, .5)]); ss_ = np.arange(0, L, .5)
tan = np.gradient(smp, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9; nor = np.c_[-tan[:, 1], tan[:, 0]]
kpath = cKDTree(smp)
def frame_at(s):
    i = int(np.clip(round(s / .5), 0, len(smp) - 1)); return smp[i], tan[i], nor[i]
def to_path(XY):
    d, i = kpath.query(XY); rel = XY - smp[i]
    return ss_[i] + np.einsum('ij,ij->i', rel, tan[i]), np.einsum('ij,ij->i', rel, nor[i]), d

P = C.P; gP = C.ground(P[:, :2]); hP = P[:, 2] - gP
dpath, _ = kpath.query(P[:, :2]); m = (dpath < 20) & (hP > .3) & (hP < HHI + 1)
P, hP = P[m], hP[m]
sP, lP, _ = to_path(P[:, :2])
kv = cKDTree(C.Xveg) if len(C.Xveg) else None
isveg = (kv.query(P, distance_upper_bound=.7)[0] < .7) if kv is not None else np.zeros(len(P), bool)
blds = []
for o in S['objects']:
    c = str(o.get('category', '')).lower()
    if c in ('building', 'wall') or c.startswith('building'):
        fp = MP.footprint(o) if (o.get('parts') or o.get('boxes')) else None
        if fp is None and 'poly' in o:
            try:
                fp = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
            except Exception:
                fp = None
        if fp is not None and fp.area > 1:
            blds.append(fp)
BU = unary_union(blds) if blds else None
hi_ = (hP > HLO) & (hP < HHI)
H = hi_ & ~isveg
def cut_at(s):
    o, t, n = frame_at(s)
    if C.drive is None:
        return None
    seg = LineString([o - 20 * n, o + 20 * n]).intersection(C.drive)
    if seg.is_empty:
        return None
    gs = [np.asarray(g.coords) for g in (seg.geoms if hasattr(seg, 'geoms') else [seg]) if hasattr(g, 'coords')]
    if not gs:
        return None
    ls = np.concatenate([(g - o) @ n for g in gs]); return float(ls.min()), float(ls.max())
bins = []
for b in np.arange(0, L, BIN):
    k = H & (np.abs(sP - (b + BIN / 2)) < WIN)
    if k.sum() < 6:
        continue
    c = cut_at(b + BIN / 2)
    if c is None or c[1] - c[0] < 5:
        continue
    lo, hi = c; la = lP[k]
    cells = np.unique(np.floor(la / .5)); cells = cells[(cells * .5 >= lo - .5) & (cells * .5 <= hi)]
    cov = len(cells) * .5 / (hi - lo); q = (hi - lo) / 4
    if cov >= COV and ((la > lo - .5) & (la < lo + q)).any() and ((la > hi - q) & (la < hi + .5)).any():
        bins.append((b + BIN / 2, cov, lo, hi))
groups = []
for b in bins:
    if groups and b[0] - groups[-1][-1][0] <= 2.0 + 1e-6:
        groups[-1].append(b)
    else:
        groups.append([b])
objs = []
from teacher_lib.common import refresh_envelope
def box(role, c, size, R, prov):
    return dict(role=role, shape='box', center=[float(x) for x in c], size=[float(x) for x in size], R=[[float(x) for x in r] for r in R], note=prov)
for gi, g in enumerate(groups):
    best = max(g, key=lambda b: b[1]); lo = float(np.median([b[2] for b in g])); hi = float(np.median([b[3] for b in g]))
    s_c = float(np.mean([b[0] for b in g]))
    o, t, n = frame_at(s_c)
    inb = (np.abs(sP - s_c) < 4) & (lP > lo - 1) & (lP < hi + 1)
    kb = inb & H; ka = inb & hi_
    rec = dict(s=round(s_c, 1), s_from_last_cam=round(s_c - (L - EXT), 1), nbins=len(g), cov=round(best[1], 2), width=round(hi - lo, 1), n=int(kb.sum()))
    log['cands'].append(rec)
    if kb.sum() < 15:
        rec['skip'] = 'few returns'; continue

    s_c = float(np.median(sP[kb])); o, t, n = frame_at(s_c)
    inb = (np.abs(sP - s_c) < 4) & (lP > lo - 6) & (lP < hi + 6); kb = inb & H; ka = inb & hi_
    th = float(np.percentile(sP[kb], 90) - np.percentile(sP[kb], 10)); hs = float(np.percentile(hP[kb], 90) - np.percentile(hP[kb], 10))
    vf = float(isveg[ka].mean()); bf = float(np.mean([BU.contains(Point(*p[:2])) for p in P[kb][::max(1, kb.sum() // 200)]])) if BU is not None else 0.0
    q05 = float(np.percentile(hP[kb], 5)); q50 = float(np.percentile(hP[kb], 50))
    rec.update(thick=round(th, 2), hsp=round(hs, 2), vegf=round(vf, 2), bldf=round(bf, 2), h_q05=round(q05, 2), h_q50=round(q50, 2))
    why = []
    if th > THICK_MAX: why.append(f'thick {th:.1f}>{THICK_MAX}')
    if hs > HSP_MAX: why.append(f'hsp {hs:.1f}>{HSP_MAX}')
    if vf > VEG_MAX: why.append(f'veg {vf:.2f}>{VEG_MAX}')
    if bf > BLD_MAX: why.append(f'bld {bf:.2f}>{BLD_MAX}')
    if q05 < CLEAR: why.append(f'clearance q05 {q05:.1f}<{CLEAR}')

    cl = np.unique(np.floor(lP[kb] / .5).astype(int)); runs = [[cl[0], cl[0]]]
    for c_ in cl[1:]:
        if c_ - runs[-1][1] <= 2: runs[-1][1] = c_
        else: runs.append([c_, c_])
    rr = [r for r in runs if r[0] * .5 <= 0 <= (r[1] + 1) * .5] or [max(runs, key=lambda r: r[1] - r[0])]
    e_lo, e_hi = rr[0][0] * .5, (rr[0][1] + 1) * .5
    rec.update(span=[round(e_lo, 1), round(e_hi, 1)])
    if e_hi - e_lo < COV * (hi - lo) and e_hi - e_lo < 8: why.append(f'band run {e_hi - e_lo:.1f} m < 70% of the cut')

    ztop_rel = q50 + .175
    cols = {}
    for side, edge, sgn in (('L', e_lo, -1), ('R', e_hi, 1)):
        k = (np.abs(sP - s_c) < 3) & (lP * sgn > edge * sgn - 1.5) & (lP * sgn < edge * sgn + 2.5) & (hP > .5) & (hP < q05) & ~isveg
        bestc = None
        if k.sum() >= 10:
            ij = np.c_[np.floor(sP[k] / .5), np.floor(lP[k] / .5)].astype(int)
            for cell in {tuple(x) for x in ij}:
                kk = (np.abs(ij[:, 0] - cell[0]) <= 1) & (np.abs(ij[:, 1] - cell[1]) <= 1)
                fill = len(np.unique(np.floor(hP[k][kk] / .5))) / max(1, int((q05 - .5) / .5))
                if bestc is None or fill > bestc[0]:
                    bestc = (fill, float(np.median(sP[k][kk])), float(np.median(lP[k][kk])))
        cols[side] = bestc
    nsup = sum(1 for v in cols.values() if v and v[0] >= COL_FILL)
    rec['col_fill'] = {k: (round(v[0], 2) if v else 0) for k, v in cols.items()}
    if nsup < 1: why.append('no LiDAR support column')

    ctr = o + n * (lo + hi) / 2; gz = float(C.ground(ctr[None])[0])
    band = Polygon([o + t * -2 + n * lo, o + t * 2 + n * lo, o + t * 2 + n * hi, o + t * -2 + n * hi])
    for ob in S['objects']:
        cc = str(ob.get('category', '')).lower()
        if cc in ('road', 'terrain', 'sidewalk', 'marking', 'curb', 'crosswalk', 'ground', 'parking'):
            continue
        prims = MP.prim_list(ob)
        for p in prims:
            try:
                Cn = MP.corners(p)
            except Exception:
                continue
            if Cn[:, 2].max() - gz > HLO and Cn[:, 2].min() - gz < HHI and MultiPoint([tuple(x) for x in Cn[:, :2]]).convex_hull.intersection(band).area > .5 * min(band.area, 4.0):
                why.append(f'already modelled by {ob["id"]}'); break
        if why and why[-1].startswith('already'):
            break
        if 'poly' in ob and ob.get('height'):
            try:
                Pp = np.asarray(ob['poly'], float)
                if Polygon(Pp[:, :2]).buffer(0).intersection(band).area > .3 * band.area and Pp[:, 2].max() + float(ob['height']) - gz > HLO:
                    why.append(f'already modelled by {ob["id"]}'); break
            except Exception:
                pass
    if why:
        rec['skip'] = '; '.join(why); continue

    ang = float(np.arctan2(n[1], n[0])); ca, sa = np.cos(ang), np.sin(ang); Rn = [[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]
    tw = {}
    for side, edge, sgn in (('L', e_lo, -1), ('R', e_hi, 1)):
        v = cols[side]
        tw[side] = v[2] if (v and v[0] >= COL_FILL) else edge + sgn * .3

    for sd in ('L', 'R'):
        v = cols[sd]
        if not (v and v[0] >= COL_FILL) and C.drive is not None and C.drive.buffer(-.3).contains(Point(*(o + n * tw[sd]))):
            tw[sd] = None
    if tw['L'] is None and tw['R'] is None:
        rec['skip'] = 'no tower position off the carriageway'; continue
    if BU is not None:
        for side in ('L', 'R'):
            if tw[side] is not None and BU.contains(Point(*(o + n * tw[side]))):
                rec['skip'] = f'tower {side} inside a building footprint'; break
        if 'skip' in rec:
            continue
    zt = gz + ztop_rel
    base = f'ds_gantry_{gi}'
    eL = tw['L'] if tw['L'] is not None else e_lo; eR = tw['R'] if tw['R'] is not None else e_hi
    span = eR - eL; mid = o + n * (eL + eR) / 2; rec['towers'] = {k: (round(v, 2) if v is not None else None) for k, v in tw.items()}
    prts = []
    prts.append(box('beam', [mid[0], mid[1], zt - .175], [span + .4, .28, .35], Rn, f'LiDAR overhead band across the drivable cut (s={s_c:.1f}, q50 {q50:.2f} m) -> gold bridge_portal'))
    placed = ['beam']
    for side in ('L', 'R'):
        if tw[side] is None:
            continue
        e = o + n * tw[side]; ge = float(C.ground(e[None])[0]); hgt = zt - ge
        prts.append(box(f'post{side}', [e[0], e[1], ge + hgt / 2], [.4, .4, hgt], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 'tower from the ground to the portal top -> gold bridge_tower'))
        placed.append(f'post{side}')

        al = sP - s_c; la = lP - tw[side]
        q = (np.abs(la) < 1.2) & (np.abs(al) > 1.5) & (np.abs(al) < 18) & (hP > 1.0) & (hP < q05 + .5) & ~isveg
        for sg in (-1, 1):
            qq = q & (np.sign(al) == sg)
            if qq.sum() < 15:
                continue

            ab = np.abs(al[qq]); hb = hP[qq]; xs, ys = [], []
            for b0 in np.arange(1.5, 18, 1.5):
                kk = (ab >= b0) & (ab < b0 + 1.5)
                if kk.sum() >= 3:
                    xs.append(b0 + .75); ys.append(float(np.median(hb[kk])))
            xs, ys = np.asarray(xs), np.asarray(ys); ok = np.ones(len(xs), bool)
            for _ in range(3):
                if ok.sum() < 4:
                    break
                slope, icpt = np.polyfit(xs[ok], ys[ok], 1); ok = np.abs(ys - (slope * xs + icpt)) < 1.0
            if ok.sum() < 4:
                continue
            slope, icpt = np.polyfit(xs[ok], ys[ok], 1)
            if slope >= -0.15 or icpt < q05 - 2.0:
                continue
            dfoot = float(np.clip(icpt / -slope, 3.0, 20.0))
            p1 = e + t * sg * dfoot; g1 = float(C.ground(p1[None])[0])
            if C.drive is not None and C.drive.buffer(-.2).contains(Point(*p1)):
                continue
            top = np.r_[e + t * sg * .1, zt - .2]; bot = np.r_[p1, g1]
            v = top - bot; ln = float(np.linalg.norm(v)); u = v / ln
            w = np.cross(u, [0, 0, 1.0]); w /= np.linalg.norm(w) + 1e-9; ww = np.cross(w, u)
            prts.append(box(f'brace{side}{"p" if sg > 0 else "m"}', (top + bot) / 2, [ln, .22, .25], np.c_[u, w, ww].tolist(), f'LiDAR inclined brace ({int(qq.sum())} returns, {int(ok.sum())} bins, slope {slope:.2f}) -> gold bridge_brace'))
            placed.append(prts[-1]['role'])
    ob = dict(id=base, category='pole', kind='static', subtype='gantry', parts=prts,
              provenance=f'm_gantry_ds_v2: overhead gantry / truss portal from sensor LiDAR (s={s_c:.1f}, band q50 {q50:.2f} m, cov {best[1]:.2f}); '
                         'gold v3.1b bridge template (portal beam 0.28x0.35 + 0.4 m posts + braces); category pole = eval class of posts / beams / mast arms')
    refresh_envelope(ob); objs.append(ob)
    rec['placed'] = [base + ':' + x for x in placed]; log['added'] += rec['placed']
if not a.detect_only:
    S['objects'] += objs
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
json.dump(log, open(f'{a.out}/m_gantry_log.json', 'w'), indent=1)
print(json.dumps(dict(key=a.key, cands=[{k: v for k, v in c.items() if k in ('s_from_last_cam', 'cov', 'width', 'thick', 'hsp', 'vegf', 'bldf', 'h_q05', 'col_fill', 'skip', 'placed')} for c in log['cands']], added=len(log['added']))))
