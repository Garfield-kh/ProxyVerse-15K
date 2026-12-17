#!/usr/bin/env python
"""m_ground_debris_v6.py (GDEBRIS; v6 = v5 + STEP field from all apron boundary samples (far side next to kept old ground stays pinned, no new seams); v5 = v4 + --no-step (DEBRIS+FLOAT only fallback variant); v4 = v3 + D46 guard (--key): moved apron slabs judged steep by the registry D46 detector are reverted; v3 = v2 + STEP residual passes, DS post-ground pass; generic: no scene ids, no gold input). Supersedes the m_ground_debris_ds.py draft.
Classes (all after the ground swap):
  STEP   : vertical step > STEP_DZ between a far-apron piece (m_ground_rebuild 'far apron' harmonic fill) and the adjacent working-region
           ground along the ROI boundary (~150 m from the path).  Seen as the thin white arc in the orbit (4604) and the dark strip near the
           horizon (1003 f236).  Fix: apron vertices get a smooth offset field = boundary mismatch (IDW of the nearest boundary samples)
           tapered linearly to 0 over TAPER m into the apron -> the apron meets the working ground, its far side stays put.  Only apron
           pieces are moved (working-region ground untouched).  Count = ceil(step length / 10 m).
  DEBRIS : a ground piece kept unchanged (same id + geometry) from --ref (pre-ground scene) whose vertices sit > TOL off the NEW (rebuilt)
           ground.  Fix: >= COVER of its area under rebuilt ground -> dropped (duplicate surface); else clipped to the part outside the
           rebuilt ground and draped on the nearest rebuilt surface (raster z, else nearest rebuilt vertex z); < 0.05 m2 left -> dropped.
  FLOAT  : marking/paint more than TOL above the ground under it -> draped to ground + 2 cm; no ground under it at all -> dropped.
CLI: python m_ground_debris_v6.py --in IN/scene.json [--ref PRE_GROUND/scene.json] --out OUTDIR [--detect] [--allstep]
  --detect: counts only (no scene written).  --allstep: also measure steps between ANY two ground pieces (STEPALL_m, eval only)."""
import argparse, json, os, re, sys
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
from shapely.ops import unary_union
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, MOD); sys.path.insert(0, F16)
import _w1_ground as W, f16_ground as FG
G = FG.G
TOL, COVER, PAINT_DZ, STEP_DZ, TAPER = 0.08, 0.5, 0.02, 0.3, float(os.environ.get('GDEBRIS_TAPER', '40'))
MARK = re.compile(r'mark|crosswalk|line|arrow|paint|stop|zebra|lane_|symbol', re.I)
sig = lambda o: json.dumps({k: v for k, v in o.items() if k != 'provenance'}, sort_keys=True, default=str)


def note(o):
    p = o.get('provenance')
    return str(p.get('note', '')) if isinstance(p, dict) else str(p or '')


is_apron = lambda o: 'far apron' in note(o)
is_mark = lambda o: bool(MARK.search(str(o.get('category', ''))))


def P3(o):
    try:
        P = np.asarray(o.get('poly') or [], float)
    except Exception:
        return None
    return P if P.ndim == 2 and P.shape[1] >= 3 and len(P) >= 3 else None


def ground_pieces(S):
    out = []
    for o in S['objects']:
        if not (W.is_ground(o) and o.get('poly')) or is_mark(o) or o.get('height'):
            continue
        P = P3(o)
        if P is None: continue
        g = Polygon(P[:, :2]); g = g if g.is_valid else g.buffer(0)
        if g.is_empty or g.area < 1e-3: continue
        c = np.linalg.lstsq(np.c_[P[:, :2], np.ones(len(P))], P[:, 2], rcond=None)[0]
        out.append((o, g, c))
    return out


def steps(GP, src, nbr, dz=STEP_DZ):
    """boundary samples (0.5 m) of pieces src vs the neighbour piece (in nbr) containing the point 5 cm outward -> rows (x, y, own-nbr dz, len)."""
    if not GP: return np.zeros((0, 4))
    T = STRtree([g for _, g, _ in GP]); out = []
    for i in src:
        o, g, _ = GP[i]; P = P3(o); n = len(P)
        try:
            ccw = Polygon(P[:, :2]).exterior.is_ccw
        except Exception:
            continue
        for j in range(n):
            a, b = P[j], P[(j + 1) % n]; L = float(np.linalg.norm(b[:2] - a[:2]))
            if L < 1e-3: continue
            nr = (1 if ccw else -1) * np.array([b[1] - a[1], -(b[0] - a[0])]) / L
            m = max(1, int(L / 0.5)); ts = (np.arange(m) + 0.5) / m
            for t in ts:
                p = a + (b - a) * t; q = p[:2] + 0.05 * nr; pt = Point(q)
                for k in T.query(pt):
                    k = int(k)
                    if k == i or k not in nbr or not GP[k][1].contains(pt): continue
                    d = p[2] - float(GP[k][2] @ [q[0], q[1], 1.0])
                    if abs(d) > dz: out.append((float(p[0]), float(p[1]), d, L / m))
                    break
    return np.asarray(out, float).reshape(-1, 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--detect', action='store_true'); ap.add_argument('--allstep', action='store_true'); ap.add_argument('--key', default=''); ap.add_argument('--no-step', dest='nostep', action='store_true'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); REF = json.load(open(a.ref)) if a.ref and os.path.exists(a.ref) else None
    log = dict(STEP=0, STEP_m=0.0, STEP_maxdz=0.0, STEP_moved_verts=0, DEBRIS=0, DEBRIS_drop=0, DEBRIS_drape=0, FLOAT=0, FLOAT_drop=0, FLOAT_drape=0,
               ref=bool(REF), nostep=a.nostep, items=[])
    # ---------------- STEP (apron vs working-region ground)
    GP = ground_pieces(S); ap_i = [i for i, (o, _, _) in enumerate(GP) if is_apron(o)]; wk = set(range(len(GP))) - set(ap_i)
    X = steps(GP, ap_i, wk, TOL)                       # samples > TOL are the fix target; the class counts samples > STEP_DZ
    big = np.abs(X[:, 2]) > STEP_DZ
    log['STEP_m'] = round(float(X[big, 3].sum()), 1); log['STEP'] = int(np.ceil(log['STEP_m'] / 10.0))
    log['STEP_maxdz'] = round(float(np.abs(X[:, 2]).max()), 2) if len(X) else 0.0
    if a.allstep:
        Y = steps(GP, range(len(GP)), set(range(len(GP))), STEP_DZ); log['STEPALL_m'] = round(float(Y[:, 3].sum()) / 2, 1)
    mv = 0; orig = {id(GP[i][0]): list(GP[i][0]['poly']) for i in ap_i} if not a.detect else {}
    for it in range(3 if not (a.detect or a.nostep) else 0):         # pass 2/3 re-measure the residual (slivers between two working pieces)
        if not big.any(): break
        XF = steps(GP, ap_i, wk, -1.0) if it == 0 else X          # v6: pass 1 field uses ALL apron boundary samples (matched ones pin dz~0)
        tr = cKDTree(XF[:, :2]); kk = min(8 if it == 0 else 1, len(XF))
        for i in ap_i:
            o = GP[i][0]; P = P3(o); dd, ii = tr.query(P[:, :2], k=kk)
            dd = np.asarray(dd).reshape(len(P), -1); ii = np.asarray(ii).reshape(len(P), -1)
            w = 1.0 / np.maximum(dd, 0.05) ** 2; off = -(w * XF[ii, 2]).sum(1) / w.sum(1)
            sh = off * np.clip(1.0 - dd[:, 0] / (TAPER if it == 0 else 2.0), 0, 1)
            if np.abs(sh).max() > 1e-4:
                P[:, 2] += sh; o['poly'] = P.tolist(); mv += int((np.abs(sh) > 1e-4).sum())
        GP = ground_pieces(S); ap_i = [i for i, (o, _, _) in enumerate(GP) if is_apron(o)]; wk = set(range(len(GP))) - set(ap_i)
        X = steps(GP, ap_i, wk, TOL); big = np.abs(X[:, 2]) > STEP_DZ
        log[f'STEP_m_after{it + 1}'] = round(float(X[big, 3].sum()), 1)
    log['STEP_moved_verts'] = mv
    if mv and a.key:                                   # D46 guard (registry detector): moved apron slabs that became steep plates go back
        import m_slab_thin as ST
        L = ST.lidar(a.key); unit = lambda oid: ST._TILE.sub('', str(oid))
        S0 = dict(S, objects=[dict(o, poly=orig[id(o)]) if id(o) in orig else o for o in S['objects']])
        h0 = {h['id'] for h in ST.steep_ground_grouped(S0, L)}; rev = 0
        for _ in range(3):
            new = {h['id'] for h in ST.steep_ground_grouped(S, L)} - h0
            back = [o for o in S['objects'] if id(o) in orig and unit(o.get('id')) in new and o['poly'] != orig[id(o)]]
            if not back: break
            for o in back: o['poly'] = orig[id(o)]; rev += 1
        log['STEP_d46_reverted'] = rev; log['STEP_d46_left'] = sorted(new)[:20]
    # ---------------- DEBRIS (kept old piece off the new ground)
    rs = {str(o.get('id')): sig(o) for o in REF['objects']} if REF else {}
    kept = lambda o: REF is not None and rs.get(str(o.get('id'))) == sig(o)
    grd = [o for o in S['objects'] if W.is_ground(o) and o.get('poly') and not is_mark(o) and not o.get('height') and P3(o) is not None]
    reb = [o for o in grd if not kept(o)]
    drop = set()
    if REF and reb:
        Rn = G.Raster(dict(S, objects=reb), res=0.25)
        U = unary_union([Polygon(P3(o)[:, :2]).buffer(0) for o in reb])
        V = np.vstack([P3(o) for o in reb]); vt = cKDTree(V[:, :2])
        for o in grd:
            if not kept(o): continue
            P = P3(o); z = Rn.ground_z(P[:, :2]); ok = np.isfinite(z)
            if ok.sum() < 3 or np.median(np.abs(P[ok, 2] - z[ok])) <= TOL: continue
            g = Polygon(P[:, :2]).buffer(0); cov = g.intersection(U).area / max(g.area, 1e-6)
            log['DEBRIS'] += 1; log['items'].append(dict(cls='DEBRIS', id=o.get('id'), cat=o.get('category'), cover=round(cov, 2), area=round(g.area, 2),
                                                         dz=round(float(np.median(P[ok, 2] - z[ok])), 2)))
            if a.detect: continue
            r = g.difference(U) if cov > 0 else g
            r = max(getattr(r, 'geoms', [r]), key=lambda x: x.area) if not r.is_empty else r
            if cov >= COVER or r.is_empty or r.geom_type != 'Polygon' or r.area < 0.05:
                drop.add(id(o)); log['DEBRIS_drop'] += 1; continue
            xy = np.asarray(r.exterior.coords)[:-1]; zz = Rn.ground_z(xy); bad = ~np.isfinite(zz)
            if bad.any(): zz[bad] = V[vt.query(xy[bad])[1], 2]
            o['poly'] = np.c_[xy, zz].tolist(); log['DEBRIS_drape'] += 1
    # ---------------- FLOAT (markings above / without ground)
    grd2 = [o for o in S['objects'] if W.is_ground(o) and o.get('poly') and not is_mark(o) and not o.get('height') and P3(o) is not None and id(o) not in drop]
    Ra = G.Raster(dict(S, objects=grd2), res=0.25) if grd2 else None
    for o in S['objects']:
        if Ra is None or o.get('height') or not is_mark(o) or id(o) in drop: continue
        P = P3(o)
        if P is None: continue
        z = Ra.ground_z(P[:, :2]); ok = np.isfinite(z)
        if not ok.any():
            log['FLOAT'] += 1; log['items'].append(dict(cls='FLOAT', id=o.get('id'), why='no_ground'))
            if not a.detect: drop.add(id(o)); log['FLOAT_drop'] += 1
            continue
        if np.max(P[ok, 2] - z[ok]) > TOL + PAINT_DZ:
            log['FLOAT'] += 1; log['items'].append(dict(cls='FLOAT', id=o.get('id'), dz=round(float(np.max(P[ok, 2] - z[ok])), 2)))
            if not a.detect:
                P[ok, 2] = z[ok] + PAINT_DZ
                if (~ok).any(): P[~ok, 2] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), P[ok, 2])
                o['poly'] = P.tolist(); log['FLOAT_drape'] += 1
    S['objects'] = [o for o in S['objects'] if id(o) not in drop]
    log['n_fix'] = 0 if a.detect else int(log['STEP_moved_verts'] > 0) + log['DEBRIS'] + log['FLOAT']; log['items'] = log['items'][:300]
    if not a.detect: json.dump(S, open(os.path.join(a.out, 'scene.json'), 'w'))
    json.dump(log, open(os.path.join(a.out, 'm_ground_debris_v6_log.json'), 'w'), indent=1)
    print('GDEBRIS', {k: v for k, v in log.items() if k != 'items'})


if __name__ == '__main__':
    main()
