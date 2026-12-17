#!/usr/bin/env python
"""m_bldkeep_ds (BLDKEEP): post-step of the BLD_RB2 lane (lane BLD_RB2k). Sensor-side guard against lost building coverage.
General rules only (no scene ids); gold scenes never read (DS input boundary active); templates = the BLD_RB2 ones (poly prism ->
box-part strip decomposition, category building / kind static, provenance src 'm_bldrebuild_ds ...'), via the frozen module's helpers.
  K1 no-footprint guard (hard): when the key has no public footprints (waymo without wgeo/<key>.json polys, or the
     rebuild placed n_fp == 0), a DS building / house / facade / tall wall that BLD_RB2 dropped is put back unchanged UNLESS a block
     rebuilt by the lane (id bldrb_*) covers its footprint (overlap > max(1 m2, 10 % of the smaller), the eval_bld overlap rule).
     Ground-fill patches of the rebuild (bld2_gfill*) lying >= 50 % under a restored footprint are removed; orphan facade details
     the rebuild dropped with it (rb_log orphan_drop) are restored when they touch a restored footprint.
  K2 lost-evidence rebuild (option a'): LiDAR building evidence cells exactly as eval_bld (>= 2.5 m above ground, 1 m cells
     >= 3 pts, off the road) that were covered in the BASE scene (<= 2 m from a building / wall footprint) and are not covered now;
     8-connected components (3x3 dilation, >= 20 cells) -> one block per component from that evidence: footprint = minimum rotated
     rectangle of the cells (+0.5 m), minus the house forbidden zone (roads / lanes / map road regions / lidar road / tracks /
     sidewalk / other solids) and the camera path + 6 m, opened 2.3 m, pieces >= 25 m2 and >= 4.5 m wide; top = p95 of the
     evidence points, base = BV.base_z (flat, just below the ground). Only when no piece can be built (evidence too fragmented /
     forbidden) the base DS buildings within 2 m of the component are put back (if they do not overlap a current building).
     v2: footprint = convex hull of the evidence cells (no +0.5 m rect); forbidden += track boxes, whole tree crowns,
     drivable / lane / map road mask + 0.8 m.
  v4: crown core radius 0.35 x min crown size (fixed rule) instead of the whole crown; hull + 0.5 m; K2 fallback never restores a sheet /
     a DS block thinner than 4 m.
  K3 (v2) every lane block (bldrb_*) clipped off the dynamic / human track boxes (+0.3 m; v3 VRU every box + 0.6 m) and (v3) off the
     scene road surface (SC.road) with the frozen clip_entity.
CLI: python m_bldkeep_ds.py --base BASE.json --cand CAND.json --rblog rb_log.json --out OUTDIR --key K"""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, os, sys, copy
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, f'{D}/g4/house'); sys.path.insert(0, f'{D}/g4/bldr'); sys.path.insert(0, f'{D}/g4/bldrb/frozen_R5')
import houselib as B2
from houselib import BV, G, L7, cat
import m_house_ds as MH
import m_bldr_ds as M
import m_bldrebuild_ds as R
import shapely, cv2
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

PATH_CLEAR = 6.0
WGEO = f'{D}/g4/bldb/wgeo'
DROP_CATS = ('building', 'house', 'facade')
VRU = ('person', 'pedestrian', 'cyclist', 'bicycle', 'rider')   # v3: every box, + 0.6 m
KP_FALLBACK = os.environ.get('KP_FALLBACK', '1') == '1'


def ovl(a, b):
    try: x = a.intersection(b).area
    except Exception: return False
    return x > max(1.0, 0.1 * min(a.area, b.area))


def has_fp(key, rblog):
    if (rblog.get('n_fp') or 0) == 0: return False
    if key.startswith('waymo'):
        f = f'{WGEO}/{key}.json'
        if not os.path.exists(f): return False
        try: return len(json.load(open(f)).get('polys') or []) > 0
        except Exception: return False
    return True


def evidence(S, key):
    """eval_bld evidence (same rule): returns pre, cell centres (cx, cy), cell index arrays, grid origin, points X (xyz) kept"""
    pre = B2.analyse(S, key); Ld, GR, SC, E = pre
    Xb, Xg, _ = M.load_evidence(key, Ld); GG = M.GGrid(Xg); hz = Xb[:, 2] - GG(Xb[:, :2])
    road_no = unary_union([SC.road, SC.lroad, SC.camz]).buffer(0)
    ok = (hz >= 2.5) & (hz <= 80) & ~shapely.contains_xy(road_no.buffer(-0.5), Xb[:, 0], Xb[:, 1])
    return pre, Xb[ok], GG


def cells(X, lo):
    ij = ((X[:, :2] - lo) / 1.0).astype(int); g = np.zeros(ij.max(0) + 3, np.int32); np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
    return ij, g


def cover(E, buf=2.0):
    fps = [e['fp'] for e in E.values()]
    return unary_union(fps).buffer(buf) if fps else Polygon()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--cand', required=True)
    ap.add_argument('--rblog', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); key = a.key
    Sb = json.load(open(a.base)); Sc = json.load(open(a.cand)); rbl = json.load(open(a.rblog))
    log = dict(key=key, base=a.base, cand=a.cand)
    fp_ok = has_fp(key, rbl); log['has_fp'] = fp_ok
    pre_b = B2.analyse(Sb, key); Eb = pre_b[3]
    cid = {str(o.get('id')) for o in Sc['objects']}
    dropped = [i for i, e in Eb.items() if str(e['id']) not in cid and (e['cat'] in DROP_CATS or (e['cat'] == 'wall' and e['H'] > 6.0))]
    log['n_base_dropped'] = len(dropped)

    def lane_fps(S):
        pre = B2.analyse(S, key); return [e['fp'] for e in pre[3].values() if str(e['id']).startswith('bldrb_')], pre
    restored = []

    def restore(ii, why):
        objs = []; fps = []
        for i in ii:
            o = copy.deepcopy(Sb['objects'][i]); objs.append(o); fps.append(Eb[i]['fp']); restored.append(dict(id=str(o.get('id')), why=why, area=round(Eb[i]['fp'].area, 1)))
        if not objs: return
        RU = unary_union(fps)
        keep = []
        for o in Sc['objects']:
            if str(o.get('id', '')).startswith('bld2_gfill') and G.is_flat_poly(o) and len(o.get('poly') or []) >= 3:
                try:
                    pg = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
                    if pg.area > 0 and pg.intersection(RU).area >= 0.5 * pg.area: log.setdefault('gfill_drop', []).append(str(o.get('id'))); continue
                except Exception: pass
            keep.append(o)
        orph = set(rbl.get('orphan_drop') or []); have = {str(o.get('id')) for o in keep}
        for o in Sb['objects']:
            oid = str(o.get('id'))
            if oid in orph and oid not in have:
                try:
                    fo = unary_union([G.footprint(p) for p in G.prims_of(o, static_only=False)])
                    if fo.buffer(0.5).intersects(RU): objs.append(copy.deepcopy(o)); log.setdefault('orphan_restore', []).append(oid)
                except Exception: pass
        Sc['objects'] = keep + objs

    # ---- K1: no public footprints -> dropped DS buildings stay unless a lane block covers them
    if not fp_ok:
        NF, _ = lane_fps(Sc); rr = []
        for i in dropped:
            if any(ovl(Eb[i]['fp'], f) for f in NF): log.setdefault('k1_covered', []).append(Eb[i]['id']); continue
            rr.append(i)
        restore(rr, 'K1 no public footprint, not covered by a rebuilt block')
        log['k1_restored'] = len(rr)

    # ---- K2: evidence covered in base, lost now -> block from that evidence
    pre_c, X, GG = evidence(Sc, key); Ld, GR, SC, Ec = pre_c
    TRK = []
    for o in Sc['objects']:                          # every dynamic / human box over all frames + 0.3 m (as the frozen rebuild's forb extra)
        if str(o.get('kind', '')).lower() in ('dynamic', 'human'):
            vru = str(o.get('kind', '')).lower() == 'human' or str(o.get('category', '')).lower() in VRU
            for b in (o.get('boxes') or [])[::(1 if vru else 3)]:
                try:
                    c0 = np.asarray(b['center'], float); sz = np.abs(np.asarray(b['size'], float)); Rm = np.asarray(b.get('R', np.eye(3)), float)
                    h = sz / 2; cs = np.array([[x, y, 0] for x in (-h[0], h[0]) for y in (-h[1], h[1])]) @ Rm.T + c0
                    TRK.append(shapely.MultiPoint([tuple(q[:2]) for q in cs]).convex_hull.buffer(0.6 if vru else 0.3))
                except Exception: pass
    TRK = unary_union(TRK).buffer(0) if TRK else Polygon()
    # K3 (v2): every block of this lane (bldrb_*) kept off the track boxes (fixed clip_entity, 0.25 m shrink steps; part < 4.6 x 4.5 m removed)
    K3M = unary_union([g_ for g_ in (TRK, SC.road) if g_ is not None and not g_.is_empty]).buffer(0) if (not TRK.is_empty or not SC.road.is_empty) else Polygon()
    if not K3M.is_empty:
        objs = []
        for o in Sc['objects']:
            if str(o.get('id', '')).startswith('bldrb_') and o.get('category') == 'building' and o.get('parts'):
                o2 = R.clip_entity(o, K3M, log)
                if o2 is None: log.setdefault('k3_track_drop', []).append(str(o.get('id'))); continue
                o = o2
            objs.append(o)
        Sc['objects'] = objs
        pre_c, X, GG = evidence(Sc, key); Ld, GR, SC, Ec = pre_c
    new = []
    if len(X):
        lo = X[:, :2].min(0) - 2; ij, g = cells(X, lo)
        I, J = np.nonzero(g >= 3); cx = lo[0] + I + 0.5; cy = lo[1] + J + 0.5
        Cb = cover(Eb); Cc = cover(Ec)
        inb = shapely.contains_xy(Cb, cx, cy) if not Cb.is_empty else np.zeros(len(cx), bool)
        inc = shapely.contains_xy(Cc, cx, cy) if not Cc.is_empty else np.zeros(len(cx), bool)
        lost = inb & ~inc; log['lost_cells'] = int(lost.sum()); log['ev_cells'] = int(len(cx))
        Mm = np.zeros_like(g, np.uint8); Mm[I[lost], J[lost]] = 1
        n, lab, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(Mm, np.ones((3, 3), np.uint8)), connectivity=8)
        path = SC.path if SC.path is not None else Point(0, 0)
        crowns = []
        for o in Sc['objects']:
            if cat(o) in ('tree', 'palm') and not G.is_flat_poly(o):     # whole crown footprint: a block never swallows a crown (D20/D24)
                for q in (o.get('parts') or []):
                    if q.get('shape') == 'ell' and 'size' in q:
                        c0 = np.asarray(q['center'], float); crowns.append(Point(c0[0], c0[1]).buffer(0.35 * float(min(q['size'][0], q['size'][1]))))   # v4: frozen rebuild crown core
        DRVK = unary_union([g_ for g_ in [SC.road_x, SC.lroad, B2.map_regions(key)] + [shapely.geometry.LineString(P_).buffer(hw) for P_, hw in B2._lines(key)] if g_ is not None and not g_.is_empty]).buffer(0)
        forb = unary_union([MH.house_forb(Sc, key, SC, Ec, set()), path.buffer(PATH_CLEAR) if SC.path is not None else Polygon(), TRK, DRVK.buffer(0.8)] + crowns).buffer(0)
        placed = []
        pidx = {}
        for k_, (a_, b_) in enumerate(ij): pidx.setdefault((a_, b_), []).append(k_)
        for c in range(1, n):
            sel = (lab == c) & (Mm == 1); nc = int(sel.sum())
            if nc < 20: continue
            ci, cj = np.nonzero(sel)
            cellpoly = unary_union([shapely.box(lo[0] + x, lo[1] + y, lo[0] + x + 1, lo[1] + y + 1) for x, y in zip(ci, cj)])
            pi = [p for x, y in zip(ci, cj) for p in pidx.get((x, y), [])]; Y = X[pi]
            rec = dict(c=[round(float(v), 1) for v in cellpoly.centroid.coords[0]], cells=nc, pts=len(pi))
            rect = cellpoly.convex_hull.buffer(0.5, join_style=2)     # K2 v2/v4: hull of the evidence cells + 0.5 m (no roof far beyond the LiDAR returns: D63)
            fz = unary_union([forb] + [p.buffer(0.3) for p in placed]) if placed else forb
            pcs = [q for q in R.pieces(R.opened(rect.difference(fz)), 25.0)]
            pcs = [q for q in pcs if min(L7.axes(q)[2][1] - L7.axes(q)[2][0], L7.axes(q)[3][1] - L7.axes(q)[3][0]) >= 4.5 and q.intersects(cellpoly)]
            made = 0
            for q, pc in enumerate(pcs):
                pc = pc.simplify(0.3, preserve_topology=True)
                zb = BV.base_z(GR, Ld, pc, None)
                gz = GG(np.asarray(pc.exterior.coords)[:-1]); gz = float(np.min(gz)) - 0.1 if gz is not None and len(gz) else None
                zs = [z for z in (zb, gz) if z is not None]
                if not zs: continue
                zb = min(zs)
                Yq = Y[shapely.contains_xy(pc.buffer(1.0), Y[:, 0], Y[:, 1])]
                if len(Yq) < 10: continue
                top = max(float(np.percentile(Yq[:, 2], 95)), zb + 3.0); top = min(top, zb + 120.0)
                oid = f'bldrb_kp{c}_{q}'
                o = R.poly_entity(oid, pc, zb, top, 'keep', dict(rule='BLDKEEP K2: LiDAR building evidence covered in the base and lost by the rebuild -> block from that evidence (min rotated rect, top p95)',
                                                              cells=nc, n=int(len(Yq))))
                e = R.poly_to_boxes(o)
                if e is None: continue
                new.append(e); placed.append(pc); made += 1
            rec['made'] = made
            if not made:
                cur = [e['fp'] for e in Ec.values()] + placed
                near = [i for i in dropped if Eb[i]['fp'].buffer(2.0).intersects(cellpoly) and str(Eb[i]['id']) not in {r['id'] for r in restored}]
                near = [i for i in near if not any(ovl(Eb[i]['fp'], f) for f in cur)]
                near = [i for i in near if not Eb[i].get('sheet') and min(Eb[i]['L'], Eb[i]['D']) >= 4.0]   # v4: never put back a sheet / thin (< 4 m) DS block
                rec['fallback_base'] = [Eb[i]['id'] for i in near]
                if near and KP_FALLBACK: restore(near, 'K2 fallback: lost evidence too fragmented / forbidden for a block')
            log.setdefault('k2', []).append(rec)
    Sc['objects'] = Sc['objects'] + new
    log['n_new'] = len(new); log['restored'] = restored; log['changed'] = bool(new or restored)
    json.dump(Sc, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/kp_log.json', 'w'), indent=1, default=float)
    print('m_bldkeep_ds', key, 'has_fp', fp_ok, 'restored', len(restored), 'new', len(new), 'lost_cells', log.get('lost_cells'))


if __name__ == '__main__':
    main()
