

import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import w2lib as W
from w2lib import G
import m_float_out as M

OUT_MIN = 8.0; OUT_FRAC = 0.05; PAD_OUT = float(os.environ.get('F2_PAD', 5.0))
SL_TH = 0.6; SL_AREA = 15.0; SL_HOVER = 2.5; SL_COV = 0.25; SL_REACH = 1.5; POST_AREA = 2.0; POST_N = 2; SL_ATTACH = 1.0
SL_BLD_GAP = 3.0
BLDW = ('building', 'house', 'facade', 'wall')
_orig_off = M.off_ground

def _filled(GU):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    return unary_union([Polygon(g.exterior) for g in getattr(GU, 'geoms', [GU]) if g.geom_type == 'Polygon'])

def edge_overhang(S, GU=None):
    from shapely.ops import unary_union
    GU = W.ground_union(S) if GU is None else GU
    FG = _filled(GU)
    s0, r0 = M.SHARE, M.RING_SHARE
    M.SHARE, M.RING_SHARE = 0.999, 9.0
    try:
        hits = _orig_off(S, GU)
    finally:
        M.SHARE, M.RING_SHARE = s0, r0
    out = []
    for h in hits:
        o = S['objects'][h['i']]
        if not any(t in W.cat(o) for t in BLDW):
            continue
        ps = G.prims_of(o, static_only=False); zb = min(G.prim_zrange(p)[0] for p in ps)
        F = unary_union([G.footprint(p).buffer(0) for p in ps if G.prim_zrange(p)[0] <= zb + 0.5])
        outer = F.difference(FG).area
        if outer > OUT_MIN and outer > OUT_FRAC * F.area:
            h = dict(h, code='EDGE_OVERHANG', reg='D84', outer_m2=round(outer, 1)); out.append(h)
    return out

def _gz_tree(S):
    return M._ground_vertex_tree(S)

def _slab_geom(o):

    from shapely.geometry import Polygon
    c = W.cat(o)
    if c in W.GROUND_CATS or 'curb' in c:
        return None
    if 'poly' in o:
        if o.get('height') not in (None, 0, 0.0) and float(o.get('height') or 0) > SL_TH:
            return None
        if float(o.get('thickness') or 0.0) > SL_TH:
            return None
        P = np.asarray(o['poly'], float)
        if P.ndim != 2 or P.shape[1] < 3 or len(P) < 3:
            return None
        g = Polygon(P[:, :2]).buffer(0)
        return g, float(P[:, 2].min())
    ps = o.get('parts') or []
    if len(ps) == 1 and ps[0].get('shape', 'box') == 'box' and 'size' in ps[0]:
        s = np.abs(np.asarray(ps[0]['size'], float))
        R = np.asarray(ps[0].get('R', np.eye(3)), float)
        if abs(R[2, 2]) > 0.95 and s[2] <= SL_TH and s[0] * s[1] > SL_AREA:
            pr = G.prims_of(o, static_only=False)
            if pr:
                return G.footprint(pr[0]).buffer(0), G.prim_zrange(pr[0])[0]
    return None

def float_slabs(S):
    T, kd = _gz_tree(S)
    if kd is None:
        return []
    sol = []
    for j, o in enumerate(S['objects']):
        if 'poly' in o and G.is_flat_poly(o):
            continue
        if str(o.get('kind', '')).lower() in ('dynamic', 'human') or W.cat(o) in G.MOBILE:
            continue
        for p in G.prims_of(o, static_only=False):
            z0, z1 = G.prim_zrange(p)
            try:
                sol.append((j, G.footprint(p).buffer(0), z0, z1, any(w in W.cat(o) for w in BLDW)))
            except Exception:
                pass
    out = []
    for i, o in enumerate(S['objects']):
        if W.measured_entity(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human'):
            continue
        sg = _slab_geom(o)
        if sg is None:
            continue
        F, zmin = sg
        if F.is_empty or F.area < SL_AREA:
            continue
        c = np.array(F.centroid.coords[0]); d, ix = kd.query(c, k=5); gz = float(np.median(T[ix, 2]))
        if zmin - gz < SL_HOVER:
            continue
        from shapely.ops import unary_union
        sup = []; posts = 0
        bld_below = False
        for j, fp, z0, z1, isb in sol:

            if isb and j != i and zmin - SL_BLD_GAP <= z1 <= zmin + 0.5 and fp.intersects(F) and fp.intersection(F).area > 0.25 * F.area:
                bld_below = True
            if j == i or z1 < zmin - SL_REACH or z0 > zmin - 0.3 or not fp.intersects(F):
                continue
            if fp.area < POST_AREA:
                posts += 1
            else:
                sup.append(fp.buffer(SL_ATTACH))
        if bld_below:
            continue
        cov = unary_union(sup).intersection(F).area / F.area if sup else 0.0
        if cov < SL_COV and posts < POST_N:
            out.append(dict(code='FLOAT_SLAB', reg='D85', id=o['id'], i=i, category=W.cat(o), area=round(F.area, 1), hover=round(zmin - gz, 1),
                            cov=round(cov, 2), posts=posts, xy=np.round(c, 1).tolist()))
    return out

ISL_MAX = 150.0

def _main_ground(S, GU):

    from shapely.geometry import LineString
    cxy = W.cams_xy(S)
    comps = [g for g in getattr(GU, 'geoms', [GU]) if g.geom_type == 'Polygon']
    if not comps or len(cxy) < 2:
        return None
    COR = LineString(cxy[:, :2]).buffer(6.0)
    return max(comps, key=lambda g: g.intersection(COR).area)

def islands(S):

    from shapely.ops import unary_union
    GU = W.ground_union(S); MG = _main_ground(S, GU)
    if MG is None:
        return []
    out = []
    for i, o in enumerate(S['objects']):
        if 'poly' in o or W.measured_entity(o) or not any(t in W.cat(o) for t in ('building', 'house')):
            continue
        ps = G.prims_of(o, static_only=False)
        if not ps:
            continue
        F = unary_union([G.footprint(p).buffer(0) for p in ps])
        d = F.distance(MG)
        if 2.0 < d <= ISL_MAX:
            out.append(dict(code='ISLAND_BLD', reg='D86', id=o['id'], i=i, category=W.cat(o), gap=round(d, 1), area=round(F.area, 1),
                            xy=np.round(np.array(F.centroid.coords[0]), 1).tolist()))
    return out

def fix_islands(S, ctx, log):

    import fixlib_v2 as FX
    hs = islands(S)
    if not hs:
        return S
    ev = FX.Evidence(ctx['key'], S); g0 = W.ground_union
    for h in hs:
        GU = g0(S); MG = _main_ground(S, GU)
        W.ground_union = lambda S_, _m=MG: _m
        try:
            r = FX.ground_tongue(S, ev, h['id'], max_len=ISL_MAX, max_cov=0.5)
        finally:
            W.ground_union = g0
        rec = dict(h); rec.pop('i'); rec['action'] = 'tongue' if r.get('ok') else 'kept'; rec['why'] = r.get('why'); log['items'].append(rec)
    return S

def detect(S, ctx):
    only = ctx.get('only') or set()
    h = []
    if not only or 'D84' in only:
        h += edge_overhang(S)
    if not only or 'D85' in only:
        h += float_slabs(S)
    if 'D86' in only:
        h += islands(S)
    return h

def fix(S, ctx):
    S = json.loads(json.dumps(S)); only = ctx.get('only') or set(); log = dict(items=[])
    if ctx.get('frozen'):
        log['frozen_detect_only'] = len(detect(S, ctx)); return S, log
    if not only or 'D85' in only:
        hs = float_slabs(S); rm = set(h['i'] for h in hs)
        for h in hs:
            r = dict(h); r.pop('i'); r['action'] = 'entity_removed'; log['items'].append(r)
        S['objects'] = [o for i, o in enumerate(S['objects']) if i not in rm]; log['slabs_removed'] = len(rm)
    if not only or 'D84' in only:
        T0, kd0 = _gz_tree(S); ids0 = set(o['id'] for o in S['objects'])
        zb_of = {}
        for h in edge_overhang(S):
            o = S['objects'][h['i']]; zb_of[o['id']] = min(G.prim_zrange(p)[0] for p in G.prims_of(o, static_only=False))
        M.off_ground = edge_overhang
        f0 = M.flat_cyls; M.flat_cyls = lambda S_: []; fb0 = M.FP_BUF; M.FP_BUF = PAD_OUT
        try:
            S, l2 = M.fix(S, dict(ctx, frozen=False))
        finally:
            M.off_ground = _orig_off; M.flat_cyls = f0; M.FP_BUF = fb0

        nz = 0
        if kd0 is not None:
            import fixlib_v2 as FX
            from shapely.geometry import Polygon
            keep, add = [], []
            for o in S['objects']:
                if o['id'] in ids0 or not (o['id'].startswith('w2sk_') or o['id'].startswith('w2hf_')):
                    keep.append(o); continue
                ent = (o.get('provenance') or {}).get('entity'); zb = zb_of.get(ent, -1e9)
                g = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
                for q, gg in enumerate(FX._row_tiles(g, 2.0)):
                    P = np.array(gg.exterior.coords)[:-1]
                    z = [max(zb, float(np.median(T0[np.atleast_1d(kd0.query(v, k=3)[1]), 2]))) for v in P]
                    add.append(dict(o, id=f"{o['id']}_t{q}", poly=np.c_[P, z].round(3).tolist(),
                                    provenance=dict(o.get('provenance') or {}, height='m_float2 D84: max(entity bottom, median of the 3 nearest pre-existing ground vertices)')))
                nz += 1
            S['objects'] = keep + add
        log['skirt_retiled'] = nz
        for it in l2.pop('items', []):
            it['code'] = 'EDGE_OVERHANG'; log['items'].append(it)
        log['skirt'] = l2
    if 'D86' in only:
        S = fix_islands(S, ctx, log)
    return S, log

if __name__ == '__main__':
    W.cli('m_float2', detect, fix)
