

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import json, os, sys
import numpy as np
C2M = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, C2M); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/checks"))
import w2lib as W
import w7lib as L7
from w2lib import G
from shapely.geometry import Polygon, box as sbox, MultiPoint
from shapely.ops import unary_union

ST = ("building", "wall", "fence"); H_OV = 4.0; PATH_R = 3.0; SEED_N = 5; SEED_CELLS = 6; GROW_N = 3; DZ = 0.8; MIN_A = 30.0
_C = {}

def pts(key):
    if key not in _C:
        d = np.load(f"{W.STG}/{key}/materials/points_static_sem.npz"); cls = [str(x) for x in d["seg_classes"]]
        X = d["xyz"].astype(float); m = np.isin(d["sem"], [cls.index(c) for c in ST if c in cls])
        Ld = W.Lidar(key); Xs = X[m]
        gz = np.median(Ld.Xg[Ld.kg.query(Xs[:, :2], k=20)[1], 2], axis=1) if Ld.kg is not None and len(Xs) else np.zeros(len(Xs))
        _C[key] = (Xs, Xs[:, 2] - gz, Ld)
    return _C[key]

def seeds(S, key):
    Xs, h, Ld = pts(key)
    SC = L7.Scene(S, key)
    if not len(SC.cams) or not len(Xs):
        return None, SC
    from scipy.spatial import cKDTree
    cams = np.asarray(SC.cams)[:, :2]; dist, _ = cKDTree(cams).query(Xs[:, :2])
    m = (dist < PATH_R) & (h > H_OV)
    C = np.floor(Xs[m, :2]).astype(int)
    u, n = np.unique(C, axis=0, return_counts=True)
    sc = {tuple(c) for c, k in zip(u, n) if k >= SEED_N}
    return sc, SC

def covered(S, cells, zlo):

    sol = []
    for o in S["objects"]:
        if W.cat(o) in ("terrain", "road", "sidewalk", "marking", "crosswalk", "curb", "tree", "shrub", "vegetation"):
            continue
        for p in G.prims_of(o):
            if G.prim_zrange(p)[1] > zlo:
                sol.append(G.footprint(p).buffer(0))
    if not sol:
        return 0.0
    U = unary_union(sol); A = unary_union([sbox(c[0], c[1], c[0] + 1, c[1] + 1) for c in cells])
    return U.intersection(A).area / max(A.area, 1e-6)

def _grow(key, sd):
    Xs, h, Ld = pts(key)
    m = h > H_OV; C = np.floor(Xs[m, :2]).astype(int); Z = Xs[m, 2]
    cells = {}
    for c, z in zip(map(tuple, C), Z):
        cells.setdefault(c, []).append(z)
    bot = {c: float(np.percentile(v, 10)) for c, v in cells.items() if len(v) >= GROW_N}
    top = {c: float(np.percentile(v, 95)) for c, v in cells.items() if len(v) >= GROW_N}
    reg = set(c for c in sd if c in bot); fr = list(reg)
    while fr:
        c = fr.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (c[0] + dx, c[1] + dy)
                if q in bot and q not in reg and abs(bot[q] - bot[c]) < DZ:
                    reg.add(q); fr.append(q)
    if not reg:
        return [], reg, bot, top
    U = unary_union([sbox(c[0], c[1], c[0] + 1, c[1] + 1) for c in reg]).buffer(1.0).buffer(-1.0).simplify(0.5)
    comps = [g for g in getattr(U, "geoms", [U]) if g.geom_type == "Polygon" and g.area >= MIN_A]

    comps = [g for g in comps if sum(g.contains(sbox(c[0] + 0.4, c[1] + 0.4, c[0] + 0.6, c[1] + 0.6)) for c in sd) >= SEED_CELLS]
    return comps, reg, bot, top

def detect(S, ctx):
    sd, SC = seeds(S, ctx["key"])
    if not sd or len(sd) < SEED_CELLS:
        return []
    Xs, h, Ld = pts(ctx["key"])
    zlo = float(np.percentile(Xs[h > H_OV, 2], 5)) if (h > H_OV).any() else 0
    cv = covered(S, sd, zlo)
    if cv > 0.5:
        return []
    comps = _grow(ctx["key"], sd)[0]
    return [dict(code="VIADUCT_MISSING", cells=len(sd), covered=round(cv, 2), deck_m2=round(sum(g.area for g in comps), 1))] if comps else []

def fix(S, ctx):
    S = json.loads(json.dumps(S)); key = ctx["key"]; log = dict(decks=[], piers=0)
    if ctx.get("frozen") or not detect(S, ctx):
        return S, log
    sd, SC = seeds(S, key); Xs, h, Ld = pts(key)
    comps, reg, bot, top = _grow(key, sd)
    forb = unary_union([g for g in (SC.road, SC.camz) if g is not None and not g.is_empty])
    for ci, P in enumerate(comps):
        cc = [c for c in reg if P.contains(sbox(c[0] + 0.4, c[1] + 0.4, c[0] + 0.6, c[1] + 0.6))]
        A = np.array([[c[0] + 0.5, c[1] + 0.5, 1.0] for c in cc]); b = np.array([bot[c] for c in cc])
        coef = np.linalg.lstsq(A, b, rcond=None)[0] if len(cc) >= 3 else np.array([0, 0, float(np.median(b))])
        thick = float(np.clip(np.median([top[c] - bot[c] for c in cc]), 0.3, 3.0))
        xy = np.asarray(P.exterior.coords)[:-1]
        zb = xy @ coef[:2] + coef[2]
        deck = dict(id=f"viaduct_deck_{ci}", category="bridge", kind="static", provenance="measured: LiDAR structure returns over the drive path (m_viaduct_ds)",
                    poly=[[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for (x, y), z in zip(xy, zb)], height=round(thick, 3), thickness=0.0)
        deck["w7_fix"] = [f"m_viaduct_ds: deck from {len(cc)} LiDAR cells, underside plane, thickness {thick:.2f} m"]
        S["objects"].append(deck); log["decks"].append(dict(id=deck["id"], area=round(P.area, 1), cells=len(cc), thick=round(thick, 2), under_z=round(float(np.median(b)), 2)))

        uz = float(np.median(b)); Pb = P.buffer(2.0)
        gzs = Ld.Xg[Ld.kg.query([P.centroid.x, P.centroid.y], k=50)[1], 2]; g0 = float(np.median(gzs))
        clr = uz - g0
        if clr < 2.0:
            continue
        mm = (h > 0.5) & (Xs[:, 2] < uz - 0.5)
        from shapely import vectorized as SV
        inside = mm.copy(); inside[mm] = SV.contains(Pb, Xs[mm, 0], Xs[mm, 1])
        Q = Xs[inside]
        if len(Q) < 30:
            continue
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        pr = cKDTree(Q[:, :2]).query_pairs(1.0, output_type="ndarray")
        import scipy.sparse as sp
        Mx = sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(Q), len(Q))) if len(pr) else sp.coo_matrix((len(Q), len(Q)))
        nc, lab = connected_components(Mx, directed=False)
        for l in range(nc):
            q = Q[lab == l]
            if len(q) < 30 or (q[:, 2].max() - q[:, 2].min()) < 0.6 * clr:
                continue
            R = MultiPoint(q[:, :2]).minimum_rotated_rectangle
            if R.geom_type != "Polygon" or R.intersection(forb).area > 0.1:
                continue
            rr = np.asarray(R.exterior.coords)[:4]; e0, e1 = rr[1] - rr[0], rr[2] - rr[1]
            sx, sy = max(np.linalg.norm(e0), 0.4), max(np.linalg.norm(e1), 0.4)
            if max(sx, sy) > 6.0:
                continue
            a = np.arctan2(e0[1], e0[0]); ctr = rr.mean(0); gz = float(np.median(Ld.Xg[Ld.kg.query(ctr, k=20)[1], 2]))
            zt = float(np.array([ctr[0], ctr[1], 1.0]) @ coef)
            Rm = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
            S["objects"].append(dict(id=f"viaduct_pier_{ci}_{l}", category="bridge", kind="static", provenance="measured: LiDAR pier returns (m_viaduct_ds)",
                                     parts=[dict(shape="box", name="pier", center=[float(ctr[0]), float(ctr[1]), (gz + zt) / 2], size=[float(sx), float(sy), float(zt - gz)], R=Rm)]))
            log["piers"] += 1
    from _static_parts_schema_ds import repair_scene
    S, repaired = repair_scene(S)
    log['static_envelopes_added'] = repaired
    return S, log

if __name__ == "__main__":
    W.cli("m_viaduct_ds", detect, fix)
