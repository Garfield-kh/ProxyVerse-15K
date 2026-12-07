

import numpy as np
import v02_lib as L
import v02_render as VR
import meshops as M

GATE = dict(sil_iou=0.7, chamfer_rel=0.03)

def metrics(e, V, F):
    prims = [p for p in L.compile_static(e, 0)]
    if not prims:
        return dict(viou=0.0, chamfer=float("inf"), chamfer_rel=float("inf"), thin=False, n_prims=0)
    glo, ghi = V.min(0), V.max(0)
    plo = np.min([L.prim_aabb(p)[0] for p in prims], 0); phi = np.max([L.prim_aabb(p)[1] for p in prims], 0)
    size = ghi - glo; pitch = M.pick_pitch(size)
    lo = np.minimum(glo, plo); hi = np.maximum(ghi, phi)
    g = M.Grid(lo, hi, pitch)
    occ_gt, _ = M.voxelize_solid(V, F, g)
    solid = [p for p in prims if p["shape"] != "mesh"]
    occ_t = M.prims_occupancy(solid, g, lambda p, X: L.inside(p, X, pitch * 0.5))
    viou = M.iou(occ_gt, occ_t)
    sil = [M.iou(occ_gt.any(a), occ_t.any(a)) for a in range(3)]
    Xg = M.sample_surface(V, F, 20000, seed=1)
    T = VR.prims_to_tris(prims)
    Vt = T.reshape(-1, 3); Ft = np.arange(len(Vt)).reshape(-1, 3)
    Xt = M.sample_surface(Vt, Ft, 20000, seed=2)
    ch = M.chamfer(Xg, Xt)
    diag = float(np.linalg.norm(size))
    thin = bool(min(size) < 3 * pitch)
    return dict(viou=float(viou), sil_iou=float(np.mean(sil)), sil_iou_axes=[round(float(x), 3) for x in sil], chamfer=ch["chamfer"], chamfer_rel=ch["chamfer"] / max(diag, 1e-6), gt_to_blk_p95=ch["gt_to_blk_p95"],
                blk_to_gt_p95=ch["blk_to_gt_p95"], thin=thin, pitch=pitch, n_prims=len(prims))

def passes(m):
    ok_c = m["chamfer_rel"] <= GATE["chamfer_rel"]
    return bool(ok_c if m["thin"] else (ok_c and m["sil_iou"] >= GATE["sil_iou"]))
