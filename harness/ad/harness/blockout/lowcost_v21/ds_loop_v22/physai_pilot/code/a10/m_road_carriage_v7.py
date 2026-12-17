

import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
import shapely
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45")); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/gate9b"))
from r45_common import smooth_ref
import road_reg2 as R2
import m_road45_v5 as V5
from r45_common import R45
from shapely import contains_xy
from scipy.ndimage import binary_closing
import road_reg as RR
MOVE_M, WIN_S, GAP_D, HALF_W, EXT_S, SIDE_D, SIDE_M2, PAR_DEG = 3.0, 20.0, 4.0, 1.5, 20.0, 8.0, 100.0, 30.0
_VEH = ("car", "truck", "bus", "vehicle", "van", "trailer")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); S = json.load(open(a.inp))
    GR = ("road", "terrain", "curb", "sidewalk")
    road = [o for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") == "road" and len(o.get("poly") or []) >= 3]
    if not road:
        json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(dict(skip="no road"), open(f"{a.out}/regpoly.json", "w")); return
    U = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in road]).buffer(0.05).buffer(-0.05); U0 = U
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"]])
    ref = smooth_ref(cams[:, :2], step=0.5, sigma_m=15.0, extend_m=80.0); xy, nrm = ref["xy"], ref["nrm"]
    dd = np.arange(-RR.D_MAX, RR.D_MAX + 1e-6, RR.DD); PG = xy[:, None, :] + dd[None, :, None] * nrm[:, None, :]
    from scipy.ndimage import median_filter, gaussian_filter1d
    tree = cKDTree(xy); pts = []
    for o in S["objects"]:
        if not any(w in str(o.get("category", "")).lower() for w in _VEH): continue
        bs = [b for b in o.get("boxes") or [] if "center" in b]
        if len(bs) < 3: continue
        C = np.array([b["center"][:2] for b in bs], float); mv = float(np.linalg.norm(C.max(0) - C.min(0)) >= MOVE_M)
        _, ii = tree.query(C); d = np.einsum("ij,ij->i", C - xy[ii], nrm[ii])

        hd = np.array([np.array(b.get("R", np.eye(3)), float)[:2, 0] for b in bs]); hd /= np.linalg.norm(hd, axis=1, keepdims=True) + 1e-9
        par = np.abs(np.einsum("ij,ij->i", hd, ref["tan"][ii])) >= np.cos(np.radians(PAR_DEG))
        pts += [(i_, d_, mv) for i_, d_, p_ in zip(ii, d, par) if p_]
    tinfo = dict(n_moving_boxes=len(pts)); n = len(xy); w = int(WIN_S / RR.DS)
    pts = np.array(pts) if pts else np.zeros((0, 3))
    tinfo["n_moving_boxes"] = int(pts[:, 2].sum()) if len(pts) else 0

    bands = []
    for s0 in range(0, n, w // 2):
        sel = pts[(pts[:, 0] >= s0) & (pts[:, 0] < s0 + w)] if len(pts) else pts
        if len(sel) < 5: continue
        od = np.argsort(sel[:, 1]); dv = sel[od, 1]; mvv = sel[od, 2]; cut = np.where(np.diff(dv) > GAP_D)[0]

        for g, gm in zip(np.split(dv, cut + 1), np.split(mvv, cut + 1)):
            if len(g) < 5 or (gm.sum() < 3 and not (g.min() - HALF_W <= 0 <= g.max() + HALF_W)): continue
            lo, hi = np.percentile(g, 2) - HALF_W, np.percentile(g, 98) + HALF_W
            if lo < 0 < hi or abs(lo) < HALF_W or abs(hi) < HALF_W: lo, hi = min(lo, -HALF_W), max(hi, HALF_W)
            c = 0.5 * (lo + hi); best = min(bands, key=lambda B: abs(B["c"] - c)) if bands else None
            if best is None or abs(best["c"] - c) > GAP_D + HALF_W: best = dict(c=c, rows=[], lo=[], hi=[]); bands.append(best)
            best["rows"].append(s0 + w // 2); best["lo"].append(lo); best["hi"].append(hi); best["c"] = float(np.median(np.r_[best["lo"], best["hi"]]))
    strips = []; tinfo["bands"] = []
    for B in bands:
        if len(B["rows"]) < 2: continue
        r0 = max(0, min(B["rows"]) - w // 2 - int(EXT_S / RR.DS)); r1 = min(n - 1, max(B["rows"]) + w // 2 + int(EXT_S / RR.DS)); rows = np.arange(r0, r1 + 1)
        lo = np.interp(rows, B["rows"], B["lo"]); hi = np.interp(rows, B["rows"], B["hi"])
        sm = lambda e: gaussian_filter1d(median_filter(e, size=int(41 / RR.DS) | 1, mode="nearest"), 8 / RR.DS, mode="nearest")
        lo, hi = sm(lo), sm(hi)
        strips.append(Polygon(np.r_[xy[rows] + hi[:, None] * nrm[rows], (xy[rows] + lo[:, None] * nrm[rows])[::-1]]).buffer(0))
        tinfo["bands"].append(dict(d=[round(float(np.median(lo)), 1), round(float(np.median(hi)), 1)], s_m=round(len(rows) * RR.DS)))
    if strips:
        ST = unary_union(strips)
        side = U.difference(ST.buffer(0.5)); keep = []
        for g in getattr(side, "geoms", [side]):
            if g.geom_type == "Polygon" and g.area >= SIDE_M2 and g.hausdorff_distance(g.intersection(ST.buffer(SIDE_D))) > 0 and not g.within(ST.buffer(SIDE_D)): keep.append(g)
        R = unary_union([ST] + keep).buffer(0.3, join_style="mitre").buffer(-0.3, join_style="mitre").simplify(0.2).buffer(0)
        info = dict(traffic=tinfo, edge=dict(iou_vs_input=round(U.intersection(R).area / max(U.union(R).area, 1e-6), 3)), strips_m2=round(ST.area, 1), side_kept=len(keep))
    else:
        R, info = R2.regularize(U, ref); info["traffic"] = tinfo
    if not strips: ST = Polygon()
    from shapely.geometry import LineString as _LS

    K_ = os.environ.get("RT_KEY", ""); bev_ = f"{R45}/bev/{K_}.npz"; kept = U; v7 = dict(src="all_input")
    if K_ and os.path.exists(bev_):
        b_ = np.load(bev_); rv_, ov_, lo_ = b_["road_v"], b_["oth_v"], b_["lo"]; tot_ = rv_ + ov_; CELL_ = 0.5
        e_ = b_["ego"][:, :2]; ei_ = np.clip(((e_ - lo_) / CELL_).astype(int), 0, np.array(rv_.shape) - 1); rsh_ = rv_[ei_[:, 0], ei_[:, 1]].sum() / max(tot_[ei_[:, 0], ei_[:, 1]].sum(), 1)
        v7["seg_path_road_share"] = round(float(rsh_), 3)
        if rsh_ >= 0.8:
            nogo = (tot_ > 0) & ~((rv_ > 0) & (rv_ >= ov_)); x0, y0, x1, y1 = U.bounds
            I0 = np.arange(max(0, int((x0 - lo_[0]) / CELL_)), min(rv_.shape[0], int((x1 - lo_[0]) / CELL_) + 1)); J0 = np.arange(max(0, int((y0 - lo_[1]) / CELL_)), min(rv_.shape[1], int((y1 - lo_[1]) / CELL_) + 1))
            ng = nogo[np.ix_(I0, J0)]; A_ = lo_[0] + (I0[:, None] + 0.5) * CELL_ * np.ones_like(ng); B_ = lo_[1] + (J0[None, :] + 0.5) * CELL_ * np.ones_like(ng)
            ins = shapely.contains_xy(U, A_[ng], B_[ng]); xs, ys = A_[ng][ins], B_[ng][ins]
            dropg = shapely.union_all(shapely.box(xs - CELL_ / 2, ys - CELL_ / 2, xs + CELL_ / 2, ys + CELL_ / 2)) if len(xs) else Polygon()
            kept = U.difference(dropg).buffer(-1.0).buffer(1.0)
            _anch = unary_union([R, _LS(cams[:, :2]).buffer(HALF_W)])
            kept = unary_union([g for g in getattr(kept, "geoms", [kept]) if g.geom_type == "Polygon" and (g.area >= SIDE_M2 or g.intersects(_anch))] or [Polygon()])
            v7.update(src="lidar_votes", dropped_m2=round(U.difference(kept).area, 1))
    ego_ = _LS(cams[:, :2]).buffer(HALF_W)
    R = unary_union([R, kept, ego_]).buffer(1.0, join_style="mitre").buffer(-2.0, join_style="mitre").buffer(1.0, join_style="mitre").union(ST).union(ego_).simplify(0.2).buffer(0)

    import scene_metrics as _SM
    _bf = [g for o in S["objects"] if str(o.get("category")) in _SM.BLD for g in _SM._obj_fp(o)]
    if _bf:
        _B = unary_union(_bf).buffer(1.0); R = unary_union([R.difference(_B), R.intersection(U), ego_]).buffer(0)
        R = max(getattr(R, "geoms", [R]), key=lambda g: g.area) if False else R
    v7["road_m2"] = round(R.area, 1)
    tinfo["v7"] = v7

    RV = np.array([p for o in road for p in o["poly"]], float); rt = cKDTree(RV[:, :2]); znear = lambda q: RV[rt.query(q)[1], 2]
    K = os.environ.get("RT_KEY", ""); bev = f"{R45}/bev/{K}.npz"
    if K and os.path.exists(bev):
        b = np.load(bev); Z = V5.zfield(b, R); ego = b["ego"]; et = cKDTree(ego[:, :2])
        def zroad(q):
            zl = np.asarray(V5.zat(Z, b["lo"], np.asarray(q, float), et, ego[:, 2]), float); zn = znear(q)

            inside = contains_xy(U0, q[:, 0], q[:, 1]); return np.where(inside | ~np.isfinite(zl), zn, zl)
    else:
        zroad = znear
    told, zold = V5.old_ground_z(S); f_old = lambda q: zold[told.query(q)[1]]
    new = []; clipped = conv = 0
    for o in S["objects"]:
        c = o.get("category")
        if o.get("kind") == "stuff" and c == "road" and o.get("poly"):
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0); rest = pg.difference(R)
            P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.is_empty or g.area < 0.2: continue
                for t_ in V5.tiles(g, f"{o['id']}_rpt{k}", "terrain", 0.3, lambda q, P3=P3, tz=tz: P3[tz.query(q)[1], 2]):
                    t_["provenance"] = dict(module="m_road_regpoly", note="road area outside the regularized road -> terrain, z kept"); new.append(t_)
                conv += 1
            continue
        if o.get("kind") == "stuff" and c in ("terrain", "sidewalk", "curb") and o.get("poly") and len(o["poly"]) >= 3:
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0)
            if not pg.intersects(R): new.append(o); continue
            rest = pg.difference(R); clipped += 1
            P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.is_empty or g.area < 0.01: continue
                for t_ in V5.tiles(g, f"{o['id']}_rp{k}", c, o.get("thickness", 0.3), lambda q, P3=P3, tz=tz: P3[tz.query(q)[1], 2]):
                    new.append(dict(o, id=t_["id"], poly=t_["poly"]))
            continue
        new.append(o)
    rtl = V5.tiles(R, "rp_road", "road", 0.15, zroad)
    for t_ in rtl: t_["provenance"] = dict(module="m_road_regpoly", note="regularized road edges (road_reg2); z = nearest original road vertex")
    oldg = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") in GR and len(o.get("poly") or []) >= 3])
    cover = unary_union([R] + [Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in new if o.get("kind") == "stuff" and o.get("category") in ("terrain", "curb", "sidewalk") and len(o.get("poly") or []) >= 3])
    gap = oldg.difference(cover); gp = [g.buffer(0.02, join_style="mitre") for g in getattr(gap, "geoms", [gap]) if g.geom_type == "Polygon" and g.area > 0.01]
    gap = unary_union([g for g in gp if g.is_valid and g.area > 0.02]).difference(R) if gp else shapely.Polygon()

    def _gz(q):
        zo = np.asarray(f_old(q), float); zr = np.asarray(zroad(q), float); return np.where(np.isfinite(zr) & (np.abs(zo - zr) > 0.5), zr, zo)
    gt = V5.tiles(gap, "rp_gap", "terrain", 0.3, _gz) if not gap.is_empty else []

    def _steep(t, SLOPE_DEG=35.0, RISE=1.0):
        P = np.array(t.get("poly") or [], float)
        if len(P) < 3 or P.shape[1] < 3: return False
        A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; (ax, ay, _), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        return np.degrees(np.arctan(np.hypot(ax, ay))) > SLOPE_DEG and (P[:, 2].max() - P[:, 2].min()) > RISE
    mine = [o for o in new if "_rp" in str(o.get("id", ""))] + rtl + gt; flat = 0
    for o in mine:
        if o.get("kind") == "stuff" and _steep(o):
            P = np.array(o["poly"], float); P[:, 2] = float(np.median(P[:, 2])); o["poly"] = P.tolist(); flat += 1
    info["d46_flattened"] = flat
    out = dict(S); out["objects"] = new + rtl + gt
    sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules"))
    try:
        import m_ground_z as GZ
        out, zlog = GZ.fix(out, dict(key=os.environ.get("RT_KEY", "")))
    except Exception as ex:
        zlog = dict(error=repr(ex))
    info["ground_z_fix"] = zlog
    flat2 = 0
    for o in out["objects"]:
        if o.get("kind") == "stuff" and ("_rp" in str(o.get("id", "")) or str(o.get("id", "")).startswith("rp_")) and _steep(o):
            P = np.array(o["poly"], float); P[:, 2] = float(np.median(P[:, 2])); o["poly"] = P.tolist(); flat2 += 1
    info["d46_flattened_after_gz"] = flat2
    gv = np.array([p for o in out["objects"] if o.get("kind") == "stuff" and o.get("category") in GR and o.get("poly") for p in o["poly"]], float)
    tn = cKDTree(gv[:, :2]); f_new = lambda q: gv[tn.query(q)[1], 2]
    nm = sum(V5.carry(o, f_old, f_new) for o in out["objects"] if o.get("kind") in ("static", "dynamic"))
    log = dict(module="m_road_carriage", reg=info, road_m2_old=round(U.area, 1), road_m2_new=round(R.area, 1), road_tiles=len(rtl), terrain_clipped=clipped,
               road_to_terrain=conv, gap_tiles=len(gt), carried=nm, secs=round(time.time() - t0, 1))
    json.dump(out, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/regpoly.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "reg"}), json.dumps(info.get("edge")))

if __name__ == "__main__":
    main()
