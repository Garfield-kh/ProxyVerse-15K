#!/usr/bin/env python
"""m_road_carriage_v2 (main(home)) = v1 + the gold-harness ground z fix used by road45 (final121_v2/modules/m_ground_z:
ground vertices > 0.5 m off the LiDAR ground snapped to it, overlays draped) before objects are carried; v1 failed 9/17 keys on
quick D45 (vertices off the LiDAR ground) / D46 (steps between new road and old terrain), af79 D46 0->13.
m_road_carriage: road surface = straight lane bands determined by traffic flow (gold af79: two parallel straight lane bands + median).
Top-down comparison (_rt_test/af79_top.jpg): on A9 the ego side is an irregular road patch and the opposite direction has only a broken thin strip; patching it (m_road_traffic) cannot match gold.
Lane bands: project all vehicle centers in all frames to (s, d) (parked vehicles merge only when within GAP_D of moving traffic = curbside parking lane; groups with only parked vehicles do not count unless they contain the ego trajectory); in each s window (WIN_S), sort d and split where adjacent difference > GAP_D = one lane band
       (same-direction adjacent lanes and curbside parking lanes are 3-4 m apart <= GAP_D 4 m; the median is wider); band left/right edges = p2/p98 of d in the group expanded by HALF_W (half vehicle width + margin);
       The band containing the ego always includes d = 0; along s each edge is median 41 m + Gaussian 8 m (same as road_reg2); the band extends EXT_S on each side over the s range with vehicles;
Road surface = union of lane bands and large connected pieces of original road more than SIDE_D from lane bands (>= SIDE_M2, branches/intersections); the remaining original road (bumps) becomes terrain.
m_road_traffic = m_road_regpoly + traffic road bands (af79: road width inferred from lanes/traffic).
af79: ego lane is -6..+2 m from the trajectory, opposing traffic is +14..+28 m (about 780 boxes), with a median between; A9 has only the ego side (2300 m2, gold 7197).
Traffic bands: on the (s, d) grid mark footprints of all vehicle boxes (all frames, including parked) (add LAT_PAD laterally); for each d column apply closing along s with TR_CLOSE_S (connect gaps between vehicles),
        then apply lateral closing TR_CLOSE_D (connect gaps between same-direction adjacent lanes; a wider median is not filled); remove blocks < TR_MIN_M2;
Road surface = original road and traffic bands -> road_reg2; z of newly grown road uses the LiDAR road field (road45 bev zfield), otherwise the nearest original road vertex.
m_road_regpoly: only regularizes existing road edges (does not rebuild the road); used for physai gold post-processing h6 and any scene with an existing road layer.
Comparison (edge_stats_all_v32.tsv): median wavy-road-edge fraction in physai gold is 0.49,
nus/waymo gold 0.21-0.26.
Method: road surface = union of existing road polygons -> road_reg2.regularize (road_reg: close 20 m along the road / open 1-2 m / median 15 m, keep junctions wider than 3 m;
      Method: road surface = union of existing road polygons -> road_reg2.regularize (road_reg: closing 20 m / opening 1-2 m / median 15 m along the road; branches/intersections wider than 3 m are kept;
then pull road-edge waves deviating <= 2 m from the along-road smoothed line onto that line);
  Layer swap (same as m_road45 layer swap, but road z uses the original road):
  New road is cut into 4 m blocks; vertex z = z of the nearest original road vertex (newly grown road also uses the nearest original road vertex);
  Parts of the original road outside the new road -> terrain (z unchanged); terrain / sidewalk / curb clipped by the new road (z from their original vertices);
Usage: RT_KEY=physai_<id> m_road_carriage.py --in scene.json --out DIR"""
import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
import shapely
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45')); sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/gate9b'))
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
        # only vehicles driving / parked along the road: heading within +-PAR_DEG of the path tangent (either direction); crossing
        # traffic at junctions and ramp traffic would widen the band sideways (23b7 junction lump, n3417 ramp)
        hd = np.array([np.array(b.get("R", np.eye(3)), float)[:2, 0] for b in bs]); hd /= np.linalg.norm(hd, axis=1, keepdims=True) + 1e-9
        par = np.abs(np.einsum("ij,ij->i", hd, ref["tan"][ii])) >= np.cos(np.radians(PAR_DEG))
        pts += [(i_, d_, mv) for i_, d_, p_ in zip(ii, d, par) if p_]
    tinfo = dict(n_moving_boxes=len(pts)); n = len(xy); w = int(WIN_S / RR.DS)
    pts = np.array(pts) if pts else np.zeros((0, 3))
    tinfo["n_moving_boxes"] = int(pts[:, 2].sum()) if len(pts) else 0
    # per s window: groups of d -> bands; band edges tracked by nearest-centre matching over windows
    bands = []   # each: dict(c=centre d, rows=[], lo=[], hi=[])
    for s0 in range(0, n, w // 2):
        sel = pts[(pts[:, 0] >= s0) & (pts[:, 0] < s0 + w)] if len(pts) else pts
        if len(sel) < 5: continue
        od = np.argsort(sel[:, 1]); dv = sel[od, 1]; mvv = sel[od, 2]; cut = np.where(np.diff(dv) > GAP_D)[0]
        # parked cars join a band only when they sit within GAP_D of moving traffic (parking lanes); a group without moving
        # traffic (car park, driveway row) is not a carriageway unless it holds the ego path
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
    # v7: traffic bands may straighten and add, they may not delete measured road. v1-v3 turned every piece of input road
    # outside the bands into terrain, so an empty lane (no vehicle boxes) vanished and the ego path could end up off the road (n02a8, 168e, n7974 start).
    # input road is dropped only where LiDAR ground cells were observed and voted not-road (road45 bev, same votes as det_road45); seg unreliable on the ego path (< 80 %, det_road45 rule) -> nothing dropped.
    # the ego path itself is always road (half width HALF_W).  edges: open/close 1 m (the detector's own smoothing scale) to keep the straightened look.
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
            kept = unary_union([g for g in getattr(kept, "geoms", [kept]) if g.geom_type == "Polygon" and (g.area >= SIDE_M2 or g.intersects(_anch))] or [Polygon()])  # islands the votes chewed off: same SIDE_M2 rule as the v1 side pieces
            v7.update(src="lidar_votes", dropped_m2=round(U.difference(kept).area, 1))
    ego_ = _LS(cams[:, :2]).buffer(HALF_W)
    R = unary_union([R, kept, ego_]).buffer(1.0, join_style="mitre").buffer(-2.0, join_style="mitre").buffer(1.0, join_style="mitre").union(ST).union(ego_).simplify(0.2).buffer(0)
    # v7b (buffer 1.0 m: n_bld detector margin): added road must not run into buildings (road_intrusion.n_bld 0->N on 10 keys): (R - U) minus building footprints; input road and ego strip stay
    import scene_metrics as _SM
    _bf = [g for o in S["objects"] if str(o.get("category")) in _SM.BLD for g in _SM._obj_fp(o)]
    if _bf:
        _B = unary_union(_bf).buffer(1.0); R = unary_union([R.difference(_B), R.intersection(U), ego_]).buffer(0)
        R = max(getattr(R, "geoms", [R]), key=lambda g: g.area) if False else R
    # v7c (r_v34): added pieces without evidence are cut back to the input road (checker blind check: n4f2bc7be rectangles, n32999289 wedge; code/r_v34/road_block.py)
    if K_ and os.path.exists(bev_):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import road_block as _RB
        _P = _RB.pieces(U, R, S, K_); _cut = [(x, g) for x, g in _P if _RB.bad_piece(x)]
        if _cut:
            R = unary_union([R.difference(unary_union([g for _, g in _cut]).buffer(0.7)).buffer(-0.3).buffer(0.3), U, ego_]).buffer(0)
        v7["cut_pieces"] = [x for x, _ in _cut]; v7["kept_pieces"] = [x for x, g in _P if not _RB.bad_piece(x)]
    v7["road_m2"] = round(R.area, 1)
    tinfo["v7"] = v7

    RV = np.array([p for o in road for p in o["poly"]], float); rt = cKDTree(RV[:, :2]); znear = lambda q: RV[rt.query(q)[1], 2]
    K = os.environ.get("RT_KEY", ""); bev = f"{R45}/bev/{K}.npz"
    if K and os.path.exists(bev):
        b = np.load(bev); Z = V5.zfield(b, R); ego = b["ego"]; et = cKDTree(ego[:, :2])
        def zroad(q):
            zl = np.asarray(V5.zat(Z, b["lo"], np.asarray(q, float), et, ego[:, 2]), float); zn = znear(q)
            # original road keeps its own surface; new road (outside the original) takes the LiDAR road field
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
    # gap z: nearest old ground vertex, unless it is > 0.5 m off the road surface field (a skirt / roof-like vertex; af79 v2 gap slabs
    # rose 6-10 m, D46) -> road surface field (same rule as road45 v4e gap tiles)
    def _gz(q):
        zo = np.asarray(f_old(q), float); zr = np.asarray(zroad(q), float); return np.where(np.isfinite(zr) & (np.abs(zo - zr) > 0.5), zr, zo)
    gt = V5.tiles(gap, "rp_gap", "terrain", 0.3, _gz) if not gap.is_empty else []
    # v3 (D46 +1 on n4069/nd3eb/ndc48): a tile written by this module that the D46 rule would flag
    # (best-fit plane > 35 deg over a z rise > 1 m; m_slab_thin SLOPE_DEG / RISE, same as m_ground_interior_v4 _steep)
    # is flattened to its median z before writing (it is a skirt / bridge vertex picked up by nearest-vertex z)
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
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules'))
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
