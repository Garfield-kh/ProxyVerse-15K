#!/usr/bin/env python
"""v2b unified geometric checks (exp_v24/geom_checks).  One command before every showing.

  python check_all.py SCENE.json [SCENE2.json ...] --out OUTDIR            # arbitrary scene files
  python check_all.py --versions FP2r10,FP3c,teacher,SNAP17,G2 --out OUTDIR    # registered versions (versions.py), all scenes
  options: --val3dity BIN (default: built binary; '' disables) --jobs N --only waymo_4655... (substring filter) --tag NAME

Per scene writes OUTDIR/<tag>/<scene>.json = {stats, violations:[{check, defects, severity, id, category, value, detail}]}.
Checks (USER_DEFECTS refs in DEFECTS below):
  V3D_<code>   val3dity on every building (CityJSON Solid per building / BuildingPart per part), snap 0.001, planarity d2p 0.01,
               normals 20 deg, overlap_tol 0.05 -> 101..609 error codes
  THIN         building footprint component inscribed width < 1.5 m and height > 4 m (paper sheet)
  SLABWALL     height > 6 m and (inscribed width < 3 m or height/width > 4) (tall wall-like building)
  ROS          right-angle orthogonality score (CityGenAgent: length share of footprint edges on two orthogonal main axes, +-5 deg) < 0.85
  OTR          over-subdivision: footprint vertices (0.05 m simplify) / vertices (1 m simplify) >= 2 with >= 12 vertices
  TEETH        >= 3 fins / notches narrower than 1 m on the footprint (opening / closing with 0.5 m)
  FIN          body part narrower than 0.6 m along the facade, deeper >= 0.6 m, taller than 3 m (e7_shapeaudit 'fins')
  SLANT        building box not upright (|Rzz| < 0.98) or building prism top tilted > 5 deg with > 0.5 m spread
  SUP_FLOAT    SceneEval SUP: entity with no part within 1 cm of ground or of another entity (gap tier: >0.01 strict, >0.3 visible)
  SUP_PART     part component of an entity not touching (1 cm) the grounded component (lamp head / arm / crown hanging)
  SUP_NOGROUND entity standing where no ground slab exists
  OOB_ROAD     non-road entity (low part, bottom < 2.5 m above ground) inside the drivable area eroded by 0.3 m (nuPlan DAC tol), area >= 0.5 m2
  TRAJ_HIT     low part of a static non-vehicle entity inside the ego swept box (4.6 x 1.9 m around every camera pose)
  ROAD_FRAG    drivable area largest-connected share (PhyScene R_walkable) < 0.95, or drivable islands < 20 m2
  GROUND_HOLE enclosed region with no ground slab and no solid on it, >= 1 m2 (bare patch); ROAD_HOLE if it touches the drivable area
  VIEW_GROUND  per camera (every 5th frame): share of BEV cells within 40 m in the camera FOV with no ground and no solid > 3 %,
               or the ground ahead breaks < 30 m along the view direction
  DAC          NAVSIM drivable-area compliance: ego box corner outside drivable (report) / outside any ground (gate)
"""
import argparse, json, math, os, subprocess, sys, tempfile, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gclib as G

DEFECTS = {
    "V3D_601": ["#20", "#24"], "V3D_306": ["#7", "#10"], "V3D_302": ["#11"], "V3D_203": ["#9", "#19"], "V3D_204": ["#9", "#19"],
    "V3D_other": ["#11"],
    "THIN": ["#1", "#5", "#22"], "SLABWALL": ["#21", "#1", "#5"], "ROS": ["#7", "#10", "#14", "#19"], "OTR": ["#7", "#10", "#14"],
    "TEETH": ["#7", "#10", "#14", "#21"], "FIN": ["#7", "#10", "#14"], "SLANT": ["#8", "#9", "#19"],
    "SUP_FLOAT": ["#8", "#15"], "SUP_PART": ["#15"], "SUP_NOGROUND": ["#3", "#17"],
    "OOB_ROAD": ["#2", "#25"], "TRAJ_HIT": ["#2", "#25"],
    "ROAD_FRAG": ["#13", "#17", "#28"], "GROUND_HOLE": ["#3", "#13", "#17"], "ROAD_HOLE": ["#13", "#17", "#18"],
    "VIEW_GROUND": ["#17", "#18", "#28"], "DAC": ["#18"],
}
VAL3DITY = os.environ.get("VAL3DITY", (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks/val3dity/build2/val3dity'))
TOL_SUP = 0.01
VEG = {"tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"}


def V(check, sev, oid, category, value, **detail):
    key = check if not check.startswith("V3D_") or check in DEFECTS else "V3D_other"
    return dict(check=check, defects=DEFECTS.get(key, []), severity=sev, id=str(oid), category=category,
                value=None if value is None else (round(float(value), 3) if isinstance(value, (int, float, np.floating, np.integer)) else value), detail=detail)


# ================================================================ buildings: shape metrics
def ros_score(poly, ang_tol=5.0):
    """length share of edges within ang_tol of the dominant axis or its perpendicular."""
    edges = []
    rings = [poly.exterior] + list(poly.interiors)
    for r in rings:
        c = np.asarray(r.coords)[:, :2]
        d = np.diff(c, axis=0); L = np.hypot(d[:, 0], d[:, 1]); a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
        k = L > 0.2
        edges.append(np.c_[a[k], L[k]])
    E = np.concatenate(edges) if edges else np.zeros((0, 2))
    if not len(E) or E[:, 1].sum() <= 0:
        return None, None
    h = np.zeros(90)
    np.add.at(h, np.floor(E[:, 0]).astype(int) % 90, E[:, 1])
    hs = sum(np.roll(h, s) for s in range(-2, 3))
    th = float(np.argmax(hs)) + 0.5
    diff = np.abs((E[:, 0] - th + 45) % 90 - 45)
    ok = diff <= ang_tol
    return float(E[ok, 1].sum() / E[:, 1].sum()), float(ok.mean())


def building_checks(sc, R, viol, st):
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.ops import unary_union, polylabel
    rows = []
    for o in sc["objects"]:
        if G.cat(o) not in G.BLD_CATS:
            continue
        pr = G.prims_of(o)
        body = [p for p in pr if p.get("sub") != "window_panel" and p.get("role", "body") == "body"] or pr
        if not body:
            continue
        oid = str(o["id"]); c = G.cat(o)
        fps = [G.footprint(p) for p in body]
        F = unary_union([f for f in fps if not f.is_empty]).buffer(0)
        if F.is_empty:
            continue
        zr = [G.prim_zrange(p) for p in body]
        zb = min(z[0] for z in zr); zt = max(z[1] for z in zr)
        comps = list(F.geoms) if isinstance(F, MultiPolygon) else [F]
        mrr = F.minimum_rotated_rectangle
        cc = np.asarray(mrr.exterior.coords)[:4]
        sides = sorted([float(np.hypot(*(cc[(i + 1) % 4] - cc[i]))) for i in range(2)])
        thin_c, slab_c = [], []
        rec = dict(id=oid, n_parts=len(pr), area=round(F.area, 2), H=round(zt - zb, 2), W_obb=round(sides[0], 2), L_obb=round(sides[1], 2), comps=[])
        for C in comps:
            if C.area < 0.05:
                continue
            Hc = max([zr[i][1] for i, f in enumerate(fps) if f.intersects(C)] or [zt]) - min([zr[i][0] for i, f in enumerate(fps) if f.intersects(C)] or [zb])
            try:
                pl = polylabel(C, tolerance=0.02); Win = 2 * C.boundary.distance(pl)
            except Exception:
                Win = 0.0
            rec["comps"].append(dict(area=round(C.area, 2), W_in=round(Win, 2), H=round(Hc, 2)))
            cxy = [round(v, 1) for v in C.centroid.coords[0]]
            if Win < 1.5 and Hc > 4:
                thin_c.append(dict(W_in=round(Win, 2), H=round(Hc, 1), area=round(C.area, 1), xy=cxy))
            elif Hc > 6 and (Win < 3 or Hc / max(Win, 1e-3) > 4):
                slab_c.append(dict(W_in=round(Win, 2), H=round(Hc, 1), h_over_w=round(Hc / max(Win, 1e-3), 1), area=round(C.area, 1), xy=cxy))
            # OTR
            n_raw = len(C.simplify(0.05).exterior.coords) - 1
            n_s = max(4, len(C.simplify(1.0).exterior.coords) - 1)
            otr = n_raw / n_s
            if n_raw >= 12 and otr >= 2:
                viol.append(V("OTR", "report", oid, c, otr, n_raw=n_raw, n_simpl=n_s))
        if thin_c:
            w = min(thin_c, key=lambda x: x["W_in"])
            viol.append(V("THIN", "gate", oid, c, w["W_in"], n_sheets=len(thin_c), sheet_area=round(sum(x["area"] for x in thin_c), 1), H=w["H"], xy=w["xy"],
                          sheets=thin_c[:5]))
        if slab_c:
            w = max(slab_c, key=lambda x: x["h_over_w"])
            viol.append(V("SLABWALL", "gate" if w["h_over_w"] > 4 and w["W_in"] < 8 else "report", oid, c, w["W_in"], h_over_w=w["h_over_w"], H=w["H"],
                          n_comp=len(slab_c), xy=w["xy"]))
        ros, ros_n = ros_score(max(comps, key=lambda g: g.area).simplify(0.02))
        rec["ros"] = None if ros is None else round(ros, 3)
        if ros is not None and ros < 0.85 and F.area > 4:
            viol.append(V("ROS", "report" if ros >= 0.6 else "gate", oid, c, ros, ros_count=round(ros_n, 3), n_edges=None))
        # teeth: fins / notches < 1 m
        try:
            op = F.buffer(-0.5, join_style=2).buffer(0.5, join_style=2)
            cl = F.buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
            fins = F.difference(op); notch = cl.difference(F)
            def ncomp(g):
                gs = list(getattr(g, "geoms", [g])) if not g.is_empty else []
                return [x for x in gs if x.area >= 0.25]
            nf, nn = ncomp(fins), ncomp(notch)
            rec["teeth"] = len(nf) + len(nn)
            if len(nf) + len(nn) >= 3:
                viol.append(V("TEETH", "report" if len(nf) + len(nn) < 6 else "gate", oid, c, len(nf) + len(nn), fins=len(nf), notches=len(nn),
                              fin_area=round(sum(x.area for x in nf), 1), notch_area=round(sum(x.area for x in nn), 1)))
        except Exception as e:
            rec["teeth_err"] = repr(e)[:60]
        # fins (part level) and slant
        for p in body:
            if p["shape"] == "prism":
                P = p["poly"]; ext = float(np.ptp(P[:, :2], axis=0).max()) if len(P) else 0
                spr = float(np.ptp(P[:, 2]))
                if spr > 0.5 and ext > 0 and math.degrees(math.atan2(spr, ext)) > 5:
                    viol.append(V("SLANT", "gate", oid, c, math.degrees(math.atan2(spr, ext)), kind="prism_top", z_spread=round(spr, 2)))
                continue
            s = p["s"]
            if not G.upright(p):
                viol.append(V("SLANT", "gate", oid, c, math.degrees(math.acos(min(1, abs(p["R"][2, 2])))), kind="tilted_part", part=p.get("name")))
            if p["shape"] == "box" and s[2] > 3 and s[0] < 0.6 and s[1] >= 0.6:
                viol.append(V("FIN", "report", oid, c, s[0], part=p.get("name"), d=round(float(s[1]), 2), h=round(float(s[2]), 1), prov=p.get("prov")))
        rows.append(rec)
    st["buildings"] = len(rows)
    st["bld_rows"] = rows


# ================================================================ SceneEval SUP + intra-entity part connectivity
def entity_list(sc):
    ents = []
    for o in sc["objects"]:
        if G.is_flat_poly(o):
            continue
        pr = G.prims_of(o)
        if not pr:
            continue
        ents.append((o, pr))
    return ents


def _aabb(p):
    Vv = G.prim_vertices(p, n=12)
    return Vv.min(0), Vv.max(0)


def prim_ground_gap(p, R):
    """(gap, n_valid): lowest-vertex height above ground under it (min over the low vertices); nan if no ground below."""
    Vv = G.prim_vertices(p, n=12)
    zmin = Vv[:, 2].min()
    low = Vv[Vv[:, 2] <= zmin + 0.02]
    if p["shape"] in ("box", "prism"):
        low = np.concatenate([low, [np.r_[low[:, :2].mean(0), zmin]]])
    gz = R.ground_z(low[:, :2])
    ok = np.isfinite(gz)
    if not ok.any():
        return np.nan, 0
    return float(np.min(low[ok, 2] - gz[ok])), int(ok.sum())


def sup_checks(sc, R, viol, st, ents):
    import networkx as nx
    allp = []; owner = []
    for ei, (o, pr) in enumerate(ents):
        for p in pr:
            allp.append(p); owner.append(ei)
    if not allp:
        return
    BB = np.array([np.r_[_aabb(p)] for p in allp])     # n x 6
    lo, hi = BB[:, :3], BB[:, 3:]
    owner = np.array(owner)
    gaps = [prim_ground_gap(p, R) for p in allp]
    n_float = n_part = n_nog = 0; n_strict = 0
    for ei, (o, pr) in enumerate(ents):
        cat = G.cat(o)
        idx = np.where(owner == ei)[0]
        g = nx.Graph(); g.add_nodes_from(idx.tolist())
        if len(idx) > 1:
            l, h = lo[idx], hi[idx]
            ov = np.all((l[:, None, :] <= h[None, :, :] + 2 * TOL_SUP) & (h[:, None, :] >= l[None, :, :] - 2 * TOL_SUP), axis=2)
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    if ov[a, b] and G.contact(allp[idx[a]], allp[idx[b]], TOL_SUP):
                        g.add_edge(int(idx[a]), int(idx[b]))
        comps = [sorted(c) for c in nx.connected_components(g)]
        grounded = []; info = []
        for comp in comps:
            gg = [gaps[i][0] for i in comp if np.isfinite(gaps[i][0])]
            gmin = min(gg) if gg else np.nan
            on_ground = np.isfinite(gmin) and gmin <= TOL_SUP
            info.append(gmin); grounded.append(on_ground)
        # support by other entities (one level)
        def other_support(comp):
            for i in comp:
                m = np.all((lo <= hi[i] + 2 * TOL_SUP) & (hi >= lo[i] - 2 * TOL_SUP), axis=1) & (owner != ei)
                for j in np.where(m)[0]:
                    if G.contact(allp[i], allp[j], TOL_SUP):
                        return str(ents[owner[j]][0].get("id"))
            return None
        sup_by = [None] * len(comps)
        for k, comp in enumerate(comps):
            if not grounded[k]:
                sup_by[k] = other_support(comp)
        any_ok = any(grounded[k] or sup_by[k] for k in range(len(comps)))
        oid = o.get("id")
        if not any_ok:
            gmin = np.nanmin([x for x in info if np.isfinite(x)]) if any(np.isfinite(x) for x in info) else np.nan
            if not np.isfinite(gmin):
                n_nog += 1
                viol.append(V("SUP_NOGROUND", "report", oid, cat, None, n_parts=len(idx)))
            else:
                n_strict += 1
                if gmin > 0.3:
                    n_float += 1
                    viol.append(V("SUP_FLOAT", "gate", oid, cat, gmin, tier="visible>0.3m", n_parts=len(idx)))
                else:
                    viol.append(V("SUP_FLOAT", "info", oid, cat, gmin, tier="strict>0.01m", n_parts=len(idx)))
        else:
            # parts hanging off the main body
            for k, comp in enumerate(comps):
                if grounded[k] or sup_by[k]:
                    continue
                # distance tier: does it touch the rest within 5 cm / 30 cm ?
                rest = [i for kk, cc in enumerate(comps) if kk != k for i in cc]
                tier = ">0.3m"
                for tol in (0.05, 0.3):
                    if any(G.contact(allp[i], allp[j], tol) for i in comp for j in rest
                           if np.all((lo[i] <= hi[j] + 2 * tol) & (hi[i] >= lo[j] - 2 * tol))):
                        tier = f"<={tol}m"; break
                n_part += 1
                viol.append(V("SUP_PART", "gate" if tier == ">0.3m" else ("report" if tier == "<=0.3m" else "info"), oid, cat,
                              info[k] if np.isfinite(info[k]) else None, tier=tier, parts=[allp[i].get("name") for i in comp][:6],
                              shapes=sorted({allp[i]["shape"] for i in comp})))
    st["sup"] = dict(entities=len(ents), float_visible=n_float, float_strict=n_strict, part_hanging=n_part, no_ground=n_nog)


# ================================================================ OOB / trajectory / ground connectivity
def road_checks(sc, R, viol, st, ents):
    import cv2
    from shapely.ops import unary_union
    res = R.res
    drv = R.drv.astype(np.uint8)
    dist_in = cv2.distanceTransform(drv, cv2.DIST_L2, 5) * res      # metres to non-drivable
    core = dist_in > 0.3
    solid = np.zeros_like(R.cov)
    # ego swept mask
    cams = R.cams
    ego = np.zeros_like(R.cov)
    fr = [f for f in sc.get("frames", []) if "c2w" in f]
    egoboxes = []
    for k, f in enumerate(fr):
        M = np.asarray(f["c2w"], float)
        fwd = M[:3, 2].copy(); fwd[2] = 0
        if np.linalg.norm(fwd) < 1e-6:
            continue
        fwd /= np.linalg.norm(fwd); lat = np.array([-fwd[1], fwd[0], 0])
        c = M[:3, 3] - 1.3 * fwd       # camera ~1.3 m ahead of the box centre
        corners = np.array([c + a * 2.3 * fwd + b * 0.95 * lat for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        egoboxes.append((k, corners))
        pi = np.c_[(corners[:, 0] - R.x0) / res, (corners[:, 1] - R.y0) / res]
        m = np.zeros(R.cov.shape, np.uint8); cv2.fillPoly(m, [np.round(pi * 4).astype(np.int32)], 1, shift=2)
        ego |= m.astype(bool)
    n_oob = 0; n_hit = 0
    for o, pr in ents:
        c = G.cat(o)
        fps = []
        veg = c in VEG
        if veg:
            trunks = [p for p in pr if p["shape"] == "cyl"]
            if trunks:
                pr = trunks
            else:   # box-only vegetation: stem disc at the box centre (crown overhang is legal)
                from shapely.geometry import Point
                for p in pr:
                    z0, z1 = G.prim_zrange(p)
                    if c in ("shrub", "hedge", "bush"):
                        fps.append(G.footprint(p))
                    else:
                        cxy = p["c"][:2] if "c" in p else np.asarray(G.footprint(p).centroid.coords[0])
                        fps.append(Point(cxy[0], cxy[1]).buffer(0.3))
                pr = []
        for p in pr:
            z0, z1 = G.prim_zrange(p)
            fp = G.footprint(p)
            if fp.is_empty:
                continue
            gz = R.ground_z(np.array(fp.centroid.coords)[:, :2])[0]
            if not np.isfinite(gz):
                gz = np.nanmedian(R.ground_z(np.asarray(fp.exterior.coords)[:, :2])) if hasattr(fp, "exterior") else np.nan
            if np.isfinite(gz) and z0 - gz > 2.5:
                continue             # overhead (crowns, arms, canopies, bridges)
            fps.append(fp)
        if not fps:
            continue
        U = unary_union(fps)
        m = R.rasterize_poly(U)
        if c not in G.MOBILE:
            solid |= m
        if c in G.ROAD_OK:
            continue
        inter = m & core
        a = inter.sum() * res * res
        if a >= 0.5:
            n_oob += 1
            depth = float(dist_in[inter].max())
            sev = "report" if c in VEG else "gate"
            ii, jj = np.where(inter)
            viol.append(V("OOB_ROAD", sev, o.get("id"), c, a, depth=round(depth, 2), xy=[round(R.x0 + jj.mean() * res, 1), round(R.y0 + ii.mean() * res, 1)]))
        if c not in G.MOBILE:
            hit = (m & ego).sum() * res * res
            if hit >= 0.25:
                n_hit += 1
                viol.append(V("TRAJ_HIT", "gate", o.get("id"), c, hit))
    # ---- camera-seen BEV mask (FOV cones, 3-50 m, every 5th frame)
    seen = np.zeros(R.cov.shape, np.uint8)
    for k, f in enumerate(fr):
        if k % 5:
            continue
        M = np.asarray(f["c2w"], float); K = np.asarray(f.get("K", [[1, 0, 1], [0, 1, 1], [0, 0, 1]]), float)
        hf = math.atan2(sc.get("width", 1024) / 2, K[0, 0])
        fwd = M[:3, 2].copy(); fwd[2] = 0
        if np.linalg.norm(fwd) < 1e-6:
            continue
        fwd /= np.linalg.norm(fwd); a0 = math.atan2(fwd[1], fwd[0])
        pts = [M[:3, 3][:2]] + [M[:3, 3][:2] + 50 * np.array([math.cos(a0 + t), math.sin(a0 + t)]) for t in np.linspace(-hf, hf, 9)]
        pts = np.array(pts); pi = np.c_[(pts[:, 0] - R.x0) / res, (pts[:, 1] - R.y0) / res]
        cv2.fillPoly(seen, [np.round(pi * 4).astype(np.int32)], 1, shift=2)
    seen = seen.astype(bool)
    st["seen_m2"] = round(float(seen.sum() * res * res), 1)
    # ---- drivable connectivity (PhyScene R_walkable)
    # restricted to what the cameras see (FOV cones within 50 m, dilated 5 m): far map roads that leave the view are not fragments
    seen_d = cv2.dilate(seen.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats((drv.astype(bool) & seen_d).astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] * res * res if nlab > 1 else np.zeros(0)
    tot = float(areas.sum())
    rw = float(areas.max() / tot) if tot > 0 else None
    edge = seen_d & ~cv2.erode(seen_d.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    touch_edge = np.zeros(nlab, bool)
    if nlab > 1:
        touch_edge[np.unique(lab[edge & (lab > 0)])] = True
    small = np.array([areas[k - 1] for k in range(1, nlab) if areas[k - 1] < 20.0 and not touch_edge[k]])
    st["road"] = dict(drivable_m2=round(tot, 1), n_comp=int(len(areas)), R_walkable=None if rw is None else round(rw, 4),
                      islands_lt20=int(len(small)), islands_area=round(float(small.sum()), 1))
    if rw is not None and (rw < 0.95 or len(small) > 0):
        viol.append(V("ROAD_FRAG", "gate" if rw < 0.9 else "report", "scene", "road", rw, n_comp=int(len(areas)), islands_lt20=int(len(small)),
                      islands_area=round(float(small.sum()), 1)))
    # ---- holes: no ground slab and no solid, enclosed (not touching raster border), seen by a camera within 50 m
    free = (~R.cov) & (~solid)
    nl, lb, sts, cen = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    holes = []; road_holes = []
    drv_d = cv2.dilate(drv, np.ones((3, 3), np.uint8)).astype(bool)
    for k in range(1, nl):
        x, y, w, h, a = sts[k]
        if x == 0 or y == 0 or x + w >= R.W or y + h >= R.H:
            continue
        am = a * res * res
        if am < 1.0:
            continue
        mk = lb[y:y + h, x:x + w] == k
        if (seen[y:y + h, x:x + w] & mk).sum() * res * res < 1.0:
            continue
        touch = bool((drv_d[y:y + h, x:x + w] & mk).any())
        xy = [round(R.x0 + cen[k][0] * res, 1), round(R.y0 + cen[k][1] * res, 1)]
        (road_holes if touch else holes).append((am, xy))
    for am, xy in sorted(road_holes, reverse=True)[:40]:
        viol.append(V("ROAD_HOLE", "gate", "scene", "road", am, xy=xy))
    for am, xy in sorted(holes, reverse=True)[:40]:
        viol.append(V("GROUND_HOLE", "report" if am < 10 else "gate", "scene", "ground", am, xy=xy))
    st["holes"] = dict(n_road=len(road_holes), area_road=round(sum(a for a, _ in road_holes), 1), n_other=len(holes), area_other=round(sum(a for a, _ in holes), 1))
    # ---- camera-view ground coverage + break distance
    worst = (0.0, None); brk = (1e9, None); fracs = []
    okmask = R.cov | solid
    for k, f in enumerate(fr):
        if k % 5:
            continue
        M = np.asarray(f["c2w"], float); K = np.asarray(f.get("K", [[1, 0, 1], [0, 1, 1], [0, 0, 1]]), float)
        hf = math.atan2(sc.get("width", 1024) / 2, K[0, 0])
        fwd = M[:3, 2].copy(); fwd[2] = 0
        if np.linalg.norm(fwd) < 1e-6:
            continue
        fwd /= np.linalg.norm(fwd); c = M[:3, 3]
        rr = np.arange(3.0, 40.0, 0.5); aa = np.linspace(-hf, hf, 41)
        A, Rr = np.meshgrid(aa, rr)
        ca, sa = np.cos(A), np.sin(A)
        dx = fwd[0] * ca - fwd[1] * sa; dy = fwd[0] * sa + fwd[1] * ca
        X = c[0] + Rr * dx; Y = c[1] + Rr * dy
        i, j = R.ij(np.c_[X.ravel(), Y.ravel()])
        v = R.valid(i, j)
        okk = np.zeros(len(i), bool); okk[v] = okmask[i[v], j[v]]
        fr_un = 1 - okk.mean(); fracs.append(fr_un)
        if fr_un > worst[0]:
            worst = (fr_un, k)
        # straight ahead
        col = okk.reshape(Rr.shape)[:, len(aa) // 2]
        bad = np.where(~col)[0]
        d = float(rr[bad[0]]) if len(bad) else 1e9
        if d < brk[0]:
            brk = (d, k)
    st["view"] = dict(frames=len(fracs), mean_uncovered=round(float(np.mean(fracs)), 4) if fracs else None, worst=round(worst[0], 4), worst_frame=worst[1],
                      min_break_m=None if brk[0] > 1e8 else brk[0], break_frame=brk[1])
    if worst[0] > 0.03 or brk[0] < 30:
        viol.append(V("VIEW_GROUND", "gate" if (worst[0] > 0.08 or brk[0] < 15) else "report", "scene", "ground", worst[0], worst_frame=worst[1],
                      min_break_m=None if brk[0] > 1e8 else brk[0], break_frame=brk[1]))
    # ---- DAC
    off_drv = off_gnd = 0
    for k, corners in egoboxes:
        i, j = R.ij(corners[:, :2]); v = R.valid(i, j)
        d_ok = np.zeros(4, bool); g_ok = np.zeros(4, bool)
        d_ok[v] = R.drv[i[v], j[v]]; g_ok[v] = R.cov[i[v], j[v]]
        off_drv += int(not d_ok.all()); off_gnd += int(not g_ok.all())
    n = max(1, len(egoboxes))
    st["dac"] = dict(frames=len(egoboxes), off_drivable=round(off_drv / n, 4), off_ground=round(off_gnd / n, 4))
    if off_gnd:
        viol.append(V("DAC", "gate", "ego", "ego", off_gnd / n, kind="corner_off_ground"))
    elif off_drv / n > 0.05:
        viol.append(V("DAC", "report", "ego", "ego", off_drv / n, kind="corner_off_drivable"))
    st["oob"] = dict(n_oob=n_oob, n_traj_hit=n_hit)


# ================================================================ val3dity
def export_cityjson(sc, path):
    """buildings -> CityJSON 2.0 (one Building per object; multi-part objects as BuildingParts, one Solid each)."""
    verts = []; vidx = {}
    def vi(p):
        k = tuple(int(round(x * 1000)) for x in p)
        if k not in vidx:
            vidx[k] = len(verts); verts.append(list(k))
        return vidx[k]
    def solid_of(p):
        if p["shape"] == "prism":
            P = p["poly"]
            xy = P[:, :2]
            area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
            if area < 0:
                P = P[::-1]
            top = [vi(q + [0, 0, p["up"]]) for q in P]; bot = [vi(q - [0, 0, p["down"]]) for q in P]
            n = len(P)
            faces = [[top], [bot[::-1]]]
            for i in range(n):
                j = (i + 1) % n
                faces.append([[bot[i], bot[j], top[j], top[i]]])
            return [faces]
        if p["shape"] == "box":
            C = G.box_corners(p)     # index = x + 2y + 4z bits
            if np.linalg.det(p["R"]) < 0:
                C = C[[1, 0, 3, 2, 5, 4, 7, 6]]
            I = [vi(c) for c in C]
            F = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
            return [[[[I[a] for a in f]] for f in F]]
        Vv = G.prim_vertices(p, n=16)   # cyl: 16 bottom then 16 top
        if p["shape"] == "cyl":
            n = 16; I = [vi(c) for c in Vv]
            sgn = np.linalg.det(p["R"]) > 0
            bot = I[:n]; top = I[n:]
            if not sgn:
                bot, top = bot[::-1], top[::-1]
            faces = [[top], [bot[::-1]]]
            for i in range(n):
                j = (i + 1) % n
                faces.append([[bot[i], bot[j], top[j], top[i]]])
            return [faces]
        return None
    co = {}
    for o in sc["objects"]:
        if G.cat(o) not in G.BLD_CATS:
            continue
        pr = [p for p in G.prims_of(o) if p["shape"] in ("box", "prism", "cyl")]
        if not pr:
            continue
        oid = str(o["id"])
        if len(pr) == 1:
            s = solid_of(pr[0])
            co[oid] = {"type": "Building", "geometry": [{"type": "Solid", "lod": "1", "boundaries": s}]}
        else:
            kids = []
            for k, p in enumerate(pr):
                s = solid_of(p)
                if s is None:
                    continue
                pid = f"{oid}__p{k}"
                kids.append(pid)
                co[pid] = {"type": "BuildingPart", "parents": [oid], "geometry": [{"type": "Solid", "lod": "1", "boundaries": s}]}
            co[oid] = {"type": "Building", "children": kids, "geometry": []}
    if not verts:
        return 0
    A = np.array(verts, np.int64); t = A.min(0)
    cj = {"type": "CityJSON", "version": "2.0", "transform": {"scale": [0.001, 0.001, 0.001], "translate": (t / 1000.0).tolist()},
          "metadata": {"referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/7415"}, "CityObjects": co, "vertices": (A - t).tolist()}
    json.dump(cj, open(path, "w"))
    return sum(1 for v in co.values() if v["type"] == "Building")


def _codes(node, fid, out):
    if isinstance(node, dict):
        if "code" in node and isinstance(node.get("code"), int):
            out.append((fid, node["code"], str(node.get("id", "")), str(node.get("info", ""))[:80]))
        f2 = node.get("id", fid) if node.get("type") in ("Building", "BuildingPart") or "primitives" in node else fid
        for k, v in node.items():
            if k != "code":
                _codes(v, f2 if k in ("primitives", "errors") else fid if k != "features" else fid, out)
    elif isinstance(node, list):
        for x in node:
            if isinstance(x, dict) and "id" in x and ("errors" in x or "primitives" in x):
                _codes(x, x["id"], out)
            else:
                _codes(x, fid, out)


def val3dity_checks(sc, viol, st, keepdir=None, name="scene"):
    if not VAL3DITY or not os.path.exists(VAL3DITY):
        st["val3dity"] = "not run (binary missing)"
        return
    td = keepdir or tempfile.mkdtemp(prefix="v3d_", dir="/tmp")
    os.makedirs(td, exist_ok=True)
    cj = os.path.join(td, f"{name}.city.json"); rep = os.path.join(td, f"{name}.report.json")
    nb = export_cityjson(sc, cj)
    if not nb:
        st["val3dity"] = dict(buildings=0); return
    cmd = [VAL3DITY, "--snap_tol", "0.001", "--planarity_d2p_tol", "0.01", "--planarity_n_tol", "20", "--overlap_tol", "0.05", "--report", rep, cj]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if not os.path.exists(rep):
        st["val3dity"] = dict(error=(r.stdout + r.stderr)[-400:]); return
    R = json.load(open(rep))
    out = []
    for f in R.get("features", []):
        fid = f.get("id")
        for e in f.get("errors", []) or []:
            out.append((fid, e.get("code"), str(e.get("id", "")), str(e.get("info", ""))[:80]))
        for p in f.get("primitives", []) or []:
            for e in p.get("errors", []) or []:
                out.append((p.get("id", fid), e.get("code"), str(e.get("id", "")), str(e.get("info", ""))[:80]))
    if not R.get("features"):
        _codes(R, None, out)
    hist = {}
    per = {}
    for fid, code, eid, info in out:
        hist[str(code)] = hist.get(str(code), 0) + 1
        b = str(fid).split("__p")[0]
        per.setdefault((b, code), []).append((eid, info))
    for (b, code), L in per.items():
        sev = "gate" if code in (601, 306, 302, 104, 305, 303) else "report"
        viol.append(V(f"V3D_{code}", sev, b, "building", len(L), first=L[0][0][:60], info=L[0][1]))
    st["val3dity"] = dict(buildings=nb, codes=hist, buildings_invalid=len({b for (b, c) in per}), sec=round(time.time() - t0, 1),
                          summary=R.get("all_errors", None) or R.get("overview_errors", None))
    if not keepdir:
        for p in (cj, rep):
            try: os.remove(p)
            except OSError: pass


# ================================================================ driver
F16D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "final16_fix")


def f16_checks(path, name, viol, st):
    """t3: the final16_fix detector classes (f16_detect.py; floats incl. dynamic tracks, entities / tracks outside the ground,
    LiDAR-ground mismatch, cyclist glyphs / thin wheels, brown envelope trees, non-vegetation trees, crowns over the LiDAR envelope,
    inferred paper sheets, floating slanted plates) as default check items F16_<CLASS> (severity report; ids in detail).
    Key = the scene directory name (two levels up), the same rule f16_detect uses.  Off with CHECK_F16=0."""
    try:
        if F16D not in sys.path:
            sys.path.insert(0, F16D)
        import f16_detect as FD
        key = name if (name.startswith("waymo_") or name.startswith("nuscenes_")) else os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
        r = FD.detect(path, key)
        for c, n in r["counts"].items():
            ids = r["ids"].get(c, [])
            for i in range(n):
                viol.append(V(f"F16_{c}", "report", ids[i] if i < len(ids) else None, None, 1))
        st["f16"] = r["counts"]
    except Exception as e:
        st["f16_error"] = repr(e)[:300]


def run_scene(path, out_json, v3d_dir=None, name=None, do_v3d=True):
    t0 = time.time()
    sc = G.load(path)
    name = name or os.path.basename(os.path.dirname(os.path.dirname(path)))
    viol = []; st = dict(path=path)
    R = G.Raster(sc, res=0.25)
    ents = entity_list(sc)
    building_checks(sc, R, viol, st)
    sup_checks(sc, R, viol, st, ents)
    road_checks(sc, R, viol, st, ents)
    if do_v3d:
        val3dity_checks(sc, viol, st, keepdir=v3d_dir, name=name)
    if os.environ.get("CHECK_F16", "1") == "1":
        f16_checks(path, name, viol, st)
    cnt = {}
    for v in viol:
        if v["severity"] in ("gate", "report"):
            cnt[v["check"]] = cnt.get(v["check"], 0) + 1
    gates = {}
    for v in viol:
        if v["severity"] == "gate":
            gates[v["check"]] = gates.get(v["check"], 0) + 1
    st["sec"] = round(time.time() - t0, 1)
    res = dict(scene=name, stats=st, counts=cnt, gates=gates, violations=viol)
    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        json.dump(res, open(out_json, "w"), indent=0, default=lambda x: float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else str(x))
    return res


def _job(a):
    path, outj, v3d_dir, name, do_v3d = a
    try:
        r = run_scene(path, outj, v3d_dir, name, do_v3d)
        return name, r["counts"], None
    except Exception as e:
        import traceback
        return name, None, traceback.format_exc()[-800:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--versions", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="custom")
    ap.add_argument("--jobs", type=int, default=64)
    ap.add_argument("--only", default="")
    ap.add_argument("--no_v3d", action="store_true")
    ap.add_argument("--keep_v3d", action="store_true", help="keep CityJSON + val3dity report next to the check json")
    a = ap.parse_args()
    jobs = []
    if a.versions:
        from versions import version_paths
        VP = version_paths()
        for v in a.versions.split(","):
            for s, p in sorted(VP[v].items()):
                if a.only and not any(x in s for x in a.only.split(",")):
                    continue
                outj = f"{a.out}/{v}/{s}.json"
                jobs.append((p, outj, f"{a.out}/{v}/_v3d" if a.keep_v3d else None, s, not a.no_v3d))
    for p in a.scenes:
        s = os.path.basename(os.path.dirname(os.path.dirname(p))) if p.endswith("scene.json") else os.path.basename(p).replace(".json", "")
        jobs.append((p, f"{a.out}/{a.tag}/{s}.json", f"{a.out}/{a.tag}/_v3d" if a.keep_v3d else None, s, not a.no_v3d))
    from multiprocessing import Pool
    t0 = time.time(); errs = []
    with Pool(min(a.jobs, max(1, len(jobs)))) as pool:
        for name, cnt, err in pool.imap_unordered(_job, jobs):
            if err:
                errs.append((name, err)); print("ERR", name, err.splitlines()[-1], flush=True)
            else:
                print(name, cnt, flush=True)
    print(f"done {len(jobs)} scenes in {time.time() - t0:.0f}s, errors {len(errs)}")
    if errs:
        json.dump(errs, open(f"{a.out}/errors_{int(time.time())}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
