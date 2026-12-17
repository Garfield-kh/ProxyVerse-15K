#!/usr/bin/env python
"""registry_eval3 detectors.  Every detector: f(ctx, ref=None, **params) -> dict(n=<count>, items=[{at:[x,y,(z)], ...}], extra...).
Counting is per CLASS of defect, never per scene id (no scene-specific special cases).  'ref' = the G2 gold Ctx of the same key
(only the *_ref detectors need it; they measure DS - gold the same way eval_v2.0 does)."""
import sys
import math, os
import numpy as np
from reglib import (E2, V201, C3, GR, cv2, ndimage, BEV, GROUND, BLD, VEG, POLE_C, VEH, OTHER, VEH_RE, WALL_RE, TREE_RE,
                    half_ext, corners, raster_fp, poly_mask, to_xy, tilt_deg, bld_masses, oid_ids, is_bld_mass)

R3 = lambda v: [round(float(x), 1) for x in v]


# ------------------------------------------------------------------ buildings
def thin_bld(ctx, ref=None, depth_max=3.0, hd_max=4.0, h_min=4.0, elong=2.0, rmax=100.0):
    """#1 #5 #21 #22: a visible building MASS (connected building primitives across objects; walls only if > 6 m tall) whose mean
    depth (footprint area / long side) < depth_max, or height / depth > hd_max, and is elongated (long side >= elong x depth)."""
    out = []
    for m in bld_masses(ctx, rmax):
        if m["h"] < h_min or m["L"] < elong * m["depth"]:
            continue
        if m["depth"] < depth_max or m["h"] / max(m["depth"], 0.05) > hd_max:
            out.append(dict(at=R3(list(m["xy"]) + [m["z0"] + m["h"] / 2]), depth=round(m["depth"], 2), L=round(m["L"], 1), h=round(m["h"], 1),
                            ids=oid_ids(ctx, m["oids"])))
    return dict(n=len(out), items=out)


def _bs(ctx, kind):
    b = ctx.geo()["bldstrip"]
    nmap = dict(vstrip="n_vstrip", hstrip="n_hstrip", hband="n_hband", comb="n_comb", stair="n_stair")
    amap = dict(vstrip="vstrip_at", hstrip="hstrip_at", hband="band_at", comb="comb_at", stair="stair_at")
    return dict(n=int(b[nmap[kind]]), items=[dict(at=a) for a in b.get(amap[kind], [])])


def comb_fins(ctx, ref=None):
    """#7 #10 #14: eval_v2.0 bldstrip: vertical narrow strips (a < 0.6 m, h > 2 m) + comb facades (>= 5 parallel strips) + stair facades."""
    v, c, s = _bs(ctx, "vstrip"), _bs(ctx, "comb"), _bs(ctx, "stair")
    return dict(n=v["n"] + c["n"] + s["n"], n_vstrip=v["n"], n_comb=c["n"], n_stair=s["n"], items=c["items"] + s["items"] + v["items"])


def stripes(ctx, ref=None):
    """#14 'horizontal stripes on far buildings': eval_v2.0 hstrip (flying horizontal slabs) + hband (renderer window bands on poly/box buildings)."""
    h, b = _bs(ctx, "hstrip"), _bs(ctx, "hband")
    return dict(n=h["n"] + b["n"], n_hstrip=h["n"], n_hband=b["n"], items=h["items"] + b["items"])


def stair_far(ctx, ref=None):
    """#14 'far buildings broken into stair-like vertical slices': stair facades + comb facades + thin building masses beyond 40 m."""
    c, s = _bs(ctx, "comb"), _bs(ctx, "stair")
    t = [it for it in thin_bld(ctx)["items"] if float(ctx.grid.d(np.array([it["at"][:2]]))[0]) > 40]
    return dict(n=c["n"] + s["n"] + len(t), n_comb=c["n"], n_stair=s["n"], n_thin_far=len(t), items=c["items"] + s["items"] + t)


def tilt_slab(ctx, ref=None, deg=5.0, min_ext=2.0, rmax=110.0):
    """#8 #9 #19: building-class primitive tilted > deg from vertical (box parts / boxes), or building poly extrusion whose base is sloped
    (z spread of the base polygon > max(1 m, tan(deg) x extent)) -> 'slanted slab'.  One count per object."""
    out = {}
    for i, o in enumerate(ctx.objs):
        if not is_bld_mass(o, int(ctx.cls[i])) and not (int(ctx.cls[i]) == BLD and WALL_RE.search(str(o.get("category", "")))):
            continue
        hit = None
        if "poly" in o and len(o["poly"]) >= 3 and float(o.get("height", 0) or 0) >= 0.3:
            p = np.array(o["poly"], float); ext = float(np.ptp(p[:, :2], 0).max()); dz = float(np.ptp(p[:, 2]))
            if ext >= min_ext and dz > max(1.0, math.tan(math.radians(deg)) * ext):
                hit = dict(kind="sloped_poly", dz=round(dz, 2), ext=round(ext, 1), at=R3(p.mean(0)))
        for q in (o.get("parts") or []) + [b for b in (o.get("boxes") or []) if not o.get("parts") and "poly" not in o and b.get("frame", -1) in (-1, None)]:
            if hit or not q.get("R") or max(q["size"]) < min_ext:
                continue
            t = tilt_deg(q["R"])
            if t > deg:
                hit = dict(kind="tilted_box", tilt=round(t, 1), size=R3(q["size"]), at=R3(q["center"]))
        if hit and float(ctx.grid.d(np.array([hit["at"][:2]]))[0]) <= rmax:
            hit["id"] = str(o.get("id")); out[i] = hit
    return dict(n=len(out), items=list(out.values()))


def bld_float(ctx, ref=None, lift=0.5, vol=1.0):
    """#8 'far buildings as floating slanted strips': building masses whose lowest point is > lift above the ground map (LiDAR ground, else own ground)."""
    out = []
    for m in bld_masses(ctx):
        v = m["area"] * max(m["z1"] - m["z0"], 0.0)
        if m["lift"] > lift and v > vol:
            out.append(dict(at=R3(list(m["xy"]) + [m["z0"]]), lift=round(m["lift"], 2), ids=oid_ids(ctx, m["oids"])))
    return dict(n=len(out), items=out)


def slab_float(ctx, ref=None):
    """#8 #9 #19 combined: tilted / sloped building slabs + floating building masses."""
    a, b = tilt_slab(ctx), bld_float(ctx)
    return dict(n=a["n"] + b["n"], n_tilt=a["n"], n_float=b["n"], items=a["items"] + b["items"])


def wall_as_bld(ctx, ref=None, h_max=6.0):
    """#6 noise / wind walls must not be completed into buildings: a building object (FP builder provenance) whose member records
    include a wall / fence / barrier, or which was built from 'wall' source ids, with height <= h_max (taller walls are #5's business)."""
    out = []
    for i, o in enumerate(ctx.objs):
        if str(o.get("category", "")).lower() != "building":
            continue
        prov = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
        recs = []
        for v in prov.values():
            if isinstance(v, dict):
                recs += v.get("member_records") or []
        cats = [str(r.get("category", "")) for r in recs if isinstance(r, dict)]
        if any(WALL_RE.search(c) for c in cats):
            ks = [k for k, p in enumerate(ctx.P) if p["oid"] == i]
            if not ks:
                continue
            C = np.array([ctx.P[k]["c"] for k in ks]); H = np.array([half_ext(ctx.P[k]) for k in ks])
            h = float((C[:, 2] + H[:, 2]).max() - (C[:, 2] - H[:, 2]).min())
            if h <= h_max:
                out.append(dict(id=str(o.get("id")), at=R3(C.mean(0)), h=round(h, 1), member_cats=sorted(set(cats))[:5]))
    return dict(n=len(out), items=out)


def win_protrude(ctx, ref=None, max_out=0.3, min_n=3):
    """#10 window panes / balconies extruded into combs: non-body parts of a building object that stick out of the nearest body part
    by more than max_out (metres, along the body's horizontal axes); a building counts when >= min_n such parts."""
    out = []
    for i, o in enumerate(ctx.objs):
        if int(ctx.cls[i]) != BLD or not o.get("parts"):
            continue
        body = [q for q in o["parts"] if q.get("role") in (None, "body")]
        other = [q for q in o["parts"] if q.get("role") not in (None, "body")]
        if not body or not other:
            continue
        n = 0; worst = 0.0
        for q in other:
            qc = np.array(q["center"], float)
            b = min(body, key=lambda bb: np.linalg.norm(np.array(bb["center"], float) - qc))
            R = np.array(b.get("R") or np.eye(3), float); bs = np.array(b["size"], float) / 2
            Rq = np.array(q.get("R") or np.eye(3), float); qs = np.array(q["size"], float) / 2
            # extent of q along body axes
            ext = np.abs(R.T @ Rq) @ qs; loc = R.T @ (qc - np.array(b["center"], float))
            vz = int(np.argmax(np.abs(R[2, :])))
            o_ = max(float(np.abs(loc[a]) + ext[a] - bs[a]) for a in range(3) if a != vz)
            if o_ > max_out:
                n += 1; worst = max(worst, o_)
        if n >= min_n:
            out.append(dict(id=str(o.get("id")), n_parts=n, worst=round(worst, 2), at=R3(np.mean([q["center"] for q in other], 0))))
    return dict(n=len(out), items=out)


def tree_bld(ctx, ref=None, min_ov=10.0, share=0.3, notch_min=4.0):
    """#20 #24 trees jammed into / carving buildings.
    (a) overlap: a vegetation object's crown/trunk volume inside building-mass primitives >= min_ov m3 and >= share of the tree, or trunk inside;
    (b) carved notch: tree crown footprint lying in a notch of a building mass (convex hull minus footprint) >= notch_min m2, z ranges overlap."""
    g = ctx.grid; M = bld_masses(ctx)
    if not M:
        return dict(n=0, items=[])
    BK = [k for m in M for k in m["prims"]]
    BC = np.array([ctx.P[k]["c"] for k in BK]); BR = np.array([ctx.P[k]["R"] for k in BK]); BE = np.array([ctx.P[k]["e"] for k in BK])
    BH = np.array([half_ext(ctx.P[k]) for k in BK])
    trees = {}
    for k, p in enumerate(ctx.P):
        if p["cls"] == VEG and TREE_RE.search(str(ctx.objs[p["oid"]].get("category", ""))):
            trees.setdefault(p["oid"], []).append(k)
    out = []
    lab = np.zeros((g.H, g.W), np.int32)
    for mi, m in enumerate(M):
        lab[m["fp"]] = mi + 1
    hulls = {}
    for oi, ks in trees.items():
        C = np.array([ctx.P[k]["c"] for k in ks]); Hh = np.array([half_ext(ctx.P[k]) for k in ks])
        lo, hi = (C - Hh).min(0), (C + Hh).max(0)
        if float(g.d(C[:, :2]).min()) > 100:
            continue
        near = np.nonzero(np.all(BC - BH <= hi + 0.1, 1) & np.all(BC + BH >= lo - 0.1, 1))[0]
        tot = 0.0; ins = 0.0; trunk_in = False
        rng = np.random.default_rng(oi)
        for k in ks:
            p = ctx.P[k]; vol = 8 * float(np.prod(p["e"])) * (math.pi / 6 if p["mesh"] == "sph" else (math.pi / 4 if "cyl" in p["mesh"] else 1.0))
            u = rng.uniform(-1, 1, (400, 3))
            if p["mesh"] == "sph":
                u = u[(u ** 2).sum(1) <= 1]
            elif "cyl" in p["mesh"]:
                u = u[(u[:, :2] ** 2).sum(1) <= 1]
            X = (u * p["e"]) @ p["R"].T + p["c"]
            inside = np.zeros(len(X), bool)
            for j in near:
                L = (X - BC[j]) @ BR[j]
                inside |= np.all(np.abs(L) <= BE[j] + 1e-6, 1)
            tot += vol; ins += vol * inside.mean() if len(X) else 0.0
            if "cyl" in p["mesh"] and p["e"][:2].max() < 0.6 and len(X) and inside.mean() > 0.5:
                trunk_in = True
        cat = str(ctx.objs[oi].get("category", ""))
        if trunk_in or (ins >= min_ov and ins >= share * tot):
            out.append(dict(kind="overlap", id=str(ctx.objs[oi].get("id")), cat=cat, ov_m3=round(ins, 1), share=round(ins / max(tot, 1e-6), 2), trunk_in=trunk_in,
                            at=R3(C.mean(0))))
            continue
        # (b) notch
        fp = raster_fp(ctx, [k for k in ks if ctx.P[k]["mesh"] == "sph"] or ks).astype(bool)
        ys, xs = np.nonzero(fp)
        if not len(xs):
            continue
        y0, y1, x0, x1 = max(ys.min() - 2, 0), min(ys.max() + 3, g.H), max(xs.min() - 2, 0), min(xs.max() + 3, g.W)
        cand = set(np.unique(lab[max(y0 - 40, 0):min(y1 + 40, g.H), max(x0 - 40, 0):min(x1 + 40, g.W)])) - {0}
        for mi1 in cand:
            m = M[mi1 - 1]
            if hi[2] < m["z0"] or lo[2] > m["z1"]:
                continue
            if mi1 not in hulls:
                pts = np.c_[m["fp"][1], m["fp"][0]].astype(np.int32)
                hm = np.zeros((g.H, g.W), np.uint8); cv2.fillConvexPoly(hm, cv2.convexHull(pts), 1)
                hulls[mi1] = hm.astype(bool) & (lab != mi1)
            notch = hulls[mi1] & fp
            a = float(notch.sum()) * BEV * BEV
            if a >= notch_min and a >= 0.3 * fp.sum() * BEV * BEV:
                out.append(dict(kind="notch", id=str(ctx.objs[oi].get("id")), cat=cat, notch_m2=round(a, 1), at=R3(C.mean(0)), bld=oid_ids(ctx, m["oids"], 2)))
                break
    return dict(n=len(out), n_overlap=sum(1 for o in out if o["kind"] == "overlap"), n_notch=sum(1 for o in out if o["kind"] == "notch"), items=out)


# ------------------------------------------------------------------ road intrusion
DRIVE_RE = __import__("re").compile(r"road|drivable|lane|crosswalk|ped_crossing|marking|carpark|parking|stop_line", __import__("re").I)


def drivable(ctx):
    return poly_mask(ctx, lambda o, k: C3.is_flat(o) and DRIVE_RE.search(str(o.get("category", ""))) is not None
                     and not __import__("re").search(r"side|walk|curb", str(o.get("category", "")), __import__("re").I))


def road_intrusion(ctx, ref=None, tol=0.3, min_area=2.0, rmax=100.0):
    """#2 #25 building masses / tall 'other' blocks (>= 2 m, >= 2 m2) whose footprint enters the drivable area (road / lane / crosswalk
    polygons of the gold if given, else the scene's own) by more than tol (mask eroded by tol); plus any static solid on the ego corridor
    (camera path +-1.2 m), which is where a 'block in the middle of the road' sits."""
    g = ctx.grid; dr = drivable(ref if ref is not None else ctx)
    er = int(round(tol / BEV))
    if er > 0:
        dr = ndimage.binary_erosion(dr, iterations=er)
    out = []
    for m in bld_masses(ctx, rmax):
        a = float(dr[m["fp"]].sum()) * BEV * BEV
        if a >= min_area:
            out.append(dict(kind="bld_on_road", area_m2=round(a, 1), at=R3(list(m["xy"]) + [m["z0"]]), ids=oid_ids(ctx, m["oids"])))
    # tall 'other' solids
    for r in np.unique(ctx.comp) if len(ctx.P) else []:
        ks = [k for k in np.nonzero(ctx.comp == r)[0] if ctx.P[k]["cls"] == OTHER]
        if not ks:
            continue
        C = np.array([ctx.P[k]["c"] for k in ks]); H = np.array([half_ext(ctx.P[k]) for k in ks])
        if float(((C + H)[:, 2]).max() - ((C - H)[:, 2]).min()) < 2.0 or float(g.d(C[:, :2]).min()) > rmax:
            continue
        fp = raster_fp(ctx, ks).astype(bool); a = float((fp & dr).sum()) * BEV * BEV
        if a >= min_area:
            out.append(dict(kind="block_on_road", area_m2=round(a, 1), at=R3(C.mean(0)), ids=oid_ids(ctx, sorted({ctx.P[k]["oid"] for k in ks}))))
    # ego corridor
    cor = (g.dist <= 1.2)
    seen = set()
    for k, p in enumerate(ctx.P):
        if p["cls"] in (POLE_C,) or k in seen:
            continue
        o = ctx.objs[p["oid"]]
        if __import__("re").search(r"bridge|overpass|skyway|sign|light|lamp|wire|cable", str(o.get("category", "")), __import__("re").I):
            continue
        Hh = half_ext(p)
        if p["c"][2] - Hh[2] > float(E2.gh_at(ctx.Z, g, p["c"][None, :2])[0]) + 4.5:     # overhead (>4.5 m clearance) is not blocking
            continue
        if 2 * Hh[2] < 1.0:
            continue
        fp = raster_fp(ctx, [k]).astype(bool); a = float((fp & cor).sum()) * BEV * BEV
        if a >= 0.5:
            seen.add(k); out.append(dict(kind="on_ego_path", area_m2=round(a, 2), at=R3(p["c"]), id=str(o.get("id")), cat=str(o.get("category"))))
    return dict(n=len(out), n_bld=sum(1 for o in out if o["kind"] == "bld_on_road"), n_block=sum(1 for o in out if o["kind"] == "block_on_road"),
                n_ego=sum(1 for o in out if o["kind"] == "on_ego_path"), area_m2=round(sum(o["area_m2"] for o in out if o["kind"] != "on_ego_path"), 1), items=out)


# ------------------------------------------------------------------ poles / vegetation / vehicles (frozen v2.0 / v2.0.1 detectors)
def lampconn(ctx, ref=None):
    """#15 lamp / signal heads and arms not connected to their shaft (eval_v2.0 lampconn, renderer primitives, gap 0.15 m)."""
    l = ctx.geo()["lampconn"]
    return dict(n=l["n"], items=l["items"])


def float_parts(ctx, ref=None):
    """#15 floating connected components (eval_v2.0 float: lowest point > 0.5 m above ground, volume > 0.05 m3, whitelist heads/bridges)."""
    f = ctx.geo()["float"]
    return dict(n=f["n"], items=f["items"])


def lamp_float(ctx, ref=None):
    a, b = lampconn(ctx), float_parts(ctx)
    return dict(n=a["n"] + b["n"], n_lampconn=a["n"], n_float=b["n"], items=a["items"] + b["items"])


def arm_miss_ref(ctx, ref=None):
    """#16 gold poles with an arm (>= 1 m from the shaft) whose matched pole (<= 2 m) has none (eval_v2.0 arm term).  Needs the gold."""
    if ref is None:
        return dict(n=0, items=[], skipped="no gold reference")
    from ev2_score import arm_missing_matched
    # t3 revision (4604 (11.6,183.9) D16 2->4): eval_v2.0 measures the arm as the reach of the pole-class
    # component; a vegetation crown that ENCLOSES the shaft bridges neighbouring poles / signs into one component and fakes a
    # several-metre "arm".  Rule: a pole whose shaft is inside a vegetation crown has no measurable arm (arm := 0) on either side,
    # so a crown-made gold arm is not required and a crown-made DS arm does not count as present.
    PG = [list(p) for p in ref.geo()["poles"]]; PA = [list(p) for p in ctx.geo()["poles"]]
    ng = _crown_zero(ref, PG); na = _crown_zero(ctx, PA)
    r = arm_missing_matched(PG, PA)
    return dict(n=r["n_missing"], crown_enclosed_gold=ng, crown_enclosed_ds=na,
                items=[dict(at=list(m["xy"]), id=m["id"], gold_arm=m["arm"], arm=m["ds_arm"]) for m in r["missing"]])


VEG_CATS = {"tree", "palm tree", "palm", "vegetation", "shrub", "bush", "hedge", "plant"}


def _crowns(ctx):
    if getattr(ctx, "_crowns", None) is None:
        out = []
        for o in ctx.objs:
            if str(o.get("category", "")).strip().lower() not in VEG_CATS:
                continue
            for p in (o.get("parts") or []):
                if "center" not in p or "size" not in p:
                    continue
                if p.get("role") == "crown" or (p.get("shape") in ("ell", "cone", "sphere") and p.get("role") not in ("trunk", "branch", "twig")):
                    R = np.asarray(p.get("R", np.eye(3)), float); out.append((np.asarray(p["center"], float), np.abs(np.asarray(p["size"], float)) / 2, R))
        ctx._crowns = out
    return ctx._crowns


def _crown_zero(ctx, poles):
    """set arm = 0 for poles whose shaft xy lies inside a vegetation crown (ellipse in the crown frame); returns how many."""
    cr = _crowns(ctx); n = 0
    for p in poles:
        xy = np.array(p[:2], float)
        for c, h, R in cr:
            L = (xy - c[:2]) @ R[:2, :2]
            if (L[0] / max(h[0], 1e-3)) ** 2 + (L[1] / max(h[1], 1e-3)) ** 2 <= 1.0:
                if p[2] > 0:
                    n += 1
                p[2] = 0.0; break
    return n


def veg_blob(ctx, ref=None):
    """#12 giant grey-white ellipsoid trees/shrubs: eval_v2.0.1 vegetation detector (untemplated / grey big ellipsoids + giant blobs
    + crowns over the LiDAR envelope)."""
    if getattr(ctx, "_veg", None) is None:
        kd, lP = ctx.lidar()
        ctx._veg = V201.measure(ctx.S.sc, ctx.cams(), ctx.grid, ctx.Z, kd, lP)
    v = ctx._veg
    items = [dict(kind="untmpl", **u) for u in v["untmpl"]] + [dict(kind="blob", **b) for b in v["blob"]] + [dict(kind="env", at=e["xy"], **{k: e[k] for k in ("top", "env97", "crown")}) for e in v["env"]]
    return dict(n=v["n_untmpl"] + v["n_blob"] + v["n_env"], n_untmpl=v["n_untmpl"], n_blob=v["n_blob"], n_env=v["n_env"], items=items)


def old_vehicle(ctx, ref=None, rmax=150.0):
    """#4 #23 #30 every vehicle object (car / truck / bus / van / trailer / construction vehicle ...) must carry the v4 template marker
    (vehicle_tmpl); otherwise it renders as the old split / stacked box car."""
    out = []
    cams = ctx.cams()[:, :2]
    for o in ctx.objs:
        cat = str(o.get("category", "")).strip()
        if not VEH_RE.match(cat) or o.get("vehicle_tmpl"):
            continue
        b = (o.get("boxes") or [None])[0]
        at = b["center"] if b else None
        if at is not None and np.linalg.norm(cams - np.array(at[:2]), axis=1).min() > rmax:
            continue
        out.append(dict(id=str(o.get("id")), cat=cat, kind=o.get("kind"), n_parts=len(o.get("parts") or []) + len(o.get("lparts") or []), at=R3(at) if at else None))
    return dict(n=len(out), items=out)


# ------------------------------------------------------------------ ground
def _support_pts(ctx, step=1.0):
    """ego camera path stations every step m (+ dynamic vehicle tracks every step m) with expected ground z."""
    g = ctx.grid; pts = []
    C = ctx.cams()
    for track, src in [(C[:, :2], "ego")] + [(np.array([b["center"][:2] for b in o["boxes"] if b.get("frame", -1) not in (-1, None)]), "veh:" + str(o.get("id")))
                                           for o in ctx.objs if o.get("kind") == "dynamic" and VEH_RE.match(str(o.get("category", ""))) and len(o.get("boxes") or []) > 3]:
        if len(track) < 2:
            continue
        seg = np.linalg.norm(np.diff(track, axis=0), axis=1); L = np.r_[0, np.cumsum(seg)]
        if L[-1] < step:
            continue
        s = np.arange(0, L[-1], step)
        xy = np.c_[np.interp(s, L, track[:, 0]), np.interp(s, L, track[:, 1])]
        pts.append((src, s, xy))
    return pts


def traj_support(ctx, ref=None, tol=0.5, step=1.0):
    """#13 #18 ground under the ego path and every moving vehicle's GT track, every 1 m: cast a ray down = BEV ground render
    (0.25 m px, 1 m x 1 m patch must be >= 50 % ground and within tol of the LiDAR ground height where LiDAR exists).
    A missed station = road hole / broken road.  Reports p_miss, first miss distance along the ego path, runs >= 2 m."""
    b = ctx.bev(); g = ctx.grid; Z = ctx.Z
    has_lidar = getattr(ctx, "zsrc", "").startswith("lidar")
    out = []; tot = 0; miss = 0; first = None; runs_all = []
    for src, s, xy in _support_pts(ctx, step):
        ij = np.floor((xy - g.lo) / BEV).astype(int); ok = np.zeros(len(xy), bool)
        for n_, (ix, iy) in enumerate(ij):
            y0, y1, x0, x1 = max(iy - 2, 0), min(iy + 2, g.H), max(ix - 2, 0), min(ix + 2, g.W)
            if y1 <= y0 or x1 <= x0:
                continue
            hit = b["gnd"][y0:y1, x0:x1]
            if has_lidar:
                hit = hit & (np.abs(b["gz"][y0:y1, x0:x1] - Z[y0:y1, x0:x1]) < tol)
            ok[n_] = hit.mean() >= 0.5
        m = ~ok; tot += len(m); miss += int(m.sum())
        nr, rr = E2.runs(m, np.ones(len(m), bool), minlen=2)
        if src == "ego" and m.any():
            first = float(s[np.argmax(m)])
        for s0, L in rr:
            runs_all.append(dict(src=src[:30], start_m=round(float(s[s0]), 1), len_m=int(L), at=R3(xy[s0])))
    return dict(n=len(runs_all), p_miss=round(miss / max(tot, 1), 4), n_station=tot, first_miss_ego_m=first, items=runs_all[:40])


def sky_below_horizon(ctx, ref=None, step=8, rng=60.0, scale=0.5, bad=0.02):
    """#17 #18 camera views: share of pixels whose ray should meet the ground within rng m (by the camera's height above the
    LiDAR/own ground) but hit nothing (sky shows through / below the horizon).  Per frame every step frames."""
    sc = ctx.S.sc; n = len(ctx.frames); per = {}
    fi = sorted(set(list(range(0, n, step)) + [n - 1]))
    W0, H0 = int(sc.get("width", 1024)), int(sc.get("height", 576))
    for f in fi:
        d, idx, _ = GR._render_frame(raster_(), sc, f, *ctx.S.st, scale, False)
        h, w = idx.shape
        fr = ctx.frames[f]; K = np.array(fr["K"], float) * scale; K[2, 2] = 1.0; M = np.array(fr["c2w"], float)
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        dirc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
        dw = dirc @ M[:3, :3].T; dw /= np.linalg.norm(dw, axis=-1, keepdims=True)
        hc = float(M[2, 3] - E2.gh_at(ctx.Z, ctx.grid, M[:2, 3][None])[0])
        dz = dw[..., 2]; t = np.where(dz < -1e-3, hc / np.maximum(-dz, 1e-6), np.inf)
        horiz = t * np.linalg.norm(dw[..., :2], axis=-1)
        exp = (dz < -1e-3) & (horiz <= rng)
        leak = exp & (idx == 0)
        per[f] = round(float(leak.sum()) / max(int(exp.sum()), 1), 5)
    v = np.array(list(per.values()))
    bad_f = [f for f, x in per.items() if x > bad]
    return dict(n=len(bad_f), mean=round(float(v.mean()), 5), p95=round(float(np.percentile(v, 95)), 5), max=round(float(v.max()), 5),
                bad_frames=bad_f[:40], per_frame=per, items=[dict(frame=f, share=per[f]) for f in bad_f[:40]])


def raster_():
    from reglib import raster
    return raster()


def ground_holes(ctx, ref=None, rmax=30.0, min_m2=1.0):
    """#3 #13 #17 enclosed holes in the ground surface near the path (BEV, 0.25 m): not ground, surrounded by ground, not covered by a
    solid standing on the ground (lowest face <= ground + 1 m); components >= min_m2."""
    b = ctx.bev(); g = ctx.grid
    reg = g.dist <= rmax + 10
    gnd = b["gnd"] & reg
    gnd_c = ndimage.binary_closing(gnd, iterations=1)          # 0.25 m seams between tiles are not holes
    filled = ndimage.binary_fill_holes(gnd_c)
    cover = b["sol_lo_hit"] & (b["sol_lo"] <= ctx.Z + 1.0)
    hole = filled & ~gnd_c & ~cover & (g.dist <= rmax)
    n, lab, st, cen = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] * BEV * BEV
        if a >= min_m2:
            out.append(dict(area_m2=round(a, 2), at=R3(g.lo + np.array(cen[i]) * BEV + BEV / 2)))
    out.sort(key=lambda x: -x["area_m2"])
    return dict(n=len(out), area_m2=round(sum(o["area_m2"] for o in out), 1), items=out[:40])


def ground_gap(ctx, ref=None, rmax=30.0, min_m2=4.0):
    """#3 open gaps in the ground near the path (not only enclosed holes): BEV px within rmax of the path that have no ground slab and
    are not covered by a solid standing on the ground (lowest face <= ground + 1 m); components >= min_m2.  Reports the uncovered share."""
    b = ctx.bev(); g = ctx.grid
    reg = g.dist <= rmax
    gnd = ndimage.binary_closing(b["gnd"], iterations=1)
    cover = b["sol_lo_hit"] & (b["sol_lo"] <= ctx.Z + 1.0)
    gap = reg & ~gnd & ~cover
    n, lab, st, cen = cv2.connectedComponentsWithStats(gap.astype(np.uint8), connectivity=8)
    out = [dict(area_m2=round(st[i, cv2.CC_STAT_AREA] * BEV * BEV, 1), at=R3(g.lo + np.array(cen[i]) * BEV + BEV / 2)) for i in range(1, n)
           if st[i, cv2.CC_STAT_AREA] * BEV * BEV >= min_m2]
    out.sort(key=lambda x: -x["area_m2"])
    return dict(n=len(out), share=round(float(gap.sum()) / max(int(reg.sum()), 1), 4), area_m2=round(sum(o["area_m2"] for o in out), 1), items=out[:40])


def ground_cc(ctx, ref=None, rmax=60.0, min_m2=2.0):
    """ground connected components (BEV ground render, seams closed by 0.25 m) within rmax of the path, area >= min_m2."""
    b = ctx.bev(); g = ctx.grid
    gnd = ndimage.binary_closing(b["gnd"], iterations=1) & (g.dist <= rmax)
    n, lab, st, cen = cv2.connectedComponentsWithStats(gnd.astype(np.uint8), connectivity=8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] * BEV * BEV >= min_m2]
    items = sorted([dict(area_m2=round(st[i, cv2.CC_STAT_AREA] * BEV * BEV, 1), at=R3(g.lo + np.array(cen[i]) * BEV)) for i in big], key=lambda x: x["area_m2"])
    return dict(n=len(big), items=items[:40])


def gfrag(ctx, ref=None):
    """isolated small / sliver ground pieces (eval_v2.0 gfrag: < 0.5 m2 or aspect > 20, not touching other ground within 0.1 m)."""
    cnt, zmn, zmx, pieces = E2.poly_rasters(ctx.S.sc, ctx.cls, ctx.grid)
    n, it = E2.gfrag(pieces, ctx.grid)
    return dict(n=n, items=[dict(at=x["xy"], area=x["area"], aspect=x["aspect"]) for x in it])


def ground_broken(ctx, ref=None):
    """#3 #13 #17 #18 combined ground check (own scene): enclosed holes near path + traj support misses + isolated fragments."""
    h, t, f = ground_holes(ctx), traj_support(ctx), gfrag(ctx)
    return dict(n=h["n"] + t["n"] + f["n"], n_hole=h["n"], hole_m2=h["area_m2"], n_support_runs=t["n"], p_miss=t["p_miss"], n_gfrag=f["n"],
                items=h["items"][:15] + t["items"][:15] + f["items"][:10])


def road_break_ref(ctx, ref=None):
    """#18 road breaks along the gold path (+-80 m extension, only where the gold has ground): eval_v2.0 road_break."""
    if ref is None:
        return dict(n=0, items=[], skipped="no gold reference")
    gr = ref.grid
    pst, pnr = E2.stations(gr, ref.frames)
    vG = E2.band_frac(ref.bev()["gnd"], gr, pst, pnr) >= 0.5
    own = ctx.bev()["gnd"] if ctx.grid.W == gr.W and ctx.grid.H == gr.H else None
    if own is None:
        return dict(n=0, items=[], skipped="grid mismatch")
    vA = E2.band_frac(own, gr, pst, pnr) >= 0.5
    n, rr = E2.runs(~vA, vG)
    return dict(n=n, items=[dict(at=R3(pst[s0]), len_m=int(L)) for s0, L in rr][:40], missing_m=int(sum(L for _, L in rr)))


def plate_stack(ctx, ref=None, t_max=0.6, l_min=3.0, h_min=1.0, n_min=5):
    """#19 parallel thin plates stacked like stairs / a ramp: >= n_min building-class box primitives (thickness <= t_max, long side >= l_min,
    height >= h_min) parallel (< 10 deg), chained side by side (normal offset step <= 3 m, overlapping along their long axis)."""
    E = []
    for k, p in enumerate(ctx.P):
        if p["cls"] != BLD or p["mesh"] != "box":
            continue
        R, e = p["R"], 2 * p["e"]
        vz = int(np.argmax(np.abs(R[2, :]))); hz = [a for a in range(3) if a != vz]
        ia, ib = (hz[0], hz[1]) if e[hz[0]] >= e[hz[1]] else (hz[1], hz[0])
        if e[ib] <= t_max and e[ia] >= l_min and e[vz] >= h_min:
            u = R[:2, ia] / max(np.linalg.norm(R[:2, ia]), 1e-9)
            E.append((k, p["c"], u, e[ia], p["c"][2] + e[vz] / 2))
    n = len(E); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            ui, uj = E[i][2], E[j][2]
            if abs(ui @ uj) < math.cos(math.radians(10)):
                continue
            d = E[j][1][:2] - E[i][1][:2]; along = abs(d @ ui); perp = abs(d[0] * ui[1] - d[1] * ui[0])
            if 0.2 <= perp <= 3.0 and along < (E[i][3] + E[j][3]) / 2:
                par[f(i)] = f(j)
    G = {}
    for i in range(n):
        G.setdefault(f(i), []).append(i)
    out = []
    for g in G.values():
        if len(g) >= n_min:
            C = np.array([E[i][1] for i in g]); tops = np.array([E[i][4] for i in g])
            out.append(dict(at=R3(C.mean(0)), n_plates=len(g), top_range=round(float(np.ptp(tops)), 2),
                            ids=sorted({str(ctx.objs[ctx.P[E[i][0]]["oid"]].get("id")) for i in g})[:4]))
    return dict(n=len(out), items=out)


def block_ahead(ctx, ref=None, ext=250.0, hw=4.0, clear=4.5, min_area=1.0):
    """#25 a solid standing in the drive corridor ahead / behind: the camera path extended ext m along its end headings
    (half width hw), plus the path itself (+-1.2 m); building masses and tall (>= 2 m) other solids whose footprint enters it
    by >= min_area m2 with clearance < clear m (overhead structures excluded)."""
    C = ctx.cams()[:, :2]
    if len(C) < 6:
        return dict(n=0, items=[])
    segs = []
    for e0, e1 in ((C[-4], C[-1]), (C[3], C[0])):
        d = e1 - e0
        if np.linalg.norm(d) > 0.5:
            d = d / np.linalg.norm(d); segs.append((e1, e1 + d * ext))
    def in_cor(X):
        m = np.zeros(len(X), bool)
        for a, b in segs:
            v = b - a; L = v @ v; t = np.clip(((X - a) @ v) / L, 0, 1); q = a + t[:, None] * v
            m |= (np.linalg.norm(X - q, axis=1) <= hw) & (((X - a) @ v) / L > 0)
        return m
    out = []; Zf = lambda xy: float(E2.gh_at(ctx.Z, ctx.grid, np.atleast_2d(xy))[0])
    if getattr(ctx, "_Pall", None) is None:          # eval_v2 prims_of drops primitives > 110 m from the path; the corridor reaches 250 m
        class _G:
            d = staticmethod(lambda xy: np.zeros(len(xy)))
        ctx._Pall = E2.prims_of(ctx.S, _G())
    PA = ctx._Pall; byo = {}
    for k, p in enumerate(PA):
        o = ctx.objs[p["oid"]]
        if (p["cls"] == BLD and is_bld_mass(o, p["cls"])) or (p["cls"] == OTHER and 2 * half_ext(p)[2] >= 2.0):
            byo.setdefault(p["oid"], []).append(k)
    cands = [(ks, "bld" if PA[ks[0]]["cls"] == BLD else "other", [str(ctx.objs[oi].get("id"))]) for oi, ks in byo.items()]
    for ks, kind, ids in cands:
        pts = []
        for k in ks:
            p = PA[k]; g = Zf(p["c"][:2])
            if p["c"][2] - half_ext(p)[2] > g + clear:
                continue
            u = np.mgrid[-1:1.01:0.25, -1:1.01:0.25].reshape(2, -1).T
            X = np.c_[u, np.zeros(len(u))] * p["e"] @ p["R"].T + p["c"]
            pts.append(X[:, :2])
        if not pts:
            continue
        X = np.concatenate(pts); m = in_cor(X)
        if not m.any():
            continue
        # area estimate: footprint area of those prims x share of samples inside
        area = sum(4 * PA[k]["e"][0] * PA[k]["e"][1] for k in ks) * m.mean()
        if area >= min_area:
            out.append(dict(kind=kind, area_m2=round(float(area), 1), at=R3(X[m].mean(0)), ids=ids))
    return dict(n=len(out), items=out)


def tree_carve_ref(ctx, ref=None, min_m2=3.0):
    """#20 #24 tree avoidance carving buildings, measured against the gold ('G2 was one whole building'): per vegetation object, the
    gold building-footprint area under its crown (+1 m) that the candidate no longer has as building >= min_m2 -> carved.
    Without a gold reference falls back to tree_bld notches."""
    if ref is None:
        r = tree_bld(ctx); its = [i for i in r["items"] if i["kind"] == "notch"]
        return dict(n=len(its), items=its, fallback="notch")
    g = ctx.grid
    def bfp(c):
        m = np.zeros((g.H, g.W), np.uint8)
        for mm in bld_masses(c):
            m[mm["fp"]] = 1
        return m.astype(bool)
    gb, ab = bfp(ref), bfp(ctx)
    hull = np.zeros((g.H, g.W), np.uint8)
    for mm in bld_masses(ctx):
        pts = np.c_[mm["fp"][1], mm["fp"][0]].astype(np.int32)
        if len(pts) >= 3:
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    lost = gb & ~ab & hull.astype(bool)          # gold building area missing INSIDE the candidate's own building hull = a carved notch
    out = []
    trees = {}
    for k, p in enumerate(ctx.P):
        if p["cls"] == VEG and TREE_RE.search(str(ctx.objs[p["oid"]].get("category", ""))):
            trees.setdefault(p["oid"], []).append(k)
    for oi, ks in trees.items():
        fp = raster_fp(ctx, ks).astype(bool)
        fp = ndimage.binary_dilation(fp, iterations=4)
        a = float((fp & lost).sum()) * BEV * BEV
        if a >= min_m2:
            C = np.array([ctx.P[k]["c"] for k in ks])
            out.append(dict(id=str(ctx.objs[oi].get("id")), carved_m2=round(a, 1), at=R3(C.mean(0))))
    return dict(n=len(out), items=out)


def light_assembly(ctx, ref=None):
    """#31 (and #15/#16 in gold): light / signal assemblies checked by the lightfix_v24 rule set (reused, not re-implemented):
    floating head / arm / pole, pole base gap > 0.20 m, render template mismatch (e.g. 11 m arm drawn as 3.3 m slab)."""
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl/lightfix_v24'))
    from fix_lights import analyze_s
    r = analyze_s(ctx.sc)
    V = r["viol"]; items = []
    for v in V[:60]:
        at = v.get("at") or v.get("center") or v.get("xyz")
        items.append(dict(kind=v.get("kind") or v.get("type"), id=v.get("id") or v.get("entity"), at=R3(at) if at is not None else None))
    ents = {(it["id"]) for it in items}
    return dict(n=len(V), n_entities=len(ents), items=items)


def wall_to_bld_ref(ctx, ref=None, cover=0.5, min_len=5.0):
    """#6 wind / noise walls completed into buildings, against the gold: a gold wall / fence / barrier (flat-topped poly or box, length
    >= min_len) whose footprint is >= cover covered by the candidate's BUILDING masses (it became part of a building volume)."""
    if ref is None:
        return dict(n=0, items=[], skipped="no gold reference")
    g = ctx.grid; bm = np.zeros((g.H, g.W), np.uint8)
    for m in bld_masses(ctx):
        bm[m["fp"]] = 1
    bm = bm.astype(bool); out = []
    for k_oid in sorted({p["oid"] for p in ref.P if WALL_RE.search(str(ref.objs[p["oid"]].get("category", "")))}):
        ks = [k for k, p in enumerate(ref.P) if p["oid"] == k_oid]
        fp = raster_fp(ref, ks).astype(bool)
        ys, xs = np.nonzero(fp)
        if len(xs) < 4:
            continue
        L = max(np.ptp(xs), np.ptp(ys)) * BEV
        if L < min_len:
            continue
        c = float((fp & bm).sum()) / float(fp.sum())
        if c >= cover:
            C = np.array([ref.P[k]["c"] for k in ks])
            out.append(dict(id=str(ref.objs[k_oid].get("id")), cat=str(ref.objs[k_oid].get("category")), covered=round(c, 2), len_m=round(L, 1), at=R3(C.mean(0))))
    return dict(n=len(out), items=out)


F16_DIR = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
F16_PY = os.environ.get("PV_PY_GEOMCHK", sys.executable)


def f16_classes(ctx, ref=None):
    """t3: final16_fix detector classes (f16_detect.detect = the f16_post fix predicates; needs shapely -> geomchk python in a
    subprocess).  Sub-count fields per class (STATIC_FLOAT, TRACK_FLOAT, NO_GROUND, TRACK_NO_GROUND, GROUND_LIDAR, BARE_ENVELOPE, NOT_VEG,
    CROWN_OVER, THIN_SHEET, CYCLIST_GLYPH, CYCLIST_THIN, SLANTED_PLATE, FLOAT_LARGE); cases use 'f16_classes:A+B'."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import f16_detect as F;print('F16JSON'+json.dumps(F.detect(%r,%r)))" % (F16_DIR, ctx.path, ctx.key))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=F16_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("F16JSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    d = _j.loads(line[-1][7:]); c = d["counts"]
    return dict(n=int(sum(c.values())), items=[dict(cls=k, id=i) for k, v in d["ids"].items() for i in v], **c)


W1_DIR = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')


def w1_ground(ctx, ref=None):
    """FINAL121_v2 W1: ground-slab render defects, m_ground_tri.detect + m_ground_edge.detect (geomchk python, subprocess).
    Sub-counts SLIVER_FAN / INVALID / FAN_FALLBACK (renderer ear-clip fans), EDGE_STAIR / GROUND_HOLE / APRON_SPIKE / ISO_CELL (lattice fill
    edge); cases use 'w1_ground:A+B'."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import m_ground_tri as T,m_ground_edge as E,m_ground_z as Z;sc=json.load(open(%r));"
            "h=T.detect(sc)+E.detect(sc)+Z.detect(sc,dict(key=%r));print('W1JSON'+json.dumps(h))" % (W1_DIR, ctx.path, ctx.key))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=W1_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("W1JSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1][6:]); c = {k: 0 for k in ("SLIVER_FAN", "INVALID", "FAN_FALLBACK", "EDGE_STAIR", "GROUND_HOLE", "GROUND_BAY", "APRON_SPIKE", "ISO_CELL", "Z_OFF_LIDAR")}
    for x in h:
        c[x["kind"].upper()] = c.get(x["kind"].upper(), 0) + 1
    return dict(n=len(h), items=[dict(cls=x["kind"].upper(), id=x.get("id"), at=x.get("xy")) for x in h][:200], **c)


def w2_float_slab(ctx, ref=None):
    """FINAL121_v2 W2: m_slab_thin.detect + m_float_out.detect (geomchk python, subprocess; LiDAR of ctx.key).  Sub-counts
    STEEP_GROUND (D46) / THIN_PANEL (D47) / FLAT_CYL (D48) / OFF_GROUND (D49); cases use 'w2_float_slab:A+B'."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import m_slab_thin as A,m_float_out as B;sc=json.load(open(%r));c=dict(key=%r);"
            "h=A.detect(sc,c)+B.detect(sc,c);print('W2JSON'+json.dumps([dict(code=x['code'],id=x['id'],xy=x.get('xy')) for x in h]))" % (W1_DIR, ctx.path, ctx.key))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=W1_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("W2JSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1][6:]); c = {k: 0 for k in ("STEEP_GROUND", "THIN_PANEL", "FLAT_CYL", "OFF_GROUND")}
    for x in h:
        c[x["code"]] = c.get(x["code"], 0) + 1
    return dict(n=len(h), items=[dict(cls=x["code"], id=x.get("id"), at=x.get("xy")) for x in h][:200], **c)


DETECTORS = dict(f16_classes=f16_classes, thin_bld=thin_bld, comb_fins=comb_fins, stripes=stripes, stair_far=stair_far, tilt_slab=tilt_slab, bld_float=bld_float, slab_float=slab_float,
                 wall_as_bld=wall_as_bld, win_protrude=win_protrude, tree_bld=tree_bld, road_intrusion=road_intrusion, lampconn=lampconn,
                 float_parts=float_parts, lamp_float=lamp_float, arm_miss_ref=arm_miss_ref, veg_blob=veg_blob, old_vehicle=old_vehicle,
                 traj_support=traj_support, sky_below_horizon=sky_below_horizon, ground_holes=ground_holes, ground_cc=ground_cc, gfrag=gfrag,
                 ground_broken=ground_broken, road_break_ref=road_break_ref,
                 ground_gap=ground_gap, plate_stack=plate_stack, block_ahead=block_ahead, tree_carve_ref=tree_carve_ref, light_assembly=light_assembly, wall_to_bld_ref=wall_to_bld_ref)
DETECTORS["w1_ground"] = w1_ground   # W1 FINAL121_v2
DETECTORS["w2_float_slab"] = w2_float_slab   # W2 FINAL121_v2
NEEDS_REF = {"arm_miss_ref", "road_break_ref", "tree_carve_ref", "wall_to_bld_ref"}


def w3_vlt(ctx, ref=None):
    """FINAL121_v2 W3: m_veh_interpen.detect (VEH_INTERPEN D50 / VEH_TIPPED D51, geomchk) + m_lamp_attach.detect (MOUNT_FLOAT
    D52/D53, main: lightlib) + m_traj_bld.detect (TRAJ_BLD D54: ego/vehicle/cyclist strict events only, LiDAR tracks of ctx.key)."""
    import subprocess, json as _j
    c = {k: 0 for k in ("VEH_INTERPEN", "VEH_TIPPED", "MOUNT_FLOAT", "TRAJ_BLD")}; items = []; err = []
    jobs = [(F16_PY, "import sys,json;sys.path.insert(0,%r);import m_veh_interpen as V,m_traj_bld as T;sc=json.load(open(%r));"
             "h=[dict(code='VEH_'+('TIPPED' if x['kind']=='veh_tipped' else 'INTERPEN'),id=x.get('id') or x.get('a')) for x in V.detect(sc)];"
             "h+=[dict(code='TRAJ_BLD',id=x['bld']) for x in T.detect(sc,dict(key=%r)) if x['cat'] in T.HARD];print('W3JSON'+json.dumps(h))" % (W1_DIR, ctx.path, ctx.key)),
            (PY_LAMP, "import sys,json;sys.path.insert(0,%r);import m_lamp_attach as L;sc=json.load(open(%r));h,_=L.detect(sc);"
             "print('W3JSON'+json.dumps([dict(code='MOUNT_FLOAT',id=x['id']) for x in h]))" % (W1_DIR, ctx.path))]
    for py, code in jobs:
        r = subprocess.run(["nice", "-n", "8", py, "-c", code], capture_output=True, text=True, cwd=W1_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
        line = [l for l in r.stdout.splitlines() if l.startswith("W3JSON")]
        if not line:
            err.append((r.stderr or "")[-400:]); continue
        for x in _j.loads(line[-1][6:]):
            c[x["code"]] += 1; items.append(dict(cls=x["code"], id=x.get("id")))
    if err:
        return dict(n=None, error=" | ".join(err))
    return dict(n=len(items), items=items[:200], **c)


PY_LAMP = os.environ.get("PV_PY_MAIN", sys.executable)
DETECTORS["w3_vlt"] = w3_vlt   # W3 FINAL121_v2


def sv_side(ctx, ref=None):
    """FINAL121_SV cars: sv_v25/sv_detect.detect (geomchk python, subprocess) -- GT objects of objects_gt_360 seen UNOCCLUDED by the
    side cameras (tier A: < 15 m and >= 10 unoccluded side frames; or tier B: < 30 m with >= 5) that the scene lacks (no same GT id, no scene
    vehicle within 2.5 m / cone within 1 m over shared frames).  Ridden two-wheelers (the rider is a person) are not counted.
    Sub-counts SIDE_VEH_MISSING (vehicles + parked two-wheelers) / SIDE_CONE_MISSING; cases use 'sv_side:A+B'."""
    import subprocess, json as _j
    code = ("import sys,json,collections;sys.path.insert(0,%r);import sv_detect as D;d=D.detect(%r,%r,occ_cache=%r);"
            "h=[dict(code=('SIDE_CONE_MISSING' if r['family']=='cone' else 'SIDE_VEH_MISSING'),id=r['src_id'],at=r['center_mid'][:2]) for r in d['rows'] "
            "if r['matched'] is None and D.sel(r,'A,B:5') and (r['family'] in ('vehicle','cone') or (r['family']=='two_wheeler' and not (r['ridden'] or (r['ridden'] is None and r['moving']))))];"
            "print('SVJSON'+json.dumps(h))" % (SV_DIR, ctx.key, ctx.path, SV_CACHE))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=SV_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("SVJSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1][6:]); c = {k: 0 for k in ("SIDE_VEH_MISSING", "SIDE_CONE_MISSING")}
    for x in h:
        c[x["code"]] += 1
    return dict(n=len(h), items=[dict(cls=x["code"], id=x.get("id"), at=x.get("at")) for x in h][:200], **c)


SV_DIR = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25')
SV_CACHE = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_SV/cars/_cache')
DETECTORS["sv_side"] = sv_side   # SV FINAL121_SV cars


def sv_bld_gtveh(ctx, ref=None):
    """FINAL121_SV fix SV-B1: sv_v25/sv_bldyield.hard_set -- GT vehicles / cones (side-camera objects sv_addcars rejected as
    'bld_interpen', plus scene vehicles whose box enters a building / house / facade / wall / fence solid, traj_replay threshold).
    Sub-count BLD_ON_GTVEH (one per GT object); cases use 'sv_bld_gtveh:BLD_ON_GTVEH'."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import sv_bldyield as B;S=json.load(open(%r));h,_=B.hard_set(%r,S);"
            "print('SVBJSON'+json.dumps([dict(id=x['hid'],src=x['src'],blds=sorted({b for y in x['boxes'] for b in y['blds']})) for x in h]))"
            % (SV_DIR, ctx.path, ctx.key))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=SV_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("SVBJSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1][7:])
    return dict(n=len(h), BLD_ON_GTVEH=len(h), items=[dict(cls="BLD_ON_GTVEH", id=x["id"], src=x["src"], blds=x["blds"]) for x in h][:200])


def sv_vehgeom(ctx, ref=None):
    """FINAL121_SV fix SV-V1: sv_v25/sv_vehfix.detect_pairs -- vehicle pairs whose DRAWN template parts (static world parts /
    lparts in the per-frame box, as gpu_render places them) interpenetrate in a shared frame (> max(0.05 m3, 2 % of the smaller)).
    Sub-count VEH_VEH_GEOM (pairs); cases use 'sv_vehgeom:VEH_VEH_GEOM'."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import sv_vehfix as V;S=json.load(open(%r));p=V.detect_pairs(S);"
            "print('SVVJSON'+json.dumps([dict(a=x['a'],b=x['b'],n=x['n_frames']) for x in p]))" % (SV_DIR, ctx.path))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=SV_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("SVVJSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    p = _j.loads(line[-1][7:])
    return dict(n=len(p), VEH_VEH_GEOM=len(p), items=[dict(cls="VEH_VEH_GEOM", id=x["a"], other=x["b"], frames=x["n"]) for x in p][:200])


DETECTORS["sv_bld_gtveh"] = sv_bld_gtveh   # SV fix SV-B1
DETECTORS["sv_vehgeom"] = sv_vehgeom       # SV fix SV-V1


def w7_thin(ctx, ref=None):
    """FINAL121_v2 W7: m_thin_bld.detect + m_comb.detect (geomchk python, subprocess; pure geometry).  Sub-counts
    THIN_SHEET_BLD (D65, check_all THIN gate) / SLABWALL_BLD (D66, check_all SLABWALL gate) / COMB_TEETH (D67); cases use 'w7_thin:A'."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import m_thin_bld as A,m_comb as B;sc=json.load(open(%r));c=dict(key=%r);"
            "h=A.detect(sc,c)+B.detect(sc,c);print('W7JSON'+json.dumps([dict(code=('THIN_SHEET_BLD' if x.get('gate')=='THIN' else 'SLABWALL_BLD') if x['code']=='THIN_BLD' else x['code'],id=x['id'],xy=x.get('xy')) for x in h]))" % (W1_DIR, ctx.path, ctx.key))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=W1_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("W7JSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1][6:]); c = {k: 0 for k in ("THIN_SHEET_BLD", "SLABWALL_BLD", "COMB_TEETH")}
    for x in h:
        c[x["code"]] = c.get(x["code"], 0) + 1
    return dict(n=len(h), items=[dict(cls=x["code"], id=x.get("id"), at=x.get("xy")) for x in h][:200], **c)


DETECTORS["w7_thin"] = w7_thin   # W7 FINAL121_v2


def w6_patch(ctx, ref=None):
    """FINAL121_v2 W6: m_patch.scan = dry-run of the evidence-checked fixlib_v2 ops (geomchk python, subprocess; LiDAR of ctx.key).
    Sub-counts BLD_ONE_HEIGHT (D60) / WALL_OVERLONG (D61) / BELOW_GROUND (D62) / ROOF_UNSUPPORTED (D63) / ARM_MISSING (D64)."""
    import subprocess, json as _j
    code = ("import sys,json;sys.path.insert(0,%r);import m_patch as M;sc=json.load(open(%r));"
            "print('W6JSON'+json.dumps([dict(code=x['code'],id=x['id']) for x in M.scan(sc,%r)]))" % (W1_DIR, ctx.path, ctx.key))
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=W1_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("W6JSON")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1][6:]); c = {k: 0 for k in ("BLD_ONE_HEIGHT", "WALL_OVERLONG", "BELOW_GROUND", "ROOF_UNSUPPORTED", "ARM_MISSING")}
    for x in h:
        c[x["code"]] = c.get(x["code"], 0) + 1
    return dict(n=len(h), items=[dict(cls=x["code"], id=x.get("id")) for x in h][:200], **c)


DETECTORS["w6_patch"] = w6_patch   # W6 FINAL121_v2


def _sv_sub(code, tag, cwd=None):
    import subprocess, json as _j
    r = subprocess.run(["nice", "-n", "8", F16_PY, "-c", code], capture_output=True, text=True, cwd=cwd or SV_DIR, env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith(tag)]
    if not line:
        return None, (r.stderr or "")[-600:]
    return _j.loads(line[-1][len(tag):]), None


def sv_vehtmpl(ctx, ref=None):
    """FINAL121_SV fix SV-T1: sv_v25/sv_vehtmpl.detect -- vehicles drawn with the generic 'vehicle' / 'box' template or without
    parts (Waymo undetermined_generic: flat wheel-less box).  Sub-count VEH_GENERIC."""
    h, e = _sv_sub("import sys,json;sys.path.insert(0,%r);import sv_vehtmpl as T;S=json.load(open(%r));print('SVTJSON'+json.dumps(T.detect(S)))" % (SV_DIR, ctx.path), "SVTJSON")
    if h is None:
        return dict(n=None, error=e)
    return dict(n=len(h), VEH_GENERIC=len(h), items=[dict(cls="VEH_GENERIC", id=x["id"]) for x in h][:200])


def sv_crown360(ctx, ref=None):
    """FINAL121_SV fix SV-C1: sv_v25/sv_crown360.detect -- crowns that f16 crown_cap would change with the 360 LiDAR vegetation
    (Waymo lidar_seg) added to the front-segmented cloud.  Sub-count CROWN_OVER360."""
    h, e = _sv_sub("import sys,json;sys.path.insert(0,%r);import sv_crown360 as CR;S=json.load(open(%r));print('SVCJSON'+json.dumps(CR.detect(S,%r),default=str))" % (SV_DIR, ctx.path, ctx.key), "SVCJSON")
    if h is None:
        return dict(n=None, error=e)
    return dict(n=len(h), CROWN_OVER360=len(h), items=[dict(cls="CROWN_OVER360", id=x.get("id"), action=x.get("action")) for x in h][:200])


def sv_sidebld(ctx, ref=None):
    """FINAL121_SV fix SV-B2: sv_v25/sv_sidebld.detect -- 360 LiDAR facade segments seen by a side / back camera within 40 m with
    nothing in the scene within 1 m (FP4 facade-line thresholds).  Sub-counts SIDE_BLD_MISSING (all) / SIDE_BLD_MISSING_SEG (labelled
    building by the dataset LiDAR segmentation: the ones the fix may add)."""
    h, e = _sv_sub("import sys,json;sys.path.insert(0,%r);import sv_sidebld as SB;S=json.load(open(%r));d,_=SB.detect(%r,S);print('SVSJSON'+json.dumps(d,default=str))" % (SV_DIR, ctx.path, ctx.key), "SVSJSON")
    if h is None:
        return dict(n=None, error=e)
    return dict(n=h["SIDE_BLD_MISSING"], SIDE_BLD_MISSING=h["SIDE_BLD_MISSING"], SIDE_BLD_MISSING_SEG=h["SIDE_BLD_MISSING_seg"],
                items=[dict(cls="SIDE_BLD_MISSING", at=s["c"], L=s["L"]) for s in h["segs"]][:200])


def sv_vehobst(ctx, ref=None):
    """FINAL121_SV fix SV-V2: sv_v25/sv_vehobst.detect -- vehicles (drawn parts) inside hedges / shrubs / fences prisms / poles /
    tree TRUNKS (crowns may overhang).  Sub-counts VEH_OBST (pairs) / VEH_OBST_ADDED (side-camera added vehicles)."""
    h, e = _sv_sub("import sys,json;sys.path.insert(0,%r);import sv_vehobst as VO;S=json.load(open(%r));d=VO.detect(S);print('SVOJSON'+json.dumps(d,default=str))" % (SV_DIR, ctx.path), "SVOJSON")
    if h is None:
        return dict(n=None, error=e)
    return dict(n=h["VEH_OBST_pairs"], VEH_OBST=h["VEH_OBST_pairs"], VEH_OBST_ADDED=h["VEH_OBST_added"],
                items=[dict(cls="VEH_OBST", id=x["veh"], other=x["obst"]) for x in h["hits"]][:200])


DETECTORS["sv_vehtmpl"] = sv_vehtmpl      # SV fix SV-T1
DETECTORS["sv_crown360"] = sv_crown360    # SV fix SV-C1
DETECTORS["sv_sidebld"] = sv_sidebld      # SV fix SV-B2
DETECTORS["sv_vehobst"] = sv_vehobst      # SV fix SV-V2


def curb_gap(ctx, ref=None):
    """gold merge line: final121_v2/modules/m_curb_gap.py --detect-only -- void strips between a jagged ground edge and building
    facades (closing 6 m), visible within 40 m of the camera path.  n = CURB_GAP components; CURB_GAP_AREA = m2 (rounded)."""
    import subprocess, json as _j
    m = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules/m_curb_gap.py')
    r = subprocess.run(["nice", "-n", "8", F16_PY, m, "--in", ctx.path, "--out", "/dev/null", "--key", ctx.key, "--detect-only"],
                       capture_output=True, text=True, cwd="/tmp", env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1])
    return dict(n=h["CURB_GAP"], CURB_GAP=h["CURB_GAP"], CURB_GAP_AREA=int(round(h["CURB_GAP_AREA"])), items=[])


DETECTORS["curb_gap"] = curb_gap          # gold merge line D72


def edge_poke(ctx, ref=None):
    """gold merge line: final121_v2/modules/m_edge_poke.py -- ground slabs poking up through the road / sidewalk / curb they overlap
    (0.5 m samples in the overlap, > 3 cm above the street slab).  n = slabs; EDGE_POKE_AREA = m2 (rounded)."""
    import subprocess, json as _j
    m = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules/m_edge_poke.py')
    r = subprocess.run(["nice", "-n", "8", F16_PY, m, "--in", ctx.path, "--key", ctx.key], capture_output=True, text=True, cwd="/tmp",
                       env=dict(os.environ, OMP_NUM_THREADS="2"))
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1])
    return dict(n=h["EDGE_POKE"], EDGE_POKE=h["EDGE_POKE"], EDGE_POKE_AREA=int(round(h["EDGE_POKE_AREA"])),
                items=[dict(cls="EDGE_POKE", id=x["a"], other=x["b"], at=x["at"]) for x in h["hits"]][:200])


DETECTORS["edge_poke"] = edge_poke        # gold merge line D73


def lamp_mast(ctx, ref=None):
    """gold merge line (D75): final121_v2/modules/m_lamp_mast.py --detect-only -- vertical members of light / sign assemblies whose
    foot is on the drivable surface (eroded 0.3 m) or that stop 0.05-3 m under an arm.  LAMP_POLE = all, LAMP_POLE_ADDED = pipeline-added."""
    import subprocess, json as _j
    m = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules/m_lamp_mast.py')
    r = subprocess.run(["nice", "-n", "8", PY_LAMP, m, "--in", ctx.path, "--out", "/dev/null", "--key", ctx.key, "--detect-only"],
                       capture_output=True, text=True, cwd="/tmp", env=dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=""))
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        return dict(n=None, error=(r.stderr or "")[-600:])
    h = _j.loads(line[-1])
    return dict(n=h["LAMP_POLE"], LAMP_POLE=h["LAMP_POLE"], LAMP_POLE_ROAD=h["LAMP_POLE_ROAD"], LAMP_POLE_UNDER_ARM=h["LAMP_POLE_UNDER_ARM"],
                LAMP_POLE_ADDED=h["added"], items=[dict(cls="+".join(x["kinds"]), id=x["id"], at=x["xy"]) for x in h["hits"]][:200])


DETECTORS["lamp_mast"] = lamp_mast        # gold merge line D75


def side_bld360(ctx, ref=None):
    """GM task B: gm_360/gm_counts.py with GOLD_CAMS=all -- side / back camera LiDAR facades with nothing in the scene whose 360
    semantics (all-camera SegFormer + Waymo lidar_seg, mat360 materials) say building.  n = SIDE_BLD_MISSING_sem360."""
    import subprocess, json as _j, tempfile
    m = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/gm_360/gm_counts.py')
    with tempfile.NamedTemporaryFile(suffix=".json") as t:
        r = subprocess.run(["nice", "-n", "8", F16_PY, m, "--key", ctx.key, "--scene", ctx.path, "--out", t.name], capture_output=True, text=True,
                           cwd="/tmp", env=dict(os.environ, OMP_NUM_THREADS="2", GOLD_CAMS="all"))
        try:
            h = _j.load(open(t.name))
        except Exception:
            return dict(n=None, error=(r.stderr or "")[-600:])
    if "SIDE_BLD_MISSING_sem360" not in h:
        return dict(n=None, error=str(h.get("side_err"))[:300])
    return dict(n=h["SIDE_BLD_MISSING_sem360"], SIDE_BLD_MISSING_sem360=h["SIDE_BLD_MISSING_sem360"], SIDE_BLD_MISSING=h.get("SIDE_BLD_MISSING"), items=[])


DETECTORS["side_bld360"] = side_bld360          # GM task B D76


def terrain_inside_drivable(ctx, ref=None):
    """D77 additional height-independent official GT ground occupancy check."""
    import subprocess, json
    command=[os.environ.get("PV_PY_GEOMCHK", sys.executable), (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/C7/terrain_inside_drivable.py'), "--scene", ctx.path, "--key", ctx.key]
    r=subprocess.run(command,capture_output=True,text=True,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
    return json.loads(r.stdout)
DETECTORS["terrain_inside_drivable"] = terrain_inside_drivable
