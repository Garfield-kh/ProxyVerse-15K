"""astra_lib.building - thin facade footprints from the LiDAR stop plane / structure layer / label instances,
height from structure + point quantiles (+ optional photo roofline), facade audit and merging, road clipping.

Representation (expert workflow 2.4): every building is a kind 'stuff' poly footprint extruded by `height`; the footprint
is a THIN slab behind the observed wall line a->b (0.22-0.28 m, far 0.05-0.15) on the side away from the cameras.
No invented depth, no giant pseudo-instance boxes spanning several buildings.

    B   = building_points(sc)                       # LiDAR building returns (Waymo seg 14) [+ pseudo static points]
    fac = facades_from_structure(sc, B)             # semi-GT facade planes -> Facade records
    fac += facades_from_points(sc, B, exclude=fac)  # LiDAR stop planes not covered by the structure layer
    fac = merge_collinear(fac)
    objs = [facade_object(sc, f, road=lambda xy: in_class(masks,'road',xy)) for f in fac]
    audit_facades(sc, objs)                         # laser pass-through share / floating base -> drop or fix
"""
import numpy as np
from scipy import ndimage

from .common import poly_obj, WAYMO_SEG, CITY
from .poly2d import segment_runs_outside


class Facade(dict):
    """dict(a, b (2,), top, base or None, ids [...], src str, n_pts int, depth float, prov str)."""


def building_points(sc, use_pseudo=True, min_frac=0.6):
    """Building / wall returns: Waymo LiDAR class 14 (on highways it also covers sound / retaining walls) plus, if
    use_pseudo, pseudo static points (points_static_sem: building, wall) - needed on nuScenes (no lidarseg).
    Returns (N,3) and a bool (N,) 'is_lidar'.  Source: waymo_11392.. build_buildings.py (sem 14), waymo_11017..
    refine_buildings.py (conf3 building points B), nuscenes_scene-0553 (pseudo depth hint)."""
    parts = []; flags = []
    if sc.seg is not None:
        p = sc.P[sc.seg == WAYMO_SEG["building"]].astype(float); parts.append(p); flags.append(np.ones(len(p), bool))
    if use_pseudo or sc.seg is None:
        q = sc.static_class(["building", "wall"], min_frac)
        parts.append(q); flags.append(np.zeros(len(q), bool))
    if not parts:
        return np.zeros((0, 3)), np.zeros(0, bool)
    return np.vstack(parts), np.concatenate(flags)


def _normal_away(sc, a, b):
    d = b - a; n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
    mid = (a + b) / 2
    cam = sc.nearest_cam_xy(mid)
    if np.dot(n, mid - cam) < 0:
        n = -n
    return n


def facade_height(sc, a, b, base, pts, band=2.5, top_q=0.97, struct_top=None, photo_top=None, min_pts=15):
    """top = max(structure top, top_q quantile of building points within `band` m of the wall line a->b, photo roofline).
    Returns (top, evidence dict).  Rule 7a: never cut a building at the LiDAR height when the photo roofline is higher -
    pass photo_top (e.g. from farbld.roof_z_from_seg or a measured pixel) and it wins when larger.
    Source: waymo_11017.. refine_buildings.py (max(structure top, q96 of conf3 points within 2.5 m)), waymo_11392..
    build_buildings.py ('inferred upper roofline from frames ...')."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9); n = np.array([-u[1], u[0]])
    ev = {}
    tops = []
    if struct_top is not None:
        tops.append(float(struct_top)); ev["structure_top"] = float(struct_top)
    if len(pts):
        rel = pts[:, :2] - a
        t = rel @ u; o = rel @ n
        L = np.linalg.norm(b - a)
        sel = (np.abs(o) < band) & (t > -1) & (t < L + 1) & (pts[:, 2] > base)
        ev["n_pts"] = int(sel.sum())
        if sel.sum() >= min_pts:
            q = float(np.quantile(pts[sel, 2], top_q)); tops.append(q); ev["points_q"] = q
    if photo_top is not None:
        tops.append(float(photo_top)); ev["photo_top"] = float(photo_top)
    return (max(tops) if tops else None), ev


def facades_from_structure(sc, pts=None, min_len=0.65, top_q=0.97):
    """Facade records from structure.json building entities (semi-GT LiDAR facade planes): wall line = params a,b
    (or the u-extent of outer_uv), top = max(structure top, point quantile).  Returns list[Facade].
    Source: waymo_11017.. refine_buildings.py (structure facades, u-range 0-100 %), waymo_9985.. build_objects.py
    (params a/b/z0/height, length >= 3)."""
    pts = np.zeros((0, 3)) if pts is None else pts
    out = []
    for e in sc.structure:
        if e.get("cls") not in ("building", "wall"):
            continue
        pr = e.get("params") or {}
        if "a" in pr and "b" in pr:
            a = np.array(pr["a"][:2], float); b = np.array(pr["b"][:2], float)
            z0 = float(pr.get("z0", pr["a"][2])); top = z0 + float(pr.get("height", 0))
        else:
            g = e.get("geometry", {}); fr = g.get("frame")
            if not fr or "outer_uv" not in g:
                continue
            uv = np.asarray(g["outer_uv"], float); org = np.asarray(fr["origin"], float)
            uu = np.asarray(fr["u"], float); vv = np.asarray(fr["v"], float)
            P3 = org + uv[:, :1] * uu + uv[:, 1:2] * vv
            u2 = uu[:2] / max(np.linalg.norm(uu[:2]), 1e-9)
            t = (P3[:, :2] - org[:2]) @ u2
            a = org[:2] + u2 * t.min(); b = org[:2] + u2 * t.max(); z0 = float(P3[:, 2].min()); top = float(P3[:, 2].max())
        if np.linalg.norm(b - a) < min_len:
            continue
        base = float(sc.ground_z([a, (a + b) / 2, b]).min())
        top2, ev = facade_height(sc, a, b, base, pts, top_q=top_q, struct_top=top)
        out.append(Facade(a=a, b=b, top=top2, base=base, ids=[e["id"]], src="structure", n_pts=ev.get("n_pts", 0),
                          prov="fitted: structure semi-GT facade plane; top = max(structure, LiDAR q%.2f)" % top_q, ev=ev))
    return out


def facades_from_points(sc, pts, exclude=(), res=0.5, min_pts=40, min_len=2.0, inlier=0.25, max_lines=6,
                        top_q=0.97, exclude_dist=1.0, rng=0):
    """'LiDAR stop plane' facades: building points rasterised at `res` m, xy-connected components, then up to
    max_lines RANSAC lines per component (inliers within `inlier` m), extent 1-99 % along the line, top = q top_q.
    Lines lying within exclude_dist of an existing Facade (e.g. from the structure layer) are skipped.
    Source: DS SNIPPETS T3 fit_facades.py (RANSAC per along-street band, SVD direction, 1-99 % extent),
    waymo_11017.. refine_buildings.py (PCA facade through instance points, 3-97 %)."""
    pts = np.asarray(pts, float)
    if len(pts) < min_pts:
        return []
    g = np.random.default_rng(rng)
    lo = pts[:, :2].min(0)
    ij = np.floor((pts[:, :2] - lo) / res).astype(int)
    shp = ij.max(0) + 1
    occ = np.zeros((shp[0], shp[1]), np.uint8); occ[ij[:, 0], ij[:, 1]] = 1
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=1), structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, n + 1):
        Q = pts[pl == k]
        for _ in range(max_lines):
            if len(Q) < min_pts:
                break
            xy = Q[:, :2]; best = None
            for _ in range(200):
                i, j = g.choice(len(xy), 2, replace=False)
                d = xy[j] - xy[i]; L = np.linalg.norm(d)
                if L < 0.5:
                    continue
                nrm = np.array([-d[1], d[0]]) / L
                inl = np.abs((xy - xy[i]) @ nrm) < inlier
                if best is None or inl.sum() > best[0].sum():
                    best = (inl, xy[i], d / L)
            if best is None or best[0].sum() < min_pts:
                break
            inl = best[0]; P2 = xy[inl]; c = P2.mean(0)
            _, _, vt = np.linalg.svd(P2 - c, full_matrices=False); u = vt[0]
            t = (P2 - c) @ u; t0, t1 = np.quantile(t, [0.01, 0.99])
            Q_rest = Q[~inl]
            if t1 - t0 >= min_len:
                nrm = np.array([-u[1], u[0]]); off = float(np.median((P2 - c) @ nrm))
                a = c + u * t0 + nrm * off; b = c + u * t1 + nrm * off
                if not any(_near_facade(a, b, f, exclude_dist) for f in list(exclude) + out):
                    base = float(sc.ground_z([a, (a + b) / 2, b]).min())
                    top, ev = facade_height(sc, a, b, base, Q[inl], band=inlier * 2, top_q=top_q)
                    if top is not None and top - base > 0.4:
                        out.append(Facade(a=a, b=b, top=top, base=base, ids=[f"pts_{k}"], src="points",
                                          n_pts=int(inl.sum()), prov="fitted: LiDAR stop-plane RANSAC line, top q%.2f" % top_q, ev=ev))
            Q = Q_rest
    return out


def _near_facade(a, b, f, dist):
    u = f["b"] - f["a"]; L = np.linalg.norm(u)
    if L < 1e-6:
        return False
    u = u / L; n = np.array([-u[1], u[0]])
    o = max(abs((a - f["a"]) @ n), abs((b - f["a"]) @ n))
    ta, tb = (a - f["a"]) @ u, (b - f["a"]) @ u
    overlap = min(max(ta, tb), L) - max(min(ta, tb), 0)
    return o < dist and overlap > 0.5 * min(np.linalg.norm(b - a), L)


def facades_from_instances(sc, pts, min_pts=10, pad=2.0, depth_q=0.2, ids=None):
    """Facades for label building instances (objects_merged src_cls building with a track, or objects_farbld_v2 track):
    PCA of the building points inside the instance box (+pad m) gives the wall line (3-97 %), shifted to the near face
    (q depth_q along the normal toward the cameras); top = q98.  Hints only: verify on >= 2 photos (farbld.verify_seg).
    Source: waymo_11017.. refine_buildings.py ('PCA facade through conf3 building points, not noisy 3D box depth')."""
    far = {o["id"]: o for o in sc.farbld}
    out = []
    for o in sc.merged:
        if o.get("src_cls") != "building" or (ids is not None and o["id"] not in ids):
            continue
        tr = o.get("track") or far.get(o["id"], {}).get("track", [])
        if not tr:
            continue
        b = tr[0]; c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float); R = np.asarray(b["R"], float)
        loc = (pts - c) @ R
        sel = (np.abs(loc[:, 0]) < sz[0] / 2 + pad) & (np.abs(loc[:, 1]) < sz[1] / 2 + pad)
        q = pts[sel]
        if len(q) < min_pts:
            continue
        xy = q[:, :2]; cc = np.median(xy, axis=0)
        _, vec = np.linalg.eigh(np.cov(xy.T)); u = vec[:, 1]; n = vec[:, 0]
        cam = sc.nearest_cam_xy(cc)
        if np.dot(n, cc - cam) < 0:
            n = -n
        t0, t1 = np.quantile((xy - cc) @ u, [0.03, 0.97]); off = np.quantile((xy - cc) @ n, depth_q)
        cc = cc + off * n
        a = cc + t0 * u; bb = cc + t1 * u
        base = float(sc.ground_z([a, (a + bb) / 2, bb]).min())
        out.append(Facade(a=a, b=bb, top=float(np.quantile(q[:, 2], 0.98)), base=base, ids=[o["id"]], src="instance",
                          n_pts=int(len(q)), prov="inferred: label instance %s, PCA facade of building points" % o["id"]))
    return out


def merge_collinear(facades, cos_tol=0.995, off_tol=0.8, gap=3.0):
    """Merge facade records that are parallel (|cos| > cos_tol), within off_tol m laterally and overlapping / within
    `gap` m along the line; top = max, ids concatenated.  Source: waymo_9985.. build_objects.py (.995 / .8 / 3 m),
    waymo_11017.. refine_buildings.py ('merge nearly coincident observed facade footprints')."""
    fac = [Facade(f) for f in facades]
    changed = True
    while changed:
        changed = False
        for i in range(len(fac)):
            if changed:
                break
            A = fac[i]; u = A["b"] - A["a"]; LA = np.linalg.norm(u)
            if LA < 1e-6:
                continue
            u = u / LA; n = np.array([-u[1], u[0]])
            for j in range(i + 1, len(fac)):
                B = fac[j]; ub = B["b"] - B["a"]; LB = np.linalg.norm(ub)
                if LB < 1e-6 or abs(u @ (ub / LB)) < cos_tol:
                    continue
                if max(abs((B["a"] - A["a"]) @ n), abs((B["b"] - A["a"]) @ n)) > off_tol:
                    continue
                ba = (B["a"] - A["a"]) @ u; bb = (B["b"] - A["a"]) @ u
                if min(ba, bb) > LA + gap or max(ba, bb) < -gap:
                    continue
                ends = np.array([0, LA, ba, bb]); old = A["a"].copy()
                A["a"] = old + u * ends.min(); A["b"] = old + u * ends.max()
                A["ids"] = list(A["ids"]) + list(B["ids"])
                tops = [x for x in (A.get("top"), B.get("top")) if x is not None]
                A["top"] = max(tops) if tops else None
                bases = [x for x in (A.get("base"), B.get("base")) if x is not None]
                A["base"] = min(bases) if bases else None
                A["n_pts"] = A.get("n_pts", 0) + B.get("n_pts", 0)
                A["prov"] = A.get("prov", "") + " + merged " + ",".join(map(str, B["ids"]))
                fac.pop(j); changed = True; break
    return fac


def footprint(a, b, n, depth):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return np.array([a, b, b + n * depth, a + n * depth])


def facade_depth(sc, a, b, n, base, top, run_gap=2.0, start_max=2.0, min_pts=15, max_depth=60.0, bin_m=1.0):
    """Evidence depth of the building behind the wall line a->b (side n): LiDAR structure returns (Cityscapes building / wall,
    pseudo static layer, vote share >= 0.5; Waymo lidar_seg building too) 1 m above the base and below the top, inside the strip
    (middle 80 % of the wall length), starting within 2 m behind the line and continuing without a gap > 2 m, >= 15 points
    -> depth = end of that run (roofs and side facades seen by the sensor).  Returns (depth, n_pts) or (None, n) when the
    sensor saw nothing behind the line (no default depth is invented).  Same rule as m_thin_bld's LiDAR evidence."""
    a = np.asarray(a, float)[:2]; b = np.asarray(b, float)[:2]; L = float(np.linalg.norm(b - a))
    if L < 0.5:
        return None, 0
    u = (b - a) / L; n = np.asarray(n, float)[:2]
    Xs = [sc.static_class(["building", "wall"])]
    try:
        if sc.seg is not None:
            Xs.append(sc.P[sc.lidar_class("building")][:, :3])
    except Exception:
        pass
    X = np.concatenate([x[:, :3] for x in Xs if len(x)]) if any(len(x) for x in Xs) else np.zeros((0, 3))
    if not len(X):
        return None, 0
    r = X[:, :2] - a; pu = r @ u; pn = r @ n
    m = (pu > 0.1 * L) & (pu < 0.9 * L) & (pn > 0.3) & (pn < max_depth) & (X[:, 2] > base + 1.0) & (X[:, 2] < top + 0.5)
    t = np.sort(pn[m])
    if len(t) < min_pts or t[0] > start_max:
        return None, int(len(t))
    end = t[0]; k = 1
    for x in t[1:]:
        if x - end > run_gap:
            break
        end = x; k += 1
    if k < min_pts or end < 1.5:
        return None, int(k)
    return float(end), int(k)


def facade_object(sc, f, depth="auto", road=None, wall_h=2.6, wall_pts=25, min_len=0.65, id=None, category=None):
    """Facade record -> list of poly footprint objects (usually one).  G5: depth='auto' (default) = LiDAR evidence depth
    (facade_depth: structure returns behind the line), falling back to a 0.24 m sheet only when the sensor saw nothing behind it
    (o['depth_src'] records which); pass a number to force a depth.  Original: thin slab of `depth` m behind the wall line on the
    side away from the nearest camera; base = f['base'] (ground under the line); height = top - base;
    category 'wall' when height < wall_h and few points (< wall_pts), else 'building' (or `category`).
    road(xy)->bool: parts of the wall line over the carriageway are cut away (Polygon.difference(road) in the expert).
    Source: facade() waymo_11392.. build_buildings.py (depth .22-.28), waymo_11017.. refine_buildings.py
    (normal away from camera, road difference, 'building' if top-z>2.6 or >25 pts), waymo_9985.. build_objects.py."""
    a = np.asarray(f["a"], float); b = np.asarray(f["b"], float)
    base = f.get("base")
    base = float(sc.ground_z([a, (a + b) / 2, b]).min()) if base is None else float(base)
    top = f.get("top")
    if top is None or top - base < 0.3:
        return []
    n = _normal_away(sc, a, b)
    runs = segment_runs_outside(a, b, road, min_len=min_len) if road is not None else [(a, b)]
    h = top - base
    cat = category or ("wall" if (h < wall_h and f.get("n_pts", 0) < wall_pts) else "building")
    out = []
    for k, (a2, b2) in enumerate(runs):
        oid = (id or ("facade_" + "_".join(map(str, f["ids"]))[:60])) + (f"_{k}" if len(runs) > 1 else "")
        dsrc = "given"
        if depth == "auto":       # G5: depth from LiDAR evidence behind the wall line; sheet only when the sensor saw nothing
            d_ev, n_ev = facade_depth(sc, a2, b2, n, base, top)
            if d_ev is not None and road is not None:      # do not grow onto the carriageway: shrink until the back corners clear it
                while d_ev > 1.5 and any(road(p) for p in (np.asarray(a2) + n * d_ev, np.asarray(b2) + n * d_ev, (np.asarray(a2) + np.asarray(b2)) / 2 + n * d_ev)):
                    d_ev -= 1.0
                d_ev = d_ev if d_ev > 1.5 else None
            dk, dsrc = (d_ev, f"lidar_run({n_ev} pts)") if d_ev is not None else (0.24, "none(sheet)")
        else:
            dk = float(depth)
        o_ = poly_obj(oid, cat, footprint(a2, b2, n, dk), base, thickness=0.1, height=h,
                      provenance=f.get("prov", "fitted"), source_ids=list(map(str, f["ids"])))
        o_["depth_src"] = dsrc
        out.append(o_)
    return out


def audit_facades(sc, objects, frames=None, n_samples=40, tol=0.10, float_tol=0.3, max_dist=80.0):
    """Per footprint object: laser pass-through share and floating base.
    pass_through = share of facade sample points (front face, 0.5..0.95 of height) that LiDAR sees THROUGH: sensor depth
    at the projected pixel > (1 + tol) x facade depth; hits = within tol.  blk ad (e) rejects > 55 % pass-through and
    > 0.3 m floating (waymo_7950 R4: 95 % of rays passed a commercial-block facade -> reverted).
    floating = base - LiDAR ground at the footprint centre.  Returns list of dict(id, pass_through, n_obs, floating).
    Source: expert workflow 2.4 'when to delete' (blk ad (e)); implemented here from the sensor_depth layer."""
    frames = frames or sc.key_frames
    depths = {f: sc.sensor_depth(f) for f in frames}
    rows = []
    for o in objects:
        if "poly" not in o or "height" not in o:
            continue
        p = np.asarray(o["poly"], float); base = p[:, 2].min(); h = float(o["height"])
        a, b = p[0, :2], p[1, :2]
        t = np.random.default_rng(0).random((n_samples, 2))
        X = np.c_[a + (b - a) * t[:, :1], base + h * (0.5 + 0.45 * t[:, 1])]
        thru = hit = 0
        for f, D in depths.items():
            if D is None:
                continue
            uv, d = sc.proj(f, X)
            ok = (d > 1) & (d < max_dist) & (uv[:, 0] >= 0) & (uv[:, 0] < sc.W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < sc.H - 1)
            if not ok.any():
                continue
            s = D[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]; dd = d[ok]
            v = s > 0
            thru += int((s[v] > dd[v] * (1 + tol)).sum()); hit += int((np.abs(s[v] - dd[v]) <= dd[v] * tol).sum())
        g = float(sc.ground_z([p[:, :2].mean(0)])[0])
        n_obs = thru + hit
        rows.append(dict(id=o["id"], pass_through=(thru / n_obs) if n_obs else None, n_obs=n_obs, floating=float(base - g)))
    return rows


def drop_duplicates(objects, inside_frac=0.97, buf=0.35):
    """Ids of building footprints lying inside a bigger and taller one (absorb them).  Raster test, no shapely.
    Source: find_duplicates.py waymo_30779.. (DS SNIPPETS D8)."""
    from .poly2d import contains
    bs = [o for o in objects if o.get("category") == "building" and "poly" in o]
    dup = []
    for A in bs:
        pa = np.asarray(A["poly"], float); za = pa[:, 2].min() + A.get("height", 0)
        sa = np.c_[np.random.default_rng(1).random((60, 2))]
        X = pa[0, :2] + sa[:, :1] * (pa[1, :2] - pa[0, :2]) + sa[:, 1:] * (pa[3 % len(pa), :2] - pa[0, :2]) if len(pa) == 4 else pa[:, :2]
        for B in bs:
            if A is B:
                continue
            pb = np.asarray(B["poly"], float); zb = pb[:, 2].min() + B.get("height", 0)
            if zb + 0.4 < za:
                continue
            c = pb[:, :2].mean(0); grown = c + (pb[:, :2] - c) * (1 + buf / max(np.linalg.norm(pb[:, :2] - c, axis=1).min(), 0.1))
            if contains(grown, X).mean() > inside_frac and abs(_parea(pb)) > 1.2 * abs(_parea(pa)):
                dup.append((A["id"], B["id"])); break
    return dup


def _parea(p):
    from .poly2d import area
    return area(p)
