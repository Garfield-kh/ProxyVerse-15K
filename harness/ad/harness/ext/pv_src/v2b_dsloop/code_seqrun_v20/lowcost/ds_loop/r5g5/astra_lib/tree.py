"""astra_lib.tree - one trunk + one crown per tree, palms, shrubs / hedges from residual foliage.

    V, Vp  = vegetation_points(sc)                  # LiDAR foliage (+ pseudo static foliage for crown-top completion)
    seeds  = trunk_seeds(sc, V, road=road_fn)       # auto tree trunks, LiDAR trunk columns, canopy-height peaks;
                                                    #   seeds on the carriageway dropped, min spacing
    trees, used, info = build_trees(sc, V, seeds, pseudo=Vp, palms=set_of_seed_indices_from_photos)
    rest   = residual_vegetation(sc, V[~used])      # shrubs / hedges / unassigned crowns
    reanchor_trees(trees + rest, zfun)              # after the ground is final (AD(t) trunk-foot / crown contact)
Rules (FORMAT.md tree rule): ONE trunk cyl + ONE crown ell per object; trunk foot on the ground, trunk top just
inside the crown base, trunk inside the crown outline.  No stacked crowns, no several trunks in one object.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .common import part, obj, refresh_envelope, WAYMO_SEG


def vegetation_points(sc, pseudo_frac=0.55, near_pseudo=2.0):
    """(V, Vp): V = LiDAR foliage points; Vp = pseudo static foliage points (for crown-top completion only, 'inferred').
    Waymo: V = lidar_seg 15 (vegetation).  nuScenes (no lidarseg): V = LiDAR points within near_pseudo m of a pseudo
    foliage point (points_static_sem sem 8, share > pseudo_frac).
    Source: waymo_11392.. build_objects.py (sem==15 + conf3 class 8), nuscenes_scene-0847 fit_trees.py
    (pseudo veg sem==8 & sem_frac>.55; LiDAR P within 2.0 m)."""
    Vp = sc.static_class("vegetation", pseudo_frac)
    if sc.seg is not None:
        V = sc.P[sc.seg == WAYMO_SEG["vegetation"]].astype(float)
    elif len(Vp):
        d, _ = cKDTree(Vp).query(sc.P, distance_upper_bound=near_pseudo)
        V = sc.P[np.isfinite(d)].astype(float)
    else:
        V = np.zeros((0, 3))
    if len(V):
        gz = sc.ground_z(V[:, :2], k=20)
        h = V[:, 2] - gz
        V = V[(h > 0.3) & (h < 35)]
    return V, Vp


def lidar_trunk_candidates(sc, V=None, link=0.3, min_pts=8, band=(0.6, 2.2), max_extent=0.9, min_span=1.0):
    """Trunk positions measured by LiDAR: Waymo class 16 (tree trunk) xy-clusters; without lidarseg, thin vertical
    columns of LiDAR points in the band (ground+0.6 .. +2.2 m) under foliage (cluster extent <= max_extent, z span >=
    min_span).  Returns (M,2) xy.  Source: waymo_11392.. build_objects.py / nuscenes_scene-0847 fit_trees.py
    (trunk_candidates.json from the lower sensor band), waymo_9985.. (lidar_tree_trunk objects)."""
    if sc.seg is not None:
        Q = sc.P[sc.seg == WAYMO_SEG["trunk"]].astype(float)
    else:
        if V is None or len(V) == 0:
            return np.zeros((0, 2))
        near = sc.ptree.query_ball_point(np.unique(np.round(V[:, :2] / 2) * 2, axis=0), 3.0)
        idx = np.unique(np.concatenate([np.asarray(i, int) for i in near if len(i)])) if len(near) else np.zeros(0, int)
        Q = sc.P[idx].astype(float)
        if len(Q):
            h = Q[:, 2] - sc.ground_z(Q[:, :2], k=20)
            Q = Q[(h > band[0]) & (h < band[1])]
    if len(Q) < min_pts:
        return np.zeros((0, 2))
    lo = Q[:, :2].min(0)
    ij = np.floor((Q[:, :2] - lo) / link).astype(int); shp = ij.max(0) + 1
    if shp[0] * shp[1] > 4e7:
        return np.zeros((0, 2))
    occ = np.zeros(shp, np.int32); np.add.at(occ, (ij[:, 0], ij[:, 1]), 1)
    lab, n = ndimage.label(occ > 0, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, n + 1):
        q = Q[pl == k]
        if len(q) < min_pts:
            continue
        ext = np.ptp(q[:, :2], axis=0).max()
        if ext <= max_extent and np.ptp(q[:, 2]) >= min_span * (0.5 if sc.seg is not None else 1.0):
            out.append(np.median(q[:, :2], axis=0))
    return np.array(out).reshape(-1, 2)


def chm_peaks(sc, V, res=0.65, size=9, hmin=3.0, min_count=1.5):
    """Canopy-height-map local maxima as crown seeds (each crown is refitted to its points later).
    Source: nuscenes_scene-0847 fit_trees.py (res .65, maximum_filter size 9, height > 3 m, gaussian count > 1.5)."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    if len(V) == 0:
        return np.zeros((0, 2))
    lo = V[:, :2].min(0) - 2; hi = V[:, :2].max(0) + 2
    shp = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    if shp[0] * shp[1] > 4e7:
        res = res * 2; shp = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    grid = np.zeros(shp); cnt = np.zeros(shp)
    ij = np.floor((V[:, :2] - lo) / res).astype(int)
    h = V[:, 2] - sc.ground_z(V[:, :2], k=20)
    np.maximum.at(grid, (ij[:, 1], ij[:, 0]), h); np.add.at(cnt, (ij[:, 1], ij[:, 0]), 1)
    hs = gaussian_filter(grid, 1)
    pk = (hs == maximum_filter(hs, size=size)) & (hs > hmin) & (gaussian_filter(cnt, 1) > min_count)
    yy, xx = np.where(pk)
    return np.c_[xx, yy] * res + lo


def auto_tree_positions(sc):
    """Trunk xy of scene_auto tree objects: ids 'lidar_tree_trunk*' / 'lidar_tree*' (sensor trunks) -> (M,2), ids."""
    xs, ids = [], []
    for o in sc.auto["objects"]:
        if o.get("kind") in ("dynamic", "human"):
            continue
        if str(o["id"]).startswith("lidar_tree"):
            xs.append(o["boxes"][0]["center"][:2]); ids.append(o["id"])
    return np.array(xs, float).reshape(-1, 2), ids


def trunk_seeds(sc, V, road=None, min_sep=2.6, use_auto=True, use_lidar=True, use_chm=True, extra=None, snap=3.5,
                avoid_xy="supported_poles", avoid_r=0.8, chm_min_dist=4.0):
    """Trunk seeds in priority order: scene_auto sensor trunks > LiDAR trunk columns > canopy-height peaks (a peak within
    `snap` m of a LiDAR trunk snaps to it) > extra (e.g. a photo-verified avenue row - log frames).  Seeds inside the
    road (road(xy)->bool) are dropped; any two seeds >= min_sep m apart.  Geometric seeds (LiDAR columns without a trunk
    class, CHM peaks) within avoid_r m of avoid_xy (default: photo-supported adref pole clusters) are dropped - a thin
    column there is the pole, not a trunk.  A CHM peak closer than chm_min_dist m to a measured trunk (auto / LiDAR trunk)
    is the same crown and is skipped.  Returns (S,2), list of source strings.
    Source: nuscenes_scene-0847 fit_trees.py (road seeds dropped, snap to trunk candidates within 3.5 m, spacing 2.7 /
    2.6 m), waymo_11392.. build_objects.py (lidar_tree trunks)."""
    cand = []
    if use_auto:
        xy, ids = auto_tree_positions(sc)
        cand += [(p, "auto:" + i) for p, i in zip(xy, ids)]
    tc = lidar_trunk_candidates(sc, V) if use_lidar else np.zeros((0, 2))
    cand += [(p, "lidar_trunk") for p in tc]
    if use_chm:
        pk = chm_peaks(sc, V)
        tt = cKDTree(tc) if len(tc) else None
        for p in pk:
            if tt is not None:
                d, j = tt.query(p)
                if d < snap:
                    p = tc[j]
            cand.append((p, "chm_peak"))
    cand += [(np.asarray(p, float), "extra") for p in (extra or [])]
    if isinstance(avoid_xy, str):
        avoid_xy = [c["xy"] for c in sc.adref.get("pole_clusters", []) if c.get("supported")]
    av = np.asarray(avoid_xy if avoid_xy is not None else [], float).reshape(-1, 2)
    seeds, src = [], []
    for p, s in cand:
        p = np.asarray(p, float)
        geometric = s == "chm_peak" or (s == "lidar_trunk" and sc.seg is None)
        if s == "chm_peak" and seeds:
            ms = [q for q, t in zip(seeds, src) if t != "chm_peak"]
            if ms and np.min(np.linalg.norm(np.array(ms) - p, axis=1)) < chm_min_dist:
                continue
        if geometric and len(av) and np.min(np.linalg.norm(av - p, axis=1)) < avoid_r:
            continue
        if road is not None and bool(np.asarray(road(p[None]))[0]):
            continue
        if seeds and np.min(np.linalg.norm(np.array(seeds) - p, axis=1)) < min_sep:
            continue
        seeds.append(p); src.append(s)
    return np.array(seeds).reshape(-1, 2), src


def measured_trunks(sc, seeds, src):
    """Seeds whose trunk is MEASURED semantically (scene_auto sensor trunks, Waymo LiDAR trunk class) - the only ones
    to use when de-duplicating pole clusters against trees (pole.build_poles(trunks_xy=...))."""
    keep = [i for i, s in enumerate(src) if s.startswith("auto:") or (s == "lidar_trunk" and sc.seg is not None)]
    return np.asarray(seeds, float).reshape(-1, 2)[keep]


def assign_points(V, seeds, ground_z, max_d=9.0, min_h=0.7):
    """owner[i] = index of the nearest seed for foliage point i (each point assigned ONCE), -1 when farther than max_d
    or lower than ground + min_h.  Source: waymo_11392.. build_objects.py (cKDTree(trunks).query, dist<10, z>ground+.7)."""
    if len(seeds) == 0 or len(V) == 0:
        return np.full(len(V), -1)
    d, owner = cKDTree(seeds).query(V[:, :2])
    gz = ground_z(V[:, :2])
    owner = np.where((d < max_d) & (V[:, 2] > gz + min_h), owner, -1)
    return owner


def fit_tree(id, xy, Q, ground, pseudo=None, palm=False, q=(0.015, 0.985), min_w=0.7, min_h=0.8, base_min=0.7,
             trunk_d=None, P_trunk=None, max_w=None, top_extra_max=4.0, frames=None, category=None):
    """One tree object from its assigned foliage points Q (>= 15) and trunk xy:
    crown = q-quantile envelope (1.5-98.5 %) as ell; horizontal >= min_w, height >= min_h; crown base >= ground+base_min;
    palm=True -> crown refitted to the upper foliage only (z > max(ground+4, q65)), slim 0.43 m trunk;
    pseudo (optional pseudo foliage near the tree) only raises a LiDAR-truncated crown top, by <= top_extra_max, and is
    flagged 'inferred'; trunk diameter = trunk_d, or 2 x q40 radius of LiDAR points P_trunk in the trunk band, clamped
    [0.12, 0.55]; trunk top = crown base + 0.12; trunk kept inside the crown outline (crown centre moves to the trunk when
    the trunk would fall outside 96 % of the half-width).  Returns (object or None, info dict).
    Source: waymo_11392.. build_objects.py (F3), nuscenes_scene-0847 fit_trees.py (F7: 1-99 %, conf3 top <= +4 m,
    trunk clip, diameter from q40 radius), waymo_9985.. build_objects.py (trunk top = base + .15), F5 palms."""
    Q = np.asarray(Q, float); xy = np.asarray(xy, float)
    if len(Q) < 15:
        return None, None
    lo = np.quantile(Q, q[0], axis=0); hi = np.quantile(Q, q[1], axis=0)
    inferred_top = False
    if palm:
        q2 = Q[Q[:, 2] > max(ground + 4, np.quantile(Q[:, 2], 0.65))]
        if len(q2) > 15:
            lo = np.quantile(q2, 0.01, axis=0); hi = np.quantile(q2, 0.99, axis=0)
    else:
        lo[2] = max(ground + base_min, lo[2])
    if pseudo is not None and len(pseudo) > 20:
        pt = float(np.quantile(pseudo[:, 2], 0.97))
        if pt > hi[2] + 1.2:
            hi[2] = min(pt, hi[2] + top_extra_max); inferred_top = True
    cen = (lo + hi) / 2; sz = hi - lo
    sz[:2] = np.maximum(sz[:2], min_w); sz[2] = max(sz[2], min_h)
    if max_w is not None:
        sz[:2] = np.minimum(sz[:2], max_w)
    if np.abs((xy - cen[:2]) / (sz[:2] / 2)).max() > 0.96:
        cen[:2] = xy
    base = max(ground + base_min, cen[2] - sz[2] / 2); cen[2] = base + sz[2] / 2
    if trunk_d is None:
        trunk_d = 0.43 if palm else 0.18
        if P_trunk is not None and len(P_trunk) > 15:
            r = np.linalg.norm(P_trunk[:, :2] - xy, axis=1)
            trunk_d = float(np.clip(np.percentile(r, 40) * 2, 0.12, 0.55))
    trunk_top = base + 0.12
    parts = [part([*xy, (ground + trunk_top) / 2], [trunk_d, trunk_d, trunk_top - ground], "cyl", axis=2),
             part(cen, sz, "ell")]
    cat = category or ("palm tree" if palm else "tree")
    prov = dict(position="fitted: trunk seed", crown="fitted: LiDAR foliage %.1f-%.1f %% envelope" % (100 * q[0], 100 * q[1]),
                crown_top="inferred: pseudo foliage (LiDAR cut off)" if inferred_top else "fitted: sensor",
                frames=frames or [])
    info = dict(id=id, category=cat, trunk_xy=xy.tolist(), n_crown=int(len(Q)), inferred_top=inferred_top,
                crown_wh=[float(max(sz[:2])), float(sz[2])], ground=float(ground))
    return obj(id, cat, parts, prov), info


def build_trees(sc, V, seeds, pseudo=None, palms=(), max_d=9.0, min_h=0.7, min_pts=15, trunk_band=(0.6, 2.0),
                id_prefix="tree", frames=True, seed_src=None):
    """All trees: assign every foliage point once (assign_points), fit one trunk + one crown per seed (fit_tree),
    trunk diameter from LiDAR points in the trunk band within 0.65 m.  palms = set of seed indices the PHOTOS show as
    palms (log frames).  Returns (objects, used_mask over V, info list).
    Source: waymo_11392.. build_objects.py (F3), nuscenes_scene-0847 fit_trees.py (F7)."""
    gz = lambda xy: sc.ground_z(xy, k=30)
    owner = assign_points(V, seeds, gz, max_d, min_h)
    used = np.zeros(len(V), bool)
    pt = cKDTree(pseudo[:, :2]) if pseudo is not None and len(pseudo) else None
    out, info = [], []
    for i, xy in enumerate(seeds):
        sel = owner == i
        if sel.sum() < min_pts:
            continue
        z0 = float(gz(xy[None])[0])
        ids = sc.ptree.query_ball_point(xy, 0.65)
        Pt = sc.P[ids].astype(float) if len(ids) else None
        if Pt is not None and len(Pt):
            Pt = Pt[(Pt[:, 2] > z0 + trunk_band[0]) & (Pt[:, 2] < z0 + trunk_band[1])]
        ps = None
        if pt is not None:
            Qx = V[sel]; r = max(1.0, float(np.ptp(Qx[:, :2], axis=0).max()) / 2)
            jj = pt.query_ball_point(xy, r)
            ps = pseudo[jj] if len(jj) else None
        fr = sc.frames_seeing([*xy, z0 + 3]) if frames else []
        o, inf = fit_tree(f"{id_prefix}_{i:03d}", xy, V[sel], z0, pseudo=ps, palm=(i in palms), P_trunk=Pt, frames=fr)
        if o is None:
            continue
        if seed_src is not None:
            inf["seed_src"] = seed_src[i]
        used[sel] = True; out.append(o); info.append(inf)
    return out, used, info


def residual_vegetation(sc, R, voxel=0.3, link_vox=2, min_pts=20, max_xy=18.0, min_hgt=0.35, shrub_max=3.0,
                        id_prefix="veg_residual"):
    """Foliage not owned by any trunk -> voxel (0.3 m) connected components (dilation link_vox voxels ~ DBSCAN eps 1 m):
    top <= ground + shrub_max -> 'shrub' (one ground-standing ell, no trunk); taller -> 'vegetation' with an inferred
    0.2 m trunk under one crown; components wider than max_xy m are NOT split (left for point-backed objects / photos).
    Returns (objects, info).  Source: waymo_11392.. build_objects.py (0.3 m voxels + DBSCAN eps 1, min 8; >18 m skipped;
    shrub if top-ground <= 3)."""
    R = np.asarray(R, float)
    if len(R) < min_pts:
        return [], []
    vox = np.unique(np.floor(R / voxel).astype(int), axis=0)
    lo = vox.min(0); vv = vox - lo; shp = vv.max(0) + 1
    if np.prod(shp.astype(float)) > 2e8:
        return [], []
    occ = np.zeros(shp, bool); occ[vv[:, 0], vv[:, 1], vv[:, 2]] = True
    dil = ndimage.binary_dilation(occ, iterations=link_vox) if link_vox > 0 else occ
    lab, n = ndimage.label(dil, structure=np.ones((3, 3, 3)))
    vl = lab[vv[:, 0], vv[:, 1], vv[:, 2]]
    out, info = [], []
    pts_v = (vox + 0.5) * voxel
    for k in range(1, n + 1):
        q = pts_v[vl == k]
        if len(q) < min_pts:
            continue
        lo_q = np.quantile(q, 0.02, axis=0); hi_q = np.quantile(q, 0.98, axis=0); sz = hi_q - lo_q; cen = (lo_q + hi_q) / 2
        if sz[0] > max_xy or sz[1] > max_xy or sz[2] < min_hgt:
            continue
        z = float(sc.ground_z(cen[None, :2])[0])
        oid = f"{id_prefix}_{k}"
        if hi_q[2] - z <= shrub_max:
            sz2 = np.maximum([sz[0], sz[1], hi_q[2] - z], 0.35); c2 = [cen[0], cen[1], z + sz2[2] / 2]
            o = obj(oid, "shrub", [part(c2, sz2, "ell")], "fitted: residual LiDAR foliage (no trunk evidence)")
        else:
            base = max(z + 0.8, lo_q[2]); c2 = [cen[0], cen[1], base + (hi_q[2] - base) / 2]
            o = obj(oid, "vegetation", [part([cen[0], cen[1], (base + 0.12 + z) / 2], [0.2, 0.2, base + 0.12 - z], "cyl", axis=2),
                                        part(c2, np.maximum([sz[0], sz[1], hi_q[2] - base], 0.4), "ell")],
                    "fitted: residual LiDAR foliage; trunk inferred (occluded)")
        out.append(o); info.append(dict(id=oid, category=o["category"], n_vox=int(len(q)), wh=[float(max(sz[:2])), float(sz[2])]))
    return out, info


def hedge_from_points(id, Q, ground_z, min_h=0.3):
    """A hedge / low bush row = one ground-standing ell over its foliage points (2-98 %).  Source: waymo_9985..
    build_objects.py (low lidar_vegetation -> shrub ell, height <= 2, width <= 6), waymo_11392.. residual shrubs."""
    Q = np.asarray(Q, float)
    lo = np.quantile(Q, 0.02, axis=0); hi = np.quantile(Q, 0.98, axis=0)
    z = float(ground_z(((lo + hi) / 2)[None, :2])[0])
    h = max(min_h, hi[2] - z); c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z + h / 2]
    return obj(id, "shrub", [part(c, [max(.35, hi[0] - lo[0]), max(.35, hi[1] - lo[1]), h], "ell")], "fitted: LiDAR foliage")


def reanchor_trees(objects, zfun, contact=0.12):
    """After the ground is final: trunk foot = zfun(trunk xy), trunk top = crown base + contact; shrubs (single ell)
    stand on the ground.  Works on any object whose parts are [cyl trunk, ell/cone crown] or [ell].  Returns n changed.
    Source: nuscenes_scene-0982 round5_edit.py ('re-anchor trees after sidewalk plane refinement', F6b), nuscenes_scene-0847
    round3.py (foot on the built ground plane)."""
    n = 0
    for o in objects:
        ps = o.get("parts") or []
        trunks = [p for p in ps if p.get("shape") == "cyl"]
        crowns = [p for p in ps if p.get("shape") in ("ell", "cone")]
        if len(crowns) != 1:
            continue
        cr = crowns[0]
        if len(trunks) == 1:
            tr = trunks[0]; xy = np.asarray(tr["center"][:2], float)
            z = float(zfun(xy[None])[0]); top = cr["center"][2] - cr["size"][2] / 2 + contact
            if top - z < 0.2:
                continue
            tr["center"][2] = (z + top) / 2; tr["size"][2] = top - z
        elif len(ps) == 1:
            z = float(zfun(np.asarray(cr["center"][:2], float)[None])[0])
            cr["center"][2] = z + cr["size"][2] / 2
        else:
            continue
        refresh_envelope(o); n += 1
    return n


def trees_in_road(objects, road):
    """Ids of tree-like objects whose trunk (or centre) lies on the carriageway (checklist e: programmatic check)."""
    bad = []
    for o in objects:
        if not any(p.get("shape") in ("ell", "cone") for p in o.get("parts") or []):
            continue
        tr = [p for p in o["parts"] if p.get("shape") == "cyl"]
        xy = np.asarray((tr[0] if tr else o["boxes"][0])["center"][:2], float)
        if bool(np.asarray(road(xy[None]))[0]):
            bad.append(o["id"])
    return bad
