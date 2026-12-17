"""astra_lib.pole - poles kept as cylinders with LiDAR height, supported clusters added, sign boards absorbed,
street-lamp arms + heads (orientation from evidence only).

    poles, audit = build_poles(sc, trunks_xy=tree_seed_xy)   # rule 6d: every start pole kept (only add, never delete)
    poles, audit2 = absorb_signs(sc, poles)                  # GT sign boards joined to their supporting pole entity
    r = lamp_arm_evidence(sc, xy, z_top)                     # photo: wide pole-class run at the top (> 3 = arm/head seen)
    d, basis = direction_to_road(masks, xy)                  # unit xy toward the nearest carriageway pixel
    add_lamp_arm(pole_obj, d, basis=basis + '; photo arm ratio %.1f frames ...')
"""
import numpy as np

from .common import part, obj, refresh_envelope, beam, WAYMO_SEG, CITY

POLE_CATS = {"pole", "street lamp", "street light", "lamp", "traffic light", "sign", "utility pole"}


def _is_pole_obj(o):
    cat = str(o.get("category", "")).lower(); oid = str(o["id"])
    return oid.startswith("lidar_pole") or cat in ("pole", "street lamp", "street light", "utility pole")


def pole_points(sc):
    """Pole-like LiDAR returns: Waymo pole / sign / traffic light (10 / 8 / 9); otherwise all LiDAR points (callers
    always restrict to a small radius around a measured pole xy)."""
    if sc.seg is not None:
        return sc.P[np.isin(sc.seg, [WAYMO_SEG["pole"], WAYMO_SEG["sign"], WAYMO_SEG["traffic_light"]])].astype(float)
    return sc.P.astype(float)


def pole_top(sc, xy, r, z0, q=0.98, min_pts=10, pts=None):
    """q-quantile (98 %) z of LiDAR points within r m of xy and above z0, or None.  Source: F1 waymo_11392.. build_objects.py."""
    if pts is None:
        ids = sc.ptree.query_ball_point(np.asarray(xy, float)[:2], r)
        Q = sc.P[ids].astype(float) if len(ids) else np.zeros((0, 3))
    else:
        Q = pts[np.linalg.norm(pts[:, :2] - np.asarray(xy)[:2], axis=1) < r]
    Q = Q[Q[:, 2] > z0]
    return float(np.quantile(Q[:, 2], q)) if len(Q) >= min_pts else None


def pole_object(sc, id, xy, top, diam=0.18, category="pole", extra_parts=(), provenance="fitted", min_h=0.8, foot=None):
    """Vertical cylinder pole from the ground (median of 30 nearest LiDAR ground points, or `foot`) to `top`
    (>= foot + min_h).  Source: pole() F1 waymo_11392.. build_objects.py."""
    z = float(sc.ground_z(np.asarray(xy, float)[None, :2])[0]) if foot is None else float(foot)
    top = max(z + min_h, float(top))
    return obj(id, category, [part([xy[0], xy[1], (z + top) / 2], [diam, diam, top - z], "cyl", axis=2)] + list(extra_parts),
               provenance)


def build_poles(sc, trunks_xy=None, cover=0.75, trunk_dup=0.6, diam_new=0.18, r_new=0.25):
    """Every start pole kept as a cylinder + supported adref pole clusters not yet covered.

    Start poles = scene_auto static objects with id 'lidar_pole*' or pole / street-lamp category.  Diameter =
    clip(min box width, 0.08, 0.28); top = max(box top, LiDAR q98 within that radius above the ground).
    Supported clusters (adref.pole_clusters supported) with no pole within `cover` m get a 0.18 m pole, top =
    max(z_bottom + height, LiDAR q98 within 0.25 m).  A supported cluster within trunk_dup m of a tree trunk is NOT added
    (pole clusters can be tree trunks - nuscenes_scene-0787 R5) and is reported.  Returns (poles, audit).
    Source: F1 waymo_11392.. build_objects.py; expert workflow 4 (rule 6d only add; trunk de-dup)."""
    poles, audit = [], []
    for o in sc.auto["objects"]:
        if o.get("kind") in ("dynamic", "human") or not o.get("boxes") or not _is_pole_obj(o):
            continue
        b = o["boxes"][0]; c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float)
        r = float(np.clip(min(sz[:2]), 0.08, 0.28))
        z0 = float(sc.ground_z(c[None, :2])[0])
        lt = pole_top(sc, c[:2], max(0.2, r), z0)
        top = max(c[2] + sz[2] / 2, lt or -1e9)
        po = pole_object(sc, o["id"], c[:2], top, r, "pole", provenance="observed: start pole kept; top = max(box, LiDAR q98)")
        poles.append(po)
        audit.append(dict(id=o["id"], action="kept_pole_cylinder", top=round(top, 2), lidar_top=lt))
    tr = np.asarray(trunks_xy, float).reshape(-1, 2) if trunks_xy is not None else np.zeros((0, 2))
    for i, c in enumerate(sc.adref.get("pole_clusters", [])):
        if not c.get("supported"):
            continue
        xy = np.asarray(c["xy"], float)
        if any(np.linalg.norm(np.asarray(p["boxes"][0]["center"][:2]) - xy) < cover for p in poles):
            continue
        if len(tr) and np.min(np.linalg.norm(tr - xy, axis=1)) < trunk_dup:
            audit.append(dict(id=f"supported_pole_{i}", action="skipped_tree_trunk_duplicate", xy=xy.tolist()))
            continue
        z0 = float(sc.ground_z(xy[None])[0])
        lt = pole_top(sc, xy, r_new, z0)
        top = max(c["z_bottom"] + c["height"], lt or -1e9)
        poles.append(pole_object(sc, f"supported_pole_{i}", xy, top, diam_new, "pole",
                                 provenance=f"observed: adref supported pole cluster (frames {c.get('support_frames', [])[:4]})"))
        audit.append(dict(id=f"supported_pole_{i}", action="added_supported_cluster", top=round(top, 2)))
    return poles, audit


def absorb_signs(sc, poles, near=0.7, barricade_w=0.6, barricade_h=1.5):
    """GT sign boards (scene_auto static objects whose category contains 'sign', box from annotation) kept exactly;
    the support goes into the SAME entity: a pole within `near` m absorbs the board (category 'sign'), otherwise a
    0.10 m post from the ground to the board.  Wide low boards (> barricade_w wide, < barricade_h tall: temporary
    barricades / small signs on a base) get a 0.09 m post.  Returns (poles + new sign objects, audit, absorbed ids).
    Source: F1 waymo_11392.. build_objects.py; waymo_6324.. refine_objects.py ('_support' pole variant)."""
    out = list(poles); audit = []; absorbed = []
    for o in sc.auto["objects"]:
        cat = str(o.get("category", "")).lower()
        if o.get("kind") in ("dynamic", "human") or "sign" not in cat or not o.get("boxes") or "poly" in o:
            continue
        b = o["boxes"][0]; c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float)
        z = float(sc.ground_z(c[None, :2])[0])
        board = [dict(p) for p in o.get("parts", [])] or [part(c, sz, "box", b.get("R"))]
        if min(sz[:2]) > barricade_w and sz[2] < barricade_h:
            out.append(obj(o["id"], "sign", board + [part([c[0], c[1], (z + c[2]) / 2], [.09, .09, max(.1, c[2] - z)], "cyl", axis=2)],
                           "annotation: GT board unchanged; fitted support"))
            audit.append(dict(id=o["id"], action="board_with_post")); absorbed.append(o["id"]); continue
        nearp = min(out, key=lambda p: np.linalg.norm(np.asarray(p["boxes"][0]["center"][:2]) - c[:2])) if out else None
        if nearp is not None and np.linalg.norm(np.asarray(nearp["boxes"][0]["center"][:2]) - c[:2]) < near and _has_cyl(nearp):
            nearp["parts"] += board; nearp["category"] = "sign" if nearp["category"] == "pole" else nearp["category"]
            nearp["provenance"] = str(nearp.get("provenance", "")) + "; annotation board " + str(o["id"])
            refresh_envelope(nearp); audit.append(dict(id=o["id"], action="absorbed_into", pole=nearp["id"]))
        else:
            out.append(pole_object(sc, o["id"], c[:2], max(z + 0.8, c[2] + sz[2] / 2), 0.10, "sign", board,
                                   "annotation: GT board; fitted support post"))
            audit.append(dict(id=o["id"], action="own_post"))
        absorbed.append(o["id"])
    return out, audit, absorbed


def _has_cyl(o):
    return any(p.get("shape") == "cyl" for p in o.get("parts") or [])


def pole_xy_top(o):
    """(xy, foot z, top z) of the pole cylinder of an object (first vertical cyl part)."""
    p = next(p for p in o["parts"] if p.get("shape") == "cyl")
    c = np.asarray(p["center"], float); h = p["size"][2]
    return c[:2], c[2] - h / 2, c[2] + h / 2


def direction_to_road(masks, xy, max_r=15.0):
    """Unit xy vector from xy toward the nearest carriageway pixel of masks['road'] + distance, with a basis string
    (the expert rule: arms reach toward the carriageway; waymo_17912 `dy = 2 if y<0 else -2` = toward the road side).
    Returns (vec, dist, basis) or (None, None, reason) when no road within max_r.  Cache masks['_road_dt'] is used."""
    g = masks["grid"]
    if "_road_dt" not in masks:
        masks["_road_dt"] = g.dist_to(masks["road"])
    dist, inds = masks["_road_dt"]
    ij = g.pix(np.asarray(xy, float)[None])[0]
    if not (0 <= ij[0] < g.shape[1] and 0 <= ij[1] < g.shape[0]):
        return None, None, "outside grid"
    d = float(dist[ij[1], ij[0]])
    if d > max_r:
        return None, d, f"no carriageway within {max_r} m"
    if d < g.res:
        return None, 0.0, "pole stands on the carriageway mask - check position"
    r, c = inds[0][ij[1], ij[0]], inds[1][ij[1], ij[0]]
    tgt = g.xy([[c, r]])[0]
    v = tgt - np.asarray(xy, float)[:2]
    return v / np.linalg.norm(v), d, f"toward nearest carriageway pixel ({d:.1f} m away)"


def photo_top(sc, xy, z0, classes=("pole", "traffic_light", "traffic_sign"), frames=None, gap=4, max_dist=120.0,
              dtol=0.35, q=0.7, min_frames=2):
    """Photo top height of a thin object standing at xy with base z0: in each frame walk UP the seg columns around the
    projected axis while the class stays in `classes` (gaps <= gap px; stop where label depth disagrees by > dtol x
    distance), intersect the top pixel's ray with the vertical line through xy.  q-quantile over unclipped frames.
    Returns (z_top or None, per-frame list).  LiDAR often stops at 5-6 m on tall masts (waymo_9985: 'lidar extends only
    to z=6.33'; the expert raised lamp / signal masts to 9 to 10 m from photos) - use the larger of LiDAR and photo top.
    Port of DS shape_tools.photo_top (same seg / depth / camera layers)."""
    import cv2
    frames = frames or sorted(sc.frames)[::3]
    ids = [CITY[c] for c in classes]
    res = []
    for f in frames:
        s = sc.seg_img(f)
        if s is None:
            continue
        dp = sc.path("newlabels", "labels", "depth", f"{f:05d}.png")
        D = cv2.imread(dp, cv2.IMREAD_UNCHANGED) if __import__("os").path.exists(dp) else None
        if D is not None:
            D = cv2.resize(D, (sc.W, sc.H), interpolation=cv2.INTER_NEAREST).astype(np.float32) * 0.004
        (uv,), (dep,) = sc.proj(f, [[xy[0], xy[1], z0 + 0.6]])
        u0, v = int(round(uv[0])), int(round(uv[1]))
        if dep < 1.5 or dep > max_dist or not (0 <= v < sc.H) or not (0 <= u0 < sc.W):
            continue
        fx = sc.frames[f]["K"][0][0]; hw = max(3, int(0.3 * fx / dep))
        best = None
        for u in range(max(0, u0 - hw), min(sc.W, u0 + hw + 1)):
            col = np.isin(s[:, u], ids)
            if D is not None:
                dc = D[:, u]; col &= (dc <= 0) | (np.abs(dc - dep) <= dtol * dep)
            if not col[max(0, v - 8):v + 1].any():
                continue
            r = v; miss = 0
            while r > 0:
                r -= 1
                if col[r]:
                    miss = 0
                else:
                    miss += 1
                    if miss > gap:
                        r += miss; break
            if best is None or r < best[1]:
                best = (u, r)
        if best is None:
            continue
        z = sc.z_at_xy(f, best[0], best[1], xy)
        if z is not None:
            res.append(dict(frame=f, z_top=round(z, 2), dist=round(float(dep), 1), clipped=bool(best[1] <= 1)))
    good = [x["z_top"] for x in res if not x["clipped"]]
    if len(good) < min_frames:
        return None, res
    return float(np.quantile(good, q)), res


def raise_to_photo_top(sc, o, max_raise=8.0, min_gain=0.5, **kw):
    """Extend the pole cylinder of object o (IN PLACE) to its photo top when that is higher than the current top by
    > min_gain (and by <= max_raise).  Returns (new_top or None, frames used).  Provenance notes 'inferred upper shaft'."""
    xy, foot, top = pole_xy_top(o)
    zt, det = photo_top(sc, xy, foot, **kw)
    if zt is None or zt - top < min_gain or zt - top > max_raise:
        return None, []
    p = next(p for p in o["parts"] if p.get("shape") == "cyl")
    p["center"][2] = (foot + zt) / 2; p["size"][2] = zt - foot
    fr = [d["frame"] for d in det if not d["clipped"]][:6]
    o["provenance"] = str(o.get("provenance", "")) + f"; inferred upper shaft to {zt:.1f} m from photos {fr}"
    refresh_envelope(o)
    return zt, fr


def lamp_arm_evidence(sc, xy, z_top, frames=None, half=3):
    """Photo evidence for an arm / lamp head at the pole top: median over frames of (widest pole-class seg run within
    +-8 rows of the projected top) / (shaft width at half height).  > 3 = sideways arm / head visible.
    Returns (ratio or None, per-frame list).  Port of DS shape_tools.arm_seen (same seg / camera data)."""
    frames = frames or sorted(sc.frames)[::3]
    pole_ids = [CITY["pole"], CITY["traffic_light"], CITY["traffic_sign"]]
    out = []
    for f in frames:
        s = sc.seg_img(f)
        if s is None:
            continue
        (uv,), (dep,) = sc.proj(f, [[xy[0], xy[1], z_top]]); (uvm,), _ = sc.proj(f, [[xy[0], xy[1], z_top * 0.5]])
        u, v, vm = int(round(uv[0])), int(round(uv[1])), int(round(uvm[1]))
        if dep < 1.5 or not (20 <= u < sc.W - 20) or not (8 <= v < sc.H - 8) or not (0 <= vm < sc.H):
            continue

        def run(row):
            p = np.isin(s[row], pole_ids); a = b = u
            if not p[max(0, u - half):u + half + 1].any():
                return 0
            while a > 0 and p[a - 1]:
                a -= 1
            while b < sc.W - 1 and p[b + 1]:
                b += 1
            return b - a + 1
        shaft = max(1, run(vm)); top = max(run(r) for r in range(max(0, v - 8), min(sc.H, v + 8)))
        out.append(dict(frame=f, ratio=top / shaft))
    return (float(np.median([o["ratio"] for o in out])) if out else None), out


def add_lamp_arm(o, direction, basis, reach=2.0, drop=0.6, rise=0.2, arm_d=0.11, head=(0.7, 0.3, 0.16), category="street lamp"):
    """Street-lamp arm + luminaire on an existing pole object, IN PLACE.  direction = unit xy vector from evidence
    (direction_to_road(), or the arm direction read on photos); basis = why (frames, rule) - stored in provenance.
    Arm: from (top - drop) up to (top + rise) reaching `reach` m horizontally (the expert 1.3-2.6 m); head flat box at the arm
    end (0.6-0.8 x 0.25-0.35 x 0.15-0.18 m), long side along the arm.  direction None -> nothing built (no default).
    Source: F2 waymo_11392.. (2.6 m, .10 cyl, .65x.3x.18), F4 waymo_6324.. (top-.5 -> +.25, 2.5 m, .8x.25x.15),
    F5 waymo_17912.. (dy toward road side, .6x.35x.18), F6 nuscenes_scene-0982 (1.3 m, .28x.65x.18)."""
    if direction is None:
        return o, None
    d = np.asarray(direction, float)[:2]; d = d / np.linalg.norm(d)
    xy, foot, top = pole_xy_top(o)
    a = np.r_[xy, top - drop]; b = np.r_[xy + d * reach, top + rise]
    yaw = np.arctan2(d[1], d[0]); c, s = np.cos(yaw), np.sin(yaw)
    R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    o["parts"] = list(o["parts"]) + [beam(a, b, arm_d), part(b - np.r_[0, 0, head[2] / 2], head, "box", R)]
    o["category"] = category
    o["provenance"] = str(o.get("provenance", "")) + f"; lamp arm {reach:.1f} m: {basis}"
    o["arm_basis"] = basis
    refresh_envelope(o)
    return o, basis


def add_twin_arms(o, direction, basis, reach=2.6, **kw):
    """Symmetric double arms (median high masts seen with arms on both sides in the photos).  Source: F2 waymo_11392.."""
    d = np.asarray(direction, float)[:2]
    add_lamp_arm(o, d, basis + " (twin)", reach, **kw)
    add_lamp_arm(o, -d, basis + " (twin)", reach, **kw)
    return o


def dedupe_poles_trees(poles, trees, dist=0.25, only_added=True):
    """Ids of ADDED poles (id not from scene_auto, e.g. supported_pole_*) standing within `dist` m of a tree trunk
    (nuscenes_scene-0787 R5 removed exactly such self-added duplicates; start poles are never removed)."""
    tx = []
    for t in trees:
        tr = [p for p in t.get("parts") or [] if p.get("shape") == "cyl"]
        if tr:
            tx.append(tr[0]["center"][:2])
    if not tx:
        return []
    tx = np.asarray(tx, float); out = []
    for p in poles:
        if only_added and not str(p["id"]).startswith("supported_pole"):
            continue
        xy = np.asarray(p["boxes"][0]["center"][:2], float)
        if np.min(np.linalg.norm(tx - xy, axis=1)) < dist:
            out.append(p["id"])
    return out
