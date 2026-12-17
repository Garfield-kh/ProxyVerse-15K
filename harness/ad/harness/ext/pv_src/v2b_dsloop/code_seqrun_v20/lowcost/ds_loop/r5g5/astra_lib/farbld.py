"""astra_lib.farbld - buildings beyond the LiDAR: photo rays + distance -> facade line and roof height.

All functions take photo measurements (frame, pixel columns / rows, a distance) that the caller READ from the photos or
the seg layer, and turn them into facade records (building.Facade) for building.facade_object().  Log the frames in
the provenance ('inferred: photo frames ...').  Do not copy pixel numbers between scenes.

    f = facade_from_pixel_span(sc, frame, u0, u1, v_roof, depth)     # nuscenes_scene-0553 skyline pattern
    f = photo_facade(sc, frame, (x0, y0, x1, y1), dist)              # waymo_3711 ray / vertical-plane pattern
    v = roof_v_from_seg(sc, frame, u0, u1)                           # roof row from seg (building/wall) for that span
    fs = farbld_facades(sc)                                          # objects_farbld_v2 facade hints (verify!)
    ok, n = verify_seg(sc, f)                                        # >= 2 frames where seg says building at the facade
"""
import numpy as np

from .building import Facade, facade_height
from .common import CITY


def facade_from_pixel_span(sc, frame, u0, u1, v_roof, depth, v_row=None, ids=None, depth_m=None, base=None):
    """Facade line between the rays of columns u0, u1 of `frame` at camera depth `depth` (m); roof = height of pixel
    (mid-u, v_roof) at that depth.  v_row = image row used for the line rays (default image centre row).
    Returns Facade (src 'photo').  Source: rebuild_buildings.py nuscenes_scene-0553
    (`a=atdepth(u0,300,d); b=atdepth(u1,300,d); roof=atdepth((u0+u1)/2, v, d)[2]`, 21 skyline towers)."""
    v_row = sc.H / 2 if v_row is None else v_row
    a = sc.atdepth(frame, u0, v_row, depth)[:2]; b = sc.atdepth(frame, u1, v_row, depth)[:2]
    roof = float(sc.atdepth(frame, (u0 + u1) / 2, v_roof, depth)[2])
    base = float(sc.ground_z([a, (a + b) / 2, b]).min()) if base is None else base
    return Facade(a=a, b=b, top=roof, base=base, ids=ids or [f"photo_f{frame}_u{int(u0)}_{int(u1)}"], src="photo", n_pts=0,
                  prov=f"inferred: photo frame {frame} columns {int(u0)}-{int(u1)} roof row {int(v_roof)} at ~{depth:.0f} m")


def photo_facade(sc, frame, bbox, dist, normal=None, base=None, ids=None):
    """Facade from a photo rectangle (x0,y0,x1,y1) = building's left/right edges and roof/bottom rows, intersected with
    a vertical plane at horizontal distance `dist` along `normal` (default: camera forward projected to xy).
    Returns Facade with top = roof intersection, base = bottom-row intersection (or `base`).
    Source: photo_facade() / ray_plane() waymo_3711.. round5.py (billboard, hillside skyline blocks)."""
    T = np.array(sc.frames[frame]["c2w"], float); cam = T[:3, 3]
    n = T[:3, 2].copy() if normal is None else np.r_[np.asarray(normal, float)[:2], 0.0]
    n[2] = 0; n /= np.linalg.norm(n)
    origin = cam + n * dist
    x0, y0, x1, y1 = bbox
    pts = [sc.ray_plane(frame, uv, origin, n) for uv in ([x0, y0], [x1, y0], [x1, y1], [x0, y1])]
    if any(p is None for p in pts):
        return None
    p = np.array(pts)
    a = p[3, :2]; b = p[2, :2]
    zb = float(min(p[2:, 2])) if base is None else base
    return Facade(a=a, b=b, top=float(max(p[:2, 2])), base=zb, ids=ids or [f"photo_f{frame}"], src="photo", n_pts=0,
                  prov=f"inferred: photo frame {frame} bbox {list(map(int, bbox))} on plane at {dist:.0f} m")


def roof_v_from_seg(sc, frame, u0, u1, v_lo=0, v_hi=None, classes=("building", "wall"), q=5, min_px=35):
    """Roof row of the building between columns u0..u1: q-th percentile row of seg pixels of `classes` in that strip
    (v_lo..v_hi).  Returns (v_roof, v_bottom) or None.  Confirm on the RGB frame too (seg is pseudo).
    Source: waymo_3711.. round5.py ('roof edges confirmed by semantic mask AND RGB', 5 / 95 % rows)."""
    s = sc.seg_img(frame)
    if s is None:
        return None
    v_hi = sc.H if v_hi is None else v_hi
    ids = [CITY[c] for c in classes]
    yy, xx = np.where(np.isin(s[int(v_lo):int(v_hi), int(u0):int(u1)], ids))
    if len(yy) < min_px:
        return None
    return float(v_lo + np.percentile(yy, q)), float(v_lo + np.percentile(yy, 100 - q))


def roof_z_from_seg(sc, a, b, base, frames=None, classes=("building", "wall"), n_cols=5, gap=4, min_frames=2, q=0.7):
    """Photo roofline height of an existing facade line a->b: for every frame where the facade is in view, walk up the
    seg column above the projected wall points while the class stays building/wall, intersect the top pixel's ray with
    the vertical plane of the facade.  Returns (z_top quantile q over frames, per-frame list) or (None, list).
    Use with building.facade_height(photo_top=...).  Same method as DS shape_tools.photo_top, applied to a wall line."""
    frames = frames or sc.key_frames
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a; nrm = np.r_[-d[1], d[0], 0.0] / max(np.linalg.norm(d), 1e-9)
    ids = [CITY[c] for c in classes]
    res = []
    for f in frames:
        s = sc.seg_img(f)
        if s is None:
            continue
        tops = []
        for t in np.linspace(0.15, 0.85, n_cols):
            X = np.r_[a + t * d, base + 1.5]
            (uv,), (dep,) = sc.proj(f, [X])
            u, v = int(round(uv[0])), int(round(uv[1]))
            if dep < 2 or not (0 <= u < sc.W) or not (0 <= v < sc.H):
                continue
            col = np.isin(s[:, u], ids)
            if not col[max(0, v - 4):v + 1].any():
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
            if r <= 1:
                continue                                   # touches the image top: lower bound only
            p = sc.ray_plane(f, [u, r], np.r_[a, 0.0], nrm)
            if p is not None:
                tops.append(p[2])
        if tops:
            res.append(dict(frame=f, z_top=float(np.median(tops))))
    if len(res) < min_frames:
        return None, res
    return float(np.quantile([r["z_top"] for r in res], q)), res


def farbld_facades(sc, min_range=0.0, require_ok=True):
    """Facade records from objects_farbld_v2 'facade' fits (pseudo-depth vertical planes: origin, u, n, u_range, z_range).
    Hints only (pseudo depth): verify each with verify_seg() / photos before building; provenance is 'inferred'.
    Source: FORMAT.md far-building layer; expert workflow 2.4 ('farbld_v2 instances > 60 m: build or explain')."""
    out = []
    for o in sc.farbld:
        fc = o.get("facade")
        if not fc or (require_ok and o.get("fit_status") not in (None, "ok")):
            continue
        if o.get("range_med_m", 1e9) < min_range:
            continue
        org = np.asarray(fc["origin"], float); u = np.asarray(fc["u"], float)[:2]; u /= np.linalg.norm(u)
        ua, ub = fc["u_range"]
        a = org[:2] + u * ua; b = org[:2] + u * ub
        z0, z1 = fc["z_range"]
        base = float(min(sc.ground_z([a, b]).min(), z0)) if z0 is not None else None
        out.append(Facade(a=a, b=b, top=float(z1), base=base, ids=[o["id"]], src="farbld", n_pts=0,
                          prov=f"inferred: objects_farbld_v2 {o['id']} facade fit (pseudo depth, {o.get('frames_tier','?')} frames)"))
    return out


def verify_seg(sc, f, frames=None, classes=("building", "wall"), min_share=0.3, min_frames=2, n=12):
    """Photo check of a facade record: in how many frames do >= min_share of the projected facade samples land on seg
    building/wall pixels?  Returns (ok, n_frames, frames).  Rule 7b: a building must be confirmed by >= 2 photos."""
    frames = frames or sc.key_frames
    a = np.asarray(f["a"], float); b = np.asarray(f["b"], float)
    base = f.get("base") or float(sc.ground_z([(a + b) / 2])[0]); top = f["top"]
    t = np.random.default_rng(0).random((n, 2))
    X = np.c_[a + (b - a) * t[:, :1], base + (top - base) * (0.3 + 0.6 * t[:, 1])]
    ids = [CITY[c] for c in classes]; good = []
    for fr in frames:
        s = sc.seg_img(fr)
        if s is None:
            continue
        uv, d = sc.proj(fr, X)
        ok = (d > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < sc.W) & (uv[:, 1] >= 0) & (uv[:, 1] < sc.H)
        if ok.sum() < n // 2:
            continue
        share = np.isin(s[uv[ok, 1].astype(int), uv[ok, 0].astype(int)], ids).mean()
        if share >= min_share:
            good.append(fr)
    return len(good) >= min_frames, len(good), good
