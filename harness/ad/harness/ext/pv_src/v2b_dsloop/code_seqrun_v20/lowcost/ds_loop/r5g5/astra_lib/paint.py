"""astra_lib.paint - lane markings and zebra crossings draped on the ground, and re-seating after ground edits.

    zf = surf.zfun(F['road'].z)                     # final ground first, field as fallback
    objs += map_line_strips(sc, zf)                 # every adref map_line (AD(b) coverage); dashes only where the map type says
    objs += crosswalk_stripes(sc, zf)               # stripes inside each map crosswalk polygon
    reseat_paint(objs, surf)                        # after ANY ground change: top = ground + 12 mm, >= 9 mm everywhere
"""
import numpy as np

from .common import poly_obj, PAINT_CATS
from .poly2d import halfclip, area as parea

WHITE = [0.96, 0.96, 0.96]
YELLOW = [0.92, 0.80, 0.12]


def is_dashed_default(typ):
    """Waymo map types say it ('BROKEN_*'); PASSING_DOUBLE_* = one solid + one broken line.  nuScenes types
    (lane_divider / road_divider) do NOT say -> treated as solid; read the dash pattern from the photos and pass
    dashed=... yourself (the expert: 'dashes split by the photo', expert workflow 3.2 AD(b))."""
    return "BROKEN" in str(typ).upper()


def _strip(a, b, half, off):
    d = b - a; L = np.linalg.norm(d)
    if L < 1e-6:
        return None
    n = np.array([-d[1], d[0]]) / L
    a2 = a + n * off; b2 = b + n * off
    return np.array([a2 + n * half, b2 + n * half, b2 - n * half, a2 - n * half])


def map_line_strips(sc, zfun, width=0.15, dash=3.0, period=12.2, double_offset=0.13, max_seg=10.0, lift=0.012,
                    thickness=0.01, dashed=None, phases=None, lines=None, id_prefix="paint"):
    """Marking strips for every adref map_line.

    zfun(xy)->z ground under the paint (use Surface.zfun so paint sits on the FINAL ground).  Each strip piece is at most
    max_seg m long so it follows the longitudinal grade; z = ground + lift (12 mm).  Dashed lines: `dash` m of paint per
    `period` m, phase continuous along the whole polyline (phases {line_index: offset_m} from photos override 0).
    DOUBLE types get two lines at +-double_offset.  dashed(type)->bool (default is_dashed_default).
    Source: waymo_11392.. build_ground.py (3 m / 12.2 m, double +-.13, 30 m pieces, roadz+.013, colors), DS SNIPPETS D6
    (waymo_30779.. ground_build.py), nuscenes_scene-0847 scene_tools.strip()."""
    dashed = dashed or is_dashed_default
    phases = phases or {}
    out, pend = [], []
    lines = sc.adref.get("map_lines", []) if lines is None else lines
    for i, line in enumerate(lines):
        pts = np.asarray(line["pts"], float)[:, :2]
        if len(pts) < 2:
            continue
        typ = str(line.get("type", ""))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; total = arc[-1]
        if total < 0.2:
            continue
        offs = [-double_offset, double_offset] if "DOUBLE" in typ.upper() else [0.0]
        color = YELLOW if "YELLOW" in typ.upper() else WHITE
        for oi, off in enumerate(offs):
            dsh = dashed(typ) or ("PASSING" in typ.upper() and oi == 1)
            ph = float(phases.get(i, 0.0))
            spans = [(max(0.0, s), min(s + dash, total)) for s in np.arange(ph - period, total, period) if s + dash > 0] if dsh else [(0.0, total)]
            for si, (s0, s1) in enumerate(spans):
                if s1 - s0 < 0.2:
                    continue
                ss = np.unique(np.r_[s0, arc[(arc > s0) & (arc < s1)], s1])
                # cut into <= max_seg pieces
                fine = [ss[0]]
                for x0, x1 in zip(ss[:-1], ss[1:]):
                    k = max(1, int(np.ceil((x1 - x0) / max_seg)))
                    fine += list(np.linspace(x0, x1, k + 1)[1:])
                p = np.c_[np.interp(fine, arc, pts[:, 0]), np.interp(fine, arc, pts[:, 1])]
                for j, (a, b) in enumerate(zip(p[:-1], p[1:])):
                    q = _strip(a, b, width / 2, off)
                    if q is not None:
                        pend.append((f"{id_prefix}_{i}_{oi}_{si}_{j}", q, typ, color))
    if not pend:
        return out
    z = zfun(np.vstack([q for _, q, _, _ in pend])).reshape(-1, 4)          # one batched ground query
    for (oid, q, typ, color), zz in zip(pend, z):
        out.append(poly_obj(oid, "marking", q, zz + lift, thickness=thickness,
                            provenance=f"annotation: map {typ}; draped on fitted ground", color=color, map_type=typ))
    return out


def crosswalk_stripes(sc, zfun, stripe=0.5, period=1.0, lift=0.014, thickness=0.012, min_area=0.025, polys=None,
                      id_prefix="crosswalk"):
    """Zebra stripes inside each adref map_crosswalk polygon: bars `stripe` m wide every `period` m, stepping along the
    polygon's long axis (= across the carriageway), clipped to the polygon, z = ground + lift.
    If the photos show only two dashed border lines instead of a zebra, do NOT use this (waymo/0800 R8 was reverted).
    Source: waymo_11392.. build_ground.py (.45 / .9, SVD long axis, clip_half), nuscenes_scene-0982 build_scene.py
    (.55 / 1.15, minAreaRect), DS SNIPPETS D6 (.66 / 1.2)."""
    out = []
    polys = sc.adref.get("map_crosswalks", []) if polys is None else polys
    for i, q in enumerate(polys):
        q = np.asarray(q, float)[:, :2]
        if len(q) < 3:
            continue
        _, _, vh = np.linalg.svd(q - q.mean(0), full_matrices=False); u = vh[0]
        ss = q @ u; lo, hi = ss.min(), ss.max()
        for j, s in enumerate(np.arange(lo, hi, period)):
            p = halfclip(q, u, s, True)
            if len(p) > 2:
                p = halfclip(p, u, min(s + stripe, hi), False)
            if len(p) < 3 or abs(parea(p)) < min_area:
                continue
            out.append(poly_obj(f"{id_prefix}_{i}_{j}", "crosswalk", p, zfun(p) + lift, thickness=thickness,
                                provenance="annotation: map crosswalk polygon; stripes draped on fitted ground", color=WHITE))
    return out


def reseat_paint(objects, surface, lift=0.012, min_clear=0.009, step=1.0, cats=PAINT_CATS):
    """Re-seat every marking / crosswalk poly on the ground beneath it: sample the outline every `step` m + centroid,
    set vertices to ground + lift, then raise the whole piece until it clears the ground by >= min_clear at every sample.
    Run after EVERY ground change (fixes R12 'paint under ground', 11 scenes in the the expert feedback rounds).  Pieces
    floating more than lift + 3 cm above the ground are re-seated too.
    Returns list of [id, old_min_gap, max_vertex_change, extra_raise].
    Source: reseat_paint.py waymo_11392.. fbfix (FEWSHOT F14)."""
    marks = [o for o in objects if o.get("category") in cats and "poly" in o]
    samples, ranges = [], []
    for o in marks:
        p = np.asarray(o["poly"], float); q = [*p[:, :2], p[:, :2].mean(0)]
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            n = max(2, int(np.linalg.norm(a[:2] - b[:2]) / step) + 1)
            q.extend(np.linspace(a[:2], b[:2], n))
        ranges.append((len(samples), len(samples) + len(q))); samples.extend(q)
    if not samples:
        return []
    samples = np.array(samples); height = surface.query(samples); report = []
    for o, (a, b) in zip(marks, ranges):
        p = np.asarray(o["poly"], float); xy = samples[a:b]; z = height[a:b]; valid = np.isfinite(z)
        if not valid.any():
            continue
        A = np.c_[p[:, :2], np.ones(len(p))]
        coef = np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
        old = np.c_[xy, np.ones(len(xy))] @ coef
        gap = old[valid] - z[valid]
        if gap.min() >= min_clear and gap.max() <= lift + 0.03:
            continue
        oldz = p[:, 2].copy(); v = z[:len(p)]; ok = np.isfinite(v)
        p[ok, 2] = v[ok] + lift
        coef = np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
        new = np.c_[xy, np.ones(len(xy))] @ coef
        extra = max(0.0, min_clear - float(np.min(new[valid] - z[valid])))
        p[:, 2] += extra
        o["poly"] = np.round(p, 6).tolist()
        report.append([o["id"], float(gap.min()), float(np.max(np.abs(p[:, 2] - oldz))), float(extra)])
    return report
