"""Oriented 3D boxes of static gold-proxy objects recomputed from their parts (yaw from part orientations / minimum-area footprint),
used by object_recall.py. As a script it writes the per-object table (seg, obj_id, centre, L/W/H, yaw, method) for a list of scenes.
"""
import argparse, csv, json, math, re
import numpy as np

VERSION = "obox v2c"
YAW_SPREAD_DEG = 10.0
ROUND_TOL = 0.05
MINAREA_SWITCH_DEFAULT = 1.05
PERSON_RE = re.compile(r"person|pedestrian|human|rider|child", re.I)
ROAD_USER_CATEGORIES = ("car", "truck", "bus", "van", "trailer", "vehicle", "motorcycle", "motorbike", "bicycle", "bike", "scooter",
                        "rider_vehicle", "construction machinery", "construction_vehicle", "person", "pedestrian", "rider", "cyclist",
                        "motorcyclist", "child")
ROAD_USER_PREFIXES = ("vehicle.", "human.")
_SGN = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
_GRID = np.radians(np.arange(0.0, 90.0, 0.5))
_FINE = np.radians(np.arange(-0.5, 0.5001, 0.05))


def _part_ok(p):
    try:
        return (np.asarray(p["center"], float).shape == (3,) and np.asarray(p["size"], float).shape == (3,)
                and np.asarray(p["R"], float).shape == (3, 3))
    except Exception:
        return False


def _height_axis(R):
    return int(np.argmax(np.abs(R[2, :])))


def is_round(p):
    sh = p.get("shape", "box")
    if sh not in ("cyl", "ell", "cone", "cup"):
        return False
    R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float)); k = _height_axis(R)
    if sh == "cyl" and int(p.get("axis", 2)) != k:
        return False
    if sh == "cup" and k != 2:
        return False
    if sh == "cone" and k != 2:
        return False
    i, j = [x for x in range(3) if x != k]
    return abs(s[i] - s[j]) <= ROUND_TOL * max(s[i], s[j], 1e-6)


def part_intervals(p, U):
    """(lo, hi) arrays of the part's points projected on the unit vectors U (n, 3) (world)."""
    U = np.atleast_2d(np.asarray(U, float))
    c = np.asarray(p["center"], float); R = np.asarray(p["R"], float); a = np.abs(np.asarray(p["size"], float)) / 2.0
    V = U @ R; cu = U @ c; sh = p.get("shape", "box")
    if sh == "ell":
        h = np.sqrt(((a * V) ** 2).sum(1)); return cu - h, cu + h
    if sh in ("cyl", "cup"):
        k = 2 if sh == "cup" else int(p.get("axis", 2)); i, j = [x for x in range(3) if x != k]
        h = a[k] * np.abs(V[:, k]) + np.hypot(a[i] * V[:, i], a[j] * V[:, j]); return cu - h, cu + h
    if sh == "cone":
        apex = a[2] * V[:, 2]; base = -a[2] * V[:, 2]; r = np.hypot(a[0] * V[:, 0], a[1] * V[:, 1])
        return cu + np.minimum(apex, base - r), cu + np.maximum(apex, base + r)
    h = (a * np.abs(V)).sum(1); return cu - h, cu + h


def _widths(parts, U):
    lo = np.full(len(U), np.inf); hi = np.full(len(U), -np.inf)
    for p in parts:
        l, h = part_intervals(p, U); lo = np.minimum(lo, l); hi = np.maximum(hi, h)
    return lo, hi


def footprint_areas(parts, thetas):
    th = np.asarray(thetas, float); c, s = np.cos(th), np.sin(th); z = np.zeros_like(th)
    lo, hi = _widths(parts, np.concatenate([np.stack([c, s, z], 1), np.stack([-s, c, z], 1)]))
    w = hi - lo; n = len(th)
    return w[:n] * w[n:]


def minarea_yaw(parts):
    """-> (yaw, area) of the minimum-area footprint rectangle. If the footprint area varies < 0.1 % over yaw (single circle,
    concentric circles) the yaw is degenerate and 0 is returned (deterministic instead of float-noise argmin)."""
    A = footprint_areas(parts, _GRID)
    if float(A.max()) <= (1.0 + 1e-3) * float(A.min()):
        return 0.0, float(A.min())
    g = float(_GRID[int(np.argmin(A))])
    F = _FINE + g; FA = footprint_areas(parts, F); i = int(np.argmin(FA))
    return float(F[i]), float(FA[i])


def _wrap90(a):
    a = (a + math.pi / 4) % (math.pi / 2) - math.pi / 4
    return a if a > -math.pi / 4 + 1e-12 else a + math.pi / 2


def _part_theta(p):
    R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float)); k = _height_axis(R)
    i, j = [x for x in range(3) if x != k]
    ax = R[:, i] if s[i] >= s[j] else R[:, j]
    if math.hypot(ax[0], ax[1]) < 1e-9:
        ax = R[:, j] if s[i] >= s[j] else R[:, i]
    return _wrap90(math.atan2(ax[1], ax[0])), float(s[i] * s[j])


def _voted_yaw(parts, flags):
    vote = [p for p in parts if not is_round(p)]
    if not vote:
        return None
    th, w = zip(*[_part_theta(p) for p in vote]); th = np.array(th); w = np.maximum(np.array(w), 1e-12)
    yaw = math.atan2((w * np.sin(4 * th)).sum(), (w * np.cos(4 * th)).sum()) / 4.0
    if max(abs(_wrap90(t - yaw)) for t in th) > math.radians(YAW_SPREAD_DEG):
        yaw = float(th[int(np.argmax(w))]); flags.append("yaw_spread")
    return yaw


def _rz(y):
    c, s = math.cos(y), math.sin(y)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _extent(parts, yaw):
    Rz = _rz(yaw); lo, hi = _widths(parts, Rz.T)
    return Rz @ ((lo + hi) / 2), hi - lo


def _box_yaw(R):
    R = np.asarray(R, float); return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def _keep(b0, method, n_parts, flags, yaw0=None):
    R = np.asarray(b0.get("R", np.eye(3)), float)
    return dict(center=[float(x) for x in np.asarray(b0["center"], float).ravel()], size=[float(x) for x in np.asarray(b0["size"], float).ravel()],
                R=R.tolist(), yaw_deg=(yaw0 if yaw0 is not None else _box_yaw(R)), method=method, n_parts=n_parts, offaxis_deg=None, flags=flags)


def _frame(b):
    f = b.get("frame", -1)
    try:
        return int(f)
    except Exception:
        return f


def is_road_user(category):
    c = str(category or "").strip().lower()
    return c in ROAD_USER_CATEGORIES or c.startswith(ROAD_USER_PREFIXES)


def _rot(b):
    try:
        return float(np.max(np.abs(np.asarray(b.get("R", np.eye(3)), float) - np.eye(3)))) >= 1e-3
    except Exception:
        return True


def part_corners(p):
    return np.asarray(p["center"], float) + (_SGN * np.asarray(p["size"], float) / 2.0) @ np.asarray(p["R"], float).T


def is_parts_envelope(b0, parts):
    """v1 test: boxes[0] == AABB of all part bounding-cube corners (centre diff < max(2 cm, 1 %), size diff < 2 %)."""
    C = np.concatenate([part_corners(p) for p in parts]); lo, hi = C.min(0), C.max(0); ac, asz = (lo + hi) / 2, hi - lo
    bc = np.asarray(b0["center"], float).ravel(); bs = np.asarray(b0["size"], float).ravel()
    if bc.shape != (3,) or bs.shape != (3,):
        return False
    return (float(np.max(np.abs(bc - ac))) < max(0.02, 0.01 * float(np.max(asz)))
            and float(np.max(np.abs(bs - asz) / np.maximum(asz, 0.1))) < 0.02)


def annotated_road_user(o, parts=None):
    """Road user whose single boxes[0] is not the conversion's axis-aligned parts envelope (R != I, or R = I but not the parts AABB):
    that box is an annotation and is kept (passthrough_annot). Road users therefore behave exactly as in v1."""
    b = o.get("boxes") or []
    if len(b) != 1 or not is_road_user(o.get("category")):
        return False
    if _rot(b[0]):
        return True
    parts = [p for p in (o.get("parts") or []) if _part_ok(p)] if parts is None else parts
    return bool(parts) and not is_parts_envelope(b[0], parts)


def eligible(o):
    """True if the object is recomputed from its parts (v2 inclusion rule, independent of the kind name)."""
    b = o.get("boxes") or []
    return (o.get("kind") not in ("human", "dynamic") and len(b) == 1 and _frame(b[0]) == -1
            and not annotated_road_user(o)
            and any(_part_ok(p) for p in (o.get("parts") or [])))


def obb_from_parts(parts, minarea_switch=MINAREA_SWITCH_DEFAULT):
    """-> center, size [L, W, H], yaw (rad, (-90, 90]), method, flags."""
    flags = []
    yaw = _voted_yaw(parts, flags)
    if yaw is None:
        yaw, _ = minarea_yaw(parts); method = "rule_allround"
    else:
        method = "rule"
        if minarea_switch is not None:
            gy, ga = minarea_yaw(parts)
            a0 = float(footprint_areas(parts, [yaw])[0])
            if a0 > float(minarea_switch) * ga:
                flags.append(f"minarea_from_{math.degrees(yaw):.1f}"); yaw = gy; method = "rule_minarea"
    c, s = _extent(parts, yaw)
    if s[1] > s[0]:
        yaw += math.pi / 2; c, s = _extent(parts, yaw)
    yaw = math.pi / 2 - ((math.pi / 2 - yaw) % math.pi)
    return c, np.maximum(s, 1e-4), yaw, method, flags


def obox(o, minarea_switch=MINAREA_SWITCH_DEFAULT):
    boxes = o.get("boxes") or []
    parts = [p for p in (o.get("parts") or []) if _part_ok(p)]
    if not boxes:
        return dict(center=None, size=None, R=None, yaw_deg=None, method="no_box", n_parts=len(parts), offaxis_deg=None, flags=[])
    b0 = boxes[0]
    if o.get("kind") in ("human", "dynamic") or len(boxes) > 1 or _frame(b0) != -1:
        return _keep(b0, "passthrough", len(parts), [])
    if annotated_road_user(o, parts):
        return _keep(b0, "passthrough_annot", len(parts), [])
    if not parts:
        person = bool(PERSON_RE.search(str(o.get("category") or "")))
        return _keep(b0, "person_default" if person else "no_parts", 0, [], 0.0 if person else None)
    c, s, yaw, method, flags = obb_from_parts(parts, minarea_switch)
    d = abs(math.degrees(yaw)) % 90.0
    return dict(center=[float(x) for x in c], size=[float(x) for x in s], R=_rz(yaw).tolist(), yaw_deg=float(math.degrees(yaw)),
                method=method, n_parts=len(parts), offaxis_deg=float(min(d, 90.0 - d)), flags=flags)


def oboxes_from_scene(scene, static_only=True, minarea_switch=MINAREA_SWITCH_DEFAULT):
    d = json.load(open(scene)) if isinstance(scene, str) else scene
    out = []
    for o in d.get("objects") or []:
        if static_only and o.get("kind") != "static" and not eligible(o):
            continue
        e = obox(o, minarea_switch); b = (o.get("boxes") or [None])[0]
        e.update(id=o.get("id"), category=o.get("category"), kind=o.get("kind"),
                 box0_center=None if b is None else [float(x) for x in np.asarray(b["center"], float).ravel()],
                 box0_size=None if b is None else [float(x) for x in np.asarray(b["size"], float).ravel()])
        out.append(e)
    return out


COLS = ["obj_id", "category", "kind", "n_parts", "method", "center_x", "center_y", "center_z", "L", "W", "H", "yaw_deg_mod180",
        "R_convention", "offaxis_deg", "offaxis_gt5", "box0_center", "box0_size", "flags"]


def rows_of(lst):
    f3 = lambda v: "" if v is None else ",".join(f"{x:.4f}" for x in v)
    for e in lst:
        c = e["center"] or [None] * 3; s = e["size"] or [None] * 3
        yield [e["id"], e["category"], e["kind"], e["n_parts"], e["method"]] + \
              ["" if x is None else f"{x:.4f}" for x in list(c) + list(s)] + \
              ["" if e["yaw_deg"] is None else f"{e['yaw_deg']:.3f}", "R=Rz(yaw)" if e["method"].startswith("rule") else "R=boxes[0].R",
               "" if e["offaxis_deg"] is None else f"{e['offaxis_deg']:.2f}", int((e["offaxis_deg"] or 0) > 5),
               f3(e["box0_center"]), f3(e["box0_size"]), ";".join(e["flags"])]


def _switch_arg(v):
    return None if str(v).lower() in ("off", "none", "0", "") else float(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True); ap.add_argument("--all", action="store_true")
    ap.add_argument("--minarea_switch", type=_switch_arg, default=MINAREA_SWITCH_DEFAULT,
                    help="ratio (default 1.05) or 'off'")
    a = ap.parse_args()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(COLS)
        w.writerows(rows_of(oboxes_from_scene(a.scene, static_only=not a.all, minarea_switch=a.minarea_switch)))
