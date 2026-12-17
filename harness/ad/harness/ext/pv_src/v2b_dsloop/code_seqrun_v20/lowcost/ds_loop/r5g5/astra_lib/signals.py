"""astra_lib.signals - traffic-light heads sized from semantic points, mast arms (booms) with hanging heads.

    L = light_points(sc)                                   # Waymo LiDAR class 9, else pseudo static traffic_light points
    poles, rep = attach_signal_heads(sc, poles, L)         # narrow head boxes on the pole they belong to
    poles, rep2 = overhead_signals(sc, poles, L)           # head clusters out over the road -> boom from a pole + head
    add_mast_arm(pole, end_xyz, basis='photo frames 0/98') # boom to a measured end point, heads hanging at t=.45/.9
"""
import numpy as np
from scipy import ndimage

from .common import part, refresh_envelope, beam, WAYMO_SEG
from .pole import pole_xy_top


def light_points(sc, min_frac=0.5):
    """Traffic-light points: Waymo LiDAR class 9; nuScenes: pseudo static points of class traffic_light (inferred)."""
    if sc.seg is not None:
        return sc.P[sc.seg == WAYMO_SEG["traffic_light"]].astype(float), "lidar"
    return sc.static_class("traffic_light", min_frac), "pseudo"


def head_box(Q, w=(0.22, 0.40), depth=0.30, h=(0.70, 1.20)):
    """Head part from points: centre = mid of the 5-95 % range, width clamped to w, depth fixed, height clamped to h.
    Never a broad fitted cuboid.  Source: F2 waymo_11392.. build_objects.py."""
    lo = np.quantile(Q, 0.05, axis=0); hi = np.quantile(Q, 0.95, axis=0)
    ext = hi[:2] - lo[:2]
    return part((lo + hi) / 2, [float(np.clip(ext.max(), *w)), depth, float(np.clip(hi[2] - lo[2], *h))])


def cluster_points(Q, link=0.5, min_pts=5):
    """xy-z connected clusters of points at `link` m voxels -> list of (N_i,3) arrays."""
    if len(Q) < min_pts:
        return []
    vox = np.floor(Q / link).astype(int); lo = vox.min(0); v = vox - lo; shp = v.max(0) + 1
    if np.prod(shp.astype(float)) > 2e8:
        return [Q]
    occ = np.zeros(shp, bool); occ[v[:, 0], v[:, 1], v[:, 2]] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    return [Q[pl == k] for k in range(1, n + 1) if (pl == k).sum() >= min_pts]


def attach_signal_heads(sc, poles, L=None, r=1.2, min_pts=5, link=0.5):
    """Every traffic-light point cluster (cluster_points, link m) whose centre is within r m of a pole cylinder gets a
    narrow head box (head_box) on THAT pole entity (several heads per pole allowed); the pole becomes 'traffic light'.
    Returns (poles, report).  Source: F2 waymo_11392.. build_objects.py (heads from LiDAR class 9 points near supported
    pole clusters, 'never broad fitted cuboids')."""
    if L is None:
        L, _ = light_points(sc)
    rep = []
    cyl = [p for p in poles if any(q.get("shape") == "cyl" for q in p["parts"])]
    if len(L) == 0 or not cyl:
        return poles, rep
    pxy = np.array([pole_xy_top(p)[0] for p in cyl])
    for Q in cluster_points(L, link, min_pts):
        c = np.median(Q, axis=0)
        d = np.linalg.norm(pxy - c[:2], axis=1); j = int(np.argmin(d))
        if d[j] > r:
            continue
        hp = head_box(Q)
        cyl[j]["parts"] = list(cyl[j]["parts"]) + [hp]
        cyl[j]["category"] = "traffic light"
        cyl[j]["provenance"] = str(cyl[j].get("provenance", "")) + f"; signal head from {len(Q)} traffic-light points"
        refresh_envelope(cyl[j])
        rep.append(dict(pole=cyl[j]["id"], n_pts=int(len(Q)), head_center=np.round(hp["center"], 2).tolist(), head_size=hp["size"]))
    return poles, rep


def add_mast_arm(o, end, basis, heads_t=(0.45, 0.9), head=(0.36, 0.35, 1.1), hang=0.55, arm_d=0.15, start_below=1.0,
                 head_parts=None):
    """Signal boom from (pole top - start_below) to the measured end point `end` (xyz read from LiDAR or photos; log in
    basis), heads hanging `hang` m below the boom at fractions heads_t (or explicit head_parts).  IN PLACE.
    Source: F4 waymo_6324.. refine_objects.py (top-1 -> end, .18 boom, heads .36x.35x1.1 at t=.45/.9 - .55),
    F6 nuscenes_scene-0982 round5_edit.py (pole 4.8 m + arm + head .55x.32x.45 at the LiDAR head cluster)."""
    xy, foot, top = pole_xy_top(o)
    a = np.r_[xy, top - start_below]; e = np.asarray(end, float)
    parts = [beam(a, e, arm_d)]
    if head_parts is None:
        d = e[:2] - a[:2]; yaw = np.arctan2(d[1], d[0]); c, s = np.cos(yaw), np.sin(yaw); R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        for t in heads_t:
            p = a * (1 - t) + e * t; p[2] -= hang
            parts.append(part(p, head, "box", R))
    else:
        parts += list(head_parts)
    o["parts"] = list(o["parts"]) + parts
    o["category"] = "traffic light"
    o["provenance"] = str(o.get("provenance", "")) + f"; mast arm to {np.round(e, 2).tolist()}: {basis}"
    refresh_envelope(o)
    return o


def overhead_signals(sc, poles, L=None, attach_r=1.2, max_reach=12.0, min_pts=8, min_height=3.5):
    """Traffic-light point clusters hanging away from any pole (> attach_r m) but within max_reach m of a pole and
    >= min_height above ground -> boom from that pole to the cluster and a head box sized from the cluster.
    Returns (poles, report).  Evidence = the cluster itself (LiDAR on Waymo; pseudo points on nuScenes -> confirm on
    photos).  Source: nuscenes_scene-0982 round5_edit.py ('LiDAR head cluster (-21.2,-49,4.45), pole (-18.9,-53.3)')."""
    if L is None:
        L, _ = light_points(sc)
    rep = []
    if len(L) == 0 or not poles:
        return poles, rep
    cyl = [p for p in poles if any(q.get("shape") == "cyl" for q in p["parts"])]
    if not cyl:
        return poles, rep
    info = [pole_xy_top(p) for p in cyl]
    pxy = np.array([i[0] for i in info])
    for Q in cluster_points(L, 0.5, min_pts):
        c = np.median(Q, axis=0)
        dd = np.linalg.norm(pxy - c[:2], axis=1); j = int(np.argmin(dd))
        if dd[j] <= attach_r or dd[j] > max_reach:
            continue
        g = float(sc.ground_z(c[None, :2])[0])
        if c[2] - g < min_height:
            continue
        hp = head_box(Q, w=(0.3, 0.6), depth=0.32, h=(0.35, 1.2))
        end = np.r_[c[:2], np.quantile(Q[:, 2], 0.95) + 0.15]
        add_mast_arm(cyl[j], end, f"{len(Q)} traffic-light points at {np.round(c, 1).tolist()}", head_parts=[hp])
        rep.append(dict(pole=cyl[j]["id"], cluster_xyz=np.round(c, 2).tolist(), n_pts=int(len(Q)), reach=float(dd[j])))
    return poles, rep
