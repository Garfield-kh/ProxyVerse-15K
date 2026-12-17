"""astra_lib.common - scene I/O, ground-height lookup, camera projection / rays, scene.json object builders.

Everything is distilled from the expert gold-standard scripts on dev/reserve driving scenes; the
source scene + script is named in each docstring.  Only numpy / scipy / cv2 are required.

Typical start:
    from astra_lib import common as C
    sc = C.Scene('.')                    # the scene work dir (cameras.json, newlabels/, ad_ref/, scene_auto.json)
    z = sc.ground_z([[x, y], ...])       # robust LiDAR ground height under xy
"""
import json, os, glob, functools
import numpy as np
from scipy.spatial import cKDTree

try:                                     # optional; nothing in the library requires it
    if os.environ.get("ASTRA_LIB_NO_SHAPELY"):
        raise ImportError
    import shapely  # noqa: F401
    HAVE_SHAPELY = True
except Exception:                        # pragma: no cover
    HAVE_SHAPELY = False

I3 = np.eye(3).tolist()
# Waymo lidar_segmentation ids (newlabels/points.npz lidar_seg; -1 = none).  nuScenes clips have no lidarseg (all -1).
WAYMO_SEG = dict(car=1, truck=2, bus=3, other_vehicle=4, motorcyclist=5, bicyclist=6, pedestrian=7, sign=8,
                 traffic_light=9, pole=10, cone=11, bicycle=12, motorcycle=13, building=14, vegetation=15,
                 trunk=16, curb=17, road=18, lane_marker=19, other_ground=20, walkable=21, sidewalk=22)
# Cityscapes ids used by newlabels/labels/seg/*.png and points_static_sem.npz 'sem'
CITY = dict(road=0, sidewalk=1, building=2, wall=3, fence=4, pole=5, traffic_light=6, traffic_sign=7,
            vegetation=8, terrain=9, sky=10, person=11, rider=12, car=13, truck=14, bus=15)
GROUND_CATS = {"road", "sidewalk", "curb", "ground", "terrain"}
PAINT_CATS = {"marking", "crosswalk"}


def _load_json(p):
    with open(p) as f:
        return json.load(f)


class Scene:
    """Lazy reader of one scene work dir (identical for DS and the expert).

    Attributes (loaded on first use): cams (cameras.json), frames {g: cam}, adref (ad_ref/adref.json), G (LiDAR ground
    points, ad_ref/ground.npz), P / seg (newlabels/points.npz, seg None when the clip has no lidarseg), static
    (points_static_sem.npz dict: xyz, sem, sem_frac), auto (scene_auto.json), merged / farbld / structure label layers.
    Source: the data-access headers every the expert script starts with (e.g. waymo_11392.. build_objects.py,
    nuscenes_scene-0847 scene_tools.py, nuscenes_scene-0982 build_scene.py)."""

    def __init__(self, work="."):
        self.work = os.path.abspath(work)
        self.key = os.path.basename(self.work.rstrip("/")) if os.path.basename(self.work) != "work" else \
            os.path.basename(os.path.dirname(self.work))

    def path(self, *a):
        return os.path.join(self.work, *a)

    # ---------- raw layers ----------
    @functools.cached_property
    def cams(self):
        return _load_json(self.path("cameras.json"))

    @functools.cached_property
    def frames(self):
        return {int(c["frame"]): c for c in self.cams["frames"]}

    @functools.cached_property
    def W(self):
        return int(self.cams["width"])

    @functools.cached_property
    def H(self):
        return int(self.cams["height"])

    @functools.cached_property
    def key_frames(self):
        import re
        fs = [int(re.findall(r"(\d+)", os.path.basename(p))[-1]) for p in glob.glob(self.path("frames", "*.jpg"))]
        return sorted(f for f in fs if f in self.frames) or sorted(self.frames)[::12]

    @functools.cached_property
    def adref(self):
        return _load_json(self.path("ad_ref", "adref.json"))

    @functools.cached_property
    def G(self):
        return np.load(self.path("ad_ref", "ground.npz"))["G"].astype(float)

    @functools.cached_property
    def gtree(self):
        return cKDTree(self.G[:, :2])

    @functools.cached_property
    def _pts(self):
        p = self.path("newlabels", "points.npz")
        if not os.path.exists(p):
            p = self.path("points.npz")
        d = np.load(p)
        P = d["P"].astype(np.float32)
        seg = d["lidar_seg"] if "lidar_seg" in d.files else None
        if seg is not None and (seg >= 0).sum() == 0:
            seg = None
        return P, seg

    @property
    def P(self):
        return self._pts[0]

    @property
    def seg(self):
        """Waymo lidar_seg per point of P, or None (nuScenes)."""
        return self._pts[1]

    @functools.cached_property
    def ptree(self):
        return cKDTree(self.P[:, :2])

    @functools.cached_property
    def static(self):
        p = self.path("newlabels", "points_static_sem.npz")
        if not os.path.exists(p):
            return None
        d = np.load(p)
        return dict(xyz=d["xyz"].astype(float), sem=d["sem"], sem_frac=d["sem_frac"].astype(float))

    @functools.cached_property
    def auto(self):
        return _load_json(self.path("scene_auto.json"))

    @functools.cached_property
    def merged(self):
        return _load_json(self.path("newlabels", "labels", "objects_merged.json"))["objects"]

    @functools.cached_property
    def farbld(self):
        p = self.path("newlabels", "labels", "objects_farbld_v2.json")
        return _load_json(p)["objects"] if os.path.exists(p) else []

    @functools.cached_property
    def structure(self):
        p = self.path("newlabels", "labels", "structure.json")
        return _load_json(p).get("entities", []) if os.path.exists(p) else []

    @property
    def dataset(self):
        return "waymo" if "waymo" in self.key else ("nuscenes" if "nuscenes" in self.key else self.auto.get("dataset", "?"))

    # ---------- derived ----------
    @functools.cached_property
    def cam_xyz(self):
        return np.array([np.array(self.frames[f]["c2w"], float)[:3, 3] for f in sorted(self.frames)])

    @functools.cached_property
    def camera_path_xy(self):
        cp = self.adref.get("camera_path_xy")
        return np.array(cp, float) if cp else self.cam_xyz[:, :2]

    def ground_z(self, xy, k=30):
        """Median z of the k nearest LiDAR ground points (ad_ref/ground.npz) under each xy -> (N,).
        Source: `ground()` / `gz()` in waymo_11392.. build_objects.py (k=30), waymo_6324.. refine_objects.py (k=60)."""
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        k = min(k, len(self.G))
        _, i = self.gtree.query(xy, k=k)
        return np.median(self.G[np.atleast_2d(i).reshape(len(xy), -1), 2], axis=1)

    def lidar_class(self, name):
        """Boolean mask over P for a Waymo lidar_seg class name (WAYMO_SEG) - all False when the clip has no lidarseg."""
        if self.seg is None:
            return np.zeros(len(self.P), bool)
        return self.seg == WAYMO_SEG[name]

    def static_class(self, names, min_frac=0.5):
        """Pseudo static points (points_static_sem.npz) of Cityscapes classes `names` with vote share >= min_frac -> (N,3).
        PSEUDO layer: use for hints / completion, mark results 'inferred'.  Source: nuscenes_scene-0847 fit_trees.py
        (sem==8 & sem_frac>.55)."""
        if self.static is None:
            return np.zeros((0, 3))
        ids = [CITY[n] for n in ([names] if isinstance(names, str) else names)]
        m = np.isin(self.static["sem"], ids) & (self.static["sem_frac"] >= min_frac)
        return self.static["xyz"][m]

    def nearest_cam_xy(self, xy):
        """xy of the camera-path sample closest to xy (used to orient facade normals away from the street)."""
        cp = self.camera_path_xy
        return cp[np.argmin(np.linalg.norm(cp - np.asarray(xy, float)[:2], axis=1))]

    # ---------- images ----------
    def seg_img(self, f):
        import cv2
        p = self.path("newlabels", "labels", "seg", f"{f:05d}.png")
        s = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
        return None if s is None else cv2.resize(s, (self.W, self.H), interpolation=cv2.INTER_NEAREST)

    def sensor_depth(self, f):
        """LiDAR depth image of frame f (metres, 0 = none) or None.  newlabels/sensor_depth/<g>.png uint16 x 0.001."""
        import cv2
        for p in (self.path("newlabels", "sensor_depth", f"{f:05d}.png"), self.path("newlabels", "sensor_depth", f"{f}.png")):
            d = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
            if d is not None:
                if d.shape[1] != self.W:
                    d = cv2.resize(d, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
                return d.astype(np.float32) * 0.001
        return None

    # ---------- cameras ----------
    def proj(self, f, X):
        """World points (N,3) -> pixels (N,2), camera depth (N,).  OpenCV axes (cameras.json c2w).
        Source: bestframes() in waymo_11392.. build_objects.py; DS shape_tools.proj."""
        c = self.frames[f]
        M = np.linalg.inv(np.array(c["c2w"], float))
        X = np.atleast_2d(np.asarray(X, float))
        Xc = X @ M[:3, :3].T + M[:3, 3]
        uv = Xc @ np.array(c["K"], float).T
        return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6), Xc[:, 2]

    def ray(self, f, u, v):
        """Camera centre and UN-normalised ray K^-1[u,v,1] rotated to world (so `centre + ray*d` is at camera depth d).
        Source: nuscenes_scene-0553 rebuild_buildings.py `ray()`."""
        c = self.frames[f]
        T = np.array(c["c2w"], float)
        return T[:3, 3], T[:3, :3] @ np.linalg.solve(np.array(c["K"], float), [u, v, 1.0])

    def atdepth(self, f, u, v, d):
        """World point seen at pixel (u,v) of frame f at camera depth d (m).
        Source: nuscenes_scene-0553 rebuild_buildings.py `atdepth(u,v,d)` (21 skyline towers)."""
        o, r = self.ray(f, u, v)
        return o + r * d

    def ray_plane(self, f, uv, origin, normal):
        """Intersection of the ray through pixel uv with the plane (origin, normal) -> xyz or None (behind camera).
        Source: waymo_3711.. round5.py `ray_plane()`."""
        o, r = self.ray(f, uv[0], uv[1])
        normal = np.asarray(normal, float)
        den = float(np.dot(r, normal))
        if abs(den) < 1e-9:
            return None
        t = float(np.dot(np.asarray(origin, float) - o, normal)) / den
        return None if t <= 0 else o + r * t

    def z_at_xy(self, f, u, v, xy):
        """Height where the ray of pixel (u,v) passes the vertical line through xy (photo top of a pole / tree).
        Source: DS shape_tools.z_at_xy (same geometry the expert used to read lamp / tower tops off photos)."""
        o, r = self.ray(f, u, v)
        d = r / np.linalg.norm(r)
        hd = np.hypot(d[0], d[1])
        if hd < 1e-6:
            return None
        t = np.dot(np.asarray(xy, float)[:2] - o[:2], d[:2] / hd) / hd
        return float(o[2] + t * d[2]) if t > 0 else None

    def frames_seeing(self, X, n=2, max_dist=120.0, step=4, margin=20):
        """Up to n frames (closest first) in which point X is inside the image - for logging photo evidence.
        Source: bestframes() in waymo_11392.. build_objects.py."""
        out = []
        for f in sorted(self.frames)[::step]:
            (uv,), (d,) = self.proj(f, [X])
            if 1.0 < d < max_dist and margin < uv[0] < self.W - margin and margin / 2 < uv[1] < self.H - margin / 2:
                out.append((d, f))
        return [f for _, f in sorted(out)[:n]]


# ------------------------------------------------------------------ object builders (FORMAT.md)
def yawR(a):
    """Rotation about z by yaw a (columns = box axes in world)."""
    c, s = np.cos(a), np.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def part(center, size, shape="box", R=None, axis=None, **kw):
    """One part {center,size,R,shape[,axis]}.  shape box|cyl|ell|cone|tray|cup (FORMAT.md).  cyl defaults to axis 2.
    Source: `part()` in waymo_11392.. build_objects.py / nuscenes_scene-0982 round5_edit.py."""
    p = dict(shape=shape, center=[float(x) for x in center], size=[float(x) for x in size],
             R=np.asarray(I3 if R is None else R, float).tolist())
    if shape == "cyl" or axis is not None:
        p["axis"] = int(2 if axis is None else axis)
    p.update(kw)
    return p


def envelope(parts):
    """Axis-aligned world envelope box {frame:-1,center,size,R} of a list of parts (|R| @ size/2 extents).
    Source: `obj()` / `envelope()` in waymo_11392.. build_objects.py, nuscenes_scene-0982 round5_edit.py."""
    lo, hi = [], []
    for p in parts:
        c = np.asarray(p["center"], float)
        e = np.abs(np.asarray(p.get("R", I3), float)) @ np.asarray(p["size"], float) / 2
        lo.append(c - e)
        hi.append(c + e)
    lo = np.min(lo, axis=0)
    hi = np.max(hi, axis=0)
    return dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=I3)


def obj(id, category, parts, provenance="fitted", kind="static", **extra):
    """Static object with parts; boxes[0] = envelope.  Source: `obj()` in waymo_11392.. build_objects.py."""
    o = dict(id=str(id), category=category, kind=kind, boxes=[envelope(parts)], parts=parts, provenance=provenance)
    o.update(extra)
    return o


def refresh_envelope(o):
    """Recompute boxes[0] after editing o['parts'] in place.  Source: nuscenes_scene-0982 round5_edit.py `envelope(o)`."""
    if o.get("parts"):
        o["boxes"] = [envelope(o["parts"])]
    return o


def box_obj(id, category, center, size, R=None, provenance="fitted", kind="static", **extra):
    """Object that IS one box (no parts; drawn by category template outdoors).  Source: waymo_6324.. refine_objects.py box()."""
    o = dict(id=str(id), category=category, kind=kind,
             boxes=[dict(frame=-1, center=[float(x) for x in center], size=[float(x) for x in size],
                         R=np.asarray(I3 if R is None else R, float).tolist())], provenance=provenance)
    o.update(extra)
    return o


def poly_obj(id, category, xy, z, thickness=0.12, height=None, provenance="fitted", **extra):
    """Poly surface / footprint {"poly":[[x,y,z]..], thickness, height?} (kind stuff).  z scalar or per-vertex.
    Source: `pol()` waymo_30779.. ground_build.py; `facade()` waymo_11392.. build_buildings.py."""
    xy = np.asarray(xy, float)[:, :2]
    z = np.broadcast_to(np.asarray(z, float), (len(xy),))
    o = dict(id=str(id), category=category, kind="stuff", poly=np.c_[xy, z].round(5).tolist(), thickness=float(thickness),
             provenance=provenance)
    if height is not None:
        o["height"] = float(height)
    o.update(extra)
    return o


def beam_R(a, b):
    """Rotation whose local z (column 2) points a->b; used for cylinders / bars between two points."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    w = b - a
    w = w / max(np.linalg.norm(w), 1e-9)
    u = np.cross([0.0, 0.0, 1.0], w)
    if np.linalg.norm(u) < 1e-6:
        u = np.array([1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    return np.column_stack([u, v, w])


def beam(a, b, d, shape="cyl", width=None):
    """Part spanning points a->b: cylinder of diameter d (shape 'cyl', axis 2 along a->b) or a bar of section d x width.
    Source: beam() waymo_6324.. refine_objects.py; cylinder_between() nuscenes_scene-0847 scene_tools.py; rod() waymo_9985.. build_objects.py."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    R = beam_R(a, b)
    if shape == "cyl":
        return part((a + b) / 2, [d, d, L], "cyl", R, axis=2)
    return part((a + b) / 2, [d, width or d, L], "box", R)


def obj_zrange(o):
    """(bottom, top) world z of an object (parts if present else boxes[0]; poly: base .. base+height)."""
    if "poly" in o:
        p = np.asarray(o["poly"], float)
        return float(p[:, 2].min()), float(p[:, 2].max() + o.get("height", 0.0))
    bs = o.get("parts") or o.get("boxes")[:1]
    lo, hi = [], []
    for p in bs:
        c = np.asarray(p["center"], float)
        e = np.abs(np.asarray(p.get("R", I3), float)) @ np.asarray(p["size"], float) / 2
        lo.append(c[2] - e[2]); hi.append(c[2] + e[2])
    return float(min(lo)), float(max(hi))


def obj_xy(o):
    if "poly" in o:
        return np.asarray(o["poly"], float)[:, :2].mean(0)
    return np.asarray(o["boxes"][0]["center"], float)[:2]


def save_scene(S, path="scene.json"):
    """json.dump with numpy-safe default (numpy scalars otherwise break blk).  Source: DS SNIPPETS S0 / the expert round scripts."""
    def _d(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        return float(x)
    with open(path, "w") as f:
        json.dump(S, f, default=_d)


def compose_scene(auto, new_objects, drop):
    """Copy of scene_auto with objects for which drop(o) is True replaced by new_objects (dynamic/human always kept).
    Keeps frames and every top-level key (FORMAT.md)."""
    import copy
    S = {k: v for k, v in auto.items() if k != "objects"}
    keep = [copy.deepcopy(o) for o in auto["objects"] if o.get("kind") in ("dynamic", "human") or not drop(o)]
    S["objects"] = keep + list(new_objects)
    return S
