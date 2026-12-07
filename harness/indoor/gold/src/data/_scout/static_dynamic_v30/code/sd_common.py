"""static_dynamic_v30 shared helpers (read-only access to upstream trees; no writes outside SD)."""
import json, os, math
import numpy as np, cv2

P = (__import__("os").environ['V2B_PROJ'])
SC = f"{P}/data/_scout"
SD = f"{SC}/static_dynamic_v30"
WALK = f"{SC}/walk_outdoor_pipeline"
SU = f"{SC}/walk_scaleup"
GOLD = f"{SC}/gold_outdoor_v2"
T_ROOTS = [r for r in os.environ.get("SD_T_ROOTS", "").split(":") if r] + [f"{SC}/sekai_v2b_trial", f"{SC}/gold_v2b_trial/video_new", f"{SU}/up"]   # SD_T_ROOTS: extra data roots (walk80_gold etc.)
GOLD_TAGS = ["empty", "sparse", "medium", "mira1", "mira2", "mira3", "pw1", "pw2", "pw3"]
DEV_TAGS = ["empty", "sparse", "medium", "mira1", "pw1", "mira3", "pw3"]
BATCH_TAGS = ["wbs1", "wbs2", "wbs4", "wbs5", "wbs6", "wbm1", "wbm2", "wbm3", "wbm4", "wbm5", "wbm6"]
SU_TAGS = ["wbx01", "wbx03", "wbx04", "wbx05", "wbx06", "wbx07", "wbx08", "wbx09", "wbx10", "wbx11", "wbx12", "wbx13", "wbx14"]

PERSON = {"person", "pedestrian", "rider"}
VEHICLE = {"car", "truck", "bus", "van", "motorcycle", "bicycle", "other_vehicle", "scooter", "tricycle"}
# Mapillary Vistas v1.2 ids (walk_common.MAPI)
MAPI_GROUND = {2, 7, 8, 9, 10, 11, 13, 14, 15, 23, 24, 29, 36, 41, 43}
MAPI_BLD = {17, 6, 3}          # building / wall / fence
MAPI_SKY = {27}
MAPI_VEG = {30}
GROUND_CATS = {"road", "sidewalk", "floor", "terrain", "grass", "parking", "ground", "crosswalk", "dirt", "gravel", "sand", "snow",
               "playingfield", "lawn", "pavement", "plaza", "pedestrian_area", "bike_lane", "service_lane", "curb", "curb_cut",
               "manhole", "catch_basin", "lane_marking", "platform", "stairs", "water"}
BLD_CATS = {"building", "wall", "house", "fence", "bridge", "canopy", "other_structure", "arcade", "tent", "roof"}


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def tag_of(sc):
    s = sc.get("seq", "")
    return s.split("skt-")[-1] if "skt-" in s else s


def t_root(tag):
    for r in T_ROOTS:
        if os.path.isdir(f"{r}/blockout/io/_staging/spatialvid_skt-{tag}"):
            return r
    return None


def mpu_of(sc):
    return float((sc.get("scale_ref") or {}).get("metres_per_unit") or 1.0)


def scene_path(tag, ver):
    if ver == "gold":
        p = f"{GOLD}/scenes/{tag}/final/scene.json"
    elif ver in ("r12", "r11", "r13"):
        p = f"{WALK}/out/{tag}/{ver}/scene.json"
        if not os.path.exists(p):
            p = f"{SU}/out/{tag}/{ver}/scene.json"
    else:
        p = f"{SD}/out/{tag}/{ver}/scene.json"
    return p if os.path.exists(p) else None


class Photo:
    """photo-side evidence: Mapillary seg / sky / dyn (preds.npz, 512x288) and staging depth (scene units, held-out frames missing)."""
    def __init__(self, tag):
        self.tag = tag; self.root = t_root(tag)
        self.st = f"{self.root}/blockout/io/_staging/spatialvid_skt-{tag}"; self.L = f"{self.st}/materials/labels"
        self.wk = f"{self.root}/labels/_shared/weak/_work/spatialvid/skt-{tag}"
        self.meta = json.load(open(f"{self.root}/labels/spatialvid/skt-{tag}/meta.json")); self.dsc = float(self.meta["depth_scale"])
        self._p = None

    @property
    def preds(self):
        if self._p is None:
            z = np.load(f"{self.wk}/preds.npz"); self._p = {k: z[k] for k in ("seg_mapi", "sky", "dyn")}
        return self._p

    def depth(self, g):
        p = f"{self.L}/depth/{g:05d}.png"
        if not os.path.exists(p):
            return None
        return cv2.imread(p, -1).astype(np.float32) * self.dsc


def cam(sc, g):
    f = sc["frames"][g]; return np.asarray(f["K"], float), np.asarray(f["c2w"], float)


def project(K, c2w, X, W, H, w=None, h=None):
    """X (n,3) world -> pixel at (w,h) resolution, z (camera depth)."""
    w = w or W; h = h or H
    R = c2w[:3, :3]; t = c2w[:3, 3]; Xc = (X - t) @ R; z = Xc[:, 2]; zz = np.where(z > 1e-9, z, 1.0)
    sx, sy = w / W, h / H
    u = (Xc[:, 0] / zz * K[0, 0] + K[0, 2] + .5) * sx - .5; v = (Xc[:, 1] / zz * K[1, 1] + K[1, 2] + .5) * sy - .5
    return u, v, z


def yaw_of(R):
    R = np.asarray(R, float); return math.atan2(R[1, 0], R[0, 0])


def tracks(sc, cats):
    out = []
    for o in sc["objects"]:
        if o.get("category") not in cats:
            continue
        bx = sorted([b for b in (o.get("boxes") or []) if b.get("frame", -1) is not None and b.get("frame", -1) >= 0], key=lambda b: b["frame"])
        if not bx:
            continue
        out.append((o, bx))
    return out
