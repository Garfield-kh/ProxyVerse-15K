"""GT-refinement harness, core: dataset adapters (sensor evidence), CPU Blender depth/id passes, metrics, geometry.

Dataset adapter contract (one class per dataset, see ADAPTERS):
  sc                     scene dict (the version being refined)
  points()               (N,3) world laser/sensor points, fused over the sequence (evidence for add/refit)
  views()                [(depth HxW m, K 3x3, c2w 4x4)]  sparse depth views for free-space carving
  floor_z                float, floor height (z-up world)
  gt_depth(f, w, h)      (h,w) sensor depth in camera z for scene frame f at render size (0 = no evidence)
  rgb(f)                 BGR full-res frame
  frame_sets()           dict diag / referee / test frame index lists (disjoint)
CA-1M: laser (Faro scan rendered per camera, gt/depth.png). ScanNet++: plug a ScanNetPPAdapter with the laser
mesh points (data/_unused/gt_blockout/scannetpp/<seq>/_cache/points.npz) z-buffered per frame (geo_qa.Evidence does it).
"""
import json, os, subprocess, sys, tempfile, time, uuid
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

P = (__import__("os").environ['V2B_PROJ'])
SCRIPTS = f"{P}/code/common/scripts"
sys.path.insert(0, SCRIPTS)
BL = os.environ.get("PV_BLENDER_ENV", "")  # prefix of an environment whose bin/python has bpy
TORCH_PY = os.environ.get("PV_PY_MAIN", sys.executable)
WORK = os.environ.get("HG_WORK", f"{P}/archive/results_v14/gt_harness_v33")
MIN_SIZE = 0.12          # render_scene / render_passes indoor cut (non-stuff objects smaller than this are not drawn)


# ------------------------------------------------------------------ dataset adapters
class CA1MAdapter:
    ds = "ca1m"

    def __init__(self, seq, scene_name="scene.json"):
        import ca1m_shape as CS
        from eval_gtq import DepthSrc
        self.seq = seq
        self.D = f"{P}/data/_unused/gt_blockout/ca1m/{seq}"
        self.raw = f"{P}/data/ca1m/val/x/{seq}"
        self.sc = json.load(open(f"{self.D}/{scene_name}"))
        self.src = DepthSrc("ca1m", self.D, self.sc)
        self.frames_raw = [os.path.normpath(os.path.join(self.D, fr["image"])).replace(".wide/image.png", "")
                           for fr in self.sc["frames"]]
        self.cache = f"{WORK}/{seq}/cache"; os.makedirs(self.cache, exist_ok=True)
        self._P = None; self._V = None; self._gd = {}
        self._CS = CS
        fl = next(o for o in self.sc["objects"] if o["id"] == "floor")
        b = fl["boxes"][0]; self.floor_z = float(b["center"][2] + b["size"][2] / 2)

    def points(self):
        if self._P is None:
            p = f"{self.cache}/points_toolframes.npz"
            if os.path.exists(p):
                self._P = np.load(p)["P"]
            else:
                from conv_ca1m import fused_points
                self._P = fused_points(self.tool_frames(), step=5).astype(np.float32)
                np.savez_compressed(p, P=self._P)
        return self._P

    def views(self):
        if self._V is None:
            self._V = self._CS.load_views(self.tool_frames(), step=4)
        return self._V

    def tool_frames(self):
        """Raw frames whose laser depth the tools may use: everything except referee / test frames."""
        fs = self.frame_sets(); held = set(fs["referee"]) | set(fs["test"])
        return [t for k, t in enumerate(self.frames_raw) if k not in held]

    def gt_depth(self, f, w, h):
        k = (f, w, h)
        if k not in self._gd:
            self._gd[k] = self.src.get(f, w, h)
        return self._gd[k]

    def rgb(self, f):
        return cv2.imread(os.path.normpath(os.path.join(self.D, self.sc["frames"][f]["image"])))

    check_name = "ARKit LiDAR"

    def check_depth(self, f, w, h):
        """Independent check: the iPad's onboard LiDAR depth (<t>.wide/depth.png), z-buffered into the RGB camera.
        Never used by tools or referee (they use the Faro laser only)."""
        from eval_gtq import zbuffer
        fr = self.sc["frames"][f]
        wide = os.path.dirname(os.path.normpath(os.path.join(self.D, fr["image"])))
        d = cv2.imread(f"{wide}/depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        kd = np.array(json.load(open(f"{wide}/depth/K.json"))); k = np.array(fr["K"]); s = w / self.sc["width"]
        v, u = np.nonzero(d > .1)
        uv = np.c_[(k[0, 0] * (u - kd[0, 2]) / kd[0, 0] + k[0, 2] + .5) * s, (k[1, 1] * (v - kd[1, 2]) / kd[1, 1] + k[1, 2] + .5) * s]
        return zbuffer(uv, d[v, u], w, h)

    def frame_sets(self):
        n = len(self.sc["frames"])
        return dict(diag=list(range(0, n, 8)), referee=list(range(4, n, 8)), test=list(range(2, n, 4)),
                    audit=list(range(2, n, 8)), final_test=list(range(6, n, 8)),
                    std=list(range(0, n, 4)))     # std = the frame set of archive/results_v12/gt_quality/ca1m_v2


class _Lazy(dict):
    """Adapters are imported on first use (each lives in its own module)."""
    MODS = {"arkitscenes": ("arkit_adapter", "ARKitAdapter"), "scannetpp": ("scannetpp_adapter", "ScanNetPPAdapter"),
            "nuscenes": ("lidar_adapter", "NuScenesAdapter"), "waymo": ("lidar_adapter", "WaymoAdapter"),
            "kitti360": ("lidar_adapter", "Kitti360Adapter"), "oxspires": ("static_map_adapter", "OxSpiresAdapter"),
            "rellis3d": ("lidar_adapter", "RellisAdapter"), "av2": ("lidar_adapter", "Av2Adapter"),
            "av2v2": ("lidar_adapter", "Av2V2Adapter")}

    def __missing__(self, k):
        import importlib
        m, c = self.MODS[k]
        v = getattr(importlib.import_module(m), c); self[k] = v
        return v


ADAPTERS = _Lazy(ca1m=CA1MAdapter)
CA1MAdapter.desc = ("an indoor home captured by an iPad video; a static laser scanner (Faro) gives metric sensor depth for "
                    "every frame and 3-D annotated object boxes exist")
CA1MAdapter.outdoor = False


# ------------------------------------------------------------------ rendering (render_passes.py, CPU Cycles)
import threading
_TW = {"proc": None, "lock": threading.Lock()}


def _torch_render(sp, tmp, scale, frames):
    """Send one request to the persistent GPU render worker (started lazily); False on any failure."""
    with _TW["lock"]:
        p = _TW["proc"]
        if p is None or p.poll() is not None:
            gl = [g for g in os.environ.get("HG_TORCH_GPUS", "0,1,2,3,4,5,6,7").split(",") if g.strip()]
            e = dict(os.environ, CUDA_VISIBLE_DEVICES=gl[os.getpid() % len(gl)], OMP_NUM_THREADS="2")
            p = _TW["proc"] = subprocess.Popen([TORCH_PY, f"{SCRIPTS}/gpu_render.py", "--serve"], stdin=subprocess.PIPE,
                                               stdout=subprocess.PIPE, stderr=open(f"{(os.environ.get('PV_LOCAL_DIR') or '/tmp')}/hg_torch_{os.getpid()}.log", "a"),
                                               text=True, env=e)
        try:
            p.stdin.write(json.dumps(dict(scene=sp, out=tmp, scale=scale, frames=list(frames))) + "\n"); p.stdin.flush()
            r = p.stdout.readline().strip()
        except Exception as ex:
            r = f"err {ex}"
        if r != "ok":
            print(f"[render] torch backend failed: {r[:300]} -- falling back to Blender", flush=True)
            return False
        return True


def render_passes(sc, frames, scale, nproc=12, threads=8, tag="r"):
    """{frame: (depth, idx)} for scene dict sc. idx = 1 + index into sc['objects'] (0 = nothing)."""
    frames = sorted(set(int(f) for f in frames))
    if not frames:
        return {}
    tmp = tempfile.mkdtemp(prefix=f"hg_{tag}_", dir="/tmp")
    sp = f"{tmp}/scene.json"
    json.dump(sc, open(sp, "w"))
    if os.environ.get("HG_RENDERER", "torch") == "torch":
        # GPU rasteriser (code/common/scripts/gpu_render.py --serve): same geometry/contract as Blender, no CPU render.
        # One persistent worker per harness process on a GPU from HG_TORCH_GPUS (default 0-7, picked by pid).
        if _torch_render(sp, tmp, scale, frames) and all(os.path.exists(f"{tmp}/{f:04d}.npz") for f in frames):
            out = {}
            for f in frames:
                z = np.load(f"{tmp}/{f:04d}.npz"); out[f] = (np.abs(z["depth"]), z["idx"])
            subprocess.run(["rm", "-rf", tmp])
            return out
    nproc = max(1, min(nproc, (len(frames) + 3) // 4))
    chunks = [frames[i::nproc] for i in range(nproc)]
    threads = int(os.environ.get("HG_RENDER_THREADS", threads))
    if threads < 1:
        raise ValueError("HG_RENDER_THREADS must be positive")
    env = dict(os.environ, LD_LIBRARY_PATH=f"{BL}/lib")
    # Each Blender worker has its own process. Avoid a second independent pool
    # from NumPy/BLAS multiplying the explicit Cycles thread budget.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    # HG_GPUS="2,3": render the chunks on these GPUs (Cycles CUDA, round robin) instead of the CPU. Only used on
    # machines without the large VLM server; each Blender process needs ~1-2 GB.
    gpus = [g for g in os.environ.get("HG_GPUS", "").split(",") if g.strip()]
    procs = []
    for k, ch in enumerate(chunks):
        lg = open(f"{tmp}/log{k}.txt", "w")
        cmd = [f"{BL}/bin/python", f"{SCRIPTS}/render_passes.py", "--scene", sp, "--out", tmp,
               "--scale", str(scale), "--frames", ",".join(map(str, ch)), "--mode", "L1", "--threads", str(threads)]
        e = env
        if gpus:
            cmd.append("--gpu"); e = dict(env, CUDA_VISIBLE_DEVICES=gpus[k % len(gpus)],
                                          CUDA_CACHE_PATH=(os.environ["PV_WORK"] + '/.cuda_cache'))
        procs.append(subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT, env=e))
    for p in procs:
        p.wait()
    miss = [f for f in frames if not os.path.exists(f"{tmp}/{f:04d}.npz")]
    if miss:  # e.g. GPU out of memory when the cards are shared: re-render the missing frames once on the CPU
        with open(f"{tmp}/log_retry.txt", "w") as lg:
            subprocess.run([f"{BL}/bin/python", f"{SCRIPTS}/render_passes.py", "--scene", sp, "--out", tmp, "--scale", str(scale),
                            "--frames", ",".join(map(str, miss)), "--mode", "L1", "--threads", str(max(threads, 8))],
                           stdout=lg, stderr=subprocess.STDOUT, env=env)
    out = {}
    for f in frames:
        fp = f"{tmp}/{f:04d}.npz"
        if not os.path.exists(fp):
            raise RuntimeError(f"render failed frame {f}: see {tmp}")
        z = np.load(fp); out[f] = (np.abs(z["depth"]), z["idx"])
    subprocess.run(["rm", "-rf", tmp])
    return out


def render_size(sc, scale):
    return round(sc["width"] * scale), round(sc["height"] * scale)


# ------------------------------------------------------------------ metrics
def frame_stats(dep, idx, gd, mask=None):
    """Sums for AbsRel (plain, as ca1m_v2_eval: |dz|/z over pixels with evidence and geometry) and
    err_c (clipped |dz|/z, holes = 1, over all pixels with evidence)."""
    ev = gd > 0.1
    if mask is not None:
        ev = ev & mask
    both = ev & (idx > 0) & (dep > 0)
    r = np.abs(dep[both] - gd[both]) / gd[both]
    hole = ev & ~((idx > 0) & (dep > 0))
    return np.array([r.sum(), both.sum(), np.minimum(r, 1).sum() + hole.sum(), ev.sum(), hole.sum()], np.float64)


def summarize(s):
    return dict(absrel=round(s[0] / max(s[1], 1), 5), err_c=round(s[2] / max(s[3], 1), 5),
                hole=round(s[4] / max(s[3], 1), 5), n_ev=int(s[3]))


def unproject(dep, fr, scale, mask):
    """World points of pixels `mask` at depth dep (render size) for scene frame dict fr."""
    v, u = np.nonzero(mask); z = dep[v, u]
    K = np.array(fr["K"]); T = np.array(fr["c2w"])
    uf = (u + 0.5) / scale - 0.5; vf = (v + 0.5) / scale - 0.5
    Xc = np.stack([(uf - K[0, 2]) / K[0, 0] * z, (vf - K[1, 2]) / K[1, 1] * z, z], 1)
    return Xc @ T[:3, :3].T + T[:3, 3], v, u


def project_pts(X, fr, scale):
    K = np.array(fr["K"]); T = np.array(fr["c2w"])
    Xc = (X - T[:3, 3]) @ T[:3, :3]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (K[0, 0] * Xc[:, 0] / z + K[0, 2] + 0.5) * scale
        v = (K[1, 1] * Xc[:, 1] / z + K[1, 2] + 0.5) * scale
    return u, v, z


# ------------------------------------------------------------------ geometry helpers
def obj_boxes(o):
    """World boxes that make up the rendered geometry of o (parts if present, else its box)."""
    if o.get("parts"):
        return o["parts"]
    return [o["boxes"][0]] if o.get("boxes") else []      # poly surfaces (outdoor ground) have no boxes


def box_corners(b):
    R = np.array(b["R"]); h = np.array(b["size"]) / 2
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    return c @ R.T + np.array(b["center"])


def obj_aabb(o):
    if not obj_boxes(o) and "poly" in o:     # v3.3: poly surfaces / extruded buildings (outdoor) -- indoor never got here
        V = np.array(o["poly"], float); h = float(o.get("height", 0) or 0); t = float(o.get("thickness", 0.02 if not h else 0) or 0)
        return np.array([V[:, 0].min(), V[:, 1].min(), V[:, 2].min() - t]), np.array([V[:, 0].max(), V[:, 1].max(), V[:, 2].max() + h])
    C = np.concatenate([box_corners(b) for b in obj_boxes(o)])
    return C.min(0), C.max(0)


def inside_box(X, b, pad=0.0):
    l = (X - np.array(b["center"])) @ np.array(b["R"])
    return np.all(np.abs(l) <= np.array(b["size"]) / 2 + pad, 1)


def inside_obj(X, o, pad=0.0):
    m = np.zeros(len(X), bool)
    for b in obj_boxes(o):
        m |= inside_box(X, b, pad)
    return m


def aabb_overlap(a, b, pad=0.0):
    return bool(np.all(a[0] - pad <= b[1]) and np.all(b[0] - pad <= a[1]))


def in_aabb(X, lo, hi, pad=0.0):
    return np.all((X >= lo - pad) & (X <= hi + pad), 1)


def rendered(o):
    if not o.get("boxes") and "poly" not in o:
        return False
    return o["kind"] == "stuff" or "poly" in o or max(o["boxes"][0]["size"]) >= MIN_SIZE


def visible_frames(sc, frames, lo, hi, scale):
    """Frames whose image the AABB [lo,hi] projects into (corner/centre test, conservative)."""
    W, H = render_size(sc, scale)
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])] + [(lo + hi) / 2])
    out = []
    for f in frames:
        u, v, z = project_pts(C, sc["frames"][f], scale)
        if (z > 0.05).sum() == 0:
            continue
        if (z <= 0.05).any():           # straddles the camera plane: keep (conservative)
            out.append(f); continue
        if u.max() >= 0 and u.min() < W and v.max() >= 0 and v.min() < H:
            out.append(f)
    return out


def obj_label(o):
    return f"{o['category']}|{str(o['id'])[:8]}"


def jdump(x, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(x, open(p, "w"), ensure_ascii=False, indent=1)
