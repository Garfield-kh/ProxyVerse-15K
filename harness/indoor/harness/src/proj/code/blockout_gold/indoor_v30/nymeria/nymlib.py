"""Nymeria helpers (indoor gold rev30, Nymeria prep): MPS trajectory / online calibration / semidense point loaders (cached npz),
Aria FisheyeRadTanThinPrism (Fisheye624) projection, preview_rgb (upright, 1408^2) <-> raw sensor orientation, pinhole undistortion maps.
World = MPS world (metres, gravity -z => z up)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import os, json, glob, numpy as np
from scipy.spatial.transform import Rotation as Rr, Slerp

P = (V2B_PROJ)
RAW = f"{P}/data/nymeria/raw"
WK = f"{P}/data/indoor_v30/nymeria_work"
SRC_FULL = 2880.0      # online-calibration params are for the full 2880^2 RGB sensor
PREV = 1408


def seq_dir(seq):
    return f"{RAW}/{seq}"


def meta(seq):
    return json.load(open(glob.glob(f"{seq_dir(seq)}/*_metadata.json")[0]))


def video_path(seq):
    return glob.glob(f"{seq_dir(seq)}/*_preview_rgb.mp4")[0]


def mps_dir(seq, rec="recording_head"):
    """unzip (once) the mps/slam folder into WK/raw/<seq>/<rec>/mps/slam"""
    out = f"{WK}/raw/{seq}"
    d = f"{out}/{rec}/mps/slam"
    if not os.path.exists(f"{d}/.ok"):
        z = glob.glob(f"{seq_dir(seq)}/*_{rec}.zip") or glob.glob(f"{WK}/dl/{seq}/*_{rec}.zip")
        os.makedirs(out, exist_ok=True)
        __import__("subprocess").run(["unzip", "-o", "-q", z[0], f"{rec}/mps/slam/*"], cwd=out)
        open(f"{d}/.ok", "w").write("ok")
    return d


def load_traj(seq, rec="recording_head"):
    d = mps_dir(seq, rec); c = f"{d}/traj_100hz.npz"
    if os.path.exists(c):
        z = np.load(c); return z["t"], z["T"]
    import pandas as pd
    df = pd.read_csv(f"{d}/closed_loop_trajectory.csv", usecols=["tracking_timestamp_us", "tx_world_device", "ty_world_device", "tz_world_device",
                                                                 "qx_world_device", "qy_world_device", "qz_world_device", "qw_world_device"])
    a = df.to_numpy(np.float64)
    t = a[:, 0] * 1e-6
    keep = np.r_[True, np.diff(np.floor(t * 100)) > 0]          # ~100 Hz
    a = a[keep]; t = t[keep]
    T = np.tile(np.eye(4), (len(a), 1, 1)); T[:, :3, :3] = Rr.from_quat(a[:, 4:8]).as_matrix(); T[:, :3, 3] = a[:, 1:4]
    np.savez_compressed(c, t=t, T=T)
    return t, T


_SL = {}


def pose_at(t_tr, T_tr, tq):
    tq = np.atleast_1d(np.asarray(tq, float)); tq = np.clip(tq, t_tr[0], t_tr[-1])
    k = (id(T_tr), len(t_tr))
    if k not in _SL:
        _SL[k] = Slerp(t_tr, Rr.from_matrix(T_tr[:, :3, :3]))
    sl = _SL[k]
    out = np.tile(np.eye(4), (len(tq), 1, 1)); out[:, :3, :3] = sl(tq).as_matrix()
    for k in range(3):
        out[:, k, 3] = np.interp(tq, t_tr, T_tr[:, k, 3])
    return out


def qT(d):
    w, (x, y, z) = d["UnitQuaternion"]
    T = np.eye(4); T[:3, :3] = Rr.from_quat([x, y, z, w]).as_matrix(); T[:3, 3] = d["Translation"]; return T


def load_calib(seq, rec="recording_head", label="camera-rgb"):
    d = mps_dir(seq, rec); c = f"{d}/calib_{label}.npz"
    if os.path.exists(c):
        z = np.load(c); return z["t"], z["params"], z["T_dc"]
    ts, ps, Ts = [], [], []
    with open(f"{d}/online_calibration.jsonl") as f:
        for i, l in enumerate(f):
            if i % 5:
                continue
            j = json.loads(l)
            for cc in j["CameraCalibrations"]:
                if cc["Label"] == label:
                    ts.append(j["tracking_timestamp_us"] * 1e-6); ps.append(cc["Projection"]["Params"]); Ts.append(qT(cc["T_Device_Camera"]))
    np.savez_compressed(c, t=np.array(ts), params=np.array(ps), T_dc=np.array(Ts))
    return np.array(ts), np.array(ps), np.array(Ts)


def calib_at(ct, cp, cT, t):
    i = int(np.clip(np.searchsorted(ct, t), 0, len(ct) - 1)); return cp[i], cT[i]


def load_points(seq, rec="recording_head", inv_std=0.001, dist_std=0.15):
    d = mps_dir(seq, rec); c = f"{d}/semidense_f.npz"
    if os.path.exists(c):
        return np.load(c)["P"]
    import pandas as pd
    df = pd.read_csv(f"{d}/semidense_points.csv.gz", usecols=["px_world", "py_world", "pz_world", "inv_dist_std", "dist_std"])
    a = df.to_numpy(np.float32)
    m = (a[:, 3] < inv_std) & (a[:, 4] < dist_std)
    Pw = a[m, :3]; np.savez_compressed(c, P=Pw, n_all=len(a))
    return Pw


def scaled_params(p, size=PREV):
    """projectaria rescale: f, cx, cy scale with (c+0.5)*s-0.5"""
    s = size / SRC_FULL; q = np.array(p, float).copy()
    q[0] *= s; q[1] = (q[1] + 0.5) * s - 0.5; q[2] = (q[2] + 0.5) * s - 0.5
    return q


def fisheye_project(p, X):
    """FisheyeRadTanThinPrism: X (N,3) in raw camera frame -> raw pixel (N,2), valid z>0"""
    f, cx, cy = p[0], p[1], p[2]; k = p[3:9]; p0, p1 = p[9], p[10]; s = p[11:15]
    z = np.maximum(X[:, 2], 1e-9); a = X[:, 0] / z; b = X[:, 1] / z
    r = np.sqrt(a * a + b * b); th = np.arctan(r)
    th2 = th * th; poly = 1.0; tp = th2
    for kk in k:
        poly = poly + kk * tp; tp = tp * th2
    thd = th * poly
    sc = np.where(r > 1e-9, thd / np.maximum(r, 1e-12), 1.0)
    xr = a * sc; yr = b * sc
    rd2 = xr * xr + yr * yr; rd4 = rd2 * rd2
    ux = xr + (2 * xr * xr + rd2) * p0 + 2 * xr * yr * p1 + s[0] * rd2 + s[1] * rd4
    uy = yr + 2 * xr * yr * p0 + (2 * yr * yr + rd2) * p1 + s[2] * rd2 + s[3] * rd4
    return np.stack([f * ux + cx, f * uy + cy], 1)


# preview is the raw image rotated to upright. ROT = "cw": preview(u,v) = (S-1-v_raw, u_raw); "ccw": (v_raw, S-1-u_raw)
def raw2prev(uv, rot, S=PREV):
    u, v = uv[:, 0], uv[:, 1]
    if rot == "cw":
        return np.stack([S - 1 - v, u], 1)
    if rot == "ccw":
        return np.stack([v, S - 1 - u], 1)
    return uv


def R_up2raw(rot):
    """3x3: point in upright camera frame -> raw camera frame. cw: x_up = -y_raw, y_up = x_raw."""
    if rot == "cw":
        return np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    if rot == "ccw":
        return np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    return np.eye(3)


def pinhole_maps(p_prev, rot, W=640, H=480, hfov=90.0):
    """remap maps from the upright pinhole (W x H, fx=fy, horizontal fov) into the preview image"""
    fx = (W / 2) / np.tan(np.radians(hfov / 2)); cx, cy = (W - 1) / 2, (H - 1) / 2
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    Xu = np.stack([(uu - cx) / fx, (vv - cy) / fx, np.ones_like(uu, float)], -1).reshape(-1, 3)
    Xr = Xu @ R_up2raw(rot).T
    uv = raw2prev(fisheye_project(p_prev, Xr), rot)
    K = [[fx, 0, cx], [0, fx, cy], [0, 0, 1]]
    return uv[:, 0].reshape(H, W).astype(np.float32), uv[:, 1].reshape(H, W).astype(np.float32), K


def cam_c2w(T_wd, T_dc, rot):
    """upright pinhole camera -> world"""
    M = np.eye(4); M[:3, :3] = R_up2raw(rot)
    return T_wd @ T_dc @ M
