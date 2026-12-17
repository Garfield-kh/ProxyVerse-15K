"""road45 common (physai #45 road layer): data access for one physai segment.
All inputs are dataset measurements or existing pseudo-labels of the pipeline:
  raw/<K>/lidar/*.npz        per-frame motion-compensated LiDAR in the world frame (xyz, intensity u8)   [GT sensor]
  labels/_seqrun/physai/<seq>/seg/*.png   front-camera semantic segmentation (cityscapes ids)       [pseudo-label]
  labels/_seqrun/physai/<seq>/cameras.json  K (1920x998 pinhole after undistortion) + c2w            [GT pose]
  $PV_CAM_HEIGHT (json)      camera height above the rig ground plane per sequence (from the dataset calibration)
No gold scene is read anywhere in road45."""
import json, os, glob
import numpy as np

PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
R45 = f"{PP}/road45"
ROAD, SIDEWALK, BUILDING, WALL, FENCE, POLE, VEG, TERRAIN, SKY = 0, 1, 2, 3, 4, 5, 8, 9, 10
CELL = 0.5


def seq_of(key):
    return key.split("_", 1)[1] if key.startswith("physai_") else key


def cams(seq):
    cj = json.load(open(f"{PP}/labels/_seqrun/physai/{seq}/cameras.json"))
    K = np.array([c["K"] for c in cj], float); C = np.array([c["c2w"] for c in cj], float)
    return K, C


def _cam_height_file():
    p = os.environ.get("PV_CAM_HEIGHT")
    if not p or not os.path.isfile(p):
        raise SystemExit("PV_CAM_HEIGHT must name a JSON file {sequence: front-wide camera height in m}, built from your own copy of the PhysicalAI-AV calibration (see ad/README.md)")
    return p


def cam_height(seq):
    return float(json.load(open(_cam_height_file()))[seq])


def ego_track(seq):
    """rig ground point per frame = camera centre minus calibrated camera height (rig z=0 on the ground plane)."""
    _, C = cams(seq); p = C[:, :3, 3].copy(); p[:, 2] -= cam_height(seq); return p


def smooth_ref(xy, step=1.0, sigma_m=15.0, extend_m=80.0):
    """reference curve: ego xy resampled by arc length, Gaussian-smoothed (sigma in metres), extended straight ahead/behind
    by extend_m along the end headings (the front camera sees the road ahead of the last pose)."""
    from scipy.ndimage import gaussian_filter1d
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-3]; xy, d = xy[keep], d[keep]
    if d[-1] < 2 * step:
        return None
    s = np.arange(0, d[-1], step); r = np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])]
    sg = max(sigma_m / step, 1.0)
    r = np.c_[gaussian_filter1d(r[:, 0], sg, mode="nearest"), gaussian_filter1d(r[:, 1], sg, mode="nearest")]
    t0 = r[min(5, len(r) - 1)] - r[0]; t0 /= np.linalg.norm(t0) + 1e-9
    t1 = r[-1] - r[max(-6, -len(r))]; t1 /= np.linalg.norm(t1) + 1e-9
    nb = int(extend_m / step); pre = r[0] - t0 * step * np.arange(nb, 0, -1)[:, None]; post = r[-1] + t1 * step * np.arange(1, nb + 1)[:, None]
    r = np.r_[pre, r, post]
    tg = np.gradient(r, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
    nrm = np.c_[-tg[:, 1], tg[:, 0]]   # left normal
    s = (np.arange(len(r)) - nb) * step
    return dict(xy=r, tan=tg, nrm=nrm, s=s, n_pre=nb, n_post=nb)


def load_points(K, frames_step=2, rmax=120.0, with_labels=True):
    """all LiDAR points of every `frames_step`-th frame (world xyz, intensity, front-camera seg label or 255)."""
    import cv2
    seq = seq_of(K); Kc, C = cams(seq)
    fl = sorted(glob.glob(f"{PP}/raw/{K}/lidar/*.npz"))
    meta = json.load(open(f"{PP}/labels/_seqrun/physai/{seq}/meta.json")); IW, IH = float(meta["W"]), float(meta["H"])
    X, I, L, F = [], [], [], []
    for fi, f in enumerate(fl):
        if fi % frames_step: continue
        z = np.load(f); xyz = z["xyz"].astype(np.float64); it = z["inten"]
        c = C[fi]; r = np.linalg.norm(xyz[:, :2] - c[:2, 3], axis=1); m = r < rmax; xyz, it = xyz[m], it[m]
        lab = np.full(len(xyz), 255, np.uint8)
        if with_labels:
            sp = f"{PP}/labels/_seqrun/physai/{seq}/seg/{fi:05d}.png"
            if os.path.exists(sp):
                seg = cv2.imread(sp, cv2.IMREAD_UNCHANGED); h, w = seg.shape[:2]
                w2c = np.linalg.inv(c); pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]; ok = pc[:, 2] > 0.5
                sx = w / IW; sy = h / IH
                u = (Kc[fi][0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-3) + Kc[fi][0, 2]) * sx
                v = (Kc[fi][1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-3) + Kc[fi][1, 2]) * sy
                ok &= (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
                lab[ok] = seg[v[ok].astype(int), u[ok].astype(int)]
        X.append(xyz.astype(np.float32)); I.append(it); L.append(lab); F.append(np.full(len(xyz), fi, np.int16))
    return np.concatenate(X), np.concatenate(I), np.concatenate(L), np.concatenate(F)


def grid_of(xy, lo, cell=CELL):
    return np.floor((xy - lo) / cell).astype(np.int64)
