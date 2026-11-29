"""Argoverse 2 (sensor dataset) adapter, camera ring_front_center (20 Hz, 1550x2048 portrait, radial distortion k1 k2 k3).
Data root: --av2_root or env AV2_ROOT = the directory that holds the split folders val/ (and train/, test/) with <log uuid>/ inside.
Frames: every 2nd image (10 Hz); undistorted with (k1, k2, 0, 0, k3) and the same K; centre crop of height round(W*9/16) around cy
(the 16:9 band), resized to 1024x576 (INTER_AREA, JPEG q95); K: cy shifted by the crop offset, then scaled by 1024/W.
c2w: city_SE3_egovehicle interpolated to the image timestamp (quaternion lerp + translation lerp) @ egovehicle_SE3_sensor.
     AV2 city frame is z up, metres; camera frames are OpenCV axes.
GT boxes: annotations.feather, nearest lidar sweep within 60 ms, ego -> city with the ego pose at that sweep."""
import os, glob
import numpy as np, cv2
from .common import OW, OH, qmat, se3

CAM = "ring_front_center"


def root(r=None):
    r = r or os.environ.get("AV2_ROOT")
    assert r, "set --av2_root or AV2_ROOT (directory with val/ train/ ... of the AV2 sensor dataset)"
    return r


def split_of(log, r=None):
    for sp in ("val", "train", "test"):
        if os.path.isdir(f"{root(r)}/{sp}/{log}"): return sp
    raise FileNotFoundError(f"AV2 log {log} not found under {root(r)}/{{val,train,test}}")


def list_segments(split="val", r=None):
    d = f"{root(r)}/{split}"
    return sorted(l for l in os.listdir(d) if os.path.isdir(f"{d}/{l}")) if os.path.isdir(d) else []


def cams(log, split=None, stride=2, r=None):
    import pandas as pd
    split = split or split_of(log, r); L = f"{root(r)}/{split}/{log}"
    imgs = sorted(glob.glob(f"{L}/sensors/cameras/{CAM}/*.jpg"))[::stride]
    ts = np.array([int(os.path.basename(p)[:-4]) for p in imgs], np.int64)
    E = pd.read_feather(f"{L}/calibration/egovehicle_SE3_sensor.feather"); e = E[E.sensor_name == CAM].iloc[0]
    ego_cam = se3(qmat(e.qw, e.qx, e.qy, e.qz), [e.tx_m, e.ty_m, e.tz_m])
    In = pd.read_feather(f"{L}/calibration/intrinsics.feather"); ri = In[In.sensor_name == CAM].iloc[0]
    K = np.array([[ri.fx_px, 0, ri.cx_px], [0, ri.fy_px, ri.cy_px], [0, 0, 1.0]]); dist = np.array([ri.k1, ri.k2, 0, 0, ri.k3])
    P = pd.read_feather(f"{L}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    pt = P.timestamp_ns.values.astype(np.int64)
    c2w = []
    for t in ts:
        j = int(np.clip(np.searchsorted(pt, t), 1, len(pt) - 1)); a = (t - pt[j - 1]) / max(1, pt[j] - pt[j - 1]); a = float(np.clip(a, 0, 1))
        r0, r1 = P.iloc[j - 1], P.iloc[j]
        q0 = np.array([r0.qw, r0.qx, r0.qy, r0.qz]); q1 = np.array([r1.qw, r1.qx, r1.qy, r1.qz])
        if np.dot(q0, q1) < 0: q1 = -q1
        q = (1 - a) * q0 + a * q1; tr = (1 - a) * np.array([r0.tx_m, r0.ty_m, r0.tz_m]) + a * np.array([r1.tx_m, r1.ty_m, r1.tz_m])
        c2w.append(se3(qmat(*q), tr) @ ego_cam)
    return imgs, np.stack(c2w), K, dist, (ts - ts[0]) / 1e9, (int(ri.width_px), int(ri.height_px)), ts


def boxes(log, split=None, r=None):
    import pandas as pd
    split = split or split_of(log, r)
    return pd.read_feather(f"{root(r)}/{split}/{log}/annotations.feather")


def pose_at(log, t, split=None, r=None):
    import pandas as pd
    split = split or split_of(log, r)
    P = pd.read_feather(f"{root(r)}/{split}/{log}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    j = int(np.argmin(np.abs(P.timestamp_ns.values.astype(np.int64) - t))); row = P.iloc[j]
    return se3(qmat(row.qw, row.qx, row.qy, row.qz), [row.tx_m, row.ty_m, row.tz_m])


def prepare(log, frames_dir, r=None, split=None):
    """Write <frames_dir>/00000.jpg.. (1024x576) and return the segment in the adapter convention:
    dict(n, c2w [n,4,4] source world, K [3,3] for 1024x576, t [n] seconds from the first frame, src_size, scale, gt [list of boxes])"""
    split = split or split_of(log, r)
    imgs, c2w, K0, dist, t, (SW, SH), ts = cams(log, split, r=r)
    cy = K0[1, 2]; ch = int(round(SW * 9 / 16)); r0 = int(round(cy - ch / 2)); s = OW / SW
    K = K0.copy(); K[1, 2] -= r0; K[:2] *= s
    os.makedirs(frames_dir, exist_ok=True)
    for i, p in enumerate(imgs):
        o = f"{frames_dir}/{i:05d}.jpg"
        if not os.path.isfile(o):
            im = cv2.undistort(cv2.imread(p), K0, dist)[r0:r0 + ch]
            cv2.imwrite(o, cv2.resize(im, (OW, OH), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    gt = []
    A = boxes(log, split, r); lt = np.unique(A.timestamp_ns.values)
    for i, tt in enumerate(ts):
        j = lt[int(np.argmin(np.abs(lt - tt)))]
        if abs(int(j) - int(tt)) > 60_000_000: continue
        a = A[A.timestamp_ns == j]; ego = pose_at(log, j, split, r)
        for row in a.itertuples(index=False):
            R = ego[:3, :3] @ qmat(row.qw, row.qx, row.qy, row.qz); c = ego[:3, :3] @ [row.tx_m, row.ty_m, row.tz_m] + ego[:3, 3]
            gt.append(dict(frame=i, label=row.category, id=row.track_uuid, center=c.tolist(), size=[row.length_m, row.width_m, row.height_m], yaw=float(np.arctan2(R[1, 0], R[0, 0]))))
    return dict(n=len(imgs), c2w=c2w, K=K, t=t, src_size=(SW, SH), scale=s, gt=gt)


def thumbs_src(log, r=None):
    split = split_of(log, r)
    return sorted(glob.glob(f"{root(r)}/{split}/{log}/sensors/cameras/{CAM}/*.jpg"))
