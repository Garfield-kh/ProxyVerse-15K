"""Common utilities for the weak-label pilot.
Directories: archive/results_v14/labelpack_weak_pilot/<ds>/<clip>/   labelpack (frames, cameras.json, depth, depth_conf, inst, objects.json, meta.json, qc.json)
      archive/results_v14/labelpack_weak_pilot/_work/<ds>/<clip>/  intermediates (images/ = model input frames, preds.npz, pan.npz, colmap/, pseudo.npz, check.json)
Resolution: frames long side <=960 (K in cameras.json matches frames); depth/depth_conf/inst are at working resolution (long side 512, same as ext_rgbd),
       K_label = K * meta.label_res_scale. depth is uint16, unit = meta.depth_scale (SfM / dataset pose unit, not meters, metric:false).
"""
import json, os
import numpy as np
import cv2

P = (__import__("os").environ['V2B_PROJ'])
R = os.environ.get('WEAK_OUT', f'{P}/archive/results_v14/labelpack_weak_pilot')   # production: WEAK_OUT=labels/_shared/weak
RD = os.environ.get('WEAK_DS_ROOT', R)   # layout: in production the dataset dirs RD/<dl3dv|spatialvid>/<clip> live in labels/, shared files in R=labels/_shared/weak
WK = f'{R}/_work'
FRAME_LONG = 960
WORK_LONG = 512


def jdump(o, p):
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(o, f, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    os.replace(tmp, p)


def jload(p):
    with open(p) as f:
        return json.load(f)


def work_hw(w, h):
    s = WORK_LONG / max(w, h)
    return round(h * s), round(w * s)


def clip_dirs(ds, clip):
    return f'{RD}/{ds}/{clip}', f'{WK}/{ds}/{clip}'


def quat_xyzw_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def write_depth(path, d, scale):
    q = np.round(d / scale)
    q[(q > 65535) | ~np.isfinite(q) | (q < 0)] = 0
    cv2.imwrite(path, q.astype(np.uint16))


def read_depth(path, scale):
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) * scale


def umeyama(X, Y, with_scale=True):
    """find s,R,t minimising |Y - (s R X + t)|; X,Y (N,3)"""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    S = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(S)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    Rm = U @ E @ Vt
    var = (Xc ** 2).sum() / len(X)
    s = (D * np.diag(E)).sum() / var if with_scale and var > 0 else 1.0
    t = my - s * Rm @ mx
    return s, Rm, t


def rot_angle_deg(Rm):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))


def box_corners(c, s, Rm):
    c = np.asarray(c, float); s = np.asarray(s, float); Rm = np.asarray(Rm, float)
    o = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    return (o * s) @ Rm.T + c
