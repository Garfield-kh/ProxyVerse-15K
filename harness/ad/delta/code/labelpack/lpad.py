"""labelpack AD (Waymo / nuScenes) common tools.

Storage conventions (AD-specific parts on top of SPEC, also written in meta.json):
- frames/%05d.jpg full-resolution undistorted pinhole image; K in cameras.json refers to full resolution.
- depth/%05d.png, depth_conf/%05d.png, depth_lidar/%05d.png: working resolution (long side 512, native ext_rgbd pseudo_v2, no upsampling),
  K_depth = K * meta.depth_res_scale; uint16, unit meta.depth_scale meters (=0.004, max 262 m).
- inst/%05d.png, seg/%05d.png: half resolution, K_inst = K * meta.inst_res_scale (=0.5).
- points/%05d.npz: xyz_cm int16 (centimeters, relative to origin), origin float64(3), world frame = shifted dataset world (meta.world_origin_offset).
  Read them as float64 meters with load_points().
"""
import json, os
import numpy as np
import cv2

P = os.environ["V2B_PROJ"]
LB = f'{P}/labels'               # organized: dataset directory LB/<waymo|nuscenes>/<clip>
LBS = f'{P}/labels/_shared/ad'    # shared files of the original labelpack_ad: STATUS/_summary_*/list_*/_logs/_nus_index/humans_check/viewer*
PSEUDO = (os.environ["PV_EXT"] + '/ext_rgbd/data/pseudo_v2')
DEPTH_SCALE = 0.004
MAX_LEN = 150
# Cityscapes trainId (the seg/ converter uses SegFormer-b5 cityscapes + flip TTA)
CS = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic_light', 'traffic_sign', 'vegetation', 'terrain', 'sky',
      'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']


def jdump(o, p):
    with open(p, 'w') as f:
        json.dump(o, f, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))


def jload(p):
    with open(p) as f:
        return json.load(f)


def split_clips(n):
    k = max(1, int(np.ceil(n / MAX_LEN)))
    return [a.tolist() for a in np.array_split(np.arange(n), k)]


def save_points(path, xyz, origin, **extra):
    d = xyz - origin
    keep = np.all(np.abs(d) < 320, 1)
    d = d[keep]
    np.savez_compressed(path, xyz_cm=np.round(d * 100).astype(np.int16), origin=np.asarray(origin, np.float64),
                        **{k: (v[keep] if np.ndim(v) else v) for k, v in extra.items()})
    return int(keep.sum())


def load_points(path):
    z = np.load(path)
    return z['xyz_cm'].astype(np.float64) / 100 + z['origin']


def write_depth(path, d_m):
    q = np.round(d_m / DEPTH_SCALE)
    q[(q > 65535) | ~np.isfinite(q)] = 0
    cv2.imwrite(path, np.clip(q, 0, 65535).astype(np.uint16))


def read_depth(path):
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) * DEPTH_SCALE


def pseudo_index(ds, seq):
    """t(int) -> (npz path, k); pseudo_v2 has 40 frames per clip, the npz contains t."""
    import glob
    idx = {}
    for p in sorted(glob.glob(f'{PSEUDO}/{ds}/{seq}/clip_*.npz')):
        z = np.load(p)
        for k, t in enumerate(z['t']):
            idx[int(t)] = (p, k)
    return idx


class PseudoCache:
    def __init__(self):
        self.p, self.z = None, None

    def get(self, p, k):
        if p != self.p:
            z = np.load(p)
            self.z = {n: z[n] for n in ('depth', 'conf', 'lidar', 'c2w', 'K', 'sky', 'dyn')}
            self.p = p
        return {n: (v[k] if v.ndim >= 3 else v) for n, v in self.z.items()}


def merge_depth(D, C, L):
    """pseudo depth D, conf C (0-3), projected LiDAR L (0 = none) -> depth, conf (0-4), stats."""
    D = D.astype(np.float32); L = L.astype(np.float32)
    v = L > 0
    agree = v & ((D <= 0) | (np.abs(D - L) <= 0.05 * L))
    out = np.where(agree, L, D)
    cf = C.copy(); cf[agree] = 4
    m3 = (C == 3) & v & (D > 0)
    mall = v & (D > 0)
    st = dict(n_lidar=int(v.sum()), n_agree=int(agree.sum()),
              absrel_conf3=float(np.mean(np.abs(D[m3] - L[m3]) / L[m3])) if m3.sum() > 50 else None, n_conf3_lidar=int(m3.sum()),
              absrel_all=float(np.mean(np.abs(D[mall] - L[mall]) / L[mall])) if mall.sum() > 50 else None,
              hist=np.bincount(cf.ravel(), minlength=5)[:5].tolist())
    return out, cf, st


def in_view(corners, w2c, K, W, H, maxd=80.0):
    Pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    if (z <= 0.5).all() or np.linalg.norm(Pc.mean(0)) > maxd:
        return False
    Pc = Pc[z > 0.5]
    uv = (K @ Pc.T).T; uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = uv.min(0); x1, y1 = uv.max(0)
    return x1 > 0 and y1 > 0 and x0 < W and y0 < H


def box_corners(c, s, R):
    c, s, R = np.asarray(c, float), np.asarray(s, float), np.asarray(R, float)
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return c + (sg * s / 2) @ R.T


EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def proj_box(b, K, w2c, W, H, near=0.1):
    P = box_corners(b['center'], b['size'], b['R']) @ w2c[:3, :3].T + w2c[:3, 3]
    if (P[:, 2] < near).all():
        return None, None, None
    pts = [p for p in P if p[2] >= near]
    for a, c in EDGES:
        pa, pb = P[a], P[c]
        if (pa[2] < near) != (pb[2] < near):
            pts.append(pa + (pb - pa) * (near - pa[2]) / (pb[2] - pa[2]))
    Q = np.array(pts); uv = (K @ Q.T).T; uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = np.clip(uv.min(0), 0, [W - 1, H - 1]); x1, y1 = np.clip(uv.max(0), 0, [W - 1, H - 1])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None, None, None
    cc = w2c[:3, :3] @ np.asarray(b['center']) + w2c[:3, 3]
    cu = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    if cc[2] > near:
        q = K @ cc; q = q[:2] / q[2]
        if x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
            cu = q
    return np.array([x0, y0, x1, y1], np.float32), cu.astype(np.float32), float(np.linalg.norm(cc))


