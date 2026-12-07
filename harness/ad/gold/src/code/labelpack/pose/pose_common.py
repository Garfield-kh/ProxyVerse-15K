"""Common helpers for near-person pose labels. CPU only.

Person-frame features (per GT human box per frame), all from labelpack files:
  h_px      projected 3D box height in px (unclipped, full-res frame)
  dist      camera-z distance of box centre (m)
  trunc     1 - (clipped projected area / full projected area)
  occ       fraction of valid pseudo-depth pixels in the (central 70% wide) projected box rect that are
            nearer than (box nearest corner depth - 0.5 m)  -> something in front of the person
"""
import json, os
import numpy as np
import cv2

P = (__import__("os").environ['V2B_PROJ'])
LB = f'{P}/labels'
OUT = f'{LB}/_pose_v15'

CORN = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])


def jload(p):
    with open(p) as f:
        return json.load(f)


def jdump(o, p):
    with open(p + '.tmp', 'w') as f:
        json.dump(o, f, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    os.replace(p + '.tmp', p)


def box_cam(b, w2c):
    X = np.asarray(b['center']) + (CORN * np.asarray(b['size'])) @ np.asarray(b['R']).T
    return X @ w2c[:3, :3].T + w2c[:3, 3]


def proj(Xc, K):
    return Xc[:, :2] / Xc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def person_frame_feats(b, c2w, K, W, H, depth=None, Kd=None, depth_scale=0.004):
    w2c = np.linalg.inv(c2w)
    Xc = box_cam(b, w2c)
    if (Xc[:, 2] < 0.5).any():
        return None
    uv = proj(Xc, K)
    bb = np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
    area = (bb[2] - bb[0]) * (bb[3] - bb[1])
    cb = np.array([max(bb[0], 0), max(bb[1], 0), min(bb[2], W), min(bb[3], H)])
    carea = max(cb[2] - cb[0], 0) * max(cb[3] - cb[1], 0)
    if carea <= 0:
        return None
    c = (np.asarray(b['center']) @ w2c[:3, :3].T + w2c[:3, 3])
    f = dict(bb=[round(float(x), 1) for x in bb], h_px=round(float(bb[3] - bb[1]), 1),
             dist=round(float(c[2]), 2), trunc=round(float(1 - carea / max(area, 1e-6)), 3), occ=None)
    if depth is not None:
        uvd = proj(Xc, Kd)
        x0, y0, x1, y1 = uvd[:, 0].min(), uvd[:, 1].min(), uvd[:, 0].max(), uvd[:, 1].max()
        w = x1 - x0
        x0, x1 = x0 + 0.15 * w, x1 - 0.15 * w
        hd, wd = depth.shape
        xa, xb = int(max(np.floor(x0), 0)), int(min(np.ceil(x1), wd))
        ya, yb = int(max(np.floor(y0), 0)), int(min(np.ceil(y1), hd))
        if xb > xa and yb > ya:
            d = depth[ya:yb, xa:xb].astype(np.float32) * depth_scale
            v = d > 0
            if v.sum() >= 4:
                f['occ'] = round(float((d[v] < Xc[:, 2].min() - 0.5).mean()), 3)
    return f


def human_objects(objs):
    return [o for o in objs if o.get('kind') == 'human']


def clip_dirs(ds):
    d = f'{LB}/{ds}'
    return sorted(x for x in os.listdir(d) if os.path.isfile(f'{d}/{x}/objects.json'))
