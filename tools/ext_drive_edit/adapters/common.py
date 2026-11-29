"""Shared helpers for the dataset adapters.
Output convention of every adapter (same as the v2p driving inputs):
  world : z up (gravity), metres; prep.py moves the origin to the first camera centre, yaw is kept from the source
  camera: OpenCV (x right, y down, z forward); c2w = camera-to-world 4x4; K for the 1024x576 output frames"""
import numpy as np

OW, OH = 1024, 576


def qmat(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def se3(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M


def project(Pw, c2w, K, W, H, dmin=1.0, dmax=45.0):
    w2c = np.linalg.inv(c2w); Pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]; uv = Pc[:, :2] / np.maximum(z[:, None], 1e-6) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    ok = (z > dmin) & (z < dmax) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
    return uv, z, ok
