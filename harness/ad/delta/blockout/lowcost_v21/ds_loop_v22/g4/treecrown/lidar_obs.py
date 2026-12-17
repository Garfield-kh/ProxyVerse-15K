#!/usr/bin/env python
"""lidar_obs.py (TREE-REBUILD2, v2): was a point in space OBSERVED EMPTY by the LiDAR?
Uses the per-frame LiDAR sweeps projected into the front camera (staging materials/sensor_depth/<f>.png, uint16 mm, visible frames
only; GT), so every return keeps its own ray (no aggregated-cloud origin guess).  For a sample X and frame f: project X into the
frame (camera ~ LiDAR origin), look at the LiDAR pixels in a small window around it (Waymo +-2 rows, nuScenes +-7 rows = half the
32-beam spacing; +-1 column); the beam went THROUGH X if a return lies farther than |X|_z + 0.5 m.  A return nearer than X means
X was occluded in that frame (unknown), no return means outside the LiDAR field of view (unknown).
X is observed-empty when >= 2 see-through returns exist over all visible frames.
Held-out frames (camcache meta heldout) are never read.  Used by D12b v2 and the rebuild's camera-top / width completion: the LiDAR
evidence only rules on crown parts the LiDAR could see; elsewhere the camera bound applies."""
import json, os
import numpy as np
import cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
CC = D + '/g4/camcache'
STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
MARGIN, MIN_HITS = 0.5, 2


class LidarObs:
    def __init__(self, S, C, key, fstep=2):
        isw = key.startswith('waymo'); self.dv = 2 if isw else 7
        fr = json.load(open(f'{STG}/{key}/materials/cameras.json'))['frames']
        meta = json.load(open(f'{CC}/{key}/meta.json')); held = set(meta.get('heldout', []))
        W = meta['width']; self.F = []
        ids = [i for i in range(len(fr)) if i not in held and os.path.exists(f'{STG}/{key}/materials/sensor_depth/{i:05d}.png')][::fstep]
        for i in ids:
            sd = cv2.imread(f'{STG}/{key}/materials/sensor_depth/{i:05d}.png', cv2.IMREAD_UNCHANGED)
            if sd is None:
                continue
            hs, ws = sd.shape; d = sd.astype(np.float32) * 1e-3; d[sd == 65535] = 0
            # window max (rows +-dv, cols +-1) of the valid returns
            dmax = cv2.dilate(d, np.ones((2 * self.dv + 1, 3), np.uint8))
            K = np.asarray(fr[i]['K'], float).copy(); K[:2] *= ws / W
            T = np.asarray(fr[i]['c2w'], float); self.F.append((K, np.linalg.inv(T), dmax, hs, ws))

    def hits(self, X):
        X = np.asarray(X, float); n = np.zeros(len(X), int)
        if not len(X):
            return n
        Xh = np.c_[X, np.ones(len(X))]
        for K, Ti, dmax, hs, ws in self.F:
            Pc = (Ti @ Xh.T).T[:, :3]; z = Pc[:, 2]; ok = z > 1.0
            u = np.full(len(X), -1); v = np.full(len(X), -1)
            u[ok] = np.floor(K[0, 0] * Pc[ok, 0] / z[ok] + K[0, 2]).astype(int); v[ok] = np.floor(K[1, 1] * Pc[ok, 1] / z[ok] + K[1, 2]).astype(int)
            ok &= (u >= 0) & (u < ws) & (v >= 0) & (v < hs)
            if not ok.any():
                continue
            j = np.nonzero(ok)[0]; dm = dmax[v[j], u[j]]
            n[j] += (dm > z[j] + MARGIN).astype(int)
        return n

    def empty(self, X):
        return self.hits(X) >= MIN_HITS
