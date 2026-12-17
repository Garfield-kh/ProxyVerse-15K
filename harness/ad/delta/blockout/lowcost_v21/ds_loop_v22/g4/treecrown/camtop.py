#!/usr/bin/env python
"""camtop.py (TREE-REBUILD2, directive item 1): camera crown top / width per tree identity.
Identity: the tree's trunk position (x, y, LiDAR ground) is projected into every visible frame with the frame's ego pose; no
per-frame instance matching.  Range r = camera z-depth of the trunk point from the pose (DA3 depth is NOT used for the range; it
only rejects vegetation pixels that belong to a clearly nearer / farther surface).
Per frame (trunk projects inside the image, 5 m < r < RMAX):
  band = image columns u +- max(0.35 crown, 1 m) * fx / r; veg = camcache cls 1 pixels whose DA3 depth is within
  max(0.3 r, crown / 2 + 2 m) of r (pixels with depth <= 0 kept);
  starting at the projection of the crown middle (LiDAR crown height), walk upward through rows that contain veg in the band
  (gaps up to max(3 px, 0.8 m)) -> top row vt;  crown top = z of the vt pixel ray at z-depth r, minus the ground at the trunk.
  vt < 3 (crown touches the image top edge) -> CENSORED lower bound.  Uncensored frames are only used at r in [RUNC0, RMAX]
  (whole crown in view).  Width = horizontal veg run around the trunk column (gaps <= 4 px) over the crown rows, p90 over rows (widest
  rows), frames r >= RUNC0 only, runs touching the image border dropped; cam_w = median over >= 3 frames, else none.
Crown bottom = lowest row (walking down from the crown middle) where veg fills >= 45 % of the band, median over >= 3
frames r >= RUNC0 whose run does not reach the image bottom.
Estimate: top = max(median of uncensored tops, max censored lower bound); n = all used frames (censored included);
spread = IQR / median on uncensored only.  Camera evidence ok = n >= 3 (spread reported, the D12b bound uses the uncensored p75).
Lower bound = 2nd-largest censored value (robust max, one stray frame cannot set it).
Held-out frames (meta.json heldout) are never read.  Output heights are relative to the LiDAR ground at the trunk."""
import json, os
import numpy as np
import cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
CC = D + '/g4/camcache'
STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
RMAX, RUNC0, N_MIN, SPREAD_MAX = 90.0, 15.0, 3, 0.15


class CamTop:
    def __init__(self, key, C, fstep=1):
        self.C = C
        fr = json.load(open(f'{STG}/{key}/materials/cameras.json'))['frames']
        meta = json.load(open(f'{CC}/{key}/meta.json')); held = set(meta.get('heldout', []))
        self.W, self.H = meta['width'], meta['height']
        hd, wd = meta.get('depth_hw', [self.H // 2, self.W // 2]); self.s = self.W / wd     # work at depth resolution
        ids = [i for i in range(len(fr)) if i not in held and os.path.exists(f'{CC}/{key}/seg/{i:05d}_cls.png')][::fstep]
        self.F = []
        for i in ids:
            cls = cv2.imread(f'{CC}/{key}/seg/{i:05d}_cls.png', cv2.IMREAD_UNCHANGED)
            if cls is None:
                continue
            veg = cv2.resize((cls == 1).astype(np.uint8), (wd, hd), interpolation=cv2.INTER_NEAREST) > 0
            try:
                dep = np.load(f'{CC}/{key}/depth/{i:05d}.npz')['depth'].astype(np.float32)
            except Exception:
                dep = np.zeros((hd, wd), np.float32)
            K = np.asarray(fr[i]['K'], float).copy(); K[:2] /= self.s
            T = np.asarray(fr[i]['c2w'], float)
            self.F.append((i, K, T, np.linalg.inv(T), veg, dep))
        self.hd, self.wd = hd, wd

    def tree(self, xy, crown=4.0, hmid=None, g=None, dbg=None):
        dbg = {} if dbg is None else dbg
        bump = lambda k: dbg.__setitem__(k, dbg.get(k, 0) + 1)
        g = float(self.C.ground(np.asarray(xy, float)[None])[0]) if g is None else float(g)
        hmid = 4.0 if hmid is None else max(float(hmid), 2.0)
        tops, cens, wids, rs, bots = [], [], [], [], []
        for fi, K, T, Ti, veg, dep in self.F:
            Pc = Ti[:3, :3] @ np.array([xy[0], xy[1], g + 1.0]) + Ti[:3, 3]; r = float(Pc[2])
            if not (5.0 < r < RMAX):
                continue
            u = K[0, 0] * Pc[0] / r + K[0, 2]
            if u < 0 or u >= self.wd:
                continue
            bump('view')
            Pm = Ti[:3, :3] @ np.array([xy[0], xy[1], g + hmid]) + Ti[:3, 3]
            vm = int(round(K[1, 1] * Pm[1] / Pm[2] + K[1, 2]))
            if vm < 0:
                vm = 0
            if vm >= self.hd:
                bump('vm_below'); continue
            hw = max(0.35 * crown, 1.0) * K[0, 0] / r
            u0, u1 = int(max(u - hw, 0)), int(min(u + hw, self.wd - 1))
            if u1 - u0 < 1:
                continue
            dlo, dhi = 0.5 * r - crown / 2, 2.0 * r + crown     # DA3 only rejects a clearly nearer occluder / far background
            okd = lambda dv: (dv <= 0) | ((dv >= dlo) & (dv <= dhi))
            dv = dep[:vm + 1, u0:u1 + 1]; band = veg[:vm + 1, u0:u1 + 1] & okd(dv)
            rowok = band.mean(1) >= 0.2
            # start: a veg row within +-6 rows of the crown middle
            st = [v for v in range(max(vm - 6, 0), vm + 1) if rowok[v]]
            if not st:
                bump('no_start'); dbg.setdefault('frac', []).append(round(float(band[max(vm - 6, 0):vm + 1].mean()), 2)); dbg.setdefault('vegfrac', []).append(round(float(veg[max(vm - 6, 0):vm + 1, u0:u1 + 1].mean()), 2)); continue
            v = st[-1]; gap = 0; gmax = max(3, int(0.8 * K[1, 1] / r)); vt = v
            while v > 0:
                v -= 1
                if rowok[v]:
                    vt = v; gap = 0
                else:
                    gap += 1
                    if gap > gmax:
                        break
            ray = np.array([(u - K[0, 2]) / K[0, 0], (vt + 0.5 - K[1, 2]) / K[1, 1], 1.0])
            ht = float((T[:3, :3] @ ray * r + T[:3, 3])[2] - g)
            # crown bottom: walk down from the start row through rows where veg fills >= 45 % of the band (a trunk fills less)
            vb2 = st[-1]; gap = 0; vbot = vb2; cut = False
            while True:
                vb2 += 1
                if vb2 >= self.hd:
                    cut = True; break
                rw_ = veg[vb2, u0:u1 + 1] & okd(dep[vb2, u0:u1 + 1])
                if rw_.mean() >= 0.45:
                    vbot = vb2; gap = 0
                else:
                    gap += 1
                    if gap > gmax:
                        break
            if not cut and r >= RUNC0:
                rayb = np.array([(u - K[0, 2]) / K[0, 0], (vbot + 0.5 - K[1, 2]) / K[1, 1], 1.0])
                bots.append(float((T[:3, :3] @ rayb * r + T[:3, 3])[2] - g))
            if vt < 2:
                cens.append(ht); rs.append(r)
            elif r < RUNC0:
                continue
            else:
                tops.append(ht); rs.append(r)
            # silhouette width over the crown rows (only frames r >= RUNC0: at close range the run is not at the trunk depth)
            if r < RUNC0:
                continue
            vb = min(vm + max(2, int(0.5 * (vm - vt))), self.hd - 1)
            rw = []
            c = int(min(max(round(u), 0), self.wd - 1))
            for vv in range(vt, vb + 1, max(1, (vb - vt) // 12)):
                row = veg[vv] & okd(dep[vv])
                if not row[max(c - 2, 0):c + 3].any():
                    continue
                L = c; gp = 0
                while L > 0 and gp <= 4:
                    L -= 1; gp = 0 if row[L] else gp + 1
                R = c; gp = 0
                while R < self.wd - 1 and gp <= 4:
                    R += 1; gp = 0 if row[R] else gp + 1
                if L > 0 and R < self.wd - 1:
                    rw.append((R - L - 8) * r / K[0, 0])
            if rw:
                wids.append(float(np.percentile(rw, 90)))     # widest crown rows
        n = len(tops) + len(cens)
        if n == 0:
            return dict(n=0, ok=False, n_view=dbg.get('view', 0))
        med = float(np.median(tops)) if tops else None
        spr = float((np.percentile(tops, 75) - np.percentile(tops, 25)) / max(med, 1e-3)) if len(tops) >= 2 else (0.0 if tops else None)
        cs = sorted(cens); lb = (float(cs[-2]) if len(cs) >= 2 else float(cs[-1])) if cs else None   # robust max (2nd largest)
        p75 = float(np.percentile(tops, 75)) if tops else None
        top = max([x for x in (med, lb) if x is not None])
        ok = n >= N_MIN
        return dict(n=n, n_unc=len(tops), n_cens=len(cens), cam_top=round(top, 2), med_unc=None if med is None else round(med, 2), p75_unc=None if p75 is None else round(p75, 2),
                    lb=None if lb is None else round(lb, 2), spread=None if spr is None else round(spr, 3),
                    cam_w=round(float(np.median(wids)), 2) if len(wids) >= N_MIN else None, n_w=len(wids), ok=bool(ok), n_view=dbg.get('view', 0),
                    cam_bot=round(float(np.median(bots)), 2) if len(bots) >= N_MIN else None)


def lidar_ceiling(S, xy, is_waymo):
    """height (world z) of the LiDAR's upper field-of-view cone above xy: max over frames of sensor z + d tan(theta), d <= range.
    Waymo top LiDAR +2.4 deg / 75 m; nuScenes +10 deg / 50 m.  Sensor height ~ camera height."""
    th, rng = (np.deg2rad(2.4), 75.0) if is_waymo else (np.deg2rad(10.0), 50.0)
    P = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
    d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]); m = d <= rng
    if not m.any():
        return -1e9
    return float((P[m, 2] + d[m] * np.tan(th)).max())
