#!/usr/bin/env python
"""b: fix_all_v21/reland.py (file unchanged, imported) with ONE change: the ground height under a person is the exact height of the
rendered ground surface (polygon ear-clipped with gpu_render._earclip, barycentric z of the triangle under xy) instead of the polygon's
least-squares plane. Why: v2 ground is planar small pieces (plane == surface), but the delivered ground polygons are large and NOT planar,
so the plane fit is off by up to ~0.35 m (nuscenes 0160: people left 0.34 m under the drawn road; regression_check R01 measures on the
triangles).
Second change: crosswalk / ped_crossing / stop_line / lane_marking are paint, not support (reland.py counts crosswalk as ground; regression_check
R01 does not). In delivered scenes some crosswalk pieces float 0.2-0.6 m above the road (nuscenes 0469 cw_*_seat*, waymo 4292
crosswalk_4_0_0) and people were put on top of them. Paint polygons are skipped from the support (they stay in the scene unchanged).
Everything else (which people / frames, z-only shift, solid step-up 0.3 m, level merge 0.6 m, poses sidecar) is reland.py.
  python reland_tri.py --in IN --out OUT --report REP [--poses-in DIR] | --measure IN"""
import os, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/fix_all_v21'))
import reland as RL
GR = RL.GR


PAINT = ("crosswalk", "ped_crossing", "stop_line", "lane_marking")


class GroundT(RL.Ground):
    def __init__(self, sc):
        sc = dict(sc, objects=[o for o in sc["objects"] if str(o.get("category", "")).lower().strip() not in PAINT])
        super().__init__(sc)
        self.T = []                                    # same polygon order / filter as RL.Ground.__init__ (self.Q, self.B)
        for o in sc["objects"]:
            c = str(o.get("category", "")).lower()
            if "poly" in o and any(c == g or c.startswith(g) for g in RL.GROUND_CATS) and c not in ("marking", "road_marking") and len(o["poly"]) >= 3:
                q = np.asarray(o["poly"], float)
                self.T.append(np.array([q[list(t)] for t in GR._earclip(q[:, :2].copy())]))
        assert len(self.T) == len(self.Q)

    @staticmethod
    def _tri_z(T, x, y):
        A, B, C = T[:, 0], T[:, 1], T[:, 2]; v0 = C[:, :2] - A[:, :2]; v1 = B[:, :2] - A[:, :2]; v2 = np.array([x, y]) - A[:, :2]
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d02 = (v0 * v2).sum(1); d12 = (v1 * v2).sum(1)
        den = d00 * d11 - d01 ** 2; den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        u = (d11 * d02 - d01 * d12) / den; v = (d00 * d12 - d01 * d02) / den
        ok = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        if not ok.any():
            return None
        z = A[ok, 2] + u[ok] * (C[ok, 2] - A[ok, 2]) + v[ok] * (B[ok, 2] - A[ok, 2]); return float(z.max())

    def z(self, xy, zref=None):
        x, y = float(xy[0]), float(xy[1])
        ii = np.nonzero((self.bb[:, 0] <= x) & (self.bb[:, 2] >= x) & (self.bb[:, 1] <= y) & (self.bb[:, 3] >= y))[0]
        zz = [z for z in (self._tri_z(self.T[i], x, y) for i in ii if len(self.T[i])) if z is not None]
        if not zz:
            return None
        if zref is None or len(zz) == 1:
            return max(zz)
        zz = np.array(zz); lv = [zz.max()]
        for v in np.sort(zz)[::-1]:
            if lv[-1] - v > 0.6:
                lv.append(v)
        lv = np.array(lv); return float(lv[np.argmin(np.abs(lv - zref))])


RL.Ground = GroundT
if __name__ == "__main__":
    RL.main()
