

import json, os, sys
import numpy as np, cv2

P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/common/scripts")
import drone_roads as DR

GND = (0, 3, 5, 7)

def std_sets(n, stride=4):
    return dict(diag=list(range(0, n, stride)), referee=list(range(stride // 2, n, stride)),
                audit=list(range(stride // 4, n, stride)), final_test=list(range(3 * stride // 4, n, stride)))

class DroneAdapter:
    outdoor = True
    ref_scale = 0.5
    primary_name = "SfM depth (depth_sfm_manual202204)"

    def __init__(self, seq, scene_name="scene.json"):
        self.ds, self.seq = "dronescapes", seq
        self.D = f"{P}/data/_unused/gt_blockout/dronescapes/{seq}"
        self.sc = json.load(open(f"{self.D}/{scene_name}"))
        self.scene = DR.SCN[seq.split("_")[0]]
        self.idx = [int(os.path.basename(f["image"]).split(".")[0]) for f in self.sc["frames"]]
        self._raw = {}; self._gd = {}; self._sem = {}; self._P = None

    def frame_sets(self):
        return std_sets(len(self.sc["frames"]))

    def raw_depth(self, f):
        if f not in self._raw:
            fp = DR.find("depth_sfm_manual202204", self.scene, self.idx[f])
            d = np.load(fp)["arr_0"].astype(np.float32) if fp else None
            if d is not None:
                d = np.squeeze(d); d[~(np.isfinite(d) & (d > 0) & (d < 400))] = 0
            self._raw[f] = d
        return self._raw[f]

    def gt_depth(self, f, w, h):
        k = (f, w, h)
        if k not in self._gd:
            d = self.raw_depth(f)
            self._gd[k] = np.zeros((h, w), np.float32) if d is None else cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        return self._gd[k]

    def sem(self, f, w, h):
        k = (f, w, h)
        if k not in self._sem:
            s, _ = DR.load_sem(self.scene, self.idx[f])
            self._sem[k] = None if s is None else cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST)
        return self._sem[k]

    def rgb(self, f):
        return cv2.imread(os.path.normpath(os.path.join(self.D, self.sc["frames"][f]["image"])))

    def points(self):
        if self._P is None:
            Ps = []
            for f in self.frame_sets()["diag"]:
                d = self.raw_depth(f)
                if d is None:
                    continue
                fr = self.sc["frames"][f]; K = np.array(fr["K"]); T = np.array(fr["c2w"])
                s = d.shape[1] / self.sc["width"]
                v, u = np.mgrid[0:d.shape[0]:4, 0:d.shape[1]:4]; z = d[v, u]; m = z > 0
                uf = (u[m] + 0.5) / s - 0.5; vf = (v[m] + 0.5) / s - 0.5; z = z[m]
                Xc = np.stack([(uf - K[0, 2]) / K[0, 0] * z, (vf - K[1, 2]) / K[1, 1] * z, z], 1)
                Ps.append(Xc @ T[:3, :3].T + T[:3, 3])
            self._P = np.concatenate(Ps).astype(np.float32)
        return self._P

    def drone_stats(self, passes, sc, frames):

        cat = np.array(["none"] + [o["category"] for o in sc["objects"]])
        S = np.zeros(8)
        for f in frames:
            d_r, idx = passes[f]; H, W = d_r.shape
            d = self.gt_depth(f, W, H); s = self.sem(f, W, H)
            if s is None:
                continue
            val = d > 0; hit = d_r > 0; g = val & np.isin(s, GND); mg = g & hit
            rr = (cat[idx] == "road") & val; rs = (s == 3) & val
            S += [np.sum(np.abs(d_r[mg] - d[mg]) / d[mg]), mg.sum(), (g & ~hit).sum(), g.sum(), (rr & rs).sum(), (rr | rs).sum(), 0, 0]
        return dict(absrel_gnd=round(S[0] / max(S[1], 1), 5), hole_gnd=round(S[2] / max(S[3], 1), 5), road_iou=round(S[4] / max(S[5], 1), 4))
