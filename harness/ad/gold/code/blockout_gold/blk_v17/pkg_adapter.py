"""Old free-mode referee adapter for the three datasets without an old gt_blockout scene (dl3dv / spatialvid / oxspires),
built on the teacher package (copied to expert_v17_strict1/_staging/<key>/):
  frames / K / c2w   = referee/frames.json (package cameras, global frame index; same frames as the teacher's v02 eval)
  frame sets         = the teacher's: referee = sets.referee, final_test = sets.final_test; diag = the other frames (every 2nd)
  gt_depth(f)        = referee/sensor_depth/<f>.png for held-out frames, materials/sensor_depth/<f>.png otherwise, x sensor.unit
                       (exactly eval_teacher.gt(): oxspires = TLS map depth (GT geometry); dl3dv / spatialvid = PSEUDO depth
                       conf 3, 3-model median, dataset units -- NOT ground truth)
  points()           = materials/points.npz (oxspires) or points_pseudo.npz
  ref_scale          = frames.json ref_scale (teacher's)
"""
import json, os
import numpy as np, cv2

P = (__import__("os").environ['V2B_PROJ'])
ST = f"{P}/blockout/gold/expert_v17_strict1/_staging"
OUTDOOR = {"dl3dv": False, "spatialvid": True, "oxspires": True}


class PkgAdapter:
    ds = None

    def __init__(self, seq, scene_name=None):
        self.seq = seq; self.key = f"{self.ds}_{seq}"; self.D = f"{ST}/{self.key}"
        self.F = json.load(open(f"{self.D}/referee/frames.json"))
        self.sc = dict(width=self.F["width"], height=self.F["height"],
                       frames=[dict(frame=i, K=f["K"], c2w=f["c2w"], image=f"{self.D}/materials/frames_all/{i:05d}.jpg")
                               for i, f in enumerate(self.F["frames"])])
        self.ref_scale = float(self.F["ref_scale"]); self.unit = float(self.F["sensor"]["unit"])
        self.outdoor = OUTDOOR[self.ds]
        self.held = set(self.F["sets"]["held_out_all"]); self._gd = {}; self._P = None
        self.primary_name = self.F["sensor"]["desc"]

    def frame_sets(self):
        n = len(self.F["frames"]); s = self.F["sets"]
        free = [i for i in range(n) if i not in self.held]
        return dict(referee=list(s["referee"]), final_test=list(s["final_test"]), diag=free[::2], audit=free[1::2], test=list(s["final_test"]))

    def gt_depth(self, f, w, h):
        k = (f, w, h)
        if k not in self._gd:
            sub = "referee" if f in self.held else "materials"
            d = cv2.imread(f"{self.D}/{sub}/sensor_depth/{f:05d}.png", cv2.IMREAD_UNCHANGED)
            d = np.zeros((h, w), np.float32) if d is None else d.astype(np.float32) * self.unit
            self._gd[k] = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) if d.shape != (h, w) else d
        return self._gd[k]

    def rgb(self, f):
        return cv2.imread(self.sc["frames"][f]["image"])

    def points(self):
        if self._P is None:
            for nm in ("points.npz", "points_pseudo.npz"):
                p = f"{self.D}/materials/{nm}"
                if os.path.exists(p):
                    z = np.load(p); k = next(k for k in ("P", "points", "xyz", "X") if k in z.files)
                    self._P = np.asarray(z[k], np.float32)[:, :3]; break
            else:
                self._P = np.zeros((0, 3), np.float32)
        return self._P


def make(ds):
    return type(f"Pkg_{ds}", (PkgAdapter,), dict(ds=ds))


ADAPTERS = {ds: make(ds) for ds in OUTDOOR}
