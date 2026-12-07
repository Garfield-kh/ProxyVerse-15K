

import os, json, numpy as np, cv2
from scipy.spatial import cKDTree
P = (__import__('os').environ['V2B_PROJ']); OUT = f"{P}/data/indoor_v30/gold"
TR = f"{OUT}/_work_mesh"; WH = f"{OUT}/_work_hum_v30"

SMPL2OP = [(12, 1), (17, 2), (19, 3), (21, 4), (16, 5), (18, 6), (20, 7), (2, 9), (5, 10), (8, 11), (1, 12), (4, 13), (7, 14)]
FOOT_J = [7, 8, 10, 11]

def jload(p):
    return json.load(open(p))

def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + ".tmp"
    json.dump(o, open(tmp, "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    os.replace(tmp, p)

class Scene:
    def __init__(self, key, sam_json=None):
        self.key = key
        self.cm = jload(f"{OUT}/_pkgs/{key}/materials/cameras.json"); self.n = len(self.cm["frames"])
        self.W, self.H = self.cm["width"], self.cm["height"]
        self.c2w = np.array([f["c2w"] for f in self.cm["frames"]], float); self.K = np.array([f["K"] for f in self.cm["frames"]], float)
        self.w2c = np.linalg.inv(self.c2w)
        st = jload(f"{TR}/segs/{key}/structure.json"); self.floor_z = float(st["info"]["floor_z"])
        z = np.load(f"{TR}/segs/{key}/mesh_crop.npz"); V = z["V"].astype(np.float64); F = z["F"].astype(np.int64)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1); nz = n[:, 2] / np.maximum(a, 1e-12)
        up = nz > 0.8; Fu = F[up]; Au = a[up] / 2

        rng = np.random.default_rng(0); cnt = np.clip((Au / 0.0036).astype(int), 1, 4000)
        idx = np.repeat(np.arange(len(Fu)), cnt); r1 = np.sqrt(rng.random(len(idx))); r2 = rng.random(len(idx))
        A_, B_, C_ = V[Fu[idx, 0]], V[Fu[idx, 1]], V[Fu[idx, 2]]
        self.SP = (1 - r1)[:, None] * A_ + (r1 * (1 - r2))[:, None] * B_ + (r1 * r2)[:, None] * C_
        self.KD = cKDTree(self.SP[:, :2]); self._dep = {}
        self.sam_json = sam_json or (f"{WH}/{key}/sam_person.json" if os.path.exists(f"{WH}/{key}/sam_person.json") else f"{TR}/segs/{key}/obj_work/sam_person.json")
        self.mask_ix = {}
        if os.path.exists(self.sam_json):
            sp = jload(self.sam_json); self.Mk = np.load(self.sam_json.replace(".json", ".npz"))["m"]
            for j, (a_, b, f, s) in enumerate(sp["items"]): self.mask_ix[(int(b), int(f))] = j

    def mask(self, q, f):
        j = self.mask_ix.get((int(q), int(f)))
        if j is None: return None
        return np.unpackbits(self.Mk[j])[:self.H * self.W].reshape(self.H, self.W).astype(bool)

    def depth(self, f):

        if f not in self._dep:
            p = f"{OUT}/_pkgs/{self.key}/materials/sensor_depth/{f:05d}.png"
            self._dep[f] = cv2.imread(p, -1).astype(np.float32) / 1000 if os.path.exists(p) else None
        return self._dep[f]

    def support(self, xy, zmin, zmax, r=0.2, top=True):
        if not np.all(np.isfinite(xy)): return None
        ii = self.KD.query_ball_point(xy, r)
        if not ii: return None
        z = self.SP[ii, 2]; z = z[(z >= zmin) & (z <= zmax)]
        if not len(z): return None
        return float(z.max() if top else np.median(z))

    def project(self, f, Xw):
        Xc = (self.w2c[f, :3, :3] @ np.asarray(Xw).T).T + self.w2c[f, :3, 3]
        p = (self.K[f] @ Xc.T).T
        return p[:, :2] / np.maximum(p[:, 2:], 1e-6), Xc[:, 2]

def stature_from_joints(J):

    return float((J[15, 2] + 0.12) - (J[:, 2].min() - 0.05))

def seated_score(Jw):

    s = []
    for h, k in [(1, 4), (2, 5)]:
        v = Jw[k] - Jw[h]; L = np.linalg.norm(v)
        if L > 1e-6: s.append(-v[2] / L)
    return float(np.mean(s)) if s else 1.0
