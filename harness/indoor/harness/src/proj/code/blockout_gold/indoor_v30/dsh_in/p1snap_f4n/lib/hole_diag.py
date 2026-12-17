"""hole_diag.py SCENE PKG OUT_PREFIX : where do the referee-depth holes of a blockout come from?
-> OUT_PREFIX.npz (hole pts world, frame ids), OUT_PREFIX.png (top-down: gray = all referee pts, red/green/blue = hole pts low/mid/high, yellow = cams),
   prints per-frame hole share and height-class split."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chk_in as CI
import torch

scene, pkgd, outp = sys.argv[1:4]
pkg = CI.Pkg(pkgd); M = CI.Metric(pkg)
sc = json.load(open(scene)); S2 = json.loads(json.dumps(sc)); fr = S2["frames"]
byid = {int(f["frame"]): f for f in fr}; n = max(max(byid), max(pkg.ref or [0])) + 1; lst = []
for i in range(n):
    f = dict(byid.get(i) or byid[min(byid, key=lambda k: abs(k - i))]); f["frame"] = i
    if i in pkg.cam:
        K, c2w = pkg.cam[i]; f["K"] = K.tolist(); f["c2w"] = c2w.tolist()
    lst.append(f)
S2["frames"] = lst
res = M.GR.passes(S2, pkg.ref, M.scale, raster=M.raster, scene_dir=os.path.dirname(os.path.abspath(scene)))
allp, holep, hf, per = [], [], [], []
for f in pkg.ref:
    d, idx = res[f]; idx = idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
    g = pkg.depth(f, referee=True)
    if g is None: continue
    g = cv2.resize(g, (idx.shape[1], idx.shape[0]), interpolation=cv2.INTER_NEAREST)
    v = (g > 0.1) & (g < 30); hit = idx > 0
    K, c2w = pkg.cam[f]; H, W = g.shape; sx = W / pkg.W; sy = H / pkg.H
    vv, uu = np.mgrid[0:H:2, 0:W:2]; z = g[vv, uu]; m = v[vv, uu]; hm = (~hit)[vv, uu] & m
    def bp(mask):
        x = ((uu[mask] + 0.5) / sx - K[0, 2]) / K[0, 0] * z[mask]; y = ((vv[mask] + 0.5) / sy - K[1, 2]) / K[1, 1] * z[mask]
        Xc = np.c_[x, y, z[mask]]; return Xc @ c2w[:3, :3].T + c2w[:3, 3]
    allp.append(bp(m)[::4]); hp = bp(hm); holep.append(hp); hf += [f] * len(hp)
    per.append((f, round(float((v & ~hit).sum() / max(v.sum(), 1)), 3)))
A = np.concatenate(allp); Hh = np.concatenate(holep) if holep else np.zeros((0, 3))
zf = np.percentile(A[:, 2], 2); zc = np.percentile(A[:, 2], 98)
cls = np.where(Hh[:, 2] < zf + 0.15, 0, np.where(Hh[:, 2] > zc - 0.25, 2, 1))
np.savez_compressed(outp + ".npz", hole=Hh.astype(np.float32), frame=np.asarray(hf, np.int32), allp=A.astype(np.float32), zf=zf, zc=zc)
print(json.dumps(dict(zf=round(float(zf), 2), zc=round(float(zc), 2), n_hole=len(Hh), split_floor_mid_ceil=[int((cls == k).sum()) for k in range(3)],
                      worst=sorted(per, key=lambda x: -x[1])[:10], mean=round(float(np.mean([p[1] for p in per])), 4))))
# top-down
lo = A[:, :2].min(0) - 0.5; hi = A[:, :2].max(0) + 0.5; s = 900 / max(hi - lo)
Wd, Hd = (np.ceil((hi - lo) * s)).astype(int) + 1
img = np.full((Hd, Wd, 3), 255, np.uint8)
def px(P): q = ((P[:, :2] - lo) * s).astype(int); return q[:, 0], Hd - 1 - q[:, 1]
x, y = px(A); img[y, x] = (190, 190, 190)
col = [(0, 0, 255), (0, 160, 0), (255, 0, 0)]
for k in range(3):
    P = Hh[cls == k]
    if len(P): x, y = px(P); img[y, x] = col[k]
# blockout footprints (static boxes), thin black
for o in sc["objects"]:
    if o.get("kind") == "human": continue
    for C in CI.solids(o):
        x, y = px(C[:, :2]); h = cv2.convexHull(np.c_[x, y].astype(np.int32)); cv2.polylines(img, [h], True, (0, 0, 0), 1)
cams = np.array([pkg.cam[f][1][:3, 3] for f in pkg.ref]); x, y = px(cams)
for a, b in zip(x, y): cv2.circle(img, (int(a), int(b)), 3, (0, 200, 255), -1)
cv2.imwrite(outp + ".png", img)
