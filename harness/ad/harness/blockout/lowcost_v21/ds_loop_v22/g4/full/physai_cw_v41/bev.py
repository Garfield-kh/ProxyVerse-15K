#!/usr/bin/env python3
"""bev.py SCENE KEY OUTDIR (physai_cw_v41): project photos onto the road surface as a top view (0.1 m cells), only pixels with photo segmentation = road (0), within 4-14 m, lower half of the image.
Ground height = median of LiDAR ground points per 1 m cell (without points: nearest camera height - camera height above ground). Outputs OUTDIR/bev.npz (gray mean, count, origin, cell size) and bev.png."""
import json, os, sys, numpy as np, cv2
from scipy.spatial import cKDTree
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
RES = 0.1
def main(sin, key, out):
    os.makedirs(out, exist_ok=True); S = json.load(open(sin)); st = f'{ST}/{key}/materials'
    CAM = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames']]); W, H = S['width'], S['height']
    P = np.load(st + '/points.npz')['P']; kd = cKDTree(P[:, :2])
    hs = []
    for c in CAM[::5]:
        z = P[kd.query_ball_point(c[:2], 4.0), 2]; z = z[z < c[2] - 0.5]
        if len(z) > 20: hs.append(c[2] - np.median(z))
    camh = float(np.median(hs)) if hs else 1.5
    lo = CAM[:, :2].min(0) - 20; hi = CAM[:, :2].max(0) + 20
    nx, ny = int((hi[0] - lo[0]) / RES) + 1, int((hi[1] - lo[1]) / RES) + 1
    # ground height: 1 m cells, median of LiDAR points within +-0.6 of camera height - camh
    g1 = 1.0; gx, gy = int((hi[0] - lo[0]) / g1) + 1, int((hi[1] - lo[1]) / g1) + 1
    tc = cKDTree(CAM[:, :2]); _, ci = tc.query(P[:, :2]); zref = CAM[ci, 2] - camh
    m = (np.abs(P[:, 2] - zref) < 0.6) & (P[:, 0] > lo[0]) & (P[:, 1] > lo[1]) & (P[:, 0] < hi[0]) & (P[:, 1] < hi[1])
    ix = ((P[m, 0] - lo[0]) / g1).astype(int); iy = ((P[m, 1] - lo[1]) / g1).astype(int)
    Zs = np.zeros((gy, gx)); Zn = np.zeros((gy, gx)); np.add.at(Zs, (iy, ix), P[m, 2]); np.add.at(Zn, (iy, ix), 1)
    XX, YY = np.meshgrid(lo[0] + (np.arange(gx) + .5) * g1, lo[1] + (np.arange(gy) + .5) * g1)
    _, cj = tc.query(np.c_[XX.ravel(), YY.ravel()]); Zd = (CAM[cj, 2] - camh).reshape(gy, gx)
    ZG = np.where(Zn >= 3, Zs / np.maximum(Zn, 1), Zd)
    SUM = np.zeros((ny, nx), np.float32); CNT = np.zeros((ny, nx), np.float32)
    for fi in range(0, len(S['frames']), 2):
        sp = f'{st}/labels/seg/{fi:05d}.png'; ip = f'{st}/frames_all/{fi:05d}.jpg'
        if not (os.path.exists(sp) and os.path.exists(ip)): continue
        c2w = np.asarray(S['frames'][fi]['c2w'], float); Mi = np.linalg.inv(c2w); K = np.asarray(S['frames'][fi]['K'], float)
        c = c2w[:3, 3]; fwd = c2w[:3, 2][:2]; fwd /= np.linalg.norm(fwd) + 1e-9
        # candidate cells: sector 4-14 m in front of the camera
        x0, x1 = int((c[0] - 15 - lo[0]) / RES), int((c[0] + 15 - lo[0]) / RES); y0, y1 = int((c[1] - 15 - lo[1]) / RES), int((c[1] + 15 - lo[1]) / RES)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, nx), min(y1, ny)
        jj, ii = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); jj = jj.ravel(); ii = ii.ravel()
        X = lo[0] + (jj + .5) * RES; Y = lo[1] + (ii + .5) * RES
        dx, dy = X - c[0], Y - c[1]; d = np.hypot(dx, dy); fw = dx * fwd[0] + dy * fwd[1]
        k = (d > 4) & (d < 14) & (fw > 3); jj, ii, X, Y = jj[k], ii[k], X[k], Y[k]
        Z = ZG[((Y - lo[1]) / g1).astype(int).clip(0, gy - 1), ((X - lo[0]) / g1).astype(int).clip(0, gx - 1)]
        Xc = (Mi[:3, :3] @ np.c_[X, Y, Z].T + Mi[:3, 3:4]).T
        uv = (K @ Xc.T).T; uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
        ok = (Xc[:, 2] > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= H * 0.5) & (uv[:, 1] < H - 1)
        im = cv2.imread(ip, 0); sg = cv2.imread(sp, -1)
        su, sv = im.shape[1] / W, im.shape[0] / H; tu, tv = sg.shape[1] / W, sg.shape[0] / H
        u = uv[ok]; g = im[(u[:, 1] * sv).astype(int), (u[:, 0] * su).astype(int)]; s = sg[(u[:, 1] * tv).astype(int), (u[:, 0] * tu).astype(int)]
        r = s == 0
        np.add.at(SUM, (ii[ok][r], jj[ok][r]), g[r]); np.add.at(CNT, (ii[ok][r], jj[ok][r]), 1)
    G = np.where(CNT > 0, SUM / np.maximum(CNT, 1), 0).astype(np.float32)
    np.savez_compressed(out + '/bev.npz', G=G, C=CNT, lo=lo, res=RES, camh=camh)
    cv2.imwrite(out + '/bev.png', np.flipud(G.clip(0, 255).astype(np.uint8)))
    print(key, 'bev', G.shape, 'cells', int((CNT > 0).sum()), 'camh %.2f' % camh)
if __name__ == '__main__': main(*sys.argv[1:4])
