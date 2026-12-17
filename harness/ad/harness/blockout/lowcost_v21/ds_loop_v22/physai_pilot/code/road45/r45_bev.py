"""road45 BEV cache for one physai segment:  python r45_bev.py KEY  -> road45/bev/<KEY>.npz
0.5 m cells over all LiDAR of every 2nd frame (<=120 m from the camera):
  zlow     : 5th-percentile z of the cell (lower envelope)
  ground pts = points with z < zlow + 0.25 m
  road_v / oth_v : front-camera seg votes of ground pts (road | sidewalk/terrain/vegetation/building/wall/fence)
  zg       : median z of ground pts;  it_med : median intensity of ground pts
plus the list of labelled-road ground points (x, y, z, intensity) for paint extraction, and a 2 m terrain lower envelope."""
import sys, time, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r45_common import *


def cell_percentile(cid, z, q):
    o = np.lexsort((z, cid)); cs = cid[o]; zs = z[o]
    u, st, cnt = np.unique(cs, return_index=True, return_counts=True)
    k = st + np.minimum((cnt * q).astype(int), cnt - 1)
    return u, zs[k], cnt


def main(K):
    t0 = time.time()
    X, I, L, F = load_points(K)
    lo = X[:, :2].min(0) - 2; hi = X[:, :2].max(0) + 2
    shp = tuple((np.ceil((hi - lo) / CELL)).astype(int) + 1)
    ij = grid_of(X[:, :2], lo); cid = ij[:, 0] * shp[1] + ij[:, 1]
    u, zl, cnt = cell_percentile(cid, X[:, 2], 0.05)
    zlow = np.full(shp[0] * shp[1], np.nan, np.float32); zlow[u] = zl
    nall = np.zeros(shp[0] * shp[1], np.int32); nall[u] = cnt
    g = X[:, 2] < zlow[cid] + 0.25
    lab = L[g]; c = cid[g]
    road_v = np.bincount(c[lab == ROAD], minlength=len(zlow)).astype(np.int32)
    oth = np.isin(lab, [SIDEWALK, VEG, TERRAIN, BUILDING, WALL, FENCE])
    oth_v = np.bincount(c[oth], minlength=len(zlow)).astype(np.int32)
    side_v = np.bincount(c[lab == SIDEWALK], minlength=len(zlow)).astype(np.int32)
    ug, zgm, ng = cell_percentile(c, X[g, 2], 0.5)
    zg = np.full(len(zlow), np.nan, np.float32); zg[ug] = zgm
    ngnd = np.zeros(len(zlow), np.int32); ngnd[ug] = ng
    ui, itm, _ = cell_percentile(c, I[g].astype(np.float32), 0.5)
    _, z90, _ = cell_percentile(c, X[g, 2], 0.9); _, z10, _ = cell_percentile(c, X[g, 2], 0.1)
    zsp = np.full(len(zlow), np.nan, np.float32); zsp[ug] = z90 - z10     # ground roughness (p90-p10 of ground pts)
    _, i90, _ = cell_percentile(c, I[g].astype(np.float32), 0.9); _, i10, _ = cell_percentile(c, I[g].astype(np.float32), 0.1)
    isp = np.full(len(zlow), np.nan, np.float32); isp[ui] = i90 - i10
    it_med = np.full(len(zlow), np.nan, np.float32); it_med[ui] = itm
    # labelled road ground points for paint (keep all; subsample to <= 6M)
    from scipy.spatial import cKDTree
    eg = ego_track(seq_of(K)); de, _ = cKDTree(eg[:, :2]).query(X[:, :2])
    rp = g & (de < 45.0)      # all LiDAR ground points within 45 m of the ego path (paint candidates; no seg filter)
    RP = np.c_[X[rp], I[rp].astype(np.float32), F[rp].astype(np.float32)]
    if len(RP) > 6_000_000: RP = RP[np.random.default_rng(0).choice(len(RP), 6_000_000, replace=False)]
    # 2 m terrain lower envelope (all points, 2nd percentile) for the optional terrain TIN
    lo2 = lo; shp2 = tuple((np.ceil((hi - lo2) / 2.0)).astype(int) + 1)
    ij2 = grid_of(X[:, :2], lo2, 2.0); cid2 = ij2[:, 0] * shp2[1] + ij2[:, 1]
    u2, z2, n2 = cell_percentile(cid2, X[:, 2], 0.02)
    zlow2 = np.full(shp2[0] * shp2[1], np.nan, np.float32); zlow2[u2] = z2
    n2a = np.zeros(shp2[0] * shp2[1], np.int32); n2a[u2] = n2
    R = lambda a: a.reshape(shp)
    np.savez_compressed(f"{R45}/bev/{K}.npz", lo=lo, shape=np.array(shp), cell=CELL, zlow=R(zlow), nall=R(nall), zg=R(zg), ngnd=R(ngnd),
                        road_v=R(road_v), oth_v=R(oth_v), side_v=R(side_v), it_med=R(it_med), zsp=R(zsp), isp=R(isp), road_pts=RP.astype(np.float32),
                        zlow2=zlow2.reshape(shp2), n2=n2a.reshape(shp2), lo2=lo2, ego=ego_track(seq_of(K)))
    print(json.dumps(dict(key=K, n_pts=int(len(X)), shape=[int(a) for a in shp], n_road_pts=int(len(RP)), secs=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]: main(k)
