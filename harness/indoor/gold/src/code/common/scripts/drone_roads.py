

import argparse, json, os
import numpy as np, cv2
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

P = (__import__('os').environ['V2B_PROJ'])
RAW = f"{P}/data/_unused/dronescapes_sample/data"
SCN = {"herculane": "herculane_DJI_0021_full", "gradistei": "gradistei_DJI_0787_0788_0789_combined_sliced_3510_13110",
       "atanasie": "atanasie_DJI_0652_full", "olanesti": "olanesti_DJI_0416_full",
       "petrova": "petrova_DJI_0525_0526_combined_sliced_2850_11850", "barsana": "barsana_DJI_0500_0501_combined_sliced_2700_14700"}
CLS = {"road": 3, "water": 5}
CELL, TILE = 1.0, 12.0

def find(kind, scene, i):
    for split in ("validation_set", "semisupervised_set", "train_set", "test_set"):
        for sub in ("", "part0/"):
            f = f"{RAW}/{split}/{kind}/{sub}{scene}_{i}.npz"
            if os.path.exists(f):
                return f
    return None

def load_sem(scene, i):
    for kind in ("semantic_segprop8", "semantic_mask2former_swin_mapillary_converted"):
        f = find(kind, scene, i)
        if f:
            a = np.load(f)["arr_0"]
            return (a.argmax(-1) if a.ndim == 3 else a).astype(np.uint8), kind
    return None, None

def terrain_interp(sc):
    V = np.array([v for o in sc["objects"] if o["category"] in ("terrain", "ground") and "poly" in o for v in o["poly"]], float)
    lin = LinearNDInterpolator(V[:, :2], V[:, 2]); near = NearestNDInterpolator(V[:, :2], V[:, 2])
    return lambda xy: np.where(np.isnan(z := lin(xy)), near(xy), z)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    D = f"{P}/data/_unused/gt_blockout/dronescapes/{a.key}"; sc = json.load(open(f"{D}/scene.json"))
    scene = SCN[a.key.split("_")[0]]
    pts = {c: [] for c in CLS}; allp = []; used = Counter_ = {}
    nf = 0
    for fr in sc["frames"]:
        i = int(os.path.basename(fr["image"]).split(".")[0])
        sem, kind = load_sem(scene, i); df = find("depth_sfm_manual202204", scene, i)
        if sem is None or df is None:
            continue
        d = np.load(df)["arr_0"].astype(np.float32); K = np.array(fr["K"]); T = np.array(fr["c2w"])
        Hh, Ww = d.shape
        if sem.shape != d.shape:
            sem = cv2.resize(sem, (Ww, Hh), interpolation=cv2.INTER_NEAREST)
        v, u = np.mgrid[0:Hh:2, 0:Ww:2]; dd = d[::2, ::2]; ss = sem[::2, ::2]
        m = (dd > 0) & (dd < 400) & np.isfinite(dd)
        X = np.stack([(u[m] - K[0, 2] + .5) / K[0, 0] * dd[m], (v[m] - K[1, 2] + .5) / K[1, 1] * dd[m], dd[m]], 1)
        Xw = X @ T[:3, :3].T + T[:3, 3]; lab = ss[m]
        allp.append(np.c_[Xw, lab]); nf += 1; used[kind] = used.get(kind, 0) + 1
    if not allp:
        raise SystemExit("no semantic frames")
    A = np.concatenate(allp); xy = A[:, :2]; lab = A[:, 3].astype(int)
    lo = xy.min(0); n = np.ceil((xy.max(0) - lo) / CELL).astype(int) + 1
    ij = ((xy - lo) / CELL).astype(int); flat = ij[:, 0] * n[1] + ij[:, 1]
    tot = np.bincount(flat, minlength=n[0] * n[1]).reshape(n)
    zt = terrain_interp(sc)
    objs = []; stats = dict(frames=nf, label_source=used)
    for c, k in CLS.items():
        sel = lab == k
        cnt = np.bincount(flat[sel], minlength=n[0] * n[1]).reshape(n)
        zsum = np.bincount(flat[sel], weights=A[sel, 2], minlength=n[0] * n[1]).reshape(n)
        mk = (tot >= 2) & (cnt >= 0.5 * tot)
        mk = ndimage.binary_closing(ndimage.binary_opening(mk, iterations=1), iterations=2)
        lb, nl = ndimage.label(mk)
        if nl:
            sz = ndimage.sum(mk, lb, range(1, nl + 1))
            for q, s in enumerate(sz):
                if s < 12:
                    mk[lb == q + 1] = False
        zc = np.where(cnt > 0, zsum / np.maximum(cnt, 1), np.nan)
        npoly = 0; area = 0.0
        tc = int(TILE / CELL)
        for ti in range(0, n[0], tc):
            for tj in range(0, n[1], tc):
                sub = mk[ti:ti + tc + 1, tj:tj + tc + 1].astype(np.uint8)
                if sub.sum() < 4:
                    continue
                cs, _ = cv2.findContours(sub.T.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cn in cs:
                    cn = cv2.approxPolyDP(cn, 0.6 / CELL, True)[:, 0, :]
                    if len(cn) < 3 or cv2.contourArea(cn.astype(np.float32)) < 3:
                        continue
                    gx = lo[0] + (ti + cn[:, 0] + 0.5) * CELL; gy = lo[1] + (tj + cn[:, 1] + 0.5) * CELL
                    g = np.c_[gx, gy]; zt_ = zt(g)
                    ii = np.clip(ti + cn[:, 0], 0, n[0] - 1); jj = np.clip(tj + cn[:, 1], 0, n[1] - 1)
                    zp = zc[ii, jj]; zp = np.where(np.isnan(zp), zt_, zp)
                    z = np.maximum(zt_, zp) + 0.12
                    objs.append(dict(id=f"{c}_{len(objs)}", category=c, kind="stuff", poly=np.round(np.c_[g, z], 3).tolist(),
                                     thickness=0.10, src="semantic_segprop8+sfm_depth", fitted="label_vote_1m_tile12m"))
                    npoly += 1; area += cv2.contourArea(cn.astype(np.float32)) * CELL * CELL
        stats[c] = dict(polys=npoly, area_m2=round(area, 1), cells=int(mk.sum()))
    out = a.out or f"{D}/scene_roads.json"
    sc2 = dict(sc); sc2["objects"] = [o for o in sc["objects"] if o["category"] not in CLS] + objs
    sc2["landcover"] = dict(version="drone_roads v1", **stats)
    json.dump(sc2, open(out, "w"))
    print(a.key, stats, "->", out)

if __name__ == "__main__":
    main()
