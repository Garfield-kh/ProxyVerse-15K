

import sys, os, json, time, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK, P
from PIL import Image
from scipy.ndimage import median_filter
key = sys.argv[1]; S = f"{WK}/segs/{key}"; wd = f"{S}/obj_work"; os.makedirs(wd, exist_ok=True); t0 = time.time()
cm = json.load(open(f"{S}/cameras.json")); seg = json.load(open(f"{S}/seg.json")); N = len(cm["frames"]); W, H = cm["width"], cm["height"]
ims = [Image.open(f"{S}/frames/{i:05d}.jpg").convert("RGB") for i in range(N)]
dev = "cuda"

COCO = f"{P}/ckpt/m2f_coco_panoptic"
if not os.path.exists(f"{wd}/pan.npz"):
    from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(COCO); proc.size = {'shortest_edge': 640, 'longest_edge': 1333}
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(COCO).to(dev).eval().half()
    maps, segs = [], []
    with torch.no_grad():
        for im in ims:
            inp = proc(images=im, return_tensors='pt').to(dev); o = m2f(pixel_values=inp['pixel_values'].half())
            r = proc.post_process_panoptic_segmentation(o, threshold=0.5, overlap_mask_area_threshold=0.8, label_ids_to_fuse=set(range(80, 133)), target_sizes=[(H, W)])[0]
            maps.append(r['segmentation'].cpu().numpy().astype(np.uint16))
            segs.append([dict(id=int(s['id']), label=int(s['label_id']), score=round(float(s['score']), 3)) for s in r['segments_info']])
    np.savez_compressed(f"{wd}/pan.npz", pan=np.stack(maps)); json.dump(segs, open(f"{wd}/pan_segments.json", "w"))
    del m2f; torch.cuda.empty_cache()
pan = np.load(f"{wd}/pan.npz")["pan"]; segs = json.load(open(f"{wd}/pan_segments.json"))
person = np.zeros((N, H, W), bool); pfr = []
for f in range(N):
    ids = [s["id"] for s in segs[f] if s["label"] == 0 and s["score"] >= 0.5]
    person[f] = np.isin(pan[f], ids) if ids else False
    pfr.append(dict(f=f, n=len(ids), frac=round(float(person[f].mean()), 4)))
person_d = np.stack([cv2.dilate(p.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for p in person])
print("pan done", round(time.time() - t0, 1), "person frames", sum(p["n"] > 0 for p in pfr), flush=True)

Pw = np.load(f"{S}/points_sd.npz")["P"].astype(np.float64)
SP = np.zeros((N, H, W), np.float32)
for f, fr in enumerate(cm["frames"]):
    K = np.array(fr["K"]); C = np.array(fr["c2w"]); Rcw = C[:3, :3].T; X = (Pw - C[:3, 3]) @ Rcw.T
    m = (X[:, 2] > 0.1) & (X[:, 2] < 12); X = X[m]
    u = np.round(K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]).astype(int); v = np.round(K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); z = X[ok, 2].astype(np.float32); pix = v[ok] * W + u[ok]
    zb = np.full(H * W, np.inf, np.float32); np.minimum.at(zb, pix, z); zb[~np.isfinite(zb)] = 0
    SP[f] = zb.reshape(H, W)

from moge.model.v2 import MoGeModel
mg = MoGeModel.from_pretrained(f"{P}/ckpt/moge2/model.pt").to(dev).eval()
D = np.zeros((N, H, W), np.float32); MK = np.zeros((N, H, W), bool)
with torch.no_grad():
    for f in range(N):
        x = torch.tensor(np.asarray(ims[f]), dtype=torch.float32, device=dev).permute(2, 0, 1) / 255.0
        o = mg.infer(x, fov_x=90.0)
        D[f] = o["depth"].float().cpu().numpy(); MK[f] = o["mask"].cpu().numpy().astype(bool)
del mg; torch.cuda.empty_cache()
D[~np.isfinite(D)] = 0
sc = np.full(N, np.nan); npair = np.zeros(N, int)
for f in range(N):
    m = (SP[f] > 0.2) & (SP[f] < 8) & MK[f] & (D[f] > 0.1) & ~person_d[f]
    npair[f] = int(m.sum())
    if m.sum() >= 80:
        r = SP[f][m] / D[f][m]; r = r[(r > 0.3) & (r < 3)]
        if len(r) >= 50:

            lr = np.log(r); h, b = np.histogram(lr, np.arange(-1.2, 1.2, 0.02)); h = np.convolve(h, np.ones(5) / 5, "same")
            s_ = float(np.exp((b[np.argmax(h)] + b[np.argmax(h) + 1]) / 2))
            for _ in range(3):
                rr = r[np.abs(r / s_ - 1) < 0.10]
                if len(rr) < 30: break
                s_ = float(np.median(rr))
            sc[f] = s_
ok = np.isfinite(sc); gs = float(np.nanmedian(sc)) if ok.any() else 1.0
scf = np.where(ok, sc, gs); scs = median_filter(scf, size=5, mode="nearest")
DS = (D * scs[:, None, None]).astype(np.float32)

SMAP = os.environ.get("NYM_SCALEMAP", "0") == "1"
if SMAP:
    from scipy.ndimage import gaussian_filter
    GX, GY = 8, 6
    for f in range(N):
        m = (SP[f] > 0.2) & (SP[f] < 8) & MK[f] & (DS[f] > 0.1) & ~person_d[f]
        if m.sum() < 200:
            continue
        lr = np.zeros((GY, GX)); wt = np.zeros((GY, GX))
        vv, uu = np.nonzero(m); r = np.log(SP[f][m] / DS[f][m]); keep = (r < np.log(1.15)) & (r > -0.6)
        vv, uu, r = vv[keep], uu[keep], r[keep]
        gi = np.minimum(vv * GY // H, GY - 1); gj = np.minimum(uu * GX // W, GX - 1)
        for a_ in range(GY):
            for b_ in range(GX):
                q = r[(gi == a_) & (gj == b_)]
                if len(q) >= 15:
                    lr[a_, b_] = np.median(q); wt[a_, b_] = 1
        if wt.sum() < 4:
            continue
        num = gaussian_filter(lr * wt, 1.0); den = gaussian_filter(wt, 1.0)
        mp = np.clip(np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0), -0.4, 0.4)
        DS[f] = DS[f] * np.exp(cv2.resize(mp.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR))

EDGE = np.zeros_like(MK)
for f in range(N):
    d = DS[f]; gx = np.abs(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)); gy = np.abs(cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3))
    EDGE[f] = (np.maximum(gx, gy) / np.maximum(d, 1e-3)) > 0.25
abs_rel = []
for f in range(N):
    m = (SP[f] > 0.2) & (SP[f] < 8) & MK[f] & ~person_d[f]
    if m.sum() > 50:
        abs_rel.append(float(np.median(np.abs(DS[f][m] - SP[f][m]) / SP[f][m])))
np.savez_compressed(f"{wd}/est_depth.npz", d=DS.astype(np.float16), mask=MK)
print("moge done", "scalemap" if SMAP else "", round(time.time() - t0, 1), "scale med", round(gs, 3), "scale p10/p90", np.round(np.nanpercentile(sc, [10, 90]), 3) if ok.any() else None,
      "absrel vs sparse GT med", round(float(np.median(abs_rel)), 4) if abs_rel else None, flush=True)

import open3d as o3d
vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.03, sdf_trunc=0.12, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
for f, fr in enumerate(cm["frames"]):
    K = np.array(fr["K"]); C = np.array(fr["c2w"])
    d = DS[f].copy(); d[~MK[f] | person_d[f] | EDGE[f] | (d > 5.0)] = 0
    intr = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(np.asarray(ims[f]))), o3d.geometry.Image(d.astype(np.float32)),
                                                              depth_scale=1.0, depth_trunc=5.0, convert_rgb_to_intensity=False)
    vol.integrate(rgbd, intr, np.linalg.inv(C))
mesh = vol.extract_triangle_mesh()
tc, ntc, _ = mesh.cluster_connected_triangles(); tc = np.asarray(tc); ntc = np.asarray(ntc)
mesh.remove_triangles_by_mask(ntc[tc] < 500); mesh.remove_unreferenced_vertices()
V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
lo = np.array(seg["crop_lo"]); hi = np.array(seg["crop_hi"]); cen = V[F].mean(1); keep = np.all((cen >= lo) & (cen <= hi), 1)
F = F[keep]; u_, inv = np.unique(F.ravel(), return_inverse=True); V = V[u_]; F = inv.reshape(-1, 3)
np.savez_compressed(f"{S}/mesh_crop.npz", V=V.astype(np.float32), F=F.astype(np.int32))
print("tsdf done", round(time.time() - t0, 1), "tris", len(F), flush=True)

sys.path.insert(0, f"{P}/code_sim/sim2blockout")
import rendering as RD
GT = RD.GTRenderer([(V.astype(float), F.astype(np.int64))])
MD = np.stack([np.asarray(GT.frame(cm, f, 1.0, shade=False)[0], np.float32) for f in range(N)])
np.savez_compressed(f"{wd}/mesh_depth.npz", d=MD.astype(np.float16))

REF = np.zeros_like(SP); cov = []
for f in range(N):
    s = SP[f].copy(); s[s <= 0] = np.inf
    s = -cv2.dilate(-s, np.ones((3, 3), np.uint8)); s[~np.isfinite(s)] = 0
    occl = (MD[f] > 0.05) & (s > 1.08 * MD[f] + 0.08)
    s[occl | person_d[f]] = 0
    REF[f] = s; cov.append(float((s > 0).mean()))
np.savez_compressed(f"{wd}/sparse_gt.npz", d=REF.astype(np.float32))
agree = []
for f in range(N):
    m = (REF[f] > 0) & (MD[f] > 0.05)
    if m.sum() > 50:
        agree.append(float(np.mean(np.abs(MD[f][m] - REF[f][m]) / REF[f][m] < 0.1)))
qc = dict(person_frames=[p for p in pfr if p["n"] > 0], n_person_frames=int(sum(p["n"] > 0 for p in pfr)), moge_scale_median=gs,
          moge_scale_p10_p90=(np.nanpercentile(sc, [10, 90]).round(4).tolist() if ok.any() else None), frames_scale_fitted=int(ok.sum()),
          est_absrel_vs_sparse_gt_median=(float(np.median(abs_rel)) if abs_rel else None), scalemap=SMAP, mesh_tris=int(len(F)),
          referee_coverage_mean=float(np.mean(cov)), referee_coverage_p10_p90=np.percentile(cov, [10, 90]).round(4).tolist(),
          fused_mesh_vs_sparse_gt_within10pct_mean=(float(np.mean(agree)) if agree else None), wall_s=round(time.time() - t0, 1))
json.dump(qc, open(f"{S}/geom_qc.json", "w"), indent=1)
print(key, json.dumps({k: v for k, v in qc.items() if k != "person_frames"}), flush=True)
