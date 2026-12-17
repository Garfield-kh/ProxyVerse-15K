#!/usr/bin/env python
# [physai pilot copy: ST/OUT -> physai_pilot]
"""camcache.py (PRECOMP): per-frame front-camera evidence cache for the DS rebuild lanes.
seg  : Mask2Former Swin-L Mapillary-Vistas semantic (65 raw classes) at full image res + compact class map.
depth: DA3-GIANT-1.1 (multi-view chunks, pose-conditioned with dataset K/c2w) -> per-frame robust median-ratio
       alignment to projected LiDAR (materials/sensor_depth) -> float16 metres at sensor_depth res + conf + valid.
Worker: python camcache.py --worker NAME --gpu G   (claims keys from QUEUE via atomic mkdir)."""
import argparse, json, os, sys, time, glob
_T = os.environ.get("CC_THREADS", "4"); os.environ["OMP_NUM_THREADS"] = _T; os.environ["MKL_NUM_THREADS"] = _T
import numpy as np, cv2, torch
torch.set_num_threads(int(_T))
ST = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/_staging')
OUT = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/camcache')
M2F = next((d for d in (os.environ.get("PV_CKPT", "") + '/m2f_mapillary', os.environ["V2B_PROJ"] + '/ckpt/m2f_mapillary') if os.path.isdir(d)), None)   # facebook/mask2former-swin-large-mapillary-vistas-semantic
if M2F is None:
    raise SystemExit("Mask2Former Mapillary weights not found: put facebook/mask2former-swin-large-mapillary-vistas-semantic at $PV_CKPT/m2f_mapillary or $V2B_PROJ/ckpt/m2f_mapillary")
DA3 = (os.environ["PV_EXT"] + '/ext_depth/ckpt/DA3-GIANT-1.1')
# compact classes (id: name, mapillary ids)
CC = [(0, "other", []), (1, "vegetation", [30]), (2, "terrain", [29]), (3, "sky", [27]),
      (4, "road", [13, 7, 8, 10, 14, 23, 24, 36, 41, 43, 12]), (5, "sidewalk", [15, 11, 9]), (6, "curb", [2]),
      (7, "building", [17, 6, 16, 18]), (8, "fence_barrier", [3, 4, 5]), (9, "vehicle", list(range(52, 63))),
      (10, "person_rider", [19, 20, 21, 22]), (11, "pole", [44, 45, 46, 47]), (12, "sign_light", [48, 49, 50, 32, 35]),
      (13, "street_furniture", [33, 34, 37, 38, 39, 40, 42, 51]), (14, "water_mountain_sand_snow", [25, 26, 28, 31]),
      (15, "ego", [63, 64]), (16, "animal", [0, 1])]
LUT = np.zeros(256, np.uint8)
for cid, _, ids in CC:
    for i in ids: LUT[i] = cid
LUT[255] = 0

def load_frames(key):
    st = f"{ST}/{key}"; FT = json.load(open(f"{st}/referee/frames.json"))
    vis = set(FT["visible"]); return st, FT, vis

def run_seg(model, proc, paths, dev, bs=6):
    out = []
    for i in range(0, len(paths), bs):
        ims = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths[i:i + bs]]
        inp = proc(images=ims, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = model(**inp)
        sem = proc.post_process_semantic_segmentation(o, target_sizes=[im.shape[:2] for im in ims])
        out += [s.to(torch.uint8).cpu().numpy() for s in sem]
    return out

def w2c_of(c2w): return np.linalg.inv(np.asarray(c2w, np.float64))

def process_key(key, segm, proc, da3, dev, res, chunk):
    st, FT, vis = load_frames(key); n = len(FT["frames"]); W, H = FT["width"], FT["height"]
    od = f"{OUT}/{key}"; t0 = time.time()
    for sub in ["seg", "depth", "_heldout_eval_only/seg", "_heldout_eval_only/depth"]: os.makedirs(f"{od}/{sub}", exist_ok=True)
    paths = [f"{st}/materials/frames_all/{f:05d}.jpg" for f in range(n)]
    dirof = lambda f: od if f in vis else f"{od}/_heldout_eval_only"
    # ---- seg
    sems = run_seg(segm, proc, paths, dev)
    for f, s in enumerate(sems):
        cv2.imwrite(f"{dirof(f)}/seg/{f:05d}_mly.png", s); cv2.imwrite(f"{dirof(f)}/seg/{f:05d}_cls.png", LUT[s])
    t_seg = time.time() - t0
    # ---- depth (chunks of consecutive frames, pose-conditioned)
    sd0 = cv2.imread(f"{st}/materials/sensor_depth/{min(vis):05d}.png", -1); hs, ws = sd0.shape
    rows = []; scales = {}
    raw = {}
    for c0 in range(0, n, chunk):
        idx = list(range(c0, min(n, c0 + chunk)))
        if len(idx) < 4 and c0 > 0: idx = list(range(max(0, n - chunk), n))
        ext = np.stack([w2c_of(FT["frames"][f]["c2w"]) for f in idx]).astype(np.float32)
        K = np.stack([np.asarray(FT["frames"][f]["K"], np.float32) for f in idx])
        with torch.no_grad():
            pr = da3.inference([paths[f] for f in idx], extrinsics=ext, intrinsics=K, process_res=res)
        for j, f in enumerate(idx):
            d = cv2.resize(pr.depth[j].astype(np.float32), (ws, hs), interpolation=cv2.INTER_LINEAR)
            cf = cv2.resize(pr.conf[j].astype(np.float32), (ws, hs), interpolation=cv2.INTER_LINEAR) if pr.conf is not None else np.ones_like(d)
            raw[f] = (d, cf)
    for f in range(n):
        d, cf = raw[f]
        cls_s = cv2.resize(LUT[sems[f]], (ws, hs), interpolation=cv2.INTER_NEAREST)
        sky = cls_s == 3; ego = cls_s == 15
        sdp = f"{st}/materials/sensor_depth/{f:05d}.png"
        if f in vis and os.path.exists(sdp):
            sd = cv2.imread(sdp, -1).astype(np.float32); m = (sd > 0) & (sd < 65535); sd = sd * 1e-3
            m &= (sd > 1.0) & (sd < 80) & (d > 1e-3) & ~sky & ~ego
            if m.sum() >= 50:
                lr = np.log(sd[m] / d[m]); r = float(np.exp(np.median(lr))); mad = float(np.median(np.abs(lr - np.log(r))))
                scales[f] = (r, int(m.sum()), mad)
    sc_vis = sorted(scales)
    for f in range(n):
        d, cf = raw[f]
        if f in scales: r, nl, mad = scales[f]; src = "lidar"
        else:
            near = sorted(sc_vis, key=lambda g: abs(g - f))[:4]
            r = float(np.median([scales[g][0] for g in near])) if near else 1.0; nl, mad = 0, -1.0; src = "neighbour" if near else "none"
        da = d * r
        cls_s = cv2.resize(LUT[sems[f]], (ws, hs), interpolation=cv2.INTER_NEAREST)
        thr = np.percentile(cf, 20)
        valid = (cf >= thr) & (cls_s != 3) & (cls_s != 15) & (da > 0.3) & (da < 300)
        absrel = -1.0
        if f in vis and os.path.exists(f"{st}/materials/sensor_depth/{f:05d}.png"):
            sd = cv2.imread(f"{st}/materials/sensor_depth/{f:05d}.png", -1).astype(np.float32); m = (sd > 0) & (sd < 65535) & (cls_s != 3)
            sd *= 1e-3; m &= sd > 1.0
            if m.sum() > 50: absrel = float(np.median(np.abs(da[m] - sd[m]) / sd[m]))
        np.savez_compressed(f"{dirof(f)}/depth/{f:05d}.npz", depth=da.astype(np.float16), conf=cf.astype(np.float16),
                            valid=valid.astype(np.uint8), scale=np.float32(r), scale_src=src, n_lidar=np.int32(nl),
                            log_mad=np.float32(mad), absrel_lidar=np.float32(absrel))
        rows.append((f, int(f in vis), src, round(r, 4), nl, round(mad, 4), round(absrel, 4)))
    with open(f"{od}/frames.tsv", "w") as fh:
        fh.write("frame\tvisible\tscale_src\tscale\tn_lidar\tlog_mad\tabsrel_lidar\n")
        for r_ in rows: fh.write("\t".join(map(str, r_)) + "\n")
    ar = [r_[6] for r_ in rows if r_[6] >= 0]
    meta = dict(key=key, n_frames=n, n_visible=len(vis), width=W, height=H, depth_hw=[hs, ws], seg_hw=[H, W],
                heldout=sorted(set(range(n)) - vis), da3=DA3, da3_process_res=res, chunk=chunk, m2f=M2F,
                median_absrel_lidar=float(np.median(ar)) if ar else None, sec_seg=round(t_seg, 1), sec_total=round(time.time() - t0, 1))
    json.dump(meta, open(f"{od}/meta.json", "w"), indent=1)
    return meta

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", required=True); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--queue", default=f"{OUT}/_queue.txt"); ap.add_argument("--res", type=int, default=756); ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--keys", default=None); ap.add_argument("--mem_gb", type=float, default=0)
    a = ap.parse_args(); dev = "cuda"
    if a.mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 1024**3 / torch.cuda.get_device_properties(0).total_memory), 0)
    from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
    proc = Mask2FormerImageProcessor.from_pretrained(M2F)
    segm = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).to(dev).eval()
    from depth_anything_3.api import DepthAnything3
    da3 = DepthAnything3.from_pretrained(DA3).to(dev).eval()
    keys = a.keys.split(",") if a.keys else [l.split()[0] for l in open(a.queue) if l.strip()]
    os.makedirs(f"{OUT}/_claim", exist_ok=True)
    for k in keys:
        if os.path.exists(f"{OUT}/{k}/meta.json"): continue
        try: os.mkdir(f"{OUT}/_claim/{k}")
        except FileExistsError: continue
        open(f"{OUT}/_claim/{k}/who", "w").write(f"{a.worker} gpu{a.gpu} {time.strftime('%H:%M:%S')}\n")
        try:
            m = process_key(k, segm, proc, da3, dev, a.res, a.chunk)
            print(f"DONE {k} n={m['n_frames']} absrel={m['median_absrel_lidar']} sec={m['sec_total']} peakGB={torch.cuda.max_memory_reserved()/1024**3:.1f}", flush=True)
            with open(f"{OUT}/_done.log", "a") as fh: fh.write(f"{k}\t{m['n_frames']}\t{a.worker}\t{m['sec_total']}\t{m['median_absrel_lidar']}\n")
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"FAIL {k} {e}", flush=True)
            with open(f"{OUT}/_fail.log", "a") as fh: fh.write(f"{k}\t{a.worker}\t{e}\n")
        torch.cuda.empty_cache()

if __name__ == "__main__": main()
