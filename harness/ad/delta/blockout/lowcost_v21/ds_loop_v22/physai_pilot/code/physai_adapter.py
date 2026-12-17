"""PhysicalAI-AV pilot stage A (labelpack AD format, written directly as one seqrun sequence dir; CPU).
Mirrors code/labelpack/adapter_waymo.py (same lpad helpers: save_points / write_depth / merge_depth / in_view, same layer
resolutions: frames full res, seg/inst half res, depth = pseudo_v2 work res) but reads $PP/raw/<KEY> (physai_a0.py) and
$PP/pseudo_v2/physai/<KEY>.  Output: $PP/labels/_seqrun/physai/<SEQ>/ (SEQ = uuid first 8 hex), BUILD_DONE.
GT boxes: obstacle.offline autolabels (rig@ref_ts -> world in physai_a0).  Per frame each track takes its nearest box within
60 ms (no interpolation / extrapolation).  static = track centre spread (p95 distance from median) < 0.5 m -> one median box f=-1
(like Waymo static objects); otherwise per-frame dynamic track.  Class map below; protruding_object (cargo sticking out of a
vehicle) is not an object of its own and is dropped (count recorded).
usage: physai_adapter.py KEY [KEY ...]"""
import os, sys, json, time, glob
import numpy as np, cv2
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/labelpack'))
from lpad import save_points, write_depth, merge_depth, in_view, box_corners, jdump, jload, DEPTH_SCALE, CS
from scipy.spatial.transform import Rotation as Rot

PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
OUT = f"{PP}/labels/_seqrun/physai"
CLS = {"automobile": "vehicle", "bus": "vehicle", "heavy_truck": "vehicle", "trailer": "vehicle", "other_vehicle": "vehicle",
       "person": "pedestrian", "stroller": "pedestrian", "rider": "cyclist", "bicycle": "cyclist", "animal": "animal"}
DROP = {"protruding_object"}


def do(key):
    t0 = time.time(); R = f"{PP}/raw/{key}"; m0 = jload(f"{R}/meta0.json"); seq = key.split("_", 1)[1]; od = f"{OUT}/{seq}"
    for s in ("frames", "points", "depth", "depth_conf", "depth_lidar", "seg"): os.makedirs(f"{od}/{s}", exist_ok=True)
    cams0 = jload(f"{R}/cams.json"); W, H = m0["W"], m0["H"]; n = len(cams0)
    # pseudo index: t = global frame index
    pidx = {}
    for p in sorted(glob.glob(f"{PP}/pseudo_v2/physai/{key}/clip_*.npz")):
        z = np.load(p)
        for k, t in enumerate(z["t"]): pidx[int(t)] = (p, k)
    cache = {}; cams = []; dstats = []; npts = []; Kd = None; dh = dw = None
    for g, c in enumerate(cams0):
        src = f"{R}/frames/{g:05d}.jpg"; dst = f"{od}/frames/{g:05d}.jpg"
        if not os.path.exists(dst): os.symlink(src, dst)
        sg = cv2.imread(f"{R}/seg/{g:05d}.png", cv2.IMREAD_UNCHANGED)
        cv2.imwrite(f"{od}/seg/{g:05d}.png", cv2.resize(sg, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST))
        c2w = np.array(c["c2w"])
        cams.append(dict(t=c["t"], K=c["K"], c2w=c["c2w"], src_ts=c["t_us"], src_frame=c["src_frame"]))
        L = np.load(f"{R}/lidar/{g:05d}.npz")
        npts.append(save_points(f"{od}/points/{g:05d}.npz", L["xyz"].astype(np.float64), np.round(c2w[:3, 3]),
                                inten=L["inten"].astype(np.float16), lab=np.full(len(L["xyz"]), -1, np.int8),
                                ret=np.zeros(len(L["xyz"]), np.int8), lidar_dt_us=np.array(0)))
        if g in pidx:
            p, k = pidx[g]
            if p not in cache: cache.clear(); cache[p] = np.load(p)
            z = cache[p]; d, cf, s = merge_depth(z["depth"][k], z["conf"][k], z["lidar"][k])
            write_depth(f"{od}/depth/{g:05d}.png", d); cv2.imwrite(f"{od}/depth_conf/{g:05d}.png", cf)
            write_depth(f"{od}/depth_lidar/{g:05d}.png", z["lidar"][k].astype(np.float32))
            dstats.append(s); Kd = z["K"]; dh, dw = z["depth"].shape[1:]
        else:
            dstats.append(None)
    for g, s in enumerate(dstats):
        if s is None:
            for sub in ("depth", "depth_lidar"): cv2.imwrite(f"{od}/{sub}/{g:05d}.png", np.zeros((dh, dw), np.uint16))
            cv2.imwrite(f"{od}/depth_conf/{g:05d}.png", np.zeros((dh, dw), np.uint8))
    jdump(cams, f"{od}/cameras.json")
    jdump([dict(f=g, clip=seq, clip_index=0, local=g) for g in range(n)], f"{od}/frame_map.json")  # one virtual clip = the sequence itself
    # objects
    ob = jload(f"{R}/objects_raw.json"); tus = np.array(ob["t_us"], np.int64); trk = np.array(ob["track"]); cls = np.array(ob["cls"])
    C = np.array(ob["center"]); S = np.array(ob["size"]); RR = np.array(ob["R"])
    ft = np.array([c["src_ts"] for c in cams], np.int64); K = np.array(cams[0]["K"]); w2c = [np.linalg.inv(np.array(c["c2w"])) for c in cams]
    objs = []; ndrop = {}; nstatic = 0
    for tid in np.unique(trk):
        ii = np.where(trk == tid)[0]; cr = cls[ii[0]]
        if cr in DROP or cr not in CLS: ndrop[cr] = ndrop.get(cr, 0) + 1; continue
        rows = []
        for f in range(len(cams)):
            dt = np.abs(tus[ii] - ft[f]); j = int(np.argmin(dt))
            if dt[j] <= 60000: rows.append((f, ii[j]))
        if not rows: continue
        cc = C[[r[1] for r in rows]]; med = np.median(cc, 0); spread = float(np.percentile(np.linalg.norm(cc - med, axis=1), 95))
        if spread < 0.5:
            jm = rows[int(np.argmin(np.linalg.norm(cc - med, axis=1)))][1]
            b = dict(center=med.tolist(), size=np.median(S[[r[1] for r in rows]], 0).tolist(), R=RR[jm].tolist())
            if not any(in_view(box_corners(b["center"], b["size"], b["R"]), w2c[f], K, W, H) for f, _ in rows[::3]): continue
            tr = [dict(f=-1, key=True, interp=False, **b)]; static = True; nstatic += 1
        else:
            tr = [dict(f=f, center=C[j].tolist(), size=S[j].tolist(), R=RR[j].tolist(), key=True, interp=False) for f, j in rows]
            if not any(in_view(box_corners(t["center"], t["size"], t["R"]), w2c[t["f"]], K, W, H) for t in tr): continue
            static = False
        objs.append(dict(id=len(objs) + 1, src_id=str(tid), cls=CLS[cr], cls_raw=cr, cls_src="gt", cls_conf=1.0, box_src="gt",
                         static=static, kind="static" if static else "dynamic",
                         moving=bool(not static and np.linalg.norm(cc[-1] - cc[0]) > 1.0), track=tr))
    jdump(objs, f"{od}/objects_gt.json")
    ok = [s for s in dstats if s]; hist = np.sum([s["hist"] for s in ok], 0) if ok else np.zeros(5)
    a3 = [s["absrel_conf3"] for s in ok if s["absrel_conf3"] is not None]
    from collections import Counter
    meta = dict(dataset="physai", clip=seq + "_seq", seq=seq, clip_uuid=m0["clip_uuid"], src=m0["src"], fps=m0["fps"], W=W, H=H, n_frames=n,
                window=dict(full_sequence=True, source_clips=[], clip_offsets=[0], note="pilot: written directly as one sequence (no clip split)"),
                world_origin_offset=[0.0, 0.0, 0.0], world=m0["world"], undistort=m0["undistort"], time=m0["time"],
                depth_scale=DEPTH_SCALE, depth_res_scale=round(dw / W, 6), depth_hw=[dh, dw], K_depth=np.asarray(Kd).tolist(),
                inst_res_scale=0.5, seg_res_scale=0.5, seg_classes=CS, seg_model="nvidia/segformer-b5-finetuned-cityscapes-1024-1024 (flip TTA) on undistorted pinhole frames",
                points_format="xyz_cm int16 + origin, world; inten f16; lab = -1 (PhysicalAI LiDAR has NO semantics); ret = 0 (not provided)",
                license="NVIDIA PhysicalAI-AV license (see HF card)", ego_human=False, n_objects=len(objs),
                cls_count=dict(Counter(o["cls"] for o in objs)), dropped_tracks=ndrop, n_static_boxes=nstatic,
                gt_sources=dict(frames="sensor RGB (front_wide f-theta -> pinhole)", cameras="dataset GT (egomotion.offline x extrinsics x f-theta intrinsics)",
                                points="GT LiDAR 128-beam, motion compensated", depth="pseudo_v2 (ext_rgbd lidar_pseudo) + LiDAR, conf4 = LiDAR agrees",
                                objects="dataset obstacle.offline autolabels v2 (automatic, not human); dynamic-type classes only",
                                seg="PSEUDO SegFormer-b5 Cityscapes", structure="none (no map, no LiDAR semantics)"))
    jdump(meta, f"{od}/meta.json")
    jdump(dict(depth_conf_frac={str(k): round(float(hist[k] / max(hist.sum(), 1)), 4) for k in range(5)},
               pseudo_vs_lidar_absrel_conf3=round(float(np.mean(a3)), 4) if a3 else None,
               lidar_agree_frac=round(float(np.sum([s["n_agree"] for s in ok]) / max(np.sum([s["n_lidar"] for s in ok]), 1)), 4),
               frames_without_pseudo=int(sum(s is None for s in dstats)), points_per_frame=int(np.mean(npts)), runtime_s=round(time.time() - t0, 1)),
          f"{od}/adapter_qc.json")
    open(f"{od}/BUILD_DONE", "w").write(json.dumps(dict(n_frames=n, n_clips=1, n_gt=len(objs))))
    print("ADAPTER_DONE", key, seq, n, "frames", len(objs), "objs", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]: do(k)
