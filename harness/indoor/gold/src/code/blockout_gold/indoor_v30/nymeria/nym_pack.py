

import sys, os, json, shutil, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK, P
GV = f"{P}/data/indoor_v30/gold"

def jload(p):
    return json.load(open(p))

def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + ".tmp"
    json.dump(o, open(tmp, "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)); os.replace(tmp, p)

key = sys.argv[1]; ds = "nymeria"; S = f"{WK}/segs/{key}"; OUT = f"{GV}/_pkgs/{key}"; t0 = time.time()
if os.path.exists(OUT):
    shutil.move(OUT, f"{OUT}.bak_{int(time.time())}")
M = f"{OUT}/materials"; R = f"{OUT}/referee"
for d in (f"{M}/frames", f"{M}/frames_all", f"{M}/sensor_depth", f"{M}/labels", f"{R}/sensor_depth", f"{OUT}/bridge"):
    os.makedirs(d, exist_ok=True)
cm = jload(f"{S}/cameras.json"); seg = jload(f"{S}/seg.json"); qc = jload(f"{S}/geom_qc.json"); W, H = cm["width"], cm["height"]; n = len(cm["frames"])
referee = [f for f in range(n) if f % 16 == 4]; final = [f for f in range(n) if f % 16 == 12]; held = sorted(referee + final)
visible = [f for f in range(n) if f not in held]
key_frames = sorted(set(np.linspace(0, n - 1, 32).round().astype(int).tolist()))
for f in range(n):
    shutil.copy(f"{S}/frames/{f:05d}.jpg", f"{M}/frames_all/{f:05d}.jpg")
for f in key_frames:
    shutil.copy(f"{S}/frames/{f:05d}.jpg", f"{M}/frames/{f:05d}.jpg")
REF = np.load(f"{S}/obj_work/sparse_gt.npz")["d"]
cov = {}
for f in range(n):
    d = REF[f]; cov[f] = float((d > 0).mean())
    u16 = np.clip(np.round(d * 1000.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(f"{(R if f in held else M)}/sensor_depth/{f:05d}.png", u16)
Ps = []
for f in visible:
    d = REF[f]; fr = cm["frames"][f]; K = np.array(fr["K"], float); T = np.array(fr["c2w"], float)
    ys, xs = np.nonzero(d > 0.05); z = d[ys, xs]
    x = (xs - K[0, 2]) / K[0, 0] * z; y = (ys - K[1, 2]) / K[1, 1] * z
    Ps.append(np.stack([x, y, z], 1) @ T[:3, :3].T + T[:3, 3])
Pw = np.concatenate(Ps).astype(np.float32)
q = np.floor(Pw / 0.02).astype(np.int64); _, ui = np.unique(q, axis=0, return_index=True); Pw = Pw[np.sort(ui)]
np.savez_compressed(f"{M}/points.npz", P=Pw)
desc = ("Nymeria MPS semidense points (ground truth, metric) z-buffered into each undistorted pinhole camera, 3x3 min-dilation; SPARSE "
        "(0 = no measurement); person pixels and points occluded per the fused mesh removed")
frames = [dict(frame=f, t=cm["frames"][f].get("t", 0.0), K=cm["frames"][f]["K"], c2w=cm["frames"][f]["c2w"]) for f in range(n)]
FJ = dict(width=W, height=H, frames=frames, sets=dict(referee=referee, final_test=final, held_out_all=held), visible=visible, ref_scale=1.0,
          sensor=dict(layer="gt_depth", rule="all", desc=desc, status="GROUND TRUTH (sparse)", unit=0.001, hw=[H, W],
                      coverage_mean=round(float(np.mean(list(cov.values()))), 4)),
          outdoor=False, metric=True, dataset=ds, key=key, clips=[dict(clip=seg["seq"], first_frame=0, n_frames=n)])
jdump(FJ, f"{R}/frames.json")
jdump(dict(width=W, height=H, up="z", units="m", camera_axes="OpenCV: x right, y down, z forward; c2w = camera-to-world 4x4; K for the frames_all/ image size",
           original_size=[W, H], image_scale=1.0, clips=FJ["clips"], frames=frames, held_out=dict(referee=referee, final_test=final,
           note="no depth is given for any held-out frame (every f%16==4 or 12); blk metrics uses the referee frames, the final score the final_test frames",
           metrics_referee_subset=referee), key_frames=key_frames,
           sensor_depth=dict(dir="sensor_depth/<frame>.png (visible frames only; 0 = no measurement)", unit_per_step=0.001, size_hw=[H, W], source=desc,
                             status="GROUND TRUTH (sparse)", coverage_mean=FJ["sensor"]["coverage_mean"])),
      f"{M}/cameras.json")
jdump(dict(key=key, dataset=ds, clips=[seg["seq"]], n_frames=n, key_frames=key_frames, modelled_scope=None, location=seg["location"], script=seg["script"],
           window_start_video_s=seg["window_start_video_s"], dur_s=seg["dur_s"], pick_note=f"Nymeria {seg['seq']} {seg['location']} {seg['script']}"),
      f"{M}/SCENE_INFO.json")
jdump(dict(note="identity", map={str(i): i for i in range(n)}), f"{OUT}/bridge/FRAME_MAP.json")
jdump(dict(kind="identity", T_pkg_to_scene=np.eye(4).tolist(), key=key, note="Nymeria: scene built in package (MPS world) coordinates, metres, z up"),
      f"{OUT}/bridge/LABELS_TO_SCENE.json")
shutil.copy(f"{S}/structure.json", f"{M}/labels/structure.json")
shutil.copy(f"{S}/mesh_crop.npz", f"{M}/labels/mesh_crop.npz")
shutil.copy(f"{S}/points_sd.npz", f"{M}/labels/semidense_points.npz")
hum_note = ""
if os.path.exists(f"{S}/humans.json"):
    shutil.copy(f"{S}/humans.json", f"{M}/labels/humans.json"); hj = jload(f"{S}/humans.json")
    hum_note = f"humans.json: {len(hj.get('humans', []))} people (estimated SMPL joints placed with the GT cameras)"
shutil.copy(f"{S}/scene.json" if os.path.exists(f"{S}/scene.json") else f"{S}/structure.json", f"{R}/scene_init.json")
SRC = f"""# 场景 {key} 的材料说明

Nymeria（Meta，Aria 眼镜头戴视频）{seg['seq']}，{seg['location']}，脚本 {seg['script']}，窗口 {seg['window_start_video_s']:.1f} s 起 {seg['dur_s']:.0f} s，5 fps。

| 层 | 怎么来的 | 可信程度 |
|---|---|---|
| frames_all / frames（照片） | preview_rgb（1408² 鱼眼）按 MPS online calibration 的 FisheyeRadTanThinPrism 模型去畸变成竖直 90° 针孔 640×480 | 原始照片 |
| cameras.json | MPS 闭环轨迹 T_world_device × online calibration T_device_camera（帧时间按半稠密点投影梯度对齐，偏移 {seg['align']['off']:.3f} s） | 真值（米制，z 朝上） |
| sensor_depth/ 与 points.npz | MPS 半稠密点（inv_dist_std<0.001、dist_std<0.15）投到每个相机，z-buffer + 3×3 最近膨胀；人像素、被融合网格挡住的点去掉。**稀疏**，平均覆盖 {FJ['sensor']['coverage_mean']*100:.1f}% 像素，0 = 无测量 | 真值（稀疏） |
| labels/semidense_points.npz | 整个裁剪范围的 MPS 半稠密真值点（米制） | 真值 |
| labels/mesh_crop.npz | MoGe-2 单目深度（已知 90° 视场）逐帧按半稠密真值点定尺度，用真值位姿 TSDF 融合（3 cm 体素）出的网格 | **估计**（尺度和位姿是真值，形状是估计；与稀疏真值深度 10% 内一致比例 {qc.get('fused_mesh_vs_sparse_gt_within10pct_mean') or 0:.2f}） |
| labels/structure.json | 自动管线在融合网格上 5 cm 栅格平面拟合出的墙 / 地 / 天花（v0.2 entities 格式） | 半估计 |
{('| labels/humans.json | 入镜的人：去畸变针孔帧上 PromptHMR 估计的 SMPL 关节，用真值相机放进米制世界 | 估计 |' if hum_note else '')}

数据集没有网格、没有物体真值；佩戴者本人（XSens 动捕）从不入镜，不建。
留出帧（f%16==4 或 12）没有深度，照片可以看。全部帧号 = cameras.json 的帧号。
"""
open(f"{M}/SOURCES.md", "w").write(SRC)
jdump(dict(note="classes come from the structure layer / video object pipeline directly (71 classes, classes-0.2)", dataset=ds, mapping={}), f"{M}/class_mapping.json")
jdump(dict(key=key, dataset=ds, clips=[S], seq=seg["seq"], location=seg["location"], script=seg["script"], packed=time.strftime("%F %T"), secs=round(time.time() - t0, 1),
           n_frames=n, referee=referee, final_test=final,
           referee_depth=dict(source=desc, status="GROUND TRUTH (sparse)", coverage_mean=FJ["sensor"]["coverage_mean"],
                              coverage_referee_frames=round(float(np.mean([cov[f] for f in referee])), 4)),
           depth_qc=dict(fused_mesh_vs_sparse_gt_within10pct_mean=qc.get("fused_mesh_vs_sparse_gt_within10pct_mean"), moge_scale_median=qc.get("moge_scale_median"),
                         moge_scale_p10_p90=qc.get("moge_scale_p10_p90"), est_absrel_vs_sparse_gt_median=qc.get("est_absrel_vs_sparse_gt_median"),
                         note="fused mesh / MoGe depth are ESTIMATES (labels only, never referee)"),
           points=dict(file="points.npz", n=int(len(Pw)), source="sparse GT depth of visible frames back-projected, 2 cm dedup"),
           labels=hum_note, mesh=f"fused mesh (estimate) {qc.get('mesh_tris')} triangles"), f"{OUT}/MANIFEST.json")
jdump(dict(key=key, secs=round(time.time() - t0, 1), n_frames=n, n_referee=len(referee), n_final_test=len(final), when=time.strftime("%F %T")), f"{OUT}/PACK_OTHER.json")
st = f"{GV}/_staging/{key}"
if os.path.islink(st):
    os.remove(st)
os.symlink(OUT, st)
print("packed", key, n, "frames, points", len(Pw), "coverage", FJ["sensor"]["coverage_mean"], round(time.time() - t0, 1), "s", flush=True)
