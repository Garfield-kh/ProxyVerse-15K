

import json, sys, os, subprocess, time
P = (__import__('os').environ['V2B_PROJ']); WK = f"{P}/data/indoor_v30/nymeria_work"; OUT = f"{P}/data/indoor_v30/gold"
T = f"{P}/code/blockout_gold/indoor_v30/add60"; NY = f"{P}/code/blockout_gold/indoor_v30/nymeria"
k = sys.argv[1]; D = json.load(open(f"{T}/desc/{k}.json")); D["reason"] = (json.load(open(f"{T}/sel_nym_a60.json")).get(k, {}) if os.path.exists(f"{T}/sel_nym_a60.json") else {}).get("reason", "best 62 s window of nym_select (path length, rotation, not a scan clip)"); seg = json.load(open(f"{WK}/segs/{k}/seg.json"))
H = json.load(open(f"{WK}/segs/{k}/humans_v2.json")) if os.path.exists(f"{WK}/segs/{k}/humans_v2.json") else {"humans": []}
sf = json.load(open(f"{WK}/struct/{k}/structure_fix.json")); shell = sf["objects"]
nw = sum(1 for o in shell if str(o.get("category")).startswith("wall")); ninf = sum(1 for o in shell if o.get("inferred") or (o.get("attrs") or {}).get("inferred"))
hp = []
for h in H["humans"]:
    fr = [b["frame"] for b in h["boxes"]]
    hp.append(f"{h['id']} (frames {min(fr)}-{max(fr)}, {len(fr)} boxes; {str(h.get('provenance', ''))[:140]})")
s0 = seg["window_start_video_s"]
note = (f"NOTE (Nymeria, location {seg['location']}, sequence {seg['seq']} (script {seg['script']}), window {s0:.1f}-{s0 + seg['dur_s']:.1f} s of the head Aria "
        f"preview_rgb video ({seg['dur_s']:.0f} s), {{nfr}} frames at 5 fps; the Aria RGB fisheye was UNDISTORTED with the MPS online calibration to an upright 90 deg "
        "pinhole 640x480 (fx=fy=320)): METRIC scene (m, z up = MPS world gravity). Every camera pose is ground truth (MPS closed-loop trajectory x online-calibration "
        "device->camera). referee/sensor_depth and points.npz are the MPS semidense points projected into each frame: GROUND TRUTH but SPARSE (0 = no measurement). "
        f"ROOM SHELL (walls / floor / ceiling, {len(shell)} objects, {nw} walls) is already rebuilt from the MPS semidense GROUND-TRUTH points of all recordings of this "
        "house registered into this world (rooms closed, doors / openings where trajectories cross; walls without point support are marked inferred): keep it, attach doors / "
        "windows / furniture to it and edit it only where the photos clearly contradict it. The OBJECT layer is an ESTIMATE (MoGe-2 depth scaled to the semidense GT, "
        f"TSDF-fused mesh, templates fitted on it): trust the photos and the sparse GT depth over it. Content: {D['scene']} PEOPLE (a rough guess from only 8 sampled frames, people in other frames are not listed, so trust the photos and do not delete anyone because of this line): {D['people'].rstrip('.')}. "
        + (f"The start has {len(hp)} person objects (PromptHMR with the ViTPose frame-index fix + Detectron2 prompts for people SAM missed; the observer is anchored to "
           "his / her Aria MPS head trajectory = GROUND TRUTH position; same person merged; the wearer's own limbs and people on screens removed; feet on the floor; "
           "temporally smoothed): " + "; ".join(hp) + ". Keep them (ids, poses); fix contacts / missing people from the photos."
           if hp else "The start has no person objects yet: add the people from the photos.")
        + " The camera wearer is never in view except hands / held phone. Known start issues: objects are coarse templates on an estimated mesh (classes and sizes may be off, "
        "some may float or intersect); fragments < 5 cm / 1 L removed.")
gt_used = ["相机 MPS 闭环轨迹 × online calib 外参（真值）", "referee 深度 MPS 半稠密点投影（真值，稀疏）", "房间壳 MPS 半稠密真值点（同房子全部录像配准合并）拟合闭合",
           "observer 位置 MPS 头部轨迹（真值，平移锚定 SMPL）"]
if any(str(h.get("id","")).startswith("gt_nym_pt2") for h in H["humans"]):
    gt_used.append("第二参与者 XSens 全身动捕（真值，nym_pt2 对时+锁到其 Aria 头部）")
E = dict(smpl=bool(hp), gt_used=gt_used, select_reason=D["reason"], note=note)
ep = f"{T}/e_{k}.json"; json.dump(E, open(ep, "w"), ensure_ascii=False, indent=1)
os.makedirs(f"{OUT}/starts/{k}", exist_ok=True); open(f"{OUT}/starts/{k}/ADD60", "w").write(time.strftime("%F %T")); r = subprocess.run([sys.executable, f"{NY}/nym_entry.py", k, ep, "--ready"], cwd=NY, capture_output=True, text=True); print(r.stdout[-400:], r.stderr[-400:])
open(f"{OUT}/_status/ADD60.md", "a").write(f"| {k} | {seg['dur_s']:.0f} s / {seg['n_frames']} 帧 | {seg['location']} {seg['script']} | {len(hp)} | 相机/稀疏深度/房间壳(MPS 真值点)/observer 位置 | READY {time.strftime('%H:%M')} | 物体层估计；人层修复版 PHMR v2 |\n")
