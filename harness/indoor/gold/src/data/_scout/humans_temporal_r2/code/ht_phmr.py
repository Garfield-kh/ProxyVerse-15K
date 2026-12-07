

import os, sys, json, argparse, time, pickle
import numpy as np, cv2, torch
from scipy.spatial.transform import Rotation as Rot, Slerp
P = (__import__('os').environ['V2B_PROJ'])
LB = f"{P}/labels"; B = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/humans_temporal_r2/out/_phmr")
SEQ = {"skt-pw1": f"{P}/data/_scout/sekai_v2b_trial/seqrun", "skt-pw3": f"{P}/data/_scout/gold_v2b_trial/video_new/seqrun", "skt-medium": f"{P}/data/_scout/sekai_v2b_trial/seqrun", "skt-mira1": f"{P}/data/_scout/sekai_v2b_trial/seqrun"}
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/data/_scout/humans_temporal_v30/code"))
from ht_track2d import ROOTS
GV = f"{P}/third_party/GVHMR/hmr4d/utils/body_model"
PERSON = ("person", "pedestrian")
MAXH = 896
A_W = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
FLIP = np.diag([1.0, -1.0, -1.0])
M_ALL = FLIP @ A_W

def jl(p):
    return json.load(open(p))

def dense_source(ds, clip, meta, ncam):
    if ds == "spatialvid" and (clip in SEQ or any(os.path.exists(f"{r}/seqrun/{ds}/{clip}/meta.json") for r in ROOTS)):
        from ht_track2d import frames_iter
        idx = [int(x) for x in meta["src_frame_idx"]]; step = 2
        dense = sorted(set(range(idx[0], idx[-1] + 1, step)) | set(idx)); pos = {s_: i for i, s_ in enumerate(dense)}
        frames = [im[..., ::-1].copy() for _, im in frames_iter(meta, dense, meta["W"], meta["H"])]
        return frames, [pos[x] for x in idx], meta["src_fps"] / step
    if ds == "spatialvid":
        mp4 = f"{B}/raw/SpatialVID/videos/group_0005/{meta['src'].split(':')[1].split()[0]}"
        idx = meta["src_frame_idx"]; step = 2
        cap = cv2.VideoCapture(mp4); frames = []; i = 0
        while True:
            ok, im = cap.read()
            if not ok or i > idx[-1]: break
            if i % step == 0: frames.append(cv2.resize(im, (meta["W"], meta["H"]), interpolation=cv2.INTER_AREA)[..., ::-1].copy())
            i += 1
        return frames, [x // step for x in idx], meta["src_fps"] / step
    if ds == "dl3dv":
        d = meta["src"] + "/images_4"; names = meta["src_frame_idx"]
        n0 = int(names[0][6:11]); n1 = int(names[-1][6:11])
        frames = [cv2.resize(cv2.imread(f"{d}/frame_{n:05d}.png"), (meta["W"], meta["H"]), interpolation=cv2.INTER_AREA)[..., ::-1].copy() for n in range(n0, n1 + 1)]
        return frames, [int(x[6:11]) - n0 for x in names], 30.0 / 2
    d = f"{LB}/{ds}/{clip}/frames"
    frames = [cv2.imread(f"{d}/{i:05d}.jpg")[..., ::-1].copy() for i in range(ncam)]
    return frames, list(range(ncam)), float(meta.get("fps") or 10.0)

def interp_cams(cams, k2d, nd):
    c2w = np.array([c["c2w"] for c in cams], float); K = np.array([c["K"] for c in cams], float)
    kt = np.array(k2d, float); t = np.clip(np.arange(nd, dtype=float), kt[0], kt[-1])
    R = Slerp(kt, Rot.from_matrix(c2w[:, :3, :3]))(t).as_matrix()
    C = np.stack([np.interp(t, kt, c2w[:, i, 3]) for i in range(3)], 1)
    Kd = np.stack([[np.interp(t, kt, K[:, i, j]) for j in range(3)] for i in range(3)]).transpose(2, 0, 1)
    out = np.tile(np.eye(4), (nd, 1, 1)); out[:, :3, :3] = R; out[:, :3, 3] = C
    return out, Kd

def mask_box(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)

def build_tracks(frames, k2d, keymasks, W, H, dense, sam2_paths):

    nd = len(frames); kd = {k2d[k]: k for k in range(len(k2d))}
    prop = {}
    if dense and keymasks:
        from pipeline.detector.sam2_video_predictor import build_sam2_video_predictor
        pred = build_sam2_video_predictor("/" + os.path.abspath("pipeline/sam2/sam2_hiera_t.yaml"), sam2_paths + "/sam2_hiera_tiny.pt")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pred.init_state(video_frames=np.stack(frames), async_loading_frames=False, offload_video_to_cpu=True)
            for q, km in keymasks.items():
                for k, m in km.items():
                    pred.add_new_mask(st, frame_idx=k2d[k], obj_id=int(q), mask=m)
            for t, oids, logits in pred.propagate_in_video(st):
                for oid, lg in zip(oids, logits):
                    prop[(int(oid), t)] = (lg[0] > 0.0).cpu().numpy()
        del pred, st; torch.cuda.empty_cache()
    tracks = {}
    for q, km in keymasks.items():
        ks = sorted(km)
        if len(ks) < 3: continue
        d0, d1 = k2d[ks[0]], k2d[ks[-1]]
        dk = np.array([k2d[k] for k in ks], float); bk = np.array([mask_box(km[k]) for k in ks])
        fr, bb, mm, det, src = [], [], [], [], []
        for i in range(d0, d1 + 1):
            if i in kd and kd[i] in km:
                m = km[kd[i]]; s = "key"
            elif not dense:
                continue
            else:
                m = prop.get((int(q), i)); s = "sam2"
                if m is None or m.sum() < 30:
                    bi = np.array([np.interp(i, dk, bk[:, j]) for j in range(4)]).round().astype(int)
                    m = np.zeros((H, W), bool); m[max(bi[1], 0):bi[3], max(bi[0], 0):bi[2]] = True; s = "interp"
            fr.append(i); bb.append(mask_box(m)); mm.append(m); det.append(s != "interp"); src.append(s)
        if not dense:
            fr_all = list(range(d0, d1 + 1)); have = {f: j for j, f in enumerate(fr)}; fa = np.array(fr, float); ba = np.array(bb)
            fr2, bb2, mm2, det2, src2 = [], [], [], [], []
            for i in fr_all:
                if i in have:
                    j = have[i]; fr2.append(i); bb2.append(bb[j]); mm2.append(mm[j]); det2.append(True); src2.append("key")
                else:
                    bi = np.array([np.interp(i, fa, ba[:, j]) for j in range(4)]); b = bi.round().astype(int)
                    m = np.zeros((H, W), bool); m[max(b[1], 0):b[3], max(b[0], 0):b[2]] = True
                    fr2.append(i); bb2.append(bi); mm2.append(m); det2.append(False); src2.append("interp")
            fr, bb, mm, det, src = fr2, bb2, mm2, det2, src2
        tracks[int(q)] = dict(track_id=int(q), bbox_format="x1y1x2y2", frames=np.array(fr), bboxes=np.array(bb, np.float32),
                              masks=np.array(mm), detected=np.array(det), src=np.array(src))
    return tracks

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--only", default=""); a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    from pipeline import Pipeline
    from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
    pipe = Pipeline(static_cam=False)
    smplx = pipe.smplx
    s2s = torch.load(f"{GV}/smplx2smpl_sparse.pt"); Jreg = torch.load(f"{GV}/smpl_neutral_J_regressor.pt")
    s2s_d = s2s.to_dense() if s2s.is_sparse else s2s
    for line in open(a.list):
        if not line.strip(): continue
        ds, clip = line.split()[:2]
        if a.only and a.only not in clip: continue
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        d = f"{SEQ[clip]}/{ds}/{clip}" if clip in SEQ else next((f"{r}/seqrun/{ds}/{clip}" for r in ROOTS if os.path.exists(f"{r}/seqrun/{ds}/{clip}/meta.json")), f"{LB}/{ds}/{clip}"); meta = jl(f"{d}/meta.json"); cams = jl(f"{d}/cameras.json")
        metric = ds in ("oxspires", "waymo", "nuscenes") or meta.get("metric") is True
        ms = 1.0 if metric else float(meta.get("scale_to_metric_est") or 1.0)
        lay = (jl(f"{d}/tc_v17_meta.json").get("inst_layer") or "inst") if os.path.exists(f"{d}/tc_v17_meta.json") else "inst"
        ob = jl(f"{d}/objects_tc_v17.json"); ob = ob if isinstance(ob, list) else ob["objects"]
        pids = sorted(o["id"] for o in ob if str(o.get("cls", "")).lower() in PERSON)
        frames, k2d, fps = dense_source(ds, clip, meta, len(cams)); nd = len(frames)
        W0, H0 = meta["W"], meta["H"]; sc = min(1.0, MAXH / H0)
        if sc < 1.0: frames = [cv2.resize(f, (round(W0 * sc), round(H0 * sc)), interpolation=cv2.INTER_AREA) for f in frames]
        H, W = frames[0].shape[:2]; sx, sy = W / W0, H / H0
        c2w_d, K_d = interp_cams(cams, k2d, nd); K_d = K_d.copy(); K_d[:, 0] *= sx; K_d[:, 1] *= sy
        keymasks = {q: {} for q in pids}
        for k in range(len(cams)):
            I = cv2.imread(f"{d}/{lay}/{k:05d}.png", -1)
            if I is None: continue
            if I.shape[:2] != (H, W): I = cv2.resize(I, (W, H), interpolation=cv2.INTER_NEAREST)
            for q in pids:
                m = I == q
                if m.sum() >= 30: keymasks[q][k] = m
        keymasks = {q: v for q, v in keymasks.items() if len(v) >= 3}
        dense = nd != len(cams)
        tracks = build_tracks(frames, k2d, keymasks, W, H, dense, pipe.data_dict["sam2"])
        t_tr = time.time() - t0
        if not tracks: print(ds, clip, "no tracks"); continue
        fx = float(np.mean(K_d[:, 0, 0] + K_d[:, 1, 1]) / 2); cx, cy = float(np.mean(K_d[:, 0, 2])), float(np.mean(K_d[:, 1, 2]))
        pipe.images = np.stack(frames); pipe.cfg.fps = fps
        pipe.cfg.smooth_cam = False; pipe.cfg.use_spec_calib = False; pipe.cfg.run_post_opt_cam = False; pipe.cfg.use_floor_rectify = False
        Rw = np.einsum("ij,ljk->lik", A_W, c2w_d[:, :3, :3]); Tw = (A_W @ (c2w_d[:, :3, 3] * ms).T).T
        pipe.results = dict(camera=dict(img_focal=np.array(fx), img_center=np.array([cx, cy]), pred_cam_R=Rw.astype(np.float32), pred_cam_T=Tw.astype(np.float32)),
                            people=tracks, timings={}, masks=None, has_tracks=True, has_hps_cam=False, has_hps_world=False, has_slam=True,
                            has_hands=False, has_2d_kpts=False, has_post_opt=False)
        pipe.estimate_2d_keypoints(); pipe.hps_estimation()
        incam = {}
        for q, v in pipe.results["people"].items():
            sc_ = v["smplx_cam"]
            rot = torch.as_tensor(sc_["rotmat"]).float(); betas = torch.as_tensor(sc_["shape"]).float().mean(0, keepdim=True)
            from prompt_hmr.utils.rotation_conversions import matrix_to_axis_angle
            aa = matrix_to_axis_angle(rot.reshape(-1, 3, 3)).reshape(len(rot), -1)
            incam[q] = dict(aa=aa.numpy(), betas=betas.numpy(), trans=np.asarray(sc_["trans"], np.float32))

        pipe.world_hps_estimation()
        def cvt(dd):
            for k_, v_ in dd.items():
                if isinstance(v_, dict): cvt(v_)
                elif isinstance(v_, torch.Tensor): dd[k_] = v_.detach().cpu().numpy()
        cvt(pipe.results)
        Twc_fin0 = np.array(pipe.results["camera_world"]["Twc"]).copy()
        trans_pre = {q: np.array(v["smplx_world"]["trans"]).copy() for q, v in pipe.results["people"].items()}
        offset = (FLIP @ Tw.T).T - Twc_fin0; off = np.median(offset, 0); off_spread = float(np.abs(offset - off).max())
        pipe.post_optimization(); pipe.smplx.cpu()
        Twc_fin1 = np.array(pipe.results["camera_world"]["Twc"])
        cam_drift = float(np.abs(Twc_fin1 - Twc_fin0).max())
        peak = torch.cuda.max_memory_reserved() / 2 ** 30
        def body(aa, betas, trans):
            L = len(aa); bt = torch.as_tensor(betas).float().expand(L, -1)
            aa = torch.as_tensor(aa).float(); tr = torch.as_tensor(trans).float()
            z = lambda n: torch.zeros(L, n)
            o = smplx(global_orient=aa[:, :3], body_pose=aa[:, 3:66], left_hand_pose=aa[:, 75:120] if aa.shape[1] >= 120 else z(45),
                      right_hand_pose=aa[:, 120:165] if aa.shape[1] >= 165 else z(45), betas=bt, transl=tr, jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3), expression=z(10))
            V = torch.einsum("sv,lvi->lsi", s2s_d, o.vertices.detach()); J = torch.einsum("jv,lvi->lji", Jreg, V)
            return V.numpy(), J.numpy()
        out = {"prompthmr": [], "prompthmr_incam": [], "prompthmr_nopost": []}; raw = []; rep = {}
        kd = {k2d[k]: k for k in range(len(k2d))}
        for q, v in pipe.results["people"].items():
            fr = np.asarray(v["frames"]); ic = incam[q]
            tp = smplx(betas=torch.as_tensor(ic["betas"]).float(), global_orient=torch.zeros(1, 3), body_pose=torch.zeros(1, 63), transl=torch.zeros(1, 3))
            vt = (s2s_d @ tp.vertices[0].detach()).numpy(); stature = float(vt[:, 1].max() - vt[:, 1].min())
            Vc, Jc = body(ic["aa"], ic["betas"], ic["trans"])
            Rc = c2w_d[fr, :3, :3]; Cc = c2w_d[fr, :3, 3]
            Vi = np.einsum("lij,lvj->lvi", Rc, Vc / ms) + Cc[:, None]; Ji = np.einsum("lij,lvj->lvi", Rc, Jc / ms) + Cc[:, None]
            sw = v["smplx_world"]
            Vf, Jf = body(sw["pose"], np.asarray(sw["shape"])[:1], sw["trans"])
            back = lambda X: ((X + off) @ M_ALL) / ms
            Vw, Jw = back(Vf), back(Jf)
            Vn, Jn = body(sw["pose"], np.asarray(sw["shape"])[:1], trans_pre[q]); Vn, Jn = back(Vn), back(Jn)
            st = stature / ms
            for name, JJ, VV in (("prompthmr", Jw, Vw), ("prompthmr_incam", Ji, Vi), ("prompthmr_nopost", Jn, Vn)):
                frs = []
                for i, dfr in enumerate(fr):
                    if dfr not in kd: continue
                    k = kd[dfr]; pel = JJ[i, 0]; so = float(VV[i, :, 2].min())
                    frs.append(dict(f=int(k), pelvis_world=np.round(pel, 5).tolist(), joints_world=np.round(JJ[i], 5).tolist(), feet_z=round(so, 5),
                                    prompt_src=str(v["src"][i]), h_px=round(float(v["bboxes"][i][3] - v["bboxes"][i][1]) / sy, 1),
                                    box=dict(center=[float(pel[0]), float(pel[1]), so + st / 2], size=[0.5 / ms, 0.5 / ms, st])))
                out[name].append(dict(id=int(q), height_m=round(stature, 3), height_src="PromptHMR-Vid mean betas, SMPL(-X->SMPL) T-pose stature", frames=frs))
            rep[int(q)] = dict(L=int(len(fr)), postopt_vs_incam_pelvis_med_m=round(float(np.median(np.linalg.norm(Jw[:, 0] - Ji[:, 0], axis=1))) * ms, 3),
                               nopost_vs_incam_pelvis_med_m=round(float(np.median(np.linalg.norm(Jn[:, 0] - Ji[:, 0], axis=1))) * ms, 3), interp_frac=round(float(np.mean(v["src"] == "interp")), 3))
            raw.append(dict(id=int(q), frames=fr, bboxes=v["bboxes"], src=v["src"], kp2d=np.asarray(v.get("keypoints_2d")), incam=ic,
                            smplx_world_final=dict(pose=np.asarray(sw["pose"]), shape=np.asarray(sw["shape"]), trans=np.asarray(sw["trans"])),
                            contact=np.asarray(v["smplx_cam"]["contact"]), stature=stature))
        sec = time.time() - t0
        cam_src = (f"labelpack cameras.json (K mean fx/fy={fx:.1f}px at {W}x{H}; c2w slerp/lerp to dense frames, translation x metric_scale {ms:.4f} "
                   f"fed as PromptHMR camera); PromptHMR DROID-SLAM/Metric3D/SPEC not used")
        od = f"{B}/prompthmr/{ds}/{clip}"; os.makedirs(od, exist_ok=True)
        for name, lst in out.items():
            json.dump(dict(method=name, version="v17 run_prompthmr.py", dataset=ds, clip=clip, camera_source=cam_src, units="clip world units",
                           metric_scale_used=ms, dense_fps=fps, n_dense=nd, prompts="our SAM3 tc_v17 inst masks" + (" + SAM2-tiny propagation" if dense else ""),
                           floor_offset_metric_finalframe=np.round(off, 4).tolist(), postopt_cam_drift=cam_drift, note=__doc__, fit=rep,
                           runtime_s=round(sec, 1), peak_vram_gb=round(peak, 2), persons=lst),
                      open(f"{od}/humans_{name}.json", "w"))
            if name == "prompthmr_incam":
                od2 = f"{B}/{name}/{ds}/{clip}"; os.makedirs(od2, exist_ok=True)
                json.dump(json.load(open(f"{od}/humans_{name}.json")), open(f"{od2}/humans_{name}.json", "w"))
        rd = f"{B}/prompthmr_raw/{ds}"; os.makedirs(rd, exist_ok=True)
        pickle.dump(dict(ds=ds, clip=clip, ms=ms, fps=fps, nd=nd, k2d=k2d, c2w_d=c2w_d, K_d=K_d, img_scale=(sx, sy), offset=off, tracks=raw,
                         n_pids=len(pids), runtime_s=sec, track_s=t_tr, peak_vram_gb=peak), open(f"{rd}/{clip}.pkl", "wb"))
        print(ds, clip, "tracks", len(tracks), "/", len(pids), "dense", nd, "fps", fps, "sec", round(sec, 1), "track_s", round(t_tr, 1),
              "peakGB", round(peak, 2), "off", np.round(off, 3).tolist(), "camdrift(phmr bug, ignored)", round(cam_drift, 3), "off_spread", off_spread,
              "postopt-incam m", [r["postopt_vs_incam_pelvis_med_m"] for r in rep.values()][:12], "nopost-incam m", [r["nopost_vs_incam_pelvis_med_m"] for r in rep.values()][:12], flush=True)
        del tracks; pipe.results = None; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
