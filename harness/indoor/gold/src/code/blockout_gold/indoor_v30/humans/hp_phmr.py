

import os, sys, json, time
import numpy as np, cv2, torch
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/data/_scout/humans_temporal_r2/code"))
from ht_phmr import build_tracks, A_W, FLIP, M_ALL, GV
P = (__import__('os').environ['V2B_PROJ']); O = f"{P}/data/indoor_v30/gold"; TR = f"{O}/_work_mesh"
key = sys.argv[1]; t0 = time.time(); WD = f"{O}/_work_hum_v30/{key}"; os.makedirs(WD, exist_ok=True)
sys.path.insert(0, os.getcwd())
from pipeline import Pipeline
from prompt_hmr.utils.rotation_conversions import matrix_to_axis_angle
pipe = Pipeline(static_cam=False); smplx = pipe.smplx

import types, pipeline.phmr_vid as _PV
from scipy.ndimage import median_filter as _mf
_PV.signal = types.SimpleNamespace(medfilt=lambda x, k: _mf(np.asarray(x, float), size=min(k, max(1, len(x) // 2 * 2 - 1)) if len(x) < k else k, mode="nearest"))
s2s = torch.load(f"{GV}/smplx2smpl_sparse.pt"); Jreg = torch.load(f"{GV}/smpl_neutral_J_regressor.pt"); s2s_d = s2s.to_dense() if s2s.is_sparse else s2s
cm = json.load(open(f"{O}/_pkgs/{key}/materials/cameras.json")); n = len(cm["frames"]); ms = 1.0
frames = [cv2.imread(f"{O}/_pkgs/{key}/materials/frames_all/{i:05d}.jpg")[..., ::-1].copy() for i in range(n)]
Hh, Ww = frames[0].shape[:2]; k2d = list(range(n)); fps = 5.0
c2w_d = np.array([f["c2w"] for f in cm["frames"]], float); K_d = np.array([f["K"] for f in cm["frames"]], float)
spj = f"{WD}/det_person.json" if os.path.exists(f"{WD}/det_person.json") else f"{TR}/segs/{key}/obj_work/sam_person.json"
sp = json.load(open(spj)); M = np.load(spj.replace(".json", ".npz"))["m"]
keymasks = {}
for j, (a, b, f, s) in enumerate(sp["items"]):
    m = np.unpackbits(M[j])[:Hh * Ww].reshape(Hh, Ww).astype(bool)
    if m.sum() >= 30: keymasks.setdefault(int(b), {})[int(f)] = m
keymasks = {q: v for q, v in keymasks.items() if len(v) >= 3}
tracks = build_tracks(frames, k2d, keymasks, Ww, Hh, False, pipe.data_dict["sam2"])
if not tracks:
    json.dump(dict(key=key, persons=[], note="no person track >= 3 frames"), open(f"{WD}/phmr_meta.json", "w")); print(key, "no tracks"); sys.exit(0)
fx = float(np.mean(K_d[:, 0, 0] + K_d[:, 1, 1]) / 2); cx, cy = float(np.mean(K_d[:, 0, 2])), float(np.mean(K_d[:, 1, 2]))
pipe.images = np.stack(frames); pipe.cfg.fps = fps
pipe.cfg.smooth_cam = False; pipe.cfg.use_spec_calib = False; pipe.cfg.run_post_opt_cam = False; pipe.cfg.use_floor_rectify = False
Rw = np.einsum("ij,ljk->lik", A_W, c2w_d[:, :3, :3]); Tw = (A_W @ (c2w_d[:, :3, 3] * ms).T).T
pipe.results = dict(camera=dict(img_focal=np.array(fx), img_center=np.array([cx, cy]), pred_cam_R=Rw.astype(np.float32), pred_cam_T=Tw.astype(np.float32)),
                    people=tracks, timings={}, masks=None, has_tracks=True, has_hps_cam=False, has_hps_world=False, has_slam=True,
                    has_hands=False, has_2d_kpts=False, has_post_opt=False)

from pipeline.detector.vitpose_estimator import load_vit_model, estimate_kp2ds_from_bbox_vitpose
from pipeline.kp_utils import convert_kps
_vm = load_vit_model(model_path='data/pretrain/vitpose-h-coco_25.pth')
for _q, _v in pipe.results['people'].items():
    _k = estimate_kp2ds_from_bbox_vitpose(_vm, pipe.images[np.asarray(_v['frames'])], _v['bboxes'], _q, _v['frames'])
    _k = convert_kps(_k, 'vitpose25', 'openpose'); _v['keypoints_2d'] = _k; _v['vitpose'] = convert_kps(_k, 'ophandface', 'cocoophf')
pipe.results['has_2d_kpts'] = True; del _vm; torch.cuda.empty_cache()
pipe.hps_estimation()
incam = {}
for q, v in pipe.results["people"].items():
    sc_ = v["smplx_cam"]; rot = torch.as_tensor(sc_["rotmat"]).float(); betas = torch.as_tensor(sc_["shape"]).float().mean(0, keepdim=True)
    aa = matrix_to_axis_angle(rot.reshape(-1, 3, 3)).reshape(len(rot), -1)
    incam[q] = dict(aa=aa.numpy(), betas=betas.numpy(), trans=np.asarray(sc_["trans"], np.float32),
                    contact=np.asarray(sc_["contact"]) if "contact" in sc_ else None)
pipe.world_hps_estimation()
def cvt(dd):
    for k_, v_ in dd.items():
        if isinstance(v_, dict): cvt(v_)
        elif isinstance(v_, torch.Tensor): dd[k_] = v_.detach().cpu().numpy()
cvt(pipe.results)
Twc_fin0 = np.array(pipe.results["camera_world"]["Twc"]).copy()
offset = (FLIP @ Tw.T).T - Twc_fin0; off = np.median(offset, 0)
pipe.post_optimization(); pipe.smplx.cpu()
def body(aa, betas, trans):
    L = len(aa); bt = torch.as_tensor(betas).float().expand(L, -1); aa = torch.as_tensor(aa).float(); tr = torch.as_tensor(trans).float()
    z = lambda k: torch.zeros(L, k)
    o = smplx(global_orient=aa[:, :3], body_pose=aa[:, 3:66], left_hand_pose=aa[:, 75:120] if aa.shape[1] >= 120 else z(45),
              right_hand_pose=aa[:, 120:165] if aa.shape[1] >= 165 else z(45), betas=bt, transl=tr, jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3), expression=z(10))
    V = torch.einsum("sv,lvi->lsi", s2s_d, o.vertices.detach()); J = torch.einsum("jv,lvi->lji", Jreg, V)
    return V.numpy(), J.numpy()
arr = {}; meta = []
for q, v in pipe.results["people"].items():
    fr = np.asarray(v["frames"]); ic = incam[q]
    tp = smplx(betas=torch.as_tensor(ic["betas"]).float(), global_orient=torch.zeros(1, 3), body_pose=torch.zeros(1, 63), transl=torch.zeros(1, 3))
    vt = (s2s_d @ tp.vertices[0].detach()).numpy(); stature = float(vt[:, 1].max() - vt[:, 1].min())
    sw = v["smplx_world"]; Vf, Jf = body(sw["pose"], np.asarray(sw["shape"])[:1], sw["trans"])
    Jw = ((Jf + off) @ M_ALL) / ms
    Vc, Jc = body(ic["aa"], ic["betas"], ic["trans"])
    kp = np.asarray(v.get("keypoints_2d"), np.float32)
    arr[f"p{q}_frames"] = fr.astype(np.int32); arr[f"p{q}_box"] = np.asarray(v["bboxes"], np.float32)
    arr[f"p{q}_src"] = np.array([str(s) for s in v["src"]]); arr[f"p{q}_kp2d"] = kp
    arr[f"p{q}_Jc"] = Jc.astype(np.float32); arr[f"p{q}_Vc"] = Vc.astype(np.float16); arr[f"p{q}_Jw"] = Jw.astype(np.float32)
    arr[f"p{q}_aa"] = np.asarray(ic["aa"], np.float32); arr[f"p{q}_betas"] = np.asarray(ic["betas"], np.float32)
    if ic["contact"] is not None: arr[f"p{q}_contact"] = np.asarray(ic["contact"], np.float32)
    meta.append(dict(id=int(q), n=int(len(fr)), f0=int(fr[0]), f1=int(fr[-1]), stature_m=round(stature, 3), kp_shape=list(kp.shape)))
np.savez_compressed(f"{WD}/phmr_raw.npz", **arr)
json.dump(dict(key=key, sam_person=spj, method="PromptHMR-video (GT camera, SAM3 person prompts, ViTPose-H 2D) evidence dump for hp_fit.py",
               floor_offset=np.round(off, 4).tolist(), persons=meta, runtime_s=round(time.time() - t0, 1)), open(f"{WD}/phmr_meta.json", "w"), indent=1)
print(key, "persons", len(meta), [m["n"] for m in meta], round(time.time() - t0, 1), "s", flush=True)
