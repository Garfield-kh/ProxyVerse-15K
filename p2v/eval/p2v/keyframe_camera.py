"""Outdoor camera metrics on the frames that carry a reliable reference pose (keyframe-based reference camera; paper setting for outdoor).

Same computation as video_metrics.py, except for the frames that enter the camera metrics (ATE / rotation):
  instead of 0,4,...,48 it takes the window frames whose reference-pose source is in --kf_flags.
  The outdoor reference camera (scene_json, one c2w per frame) is built from keyframes; every other frame is either
  registered to the keyframe map by PnP ("pnp") or interpolated between keyframes ("interp"). The flag of each frame is stored
  in the scene_json frames ("flag"), or can be given by a table (--frame_flags <json>: {key: {"flags_in_window": [49 flags]}}).
  Variants (all with --cam_skip_first 1, i.e. frame 0 dropped and the first remaining frame is the anchor):
    C  --kf_flags keyframe,pnp     paper (outdoor Rot. / ATE)  -> metrics_kfC.json
    I  --kf_flags keyframe,interp  supplementary               -> metrics_kfI.json
    A  --kf_flags keyframe         supplementary               -> metrics_kfA.json
    P  --kf_flags pnp              supplementary               -> metrics_kfP.json
  Each clip records n_pose (number of poses used) and sel (frame numbers); clips with fewer than 3 poses are skipped
  (recorded with "skipped", missing in the tables).
Only the camera columns (ate_rel / rot_deg) of these files are used; depth, PSNR and SSIM come from video_metrics.py.
  python keyframe_camera.py --inputs <dir> --gen_dirs name=dir --kf_flags keyframe,pnp --cam_skip_first 1 --out metrics_kfC.json
"""
import os, sys, json, argparse
import numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_metrics as FM
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True); ap.add_argument("--gen_dirs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--require_cam_json", type=int, default=1, help="1 = driving clips must have cam_json in item.json (scene camera); error otherwise")
ap.add_argument("--static_len", type=float, default=0.5)
ap.add_argument("--frame_flags", default="scene", help="'scene' = read the per-frame flag from the scene_json frames of item.json; or a json table {key: {flags_in_window: [...]}}")
ap.add_argument("--kf_flags", default="keyframe,pnp", help="pose sources whose frames are used: keyframe,pnp (paper), keyframe,interp, keyframe, pnp")
ap.add_argument("--cam_skip_first", type=int, default=0, help="1 = drop frame 0 from the camera metrics, anchor = first remaining frame (paper setting)")
ap.add_argument("--skip_first", type=int, default=1, help="1 = per-frame metrics start at frame 1 (frame 0 is the given real frame); both variants are stored, this selects the unsuffixed keys")
args = ap.parse_args(); r, n = map(int, args.shard.split("/"))
FM.init("cuda")
read, run_pi3, umeyama, absrel, psnr, ssim = FM.read, FM.run_pi3, FM.umeyama, FM.absrel, FM.psnr, FM.ssim

def cam_err(est, ref, minlen=1e-3):
    """ATE (after Sim(3) alignment, divided by the reference trajectory length; NaN if the reference is static) and per-frame rotation error (deg) relative to the first used frame."""
    ce, cr = est[:, :3, 3], ref[:, :3, 3]
    L = np.linalg.norm(np.diff(cr, axis=0), axis=1).sum()
    if L < minlen: ate = float("nan")
    else:
        c, R, t = umeyama(ce, cr); al = (c * (R @ ce.T)).T + t
        ate = float(np.sqrt(((al - cr) ** 2).sum(1).mean()) / L)
    errs = []
    for i in range(1, len(est)):
        Re = est[0, :3, :3].T @ est[i, :3, :3]; Rr = ref[0, :3, :3].T @ ref[i, :3, :3]
        cosv = (np.trace(Re.T @ Rr) - 1) / 2; errs.append(float(np.degrees(np.arccos(np.clip(cosv, -1, 1)))))
    return ate, errs, float(L)

KFS = json.load(open(args.frame_flags)) if args.frame_flags != "scene" else {}
def window_flags(nm, it, nf):
    """pose-source flag of every window frame"""
    if args.frame_flags != "scene": return KFS[nm]["flags_in_window"]
    assert it.get("scene_json") and os.path.exists(it["scene_json"]), f"{nm}: no scene_json in item.json (needed for the frame flags)"
    fr = json.load(open(it["scene_json"]))["frames"]; assert "flag" in fr[0], f"{it['scene_json']}: frames have no 'flag'"
    fb = {int(f.get("frame", i)): f for i, f in enumerate(fr)}
    return [fb[it["start"] + i * it.get("stride", 1)]["flag"] for i in range(nf)]

gens = dict(kv.split("=", 1) for kv in args.gen_dirs.split(","))
names = sorted(d for d in os.listdir(args.inputs) if os.path.exists(f"{args.inputs}/{d}/arrays.npz"))[r::n]
res = {"_meta": dict(script=os.path.abspath(__file__), args=vars(args))}
for nm in names:
    it = json.load(open(f"{args.inputs}/{nm}/item.json")); z = np.load(f"{args.inputs}/{nm}/arrays.npz"); ctl, ref = z["ctrl"], z["ref"]
    sel = [i for i, fl in enumerate(window_flags(nm, it, len(ctl))) if fl in args.kf_flags.split(",")]; k1 = [j for j, i in enumerate(sel) if i >= 1]
    if args.cam_skip_first: sel = [i for i in sel if i >= 1]; k1 = list(range(len(sel)))
    if len(sel) < 3: res[nm] = {"domain": it["domain"], "n_pose": len(sel), "sel": sel, "skipped": "n_pose<3"}; print(nm, "skip n_pose", len(sel), flush=True); continue
    cp_ctl, d_ctl = run_pi3(ctl[sel])
    _, d_real = run_pi3(ref[sel])
    refcam, refsrc = cp_ctl, "pi3_on_proxy"; camfile = None
    if it["domain"] == "ad" and args.require_cam_json: assert it.get("cam_json"), f"{nm}: driving clip without cam_json in item.json (run attach_cameras.py)"
    if it.get("cam_json"):
        fr = json.load(open(it["cam_json"]))["frames"]; assert "c2w" in fr[0], it["cam_json"]
        fb = {int(f.get("frame", i)): f for i, f in enumerate(fr)}
        refcam = np.array([fb[it["start"] + i * it.get("stride", 1)]["c2w"] for i in sel], float); refsrc = "scene_json"; camfile = "cam_json"
    elif it.get("scene_json") and os.path.exists(it["scene_json"]):
        fr = json.load(open(it["scene_json"]))["frames"]
        if "c2w" in fr[0]:
            fb = {int(f.get("frame", i)): f for i, f in enumerate(fr)}
            refcam = np.array([fb[it["start"] + i * it.get("stride", 1)]["c2w"] for i in sel], float); refsrc = "scene_json"; camfile = "scene_json"
    minlen = args.static_len if (it["domain"] == "ad" and refsrc == "scene_json") else 1e-3
    row = {"domain": it["domain"], "ref_cam": refsrc, "ref_cam_file": it.get("cam_json") if camfile == "cam_json" else it.get("scene_json") if camfile else None, "scene_json": it.get("scene_json"), "ref_traj_len": None, "n_pose": len(sel), "sel": sel}
    srcs = dict(gens); srcs["_blockout"] = None; srcs["_real"] = None
    for name, d in srcs.items():
        if name == "_blockout": v = ctl
        elif name == "_real": v = ref
        else:
            f = f"{d}/{nm}.mp4"
            assert os.path.exists(f), f"missing {f} (run precheck.py first)"
            v = read(f)
            assert v.shape == ctl.shape, f"{f} shape {v.shape} != inputs {ctl.shape} (run precheck.py first)"
        cp, dp = run_pi3(v[sel])
        ate, errs, L = cam_err(cp, refcam, minlen); row["ref_traj_len"] = L
        if refsrc == "scene_json":
            ate2, errs2, _ = cam_err(cp, cp_ctl, 1e-3); px = dict(ate_rel_proxycam=ate2, rot_deg_proxycam=float(np.mean(errs2)))
        else: px = {}
        m = dict(**px, ate_rel=ate, rot_deg=float(np.mean(errs)), rot_deg_median_in_seg=float(np.median(errs)), rot_deg_per_frame=[round(x, 3) for x in errs],
                 first_psnr=psnr(v[0], ref[0]), first_jump=float(np.abs(v[1].astype(np.float32) - v[0].astype(np.float32)).mean()))
        if name != "_real":
            m["depth_absrel_vs_real_excl0"] = absrel([dp[j] for j in k1], [d_real[j] for j in k1]); m["depth_absrel_vs_real_incl0"] = absrel(dp, d_real)
        if name != "_blockout":
            m["depth_absrel_vs_blockout_excl0"] = absrel([dp[j] for j in k1], [d_ctl[j] for j in k1])
            m["depth_absrel_vs_blockout_incl0"] = absrel(dp, d_ctl)
        else:
            m["depth_absrel_vs_blockout_excl0"] = m["depth_absrel_vs_blockout_incl0"] = 0.0
        if name != "_real":
            ps = [psnr(a, b) for a, b in zip(v, ref)]
            m["psnr_vs_real_excl0"] = float(np.mean(ps[1:])); m["psnr_vs_real_incl0"] = float(np.mean(ps))
            ss = {i: ssim(v[i], ref[i]) for i in sel}
            m["ssim_vs_real_excl0"] = float(np.mean([ss[i] for i in sel if i >= 1])); m["ssim_vs_real_incl0"] = float(np.mean(list(ss.values())))
        suf = "_excl0" if args.skip_first else "_incl0"
        for k in ["depth_absrel_vs_blockout", "depth_absrel_vs_real", "psnr_vs_real", "ssim_vs_real"]:
            if k + suf in m: m[k] = m[k + suf]
        row[name] = m
    res[nm] = row
    print(nm, row["ref_cam"], json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in row.items() if isinstance(v, dict)}), flush=True)
json.dump(res, open(args.out, "w"), indent=1)
