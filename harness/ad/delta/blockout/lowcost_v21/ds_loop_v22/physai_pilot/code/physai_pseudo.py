"""pilot: run ext_rgbd lidar_pseudo.process (imported unchanged) on PhysicalAI raw pinhole sequences.
usage: CUDA_VISIBLE_DEVICES=g physai_pseudo.py KEY [KEY...]  -> $PP/pseudo_v2/physai/<KEY>/clip_XXX.npz (+json), t = global frame index"""
import os, sys, json, tempfile, traceback, time
import numpy as np, torch
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
os.environ.setdefault("OUT", f"{PP}/pseudo_v2")
sys.path.insert(0, (os.environ["PV_WORK"] + '/ext/pv_src/projects/ext_rgbd/workspace/pseudo/v2'))
import lidar_pseudo as LP
from run_models import Models
CLIP = LP.CLIP
M = Models()
for key in sys.argv[1:]:
    R = f"{PP}/raw/{key}"; od = f"{PP}/pseudo_v2/physai/{key}"; os.makedirs(od, exist_ok=True)
    cams = json.load(open(f"{R}/cams.json"))
    fr = []
    for g, c in enumerate(cams):
        fr.append(dict(img=f"{R}/frames/{g:05d}.jpg", K=np.array(c["K"]), c2w=np.array(c["c2w"]), t=g,
                       pts=(lambda g=g: np.load(f"{R}/lidar/{g:05d}.npz")["xyz"].astype(np.float64))))
    spans = [list(range(i, min(i + CLIP, len(fr)))) for i in range(0, len(fr), CLIP)]
    failed = 0
    for ci, sp in enumerate(spans):
        out = f"{od}/clip_{ci:03d}.npz"
        if os.path.exists(out): continue
        if len(sp) < 8:
            json.dump(dict(skipped=len(sp)), open(f"{od}/clip_{ci:03d}.json", "w")); continue
        try:
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as tmp:
                arr, st = LP.process(M, [fr[k] for k in sp], 10, tmp)
            st["frame_index"] = [sp[0], sp[-1] + 1]
            np.savez_compressed(out + ".tmp.npz", **arr); os.replace(out + ".tmp.npz", out)
            json.dump(st, open(f"{od}/clip_{ci:03d}.json", "w"))
            print(key, ci, "ok", st["t_total"], "conf3 %.2f" % st["frac"][3], "lidar_err_conf3", st["lidar_err_conf3"], flush=True)
        except Exception:
            failed += 1
            print(key, ci, "FAILED", traceback.format_exc()[-1500:], flush=True)
        torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"{key}: {failed} pseudo-depth clips failed")
    open(f"{od}/DONE", "w").write(str(len(spans)))
print("PSEUDO_ALL_DONE", flush=True)
