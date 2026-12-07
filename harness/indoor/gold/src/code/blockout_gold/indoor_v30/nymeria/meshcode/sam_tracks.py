

import os, sys, time
os.environ.setdefault("MAXT", "8"); os.environ.setdefault("MAXP", "10"); os.environ.setdefault("MAXOBJ", "12")
import numpy as np
from tcommon import P, sd, cams, jdump, jload
sys.path.insert(0, f"{P}/code/labelpack/weak")
import inst_weak as IW
sid = sys.argv[1]; t0 = time.time(); cm = cams(sid); N = len(cm["frames"]); H, W = cm["height"], cm["width"]
wd = f"{sd(sid)}/obj_work"
pan = np.load(f"{wd}/pan.npz")["pan"]; segs = jload(f"{wd}/pan_segments.json")
prompts = [p for p in IW.choose_prompts(pan, segs, N) if p["text"] != "person"]
prompts.append(dict(label=0, text="person", kind="thing", allowed={0}, n_frames=N, area=0.0))
print(sid, "prompts", [p["text"] for p in prompts], flush=True)
pred = IW.load_sam()
tracks = IW.run_sam(pred, f"{sd(sid)}/frames", prompts, N, (H, W)) if prompts else {}
n_raw = len(tracks); tracks = IW.dedup(tracks)
items = [(int(k[0]), int(k[1]), int(f), float(v[1])) for k in tracks for f, v in sorted(tracks[k].items())]
ms = [np.packbits(tracks[(a, b)][f][0].reshape(-1)) for a, b, f, _ in items]
np.savez_compressed(f"{wd}/sam_tracks.npz", m=np.array(ms) if ms else np.zeros((0, 1), np.uint8))
jdump(dict(prompts=[dict(p, allowed=sorted(p["allowed"])) for p in prompts], items=items, n_raw=n_raw, n_dedup=len(tracks), sam_s=round(time.time() - t0, 1)), f"{wd}/sam_tracks.json")
print(sid, "tracks raw", n_raw, "dedup", len(tracks), round(time.time() - t0, 1), "s", flush=True)
