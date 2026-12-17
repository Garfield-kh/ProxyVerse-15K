#!/usr/bin/env python
"""VAL64 render_nup.py: one-row camera video [photo?] | scene_1 | ... | scene_N, each cell W wide, labelled
(same render_gn functions as g4/g18/render_g18quad.py).  Used for the HOLDOUT 3-up: pre-render 'photo | 2g' now, render the '2h' cell
later, then ffmpeg hstack.   python render_nup.py --key K --scenes A.json[,B.json] --names "A[|B]" [--photo 1] --out FILE.mp4"""
import argparse, json, os, sys, time
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/gold_new'))
import render_gn as RG
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scenes", required=True)
ap.add_argument("--names", required=True); ap.add_argument("--out", required=True); ap.add_argument("--photo", type=int, default=1)
ap.add_argument("--crf", type=int, default=22); ap.add_argument("--w", type=int, default=960)
a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); t0 = time.time(); st = f"{RG.V2}/_staging/{a.key}"
FT = json.load(open(f"{st}/referee/frames.json")); n = len(FT["frames"]); t = [float(f.get("t", 0)) for f in FT["frames"]]
fps = (n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 10.0
w_ = a.w; h_ = int(round(w_ * FT["height"] / FT["width"] / 2)) * 2
names = a.names.split("|"); paths = a.scenes.split(","); assert len(names) == len(paths)
raster = RG.GR.Raster("cuda"); pan = []
for p in paths:
    sc = json.load(open(p)); assert len(sc["frames"]) == n, (p, len(sc["frames"]), n)
    pan.append(RG.render_all(sc, list(range(n)), w_ * 1.0 / sc["width"], raster, os.path.dirname(p)))
fit = lambda im: cv2.resize(im, (w_, h_), interpolation=cv2.INTER_AREA) if im.shape[:2] != (h_, w_) else im.copy()
ncell = len(paths) + (1 if a.photo else 0)
tmp = a.out + ".tmp.mp4"; enc = RG.encoder(tmp, ncell * w_, h_, fps, crf=a.crf)
for f in range(n):
    cells = []
    if a.photo:
        ph = fit(cv2.imread(f"{st}/materials/frames_all/{f:05d}.jpg")); RG.namebox(ph, f"photo  frame {f}", 2); cells.append(ph)
    for i in range(len(paths)):
        im = fit(pan[i][f]); RG.namebox(im, names[i], 2); cells.append(im)
    enc.stdin.write(np.ascontiguousarray(np.hstack(cells)).tobytes())
enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, a.out); print("done", a.key, n, "frames", round(time.time() - t0), "s", flush=True)
