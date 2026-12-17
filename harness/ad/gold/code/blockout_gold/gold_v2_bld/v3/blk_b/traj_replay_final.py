#!/usr/bin/env python
"""4th: traj_replay_check.py on a composed round (default FINAL121_expertb) instead of SNAP17: same code, SNAP -> ROUND
(version "SNAP17" in the output = ROUND/<k>/inputs.json new, i.e. the composed ty scene).
  python traj_replay_final.py --out DIR [--round DIR] [--keys FILE] [--procs N]"""
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/checks'))
import traj_replay_check as M
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=48)
ap.add_argument("--round", default=f"{M.G}/gold_new/rounds/FINAL121_expertb"); ap.add_argument("--keys", default=""); ap.add_argument("--sub", default="", help="use ROUND/<k>/<sub>/scene.json instead of inputs new")
a = ap.parse_args(); M.SNAP = a.round
keys = open(a.keys or f"{a.round}/keys121.txt").read().split()
os.makedirs(f"{a.out}/per_key", exist_ok=True)
g2 = json.load(open(M.G2J)); g2map = {k: v.get("gold") for k, v in g2.items()}
def _inp(k):
    d = json.load(open(f"{a.round}/{k}/inputs.json"))
    if a.sub:
        d = dict(d, new=f"{a.round}/{k}/{a.sub}/scene.json")
    return d
jobs = [(k, _inp(k), g2map, a.out) for k in keys]
errs = {}
with Pool(min(a.procs, len(jobs))) as pool:
    for k, e in pool.imap_unordered(M.run_key, jobs):
        if e:
            errs[k] = e; print("ERR", k, e.splitlines()[-1], flush=True)
json.dump(errs, open(f"{a.out}/errors.json", "w"), indent=1)
M.summarize(a.out, keys); print("TRAJ_REPLAY_FINAL_DONE", len(keys), "errors", len(errs))
