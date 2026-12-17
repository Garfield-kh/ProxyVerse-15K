#!/usr/bin/env python3
"""gpu_pick_a6.py NEED_MB (add605, adapted copy of new20/gpu_pick_n20.py): picks only among GPUs listed in env S13_GPUS (from $A/conf/gpus.<host>; GPUs of other jobs are not listed);
requires actual free memory >= max(NEED,22000) (other processes may be on the GPU, so rank by actual free memory); random one of the 2 GPUs with most free memory; waits if none."""
import os, random, subprocess, sys, time
need = int(sys.argv[1]) if len(sys.argv) > 1 else 15000
ok = [int(x) for x in os.environ.get("S13_GPUS", "").split(",") if x.strip()]
if not ok: sys.exit("no S13_GPUS")
thr = max(need, int(os.environ.get("A6_MINFREE", "22000")))
while True:
    r = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).decode().strip().split("\n")
    c = sorted(((int(x.split(",")[1]), int(x.split(",")[0])) for x in r if int(x.split(",")[0]) in ok), reverse=True); c = [g for m, g in c if m >= thr]   # previously only the top 2 free GPUs were candidates, so when both were slot-full a third GPU with a free slot was never used; now random among GPUs with enough memory
    if c: print(random.choice(c)); break
    time.sleep(30)
