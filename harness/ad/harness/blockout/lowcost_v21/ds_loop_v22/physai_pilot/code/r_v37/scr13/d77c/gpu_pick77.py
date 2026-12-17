#!/usr/bin/env python3
"""D77 copy of r_v34 gpu_pick: cards from env D77_GPUS (comma list, default 0-5 like the original); real free memory >= need MB; random among the best 3; waits. Only picks a card, does not change results."""
import os, random, subprocess, sys, time
need = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
ok = [int(x) for x in os.environ.get("D77_GPUS", "0,1,2,3,4,5").split(",")]
while True:
    r = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).decode().strip().split("\n")
    c = sorted(((int(x.split(",")[1]), int(x.split(",")[0])) for x in r if int(x.split(",")[0]) in ok), reverse=True); c = [g for m, g in c if m >= need][:3]
    if c: print(random.choice(c)); break
    time.sleep(30)
