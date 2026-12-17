#!/usr/bin/env python3
"""gpu_pick.py FALLBACK [MIN_FREE_MB=15000] : print a card of THIS host with real free memory (cards may be shared with other jobs; holdout tools must look before use).
random among the 3 cards with most free memory that have >= MIN_FREE_MB; waits (30 s poll, max 60 min) when none; nvidia-smi error or timeout -> FALLBACK."""
import os, random, socket, subprocess, sys, time
allow = os.environ.get("GPU_ALLOW") or ""   # optional comma list of the cards this tool may use
allow = {int(x) for x in allow.split(",") if x}
fb = sys.argv[1] if len(sys.argv) > 1 else "0"; need = int(sys.argv[2]) if len(sys.argv) > 2 else 15000; t0 = time.time()
while True:
    try:
        r = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], timeout=60).decode().strip().split("\n")
        c = sorted(((int(x.split(",")[1]), int(x.split(",")[0])) for x in r if not allow or int(x.split(",")[0]) in allow), reverse=True); ok = [i for f, i in c[:3] if f >= need]
    except Exception:
        print(fb); sys.exit(0)
    if ok: print(random.choice(ok)); sys.exit(0)
    if time.time() - t0 > 3600: print(c[0][1]); sys.exit(0)
    time.sleep(30)
