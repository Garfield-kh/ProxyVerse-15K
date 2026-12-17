#!/usr/bin/env python3
"""run13.py STEPLOG KEY STEP GPU -- CMD... (per-step timing for scratch13): runs CMD and records start/end, wall seconds, child CPU seconds (user+sys), mean cores, child max RSS (MB),
peak VRAM increase on the GPU used (polls that GPU's used VRAM every 5 s minus the value at start; GPUs are shared, so approximate). Appends one TSV line to STEPLOG. Exit code passed through."""
import os, sys, time, subprocess, threading, resource, datetime
log, key, step, gpu = sys.argv[1:5]; cmd = sys.argv[sys.argv.index('--') + 1:]
now_local = lambda: datetime.datetime.now().strftime('%m-%d %H:%M:%S')
def used(g):
    try:
        o = subprocess.check_output(['nvidia-smi', '-i', str(g), '--query-gpu=memory.used', '--format=csv,noheader,nounits'], timeout=20).decode().split()
        return int(o[0])
    except Exception: return None
peak = [0]; stop = [False]; base = used(gpu) if gpu not in ('-', '') else None
def poll():
    while not stop[0]:
        u = used(gpu)
        if u is not None and base is not None: peak[0] = max(peak[0], u - base)
        time.sleep(5)
th = threading.Thread(target=poll, daemon=True)
if base is not None: th.start()
t0 = time.time(); s0 = now_local(); r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
rc = subprocess.call(cmd, stdin=subprocess.DEVNULL)
t1 = time.time(); r1 = resource.getrusage(resource.RUSAGE_CHILDREN); stop[0] = True
cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime); wall = t1 - t0
with open(log, 'a') as f:
    f.write('\t'.join(map(str, [key, step, s0, now_local(), round(wall), rc, gpu, round(cpu), round(cpu / max(wall, 1), 2), round(r1.ru_maxrss / 1024), (peak[0] if base is not None else '-')])) + '\n')
sys.exit(rc)
