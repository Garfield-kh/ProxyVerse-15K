

import random, subprocess, sys, time
need = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
while True:
    r = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).decode().strip().split("\n")
    c = sorted(((int(x.split(",")[1]), int(x.split(",")[0])) for x in r if int(x.split(",")[0]) <= 5), reverse=True); c = [g for m, g in c if m >= need][:3]
    if c: print(random.choice(c)); break
    time.sleep(30)
