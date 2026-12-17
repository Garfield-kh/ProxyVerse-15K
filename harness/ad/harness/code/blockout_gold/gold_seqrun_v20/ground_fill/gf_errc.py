"""err_c base vs ground-filled scene (same frame sets / renderer as object_tmpl/eval_ot.py; object counts differ, so no per-family split)."""
import os
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl'))
import eval_ot as E
ap = argparse.ArgumentParser(); ap.add_argument("--key"); ap.add_argument("--base"); ap.add_argument("--new"); ap.add_argument("--out"); a = ap.parse_args()
t0 = time.time(); sc = {"base": json.load(open(a.base)), "new": json.load(open(a.new))}
famid = np.zeros(max(len(s["objects"]) for s in sc.values()) + 1, int)
r = E.run(a.key, sc, famid, "cuda")
out = {n: {t: r[n][t]["err_c"] for t in sc} for n in r}; out["secs"] = round(time.time() - t0, 1)
json.dump(out, open(a.out, "w"), indent=1, default=float); print(a.key, json.dumps(out), flush=True)
