#!/usr/bin/env python
"""A/B evaluation of one final scene: same frozen tools for A / B0 / B1.
  python ab_eval.py ARM KEY SCENE  -> $PP/ab/<ARM>_<KEY>.json
  detectors = cand_ad2w `g check` (gates.json gold max for pass/fail), err_c = errc_physai.py (held-out LiDAR, base = init scene),
  temporal = temporal_stab.py (dynamic objects vs the scene's own ground layer)."""
import json, os, re, shutil, subprocess, sys, time
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
OPY = os.environ.get("PV_PY_MAIN", sys.executable); GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
arm, K, S = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
w = f"{(os.environ.get('PV_LOCAL_DIR') or '/tmp')}/physai_b/abeval/{arm}_{K}"
if os.path.exists(w): shutil.move(w, w + f".old_{int(time.time())}")
os.makedirs(w); shutil.copy2(S, f"{w}/scene.json"); open(f"{w}/.key", "w").write(K)
env = dict(os.environ, G_KEY=K, CUDA_VISIBLE_DEVICES="")
t0 = time.time()
r = subprocess.run([os.environ.get("PV_PY_MAIN", sys.executable), f"{PP}/B_arm/cand_ad2w/tools/g", "check"], cwd=w, env=env, capture_output=True, text=True, timeout=1800)
try: summ = json.load(open(f"{w}/g_out/check.json"))["summary"]
except Exception as e: summ = {"error": str(e)}
thr = json.load(open(f"{PP}/B_arm/cand_ad2w/gates.json"))["max"]
fails = {d: summ.get(d) for d, mx in thr.items() if isinstance(summ.get(d), (int, float)) and summ[d] > mx}
o = f"{w}/errc.json"
subprocess.run([OPY, f"{PP}/code/errc_physai.py", "--key", K, "--base", f"{PP}/{K}/init_scene.json", "--new", S, "--out", o],
               capture_output=True, text=True, timeout=1200)
try:
    sc = json.load(open(o))["score"]; errc = dict(init=sc["final_test"]["base"]["err_c"], final=sc["final_test"]["new"]["err_c"],
                                                  referee_init=sc["referee"]["base"]["err_c"], referee_final=sc["referee"]["new"]["err_c"])
except Exception as e: errc = {"error": str(e)}
tr = subprocess.run([GPY, f"{PP}/code/temporal_stab.py", S], capture_output=True, text=True, timeout=900)
try: temporal = json.loads(tr.stdout.strip().splitlines()[-1])
except Exception as e: temporal = {"error": str(e), "stderr": tr.stderr[-500:]}
res = dict(arm=arm, key=K, scene=S, check=summ, gold_fail=fails, passed=(not fails and "error" not in summ), errc=errc, temporal=temporal,
           eval_s=round(time.time() - t0, 1))
os.makedirs(f"{PP}/ab", exist_ok=True); json.dump(res, open(f"{PP}/ab/{arm}_{K}.json", "w"), indent=1, default=str)
print(json.dumps(res, default=str)[:600])
