"""gate_a5 -- per-layer gate for the A5 lanes, same rules as gate_physai_v3 / gate_road45_v2.
python gate_a5.py KEY CAND BASE OUTDIR --only veh,w3x,fc --owned veh.NOT_V4,rider,... [--guard m1,m2] [--base_raw DIR]
  detectors = the preshow QA set (code/preshow/one_key.sh, PQ_ONLY subset), unchanged.
  owned + guard metrics: cand <= gold max, or (input already > gold max and cand <= input).  gold max = gates.json where the preshow
    column maps to it, else max over the same detector on GOLDv31b_REF (31 nus/waymo gold keys, qa_preshow/GOLDv31b_REF) -- never stricter than gold.
  err_c (errc_physai.py, held-out LiDAR): cand <= base + errc_tol (layers.json, 0.005).
  gold scenes are never inputs (only their detector numbers)."""
# [D77 speedup copy, switchable: D77_CACHE=1 caches detector results by scene sha256 (detcache.py); D77_SKIP=1 does not rerun candidate detectors when candidate and input are byte-identical (err_c still computed),
#  judge by the input detector values under the original rules (C=B); record PASS only if there are no failures, and if any failure occurs rerun the full original gate from the start; do not skip BLD_ENT/ROAD_CARR7 (adopt_r reads err_c). With both switches off it is identical to the original gate.]
import argparse, json, os, subprocess, sys, shutil, copy
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import detcache as DC
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
OPY = os.environ.get("PV_PY_MAIN", sys.executable)
sys.path.insert(0, f"{PP}/code/preshow"); import preshow_qa as PQ
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("cand"); ap.add_argument("base"); ap.add_argument("out")
ap.add_argument("--only", required=True); ap.add_argument("--owned", required=True); ap.add_argument("--guard", default="")
ap.add_argument("--base_raw", default=""); ap.add_argument("--noerrc", action="store_true"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); cand, base = os.path.abspath(a.cand), os.path.abspath(a.base)
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)

def raw(scene, tag, pre=""):
    need = [f"{pre}/{t}.json" if t != "ca" else f"{pre}/ca" for t in a.only.split(",")]
    o = pre if pre and os.path.isdir(pre) and all(os.path.exists(x) for x in need) else f"{a.out}/raw_{tag}"
    if o == f"{a.out}/raw_{tag}":
        os.makedirs(o, exist_ok=True); _h = DC.fill(o, scene, a.key, a.only)
        subprocess.run(["bash", f"{PP}/code/preshow/one_key.sh", "A5G", a.key, scene, o], env=dict(os.environ, PQ_ONLY=a.only),
                       stdout=open(f"{o}/one_key.out", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        DC.store(o, scene, a.key, a.only, _h)
    RAWDIR[tag] = o
    return PQ.flat("A5G", a.key, o)[0]
RAWDIR = {}
SK = os.environ.get("D77_SKIP") == "1" and getattr(a, "stage", "") not in ("BLD_ENT", "ROAD_CARR7") and open(cand, "rb").read() == open(base, "rb").read()
def sk_raw_cand():  # the original gate leaves raw_cand (needed by final_step/fc_step/next layer base_raw); for the same scene content, copy only this layer's only detector outputs (teacher: whitelist, no extra files)
    d = f"{a.out}/raw_cand"; s = RAWDIR["base"]; os.makedirs(d, exist_ok=False)
    for t in a.only.split(","):
        if t == "ca":
            if os.path.isdir(f"{s}/ca"): shutil.copytree(f"{s}/ca", f"{d}/ca", copy_function=shutil.copy)
        else:
            for x in (f"{t}.json", f"{t}.log"):
                if os.path.exists(f"{s}/{x}"): shutil.copy(f"{s}/{x}", f"{d}/{x}")
    os.makedirs(f"{d}/_link/{a.key}/final"); os.symlink(cand, f"{d}/_link/{a.key}/final/scene.json")
    open(f"{d}/_d77_skip.txt", "w").write(f"copied {a.only} from {s}\n")
def sk_fallback():
    os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, D77_SKIP="0"))

GM = {}
gref = PQ.load_ref("GOLDv31b_REF"); gk = {c[3]: c[6] for c in PQ.COLS}
def gmax(m):
    if m not in GM:
        if gk.get(m) and gk[m] in PQ.GATES: GM[m] = PQ.GATES[gk[m]]
        else:
            v = [r["metrics"].get(m) for r in gref.values() if num(r["metrics"].get(m))]; GM[m] = max(v) if v else None
    return GM[m]

fail = []; res = dict(gate="gate_a5", key=a.key, candidate=cand, base=base, only=a.only)
try:
    B = raw(base, "base", a.base_raw); C = copy.deepcopy(B) if SK else raw(cand, "cand"); rows = {}
    for kind, ms in (("owned", a.owned), ("guard", a.guard)):
        for m in [x for x in ms.split(",") if x]:
            b, c, g = B.get(m), C.get(m), gmax(m); rows[m] = dict(kind=kind, base=b, cand=c, gold_max=g)
            if not num(c): fail.append(f"{m} not computed"); continue
            if g is None: g = b if num(b) else 0
            if c > g and not (num(b) and b > g and c <= b): fail.append(f"{m} {c} > gold max {g} (input {b})")
    res["metrics"] = rows
    if not a.noerrc:  # teacher: the skipped version still computes err_c as usual (it will fail/time out; the original gate would FAIL then)
        tol = float(json.load(open(f"{PP}/B_arm/cand_ad2w/layers.json")).get("errc_tol", 0.005)); eo = f"{a.out}/errc.json"
        subprocess.run([OPY, f"{PP}/code/a5/errc_a5.py", "--key", a.key, "--base", base, "--new", cand, "--out", eo], stdout=open(f"{a.out}/errc.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=__import__("subprocess").check_output(["python3", (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/gpu_pick77.py'), os.environ.get("PHYSAI_ERRC_GPU", "3")]).decode().strip()))
        sc = json.load(open(eo))["score"]["final_test"]; e0, e1 = sc["base"]["err_c"], sc["new"]["err_c"]
        res["errc"] = dict(base=e0, cand=e1, tol=tol)
        if e1 > e0 + tol: fail.append(f"err_c {e0:.4f} -> {e1:.4f} (> +{tol})")
except Exception as e:
    import traceback; fail.append(f"gate error: {e!r}"); res["tb"] = traceback.format_exc()[-800:]
if SK:
    if fail: sk_fallback()
    sk_raw_cand(); res["d77_skip"] = "cand bytes == base: cand detectors not recomputed, judged on base values (C=B); err_c computed as usual"
res.update(passed=not fail, reasons=fail)
json.dump(res, open(f"{a.out}/verdict.json", "w"), indent=1, default=str)
print("gate_a5", a.key, "PASS" if not fail else "FAIL", fail)
