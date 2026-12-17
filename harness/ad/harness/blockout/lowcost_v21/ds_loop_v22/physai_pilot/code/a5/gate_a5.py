

import argparse, json, os, subprocess, sys
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
OPY = ((__import__('os').environ.get('PV_PY_MAIN') or 'python'))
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
        os.makedirs(o, exist_ok=True)
        subprocess.run(["bash", f"{PP}/code/preshow/one_key.sh", "A5G", a.key, scene, o], env=dict(os.environ, PQ_ONLY=a.only),
                       stdout=open(f"{o}/one_key.out", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    return PQ.flat("A5G", a.key, o)[0]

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
    B, C = raw(base, "base", a.base_raw), raw(cand, "cand"); rows = {}
    for kind, ms in (("owned", a.owned), ("guard", a.guard)):
        for m in [x for x in ms.split(",") if x]:
            b, c, g = B.get(m), C.get(m), gmax(m); rows[m] = dict(kind=kind, base=b, cand=c, gold_max=g)
            if not num(c): fail.append(f"{m} not computed"); continue
            if g is None: g = b if num(b) else 0
            if c > g and not (num(b) and b > g and c <= b): fail.append(f"{m} {c} > gold max {g} (input {b})")
    res["metrics"] = rows
    if not a.noerrc:
        tol = float(json.load(open(f"{PP}/B_arm/cand_ad2w/layers.json")).get("errc_tol", 0.005)); eo = f"{a.out}/errc.json"
        subprocess.run([OPY, f"{PP}/code/a5/errc_a5.py", "--key", a.key, "--base", base, "--new", cand, "--out", eo], stdout=open(f"{a.out}/errc.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=__import__("subprocess").check_output(["python3", (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/holdout/gpu_pick.py"), os.environ.get("PHYSAI_ERRC_GPU", "3")]).decode().strip()))
        sc = json.load(open(eo))["score"]["final_test"]; e0, e1 = sc["base"]["err_c"], sc["new"]["err_c"]
        res["errc"] = dict(base=e0, cand=e1, tol=tol)
        if e1 > e0 + tol: fail.append(f"err_c {e0:.4f} -> {e1:.4f} (> +{tol})")
except Exception as e:
    import traceback; fail.append(f"gate error: {e!r}"); res["tb"] = traceback.format_exc()[-800:]
res.update(passed=not fail, reasons=fail)
json.dump(res, open(f"{a.out}/verdict.json", "w"), indent=1, default=str)
print("gate_a5", a.key, "PASS" if not fail else "FAIL", fail)
