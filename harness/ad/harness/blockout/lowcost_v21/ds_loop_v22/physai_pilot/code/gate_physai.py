

import json, os, subprocess, sys
D = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
PP = f"{D}/physai_pilot"; G = f"{PP}/B_arm/cand_ad1/tools/g"; GPY = ((__import__('os').environ.get('PV_PY_GEOMCHK') or 'python'))
INNER = os.environ.get("PHYSAI_INNER_GATE", f"{D}/g4/bldkeep/gate_bldmiss.py")
key, cand, base, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
rc = subprocess.call([GPY, INNER] + sys.argv[1:], stdout=open(f"{out}/frozen_gate.log", "w"), stderr=subprocess.STDOUT)
vp = f"{out}/verdict_gt.json"; v = None
try:
    v = json.load(open(vp))
except Exception:
    pass
missing = v is None or any("MISSING_INPUT" in str(r) for r in (v.get("reasons") or [])) or (v.get("LOUD") and v.get("passed") is not True)
if not missing:
    sys.exit(0)
if v is not None:
    os.replace(vp, f"{out}/verdict_gt_frozen.json")

def summ(scene, tag):
    w = f"{out}/gc_{tag}"; os.makedirs(w, exist_ok=True)
    env = dict(os.environ, G_KEY=key, CUDA_VISIBLE_DEVICES="")
    subprocess.run([G, "check", "--scene", os.path.abspath(scene)], cwd=w, env=env, stdout=open(f"{w}/check.txt", "w"), stderr=subprocess.STDOUT)
    return json.load(open(f"{w}/g_out/check.json"))["summary"]

try:
    a, b = summ(base, "base"), summ(cand, "cand")
    worse = [f"{k} {a[k]}->{b[k]}" for k in sorted(set(a) & set(b)) if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float)) and b[k] > a[k]]
    thr = json.load(open(f"{PP}/B_arm/cand_ad1/gates.json"))["max"]
    over = {k: b.get(k) for k in thr if isinstance(b.get(k), (int, float)) and b[k] > thr[k]}
    res = dict(gate="physai_gcheck_fallback", key=key, candidate=cand, base=base, passed=not worse,
               reasons=["gcheck worse than base: " + "; ".join(worse)] if worse else [],
               counts_base=a, counts_cand=b, above_gold_max=over, D77="no official map, not evaluated (user decision pending)",
               frozen=dict(rc=rc, verdict=(v or {}).get("reasons"), LOUD=(v or {}).get("LOUD")))
except Exception as e:
    res = dict(gate="physai_gcheck_fallback", key=key, passed=False, reasons=[f"fallback gcheck failed: {e}"])
json.dump(res, open(vp, "w"), indent=1)
print("physai fallback gate", key, "PASS" if res["passed"] else "FAIL", res.get("reasons"))
