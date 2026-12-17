"""gate_road45 (v2: + ground absolute checks owned) -- whole-layer gate for the ROAD45 lane (A4), same rules as gate_physai_v3.
python gate_road45.py KEY CAND BASE OUTDIR  -> OUTDIR/verdict.json
Owned detectors (the road layer owns them; everything else is recorded, judged by its own layer / final gold check):
  - #45 count45 (det_road45.py): <= gold max (physai gold, road45/CALIB.json), or if the input already exceeds it, not larger
  - road_intrusion (cand_ad2w g check; ground layer owns it in B1 layers.json): <= gold max (gates.json) or not larger than input
  - err_c (errc_physai.py, held-out LiDAR): cand <= base + errc_tol (layers.json, 0.005)
Never stricter than gold; gold scenes are never inputs (CALIB.json holds numbers only)."""
import json, os, subprocess, sys
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable); OPY = os.environ.get("PV_PY_MAIN", sys.executable)
G = f"{PP}/B_arm/cand_ad2w/tools/g"; GATES = f"{PP}/B_arm/cand_ad2w/gates.json"; LAYERS = f"{PP}/B_arm/cand_ad2w/layers.json"
HERE = os.path.dirname(os.path.abspath(__file__))
key, cand, base, out = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)


def gcheck(scene, tag):
    w = f"{out}/gc_{tag}"; os.makedirs(w, exist_ok=True)
    subprocess.run([os.environ.get("PV_PY_MAIN", sys.executable), G, "check", "--scene", scene], cwd=w, env=dict(os.environ, G_KEY=key, CUDA_VISIBLE_DEVICES=""), stdout=open(f"{w}/check.txt", "w"), stderr=subprocess.STDOUT)
    return json.load(open(f"{w}/g_out/check.json"))["summary"]


def det45(scene, tag):
    o = f"{out}/r45_{tag}.json"
    subprocess.run([GPY, f"{HERE}/det_road45.py", scene, key, o], stdout=open(f"{out}/r45_{tag}.log", "w"), stderr=subprocess.STDOUT)
    return json.load(open(o))


fail = []; res = dict(gate="road45_wholelayer_v1", key=key, candidate=cand, base=base, D77="no official map, not evaluated (dataset policy)")
try:
    a, b = gcheck(base, "base"), gcheck(cand, "cand"); thr = json.load(open(GATES))["max"]
    res.update(counts_base=a, counts_cand=b, above_gold_max={k: b.get(k) for k in thr if num(b.get(k)) and b[k] > thr[k]})
    d = "road_intrusion"
    if not num(b.get(d)): fail.append(f"{d} missing")
    elif b[d] > thr[d] and not (num(a.get(d)) and a[d] > thr[d] and b[d] <= a[d]): fail.append(f"{d} {b[d]} > gold max {thr[d]} (input {a.get(d)})")
    ra, rb = det45(base, "base"), det45(cand, "cand")
    cal = json.load(open(f"{PP}/road45/CALIB.json")); gm = cal["count45_gold_max"]
    res["road45"] = dict(base={k: ra.get(k) for k in ("count45", "JAG", "SNAKE", "NARROW", "WIDE", "width_med", "width_lidar_med")},
                         cand={k: rb.get(k) for k in ("count45", "JAG", "SNAKE", "NARROW", "WIDE", "width_med", "width_lidar_med")}, gold_max=gm)
    c, p = rb.get("count45"), ra.get("count45")
    if not num(c): fail.append("count45 not computed")
    elif c > gm and not (num(p) and p > gm and c <= p): fail.append(f"count45 {c} > gold max {gm} (input {p})")
    # ground absolute checks (quick_chk_ds copy: D42/D74, D45, D46, EDGE_POKE; D77 not evaluated) -- the road layer owns them.
    # never stricter than gold: <= max over GOLDv31b_REF nus/waymo gold (preshow TABLE reference row, 173) or, if the input already exceeds it, not larger
    def qk(scene, tag):
        r = subprocess.run([GPY, f"{PP}/code/preshow/quick_x.py", key, scene, base], capture_output=True, text=True)
        open(f"{out}/quick_{tag}.json", "w").write(r.stdout); return json.loads(r.stdout.strip().splitlines()[-1])
    qa, qb = qk(base, "base"), qk(cand, "cand"); GABS = 173
    res["ground_abs"] = dict(base={k: qa.get(k) for k in ("D42_74_n", "D45", "D46", "poke", "abs_total")}, cand={k: qb.get(k) for k in ("D42_74_n", "D45", "D46", "poke", "abs_total")}, gold_max=GABS)
    ca_, pa_ = qb.get("abs_total"), qa.get("abs_total")
    if not num(ca_): fail.append("ground abs not computed")
    elif ca_ > GABS and not (num(pa_) and pa_ > GABS and ca_ <= pa_): fail.append(f"ground abs {ca_} > gold max {GABS} (input {pa_})")
    tol = float(json.load(open(LAYERS)).get("errc_tol", 0.005)); eo = f"{out}/errc.json"
    subprocess.run([OPY, f"{PP}/code/errc_physai.py", "--key", key, "--base", base, "--new", cand, "--out", eo], stdout=open(f"{out}/errc.log", "w"), stderr=subprocess.STDOUT,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=subprocess.check_output(["python3", (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/holdout/gpu_pick.py'), os.environ.get("PHYSAI_ERRC_GPU", "3")]).decode().strip()))
    sc = json.load(open(eo))["score"]["final_test"]; e0, e1 = sc["base"]["err_c"], sc["new"]["err_c"]
    res["errc"] = dict(base=e0, cand=e1, tol=tol)
    if e1 > e0 + tol: fail.append(f"err_c {e0:.4f} -> {e1:.4f} (> +{tol})")
except Exception as e:
    fail.append(f"gate error: {e!r}")
res.update(owned=["count45", "road_intrusion", "ground_abs(D42/D74/D45/D46/EDGE_POKE)", "err_c"], passed=not fail, reasons=fail)
json.dump(res, open(f"{out}/verdict.json", "w"), indent=1, default=str)
print("road45 gate", key, "PASS" if not fail else "FAIL", fail)
