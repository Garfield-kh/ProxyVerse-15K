"""gate_r (r_v34: gate_a9b + gate_policy C4 + severe veto; decisions in verdict.json: decision=PASS/REVIEW/FAIL/VETO, passed only on PASS; REVIEW candidates stay on disk and go to r_v34/REVIEW_QUEUE.tsv)
gate_a9b (copy of gate_a9 + check9b: regressions gate_a9 cannot see = road area ratio, marking count ratio, road IoU vs gold hfinal, building fragments, stage order; thresholds fixed in code/gate9b/thr9b.json, calibrated on 1046 transitions + 26 gold + 17 reverted ROAD45 reruns).
  gate_a9 (copy of gate_a5 + --noinc): metrics listed in --noinc must not rise above the input scene (cand <= base),
  used for a layer's own detectors where the checker fixed the rule as absolute (ground checks) -- A8 GROUND_INTERIOR passed gate_a5 on 2f07/3417 while D45/D46/D42 rose.
gate_a5 -- per-layer gate for the A5 lanes, same rules as gate_physai_v3 / gate_road45_v2.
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
ap.add_argument("--base_raw", default=""); ap.add_argument("--noinc", default=""); ap.add_argument("--noerrc", action="store_true"); ap.add_argument("--errc_tol", type=float, default=None); ap.add_argument("--stage", required=True); ap.add_argument("--chain", default=""); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); cand, base = os.path.abspath(a.cand), os.path.abspath(a.base)
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)

# hard reject, before any detector: NaN/Inf renders blank in orbit/top views while the front view looks normal (n047843a2 gr1_terrain_11901_gil_00000). No thresholds involved.
def nonfinite(o, path=""):
    import math
    if isinstance(o, float):
        if not math.isfinite(o): yield path
    elif isinstance(o, dict):
        for k, v in o.items(): yield from nonfinite(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from nonfinite(v, f"{path}/{i}")
_nf = list(nonfinite(json.load(open(cand))))
if _nf:
    r_ = [f"scene has NaN/Inf: {len(_nf)} values, first {_nf[0]}"]
    json.dump(dict(gate="gate_r", key=a.key, candidate=cand, base=base, only=a.only, passed=False, reasons=r_, decision="FAIL", reasons_struct=[dict(kind="nonfinite", item="nan_inf", c=len(_nf))]), open(f"{a.out}/verdict.json", "w"), indent=1)
    print("gate_r", a.key, "FAIL", r_); sys.exit(0)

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

fail = []; rs = []; res = dict(gate="gate_r", key=a.key, candidate=cand, base=base, only=a.only)
try:
    B = raw(base, "base", a.base_raw); C = copy.deepcopy(B) if SK else raw(cand, "cand"); rows = {}
    for kind, ms in (("owned", a.owned), ("guard", a.guard)):
        for m in [x for x in ms.split(",") if x]:
            b, c, g = B.get(m), C.get(m), gmax(m); rows[m] = dict(kind=kind, base=b, cand=c, gold_max=g)
            if not num(c): fail.append(f"{m} not computed"); rs.append(dict(kind="not_computed", item=m)); continue
            if g is None: g = b if num(b) else 0
            if c > g and not (num(b) and b > g and c <= b): fail.append(f"{m} {c} > gold max {g} (input {b})"); rs.append(dict(kind="goldmax", item=m, b=b, c=c))
    for m in [x for x in a.noinc.split(",") if x]:
        b, c = B.get(m), C.get(m); rows[m] = dict(kind="noinc", base=b, cand=c)
        if not num(c): fail.append(f"{m} not computed"); rs.append(dict(kind="not_computed", item=m)); continue
        if num(b) and c > b: fail.append(f"{m} {c} > input {b} (noinc)"); rs.append(dict(kind="noinc", item=m, b=b, c=c))
    res["metrics"] = rows
    sys.path.insert(0, f"{PP}/code/gate9b"); import scene_metrics as SM, check9b as C9
    A9, ra = SM.metrics(json.load(open(base))); B9, rb = copy.deepcopy((A9, ra)) if SK else SM.metrics(json.load(open(cand))); i0 = i1 = None; gp = "/nonexistent/d75_no_gold"  # D75 exam: do not let gold participate in the gate; same behavior as a segment without gold
    if os.path.exists(gp):
        G9 = SM.road_poly(json.load(open(gp))); i0, i1 = SM.iou(ra, G9), SM.iou(rb, G9)
    prior = [l.split("\t")[1] for l in open(a.chain) if l.split("\t")[2] == "PASS"] if a.chain and os.path.exists(a.chain) else []
    f9 = C9.checks(a.stage, A9, B9, i0, i1, prior)
    if a.stage in ("SLAB_FIX", "SKY_FIX"):  # r14: bld_small only counts blocks owned by objects added/changed in this stage; un-merged old objects are recorded, not counted. Only this stage.
        sys.path.insert(0, f"{PP}/code/r_v34"); import bs_slab as BSS
        rs_ = BSS.attrib(json.load(open(base)), json.load(open(cand))); res["bld_small_slab"] = rs_; f9 = [x for x in f9 if not x.startswith("bld_small ")]
        if rs_["fail"]: f9.append(f"bld_small net +{rs_['net']} counted {len(rs_['counted'])} (owner changed in stage)")
    import metrics2 as M2G; a2 = M2G.m2(base, a.key); b2 = copy.deepcopy(a2) if SK else M2G.m2(cand, a.key); f9 += C9.checks2(a2, b2) + C9.relative(B, C)
    res["check9b"] = dict(base=A9, cand=B9, iou0=i0, iou1=i1, prior=prior, fails=f9, m2_base=a2, m2_cand=b2); fail += f9; rs += [dict(kind="9b", item=x.split()[0]) for x in f9]
    if not a.noerrc:  # teacher: the skipped version still computes err_c as usual (it will fail/time out; the original gate would FAIL then)
        tol = a.errc_tol if a.errc_tol is not None else float(json.load(open(f"{PP}/B_arm/cand_ad2w/layers.json")).get("errc_tol", 0.005)); eo = f"{a.out}/errc.json"
        subprocess.run([OPY, f"{PP}/code/a5/errc_a5.py", "--key", a.key, "--base", base, "--new", cand, "--out", eo], stdout=open(f"{a.out}/errc.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=__import__("subprocess").check_output(["python3", (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/gpu_pick77.py'), os.environ.get("PHYSAI_ERRC_GPU", "3")]).decode().strip()))
        sc = json.load(open(eo))["score"]["final_test"]; e0, e1 = sc["base"]["err_c"], sc["new"]["err_c"]
        res["errc"] = dict(base=e0, cand=e1, tol=tol)
        if e1 > e0 + tol: fail.append(f"err_c {e0:.4f} -> {e1:.4f} (> +{tol})"); rs.append(dict(kind="errc", item="errc"))
except Exception as e:
    import traceback; fail.append(f"gate error: {e!r}"); rs.append(dict(kind="infra", item="gate_error")); res["tb"] = traceback.format_exc()[-800:]
sys.path.insert(0, f"{PP}/code/r_v34"); import gate_policy as GP
# R_DEFER: far/facade stages add building pieces that BLD_ENT/BLD_BLOCK merge later (the current version passed them before gate_9b existed; B lost them: FAR_CONSOLIDATE 46, WALL_FAR 44 of 64). Fragment items on these stages move to the check after BLD_ENT; the severe veto still applies.
_DF_ST = ("WALL_FILL", "FACADE_MASS", "FAR_CONSOLIDATE", "FAR_TERRAIN", "FACADE_MASS2", "WALL_FAR9"); _DF_IT = ("reg.w7_thin.n", "reg.bld_float.n", "reg.road_intrusion.n_bld", "reg.float_parts.n", "bld_small", "bld_parts"); deferred = []
if os.environ.get("R_DEFER") == "1" and a.stage in _DF_ST:
    deferred = [x for x in fail if x.split()[0] in _DF_IT]; fail = [x for x in fail if x.split()[0] not in _DF_IT]; rs = [x for x in rs if x["item"] not in _DF_IT]; res["deferred"] = deferred
# tunnel exception: the tunnel rebuild replaces road/terrain wholesale, so these road and sky checks cannot apply.
# Conditions, all required: stage CARVE; m_tunnel found a run (tunnel.json runs_m); err_c drops by >= 0.03; n_block, n_ego, ba_fwd do not rise. Exempt items only: road_ratio, road_iou_gold, sky_below_horizon, traj_support.
_tj = os.path.join(os.path.dirname(cand), "tunnel.json"); _ec = res.get("errc") or {}
if a.stage == "CARVE" and os.path.exists(_tj) and json.load(open(_tj)).get("runs_m") and _ec and _ec["cand"] <= _ec["base"] - 0.03:
    _EX = ("road_ratio", "road_iou_gold", "sky.sky_below_horizon.n")
    if rs and all(x["item"] in _EX for x in rs) or not rs:
        _s0, _s1 = [json.loads(subprocess.check_output([OPY, f"{PP}/code/r_v34/severe.py", x, a.key], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).decode().strip().split("\n")[-1]) for x in (base, cand)]
        if all((_s1.get(k) or 0) <= (_s0.get(k) or 0) for k in ("n_block", "n_ego", "ba_fwd")):
            res["tunnel_exception"] = dict(exempted=fail, severe_base=_s0, severe_cand=_s1, runs_m=json.load(open(_tj))["runs_m"]); rs = []; fail = []
# ROAD_NIGHT exception: current road median width <4.5 m and LiDAR width >=7 m; this layer only relaxes road_ratio, other gates unchanged. gold nb9b ratio 4.46 also fails.
_rn = os.path.join(os.path.dirname(cand), "road_night_log.json")
if a.stage.startswith("ROAD_NIGHT") and os.path.exists(_rn):
    _j = json.load(open(_rn))
    if _j.get("go") and _j.get("auto", 9) < 4.5 and _j.get("lidar", 0) >= 7:
        _x = [f_ for f_ in fail if f_.split()[0] == "road_ratio"]; fail = [f_ for f_ in fail if f_.split()[0] != "road_ratio"]; rs = [r_ for r_ in rs if r_["item"] != "road_ratio"]; res["road_night_exception"] = _x
# VEH_ROAD candidate exception (candidate only; does not enter default chain; active only with R28_VROAD_CAND=1): detector triggered; err_c does not rise; new pavement is inside the vehicle trajectory envelope; n_bld does not increase (GUARD item; here only relax road_ratio, other gates unchanged).
_vl = os.path.join(os.path.dirname(cand), "veh_road_log.json")
if os.environ.get("R28_VROAD_CAND") == "1" and a.stage.startswith("VEH_ROAD") and os.path.exists(_vl):
    _j = json.load(open(_vl)); _e = res.get("errc") or {}
    if _j.get("go") and (_j.get("env_frac", 0) >= .999 or _j.get("excess_m2", 1e9) <= 30) and _e and _e["cand"] <= _e["base"] and not any(f_.split()[0] == "reg.road_intrusion.n_bld" for f_ in fail):
        _x = [f_ for f_ in fail if f_.split()[0] == "road_ratio"]; fail = [f_ for f_ in fail if f_.split()[0] != "road_ratio"]; rs = [r_ for r_ in rs if r_["item"] != "road_ratio"]; res["veh_road_exception"] = _x
if SK:
    if fail or rs or deferred: sk_fallback()
    sk_raw_cand(); res["d77_skip"] = "cand bytes == base: cand detectors not recomputed, judged on base values (C=B); err_c computed as usual"
ec = res.get("errc") or {}; dec = GP.decide(rs, ec.get("base"), ec.get("cand")); vt = []
if (rs or deferred) and dec != "FAIL":
    a0, a1 = [json.loads(subprocess.check_output([OPY, f"{PP}/code/r_v34/severe.py", x, a.key], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).decode().strip().split("\n")[-1]) for x in (base, cand)]; vt = GP.veto(a0, a1); res["severe"] = dict(base=a0, cand=a1, veto=vt)  # severe needs torch (main), gate runs in geomchk
    if vt: dec = "VETO"
if dec == "REVIEW":
    open(os.environ.get("D77_REVIEWQ", f"{PP}/r_v37/scr13/d77c/REVIEW_QUEUE.tsv"), "a").write("\t".join([a.key, a.stage, cand, base, ";".join(fail)]) + "\n")
res.update(passed=dec == "PASS", reasons=fail, decision=dec, reasons_struct=rs)
json.dump(res, open(f"{a.out}/verdict.json", "w"), indent=1, default=str)
print("gate_r", a.key, dec, fail)
