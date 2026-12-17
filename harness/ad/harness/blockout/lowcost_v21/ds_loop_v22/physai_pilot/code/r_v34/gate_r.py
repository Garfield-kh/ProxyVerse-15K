

import argparse, json, os, subprocess, sys
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
OPY = ((__import__('os').environ.get('PV_PY_MAIN') or 'python'))
sys.path.insert(0, f"{PP}/code/preshow"); import preshow_qa as PQ
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("cand"); ap.add_argument("base"); ap.add_argument("out")
ap.add_argument("--only", required=True); ap.add_argument("--owned", required=True); ap.add_argument("--guard", default="")
ap.add_argument("--base_raw", default=""); ap.add_argument("--noinc", default=""); ap.add_argument("--noerrc", action="store_true"); ap.add_argument("--errc_tol", type=float, default=None); ap.add_argument("--stage", required=True); ap.add_argument("--chain", default=""); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); cand, base = os.path.abspath(a.cand), os.path.abspath(a.base)
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)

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

fail = []; rs = []; res = dict(gate="gate_r", key=a.key, candidate=cand, base=base, only=a.only)
try:
    B, C = raw(base, "base", a.base_raw), raw(cand, "cand"); rows = {}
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
    A9, ra = SM.metrics(json.load(open(base))); B9, rb = SM.metrics(json.load(open(cand))); i0 = i1 = None; gp = f"{PP}/gold/hfinal/{a.key}/scene.json"
    if os.path.exists(gp):
        G9 = SM.road_poly(json.load(open(gp))); i0, i1 = SM.iou(ra, G9), SM.iou(rb, G9)
    prior = [l.split("\t")[1] for l in open(a.chain) if l.split("\t")[2] == "PASS"] if a.chain and os.path.exists(a.chain) else []
    f9 = C9.checks(a.stage, A9, B9, i0, i1, prior)
    if a.stage in ("SLAB_FIX", "SKY_FIX"):
        sys.path.insert(0, f"{PP}/code/r_v34"); import bs_slab as BSS
        rs_ = BSS.attrib(json.load(open(base)), json.load(open(cand))); res["bld_small_slab"] = rs_; f9 = [x for x in f9 if not x.startswith("bld_small ")]
        if rs_["fail"]: f9.append(f"bld_small net +{rs_['net']} counted {len(rs_['counted'])} (owner changed in stage)")
    import metrics2 as M2G; a2, b2 = M2G.m2(base, a.key), M2G.m2(cand, a.key); f9 += C9.checks2(a2, b2) + C9.relative(B, C)
    res["check9b"] = dict(base=A9, cand=B9, iou0=i0, iou1=i1, prior=prior, fails=f9, m2_base=a2, m2_cand=b2); fail += f9; rs += [dict(kind="9b", item=x.split()[0]) for x in f9]
    if not a.noerrc:
        tol = a.errc_tol if a.errc_tol is not None else float(json.load(open(f"{PP}/B_arm/cand_ad2w/layers.json")).get("errc_tol", 0.005)); eo = f"{a.out}/errc.json"
        subprocess.run([OPY, f"{PP}/code/a5/errc_a5.py", "--key", a.key, "--base", base, "--new", cand, "--out", eo], stdout=open(f"{a.out}/errc.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=__import__("subprocess").check_output(["python3", (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/gpu_pick.py"), os.environ.get("PHYSAI_ERRC_GPU", "3")]).decode().strip()))
        sc = json.load(open(eo))["score"]["final_test"]; e0, e1 = sc["base"]["err_c"], sc["new"]["err_c"]
        res["errc"] = dict(base=e0, cand=e1, tol=tol)
        if e1 > e0 + tol: fail.append(f"err_c {e0:.4f} -> {e1:.4f} (> +{tol})"); rs.append(dict(kind="errc", item="errc"))
except Exception as e:
    import traceback; fail.append(f"gate error: {e!r}"); rs.append(dict(kind="infra", item="gate_error")); res["tb"] = traceback.format_exc()[-800:]
sys.path.insert(0, f"{PP}/code/r_v34"); import gate_policy as GP

_DF_ST = ("WALL_FILL", "FACADE_MASS", "FAR_CONSOLIDATE", "FAR_TERRAIN", "FACADE_MASS2", "WALL_FAR9"); _DF_IT = ("reg.w7_thin.n", "reg.bld_float.n", "reg.road_intrusion.n_bld", "reg.float_parts.n", "bld_small", "bld_parts"); deferred = []
if os.environ.get("R_DEFER") == "1" and a.stage in _DF_ST:
    deferred = [x for x in fail if x.split()[0] in _DF_IT]; fail = [x for x in fail if x.split()[0] not in _DF_IT]; rs = [x for x in rs if x["item"] not in _DF_IT]; res["deferred"] = deferred

_tj = os.path.join(os.path.dirname(cand), "tunnel.json"); _ec = res.get("errc") or {}
if a.stage == "CARVE" and os.path.exists(_tj) and json.load(open(_tj)).get("runs_m") and _ec and _ec["cand"] <= _ec["base"] - 0.03:
    _EX = ("road_ratio", "road_iou_gold", "sky.sky_below_horizon.n")
    if rs and all(x["item"] in _EX for x in rs) or not rs:
        _s0, _s1 = [json.loads(subprocess.check_output([OPY, f"{PP}/code/r_v34/severe.py", x, a.key], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).decode().strip().split("\n")[-1]) for x in (base, cand)]
        if all((_s1.get(k) or 0) <= (_s0.get(k) or 0) for k in ("n_block", "n_ego", "ba_fwd")):
            res["tunnel_exception"] = dict(exempted=fail, severe_base=_s0, severe_cand=_s1, runs_m=json.load(open(_tj))["runs_m"]); rs = []; fail = []

_rn = os.path.join(os.path.dirname(cand), "road_night_log.json")
if a.stage.startswith("ROAD_NIGHT") and os.path.exists(_rn):
    _j = json.load(open(_rn))
    if _j.get("go") and _j.get("auto", 9) < 4.5 and _j.get("lidar", 0) >= 7:
        _x = [f_ for f_ in fail if f_.split()[0] == "road_ratio"]; fail = [f_ for f_ in fail if f_.split()[0] != "road_ratio"]; rs = [r_ for r_ in rs if r_["item"] != "road_ratio"]; res["road_night_exception"] = _x

_vl = os.path.join(os.path.dirname(cand), "veh_road_log.json")
if os.environ.get("R28_VROAD_CAND") == "1" and a.stage.startswith("VEH_ROAD") and os.path.exists(_vl):
    _j = json.load(open(_vl)); _e = res.get("errc") or {}
    if _j.get("go") and (_j.get("env_frac", 0) >= .999 or _j.get("excess_m2", 1e9) <= 30) and _e and _e["cand"] <= _e["base"] and not any(f_.split()[0] == "reg.road_intrusion.n_bld" for f_ in fail):
        _x = [f_ for f_ in fail if f_.split()[0] == "road_ratio"]; fail = [f_ for f_ in fail if f_.split()[0] != "road_ratio"]; rs = [r_ for r_ in rs if r_["item"] != "road_ratio"]; res["veh_road_exception"] = _x
ec = res.get("errc") or {}; dec = GP.decide(rs, ec.get("base"), ec.get("cand")); vt = []
if (rs or deferred) and dec != "FAIL":
    a0, a1 = [json.loads(subprocess.check_output([OPY, f"{PP}/code/r_v34/severe.py", x, a.key], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).decode().strip().split("\n")[-1]) for x in (base, cand)]; vt = GP.veto(a0, a1); res["severe"] = dict(base=a0, cand=a1, veto=vt)
    if vt: dec = "VETO"
if dec == "REVIEW":
    open(f"{PP}/r_v34/REVIEW_QUEUE.tsv", "a").write("\t".join([a.key, a.stage, cand, base, ";".join(fail)]) + "\n")
res.update(passed=dec == "PASS", reasons=fail, decision=dec, reasons_struct=rs)
json.dump(res, open(f"{a.out}/verdict.json", "w"), indent=1, default=str)
print("gate_r", a.key, dec, fail)
