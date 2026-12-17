#!/usr/bin/env python
"""physai gate wrapper v3 (r2, copy of gate_physai_v2.py which stays unchanged): + the facade lane FACADE_SOLID_* (A3) is a whole-layer
lane judged like BLD_RB2k: owned detectors thin / tilted_slab / bld_float each <= gold max, or (if the input was already above) not larger;
plus err_c (errc_physai, held-out LiDAR) of CAND vs BASE must not rise by more than errc_tol (layers.json, 0.005).  D77: dataset policy =
no official map -> not evaluated.
(v2 doc:) physai pilot gate wrapper v2 (copy of gate_physai.py, which stays unchanged). Same argv: KEY CAND BASE OUTDIR [--ground].
Fix: whole-layer rebuild lanes (GROUND2_LANE_*, BLD_RB2k_*) are no longer judged by the paired "no count higher than the previous layer" rule
(rule: a rebuilt layer is judged by ABSOLUTE thresholds, not item-by-item against the old version).
1. frozen gate first, unchanged (as v1). If it gives a verdict without MISSING_INPUT, that verdict stands.
2. fallback = ./g check on CAND and BASE (same detectors / frozen inputs as v1 and as the B arm).
   - whole-layer lane: only the detectors the layer OWNS are judged (ownership = B1's layers.json, the same table B1's layered acceptance
     uses: ground -> road_intrusion; buildings -> building_blocks_view, bld_float, part_float, thin, float_slab, tilted_slab, road_intrusion).
     Detector d passes if cand[d] <= gold max (gates.json, max over 32 gold keys).  If the INPUT was already above gold max on d
     (inherited from init, e.g. tilted_slab whose gold max is 0), the layer may not make it larger (cand[d] <= base[d]).  Detectors owned
     only by other layers are deferred (recorded) -- they are judged by their own layer and by the final gold-max check.
     Never stricter than gold, never stricter than v1 on owned detectors; report_only detectors (patch, cone_tree) are not judged (as gates.json).
   - every other lane: unchanged paired acceptance (v1).
   D77 = 'no official map, not evaluated'."""
import json, os, re, subprocess, sys
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
PP = f"{D}/physai_pilot"; G = f"{PP}/B_arm/cand_ad1/tools/g"; GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
INNER = os.environ.get("PHYSAI_INNER_GATE", f"{D}/g4/bldkeep/gate_bldmiss.py")
GATES = f"{PP}/B_arm/cand_ad1/gates.json"; LAYERS = f"{PP}/B_arm/cand_ad2w/layers.json"
key, cand, base, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
lane = re.sub(r"^s\d+_", "", os.path.basename(os.path.dirname(os.path.abspath(out))))
layer = "ground" if lane.startswith("GROUND2_LANE") else "buildings" if lane.startswith("BLD_RB2k") else "facade" if lane.startswith("FACADE_SOLID") else None
FACADE_DETS = ["thin", "tilted_slab", "bld_float"]   # the facade lane owns these three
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
    subprocess.run([os.environ.get("PV_PY_MAIN", sys.executable), G, "check", "--scene", os.path.abspath(scene)], cwd=w, env=env, stdout=open(f"{w}/check.txt", "w"), stderr=subprocess.STDOUT)
    return json.load(open(f"{w}/g_out/check.json"))["summary"]


num = lambda x: isinstance(x, (int, float))
try:
    a, b = summ(base, "base"), summ(cand, "cand")
    thr = json.load(open(GATES))["max"]
    over = {k: b.get(k) for k in thr if num(b.get(k)) and b[k] > thr[k]}
    common = dict(key=key, candidate=cand, base=base, lane=lane, counts_base=a, counts_cand=b, above_gold_max=over,
                  D77="no official map, not evaluated (dataset policy)", frozen=dict(rc=rc, verdict=(v or {}).get("reasons"), LOUD=(v or {}).get("LOUD")))
    if layer:
        own = [d for d in (FACADE_DETS if layer == "facade" else json.load(open(LAYERS))["layers"][layer]["dets"]) if d in thr]
        fail = []
        for d in own:
            c, p = b.get(d), a.get(d)
            if not num(c):
                fail.append(f"{d} missing in check"); continue
            if c <= thr[d]:
                continue
            if num(p) and p > thr[d] and c <= p:
                continue
            fail.append(f"{d} {c} > gold max {thr[d]}" + (f" (input {p})" if num(p) else ""))
        if layer == "facade":
            tol = float(json.load(open(LAYERS)).get("errc_tol", 0.005)); eo = f"{out}/errc.json"
            subprocess.run([os.environ.get("PV_PY_MAIN", sys.executable), f"{PP}/code/errc_physai.py", "--key", key, "--base", base, "--new", cand, "--out", eo],
                           stdout=open(f"{out}/errc.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=__import__("subprocess").check_output(["python3", (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/holdout/gpu_pick.py'), os.environ.get("PHYSAI_ERRC_GPU", "4")]).decode().strip()))   # errc rasterises on GPU (r2: shared host card 4/6/7 spare VRAM)
            try:
                sc = json.load(open(eo))["score"]["final_test"]; e0, e1 = sc["base"]["err_c"], sc["new"]["err_c"]
                common["errc"] = dict(base=e0, cand=e1, tol=tol)
                if e1 > e0 + tol: fail.append(f"err_c {e0:.4f} -> {e1:.4f} (> +{tol})")
            except Exception as ex:
                fail.append(f"err_c not computed ({ex})")
        res = dict(gate="physai_wholelayer_abs_v3", layer=layer, owned=own, deferred=sorted(k for k in thr if k not in own),
                   passed=not fail, reasons=["whole-layer absolute: " + "; ".join(fail)] if fail else [], **common)
    else:
        worse = [f"{k} {a[k]}->{b[k]}" for k in sorted(set(a) & set(b)) if num(a[k]) and num(b[k]) and b[k] > a[k]]
        res = dict(gate="physai_gcheck_fallback", passed=not worse, reasons=["gcheck worse than base: " + "; ".join(worse)] if worse else [], **common)
except Exception as e:
    res = dict(gate="physai_gate_v2", key=key, lane=lane, passed=False, reasons=[f"fallback gcheck failed: {e}"])
json.dump(res, open(vp, "w"), indent=1)
print("physai gate v2", key, lane, res["gate"], "PASS" if res["passed"] else "FAIL", res.get("reasons"))
