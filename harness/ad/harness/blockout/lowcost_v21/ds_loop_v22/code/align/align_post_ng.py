#!/usr/bin/env python
# NG copy (VAL64) of code/align/align_post.py: keys outside gold121 read set/ds from ALIGN_MANIFEST; person_vs_gold (eval-only) skipped without gold. Gold121 keys -> identical.
"""ds_loop_v22 gold-aligned post-processing.  Runs on any AD scene.json (DS, teacher std, ...) the SAME post chain that turned
teacher's delivered scene into the gold (official) version, so DS and gold are compared after identical post-processing.

  set = gold121.json[KEY].set
  fixv2 (79 gold scenes):
    g  fix_ground_v2.py --key K --out W/g --src SCENE                         (original file, unchanged)
    t  tree_fix_v21/tree_fix.py --in W/g/scene.json --out W/t/scene.json        (as run_tp.sh)
    p  fix_all_v21/reland.py --in W/t/scene.json --out W/v2/scene.json --poses-in dirname(SCENE)   (= finish_v2.py; its one
       teacher-specific deletion (waymo 14964 lidar_tree_trunk_024) is NOT applied: it names a teacher object id)
    checks on SCENE ('delivered') and W/v2 ('v2'):  ap_eval.py (= eval_v2.py), ap_check.py (= check_v2.py), ap_pc.py (= proj_check,
       CPU rasteriser) -> pick_final.py rules R0..R9 verbatim; R10 (teacher review round) not applicable -> skipped, recorded.
    pick v2 -> W/v2/scene.json ; pick delivered -> W/dlr/scene.json = reland_tri.py on SCENE (= dlr_v22/reland_dl.py, the 29
       'delivered_reland' gold scenes)
  b50 (42 gold scenes): no ground fix (gold has none; the teacher feedback round fbfix is not reproduced) -> base = SCENE
  both: people = labelpack/tc_v17b_ad_v22/ad_attach.py on the base (same code/labels as gold ad_smpl: GT boxes kept, seq-level tc_v17b
        skeletons, feet on THIS scene's ground) -> OUT/scene.json ; person boxes compared to gold (frames / xy / size must match)
        regression_check.py v1.5 -> D/regression15/KEY/ARM.json
  out: D/aligned/ARM/KEY/{scene.json, attach_report.json, align.json, work/...}
  python align_post.py KEY ARM SCENE [--force]
  env DSL_R3=referee -> R3 compares REFEREE-frame err_c (score.referee.err_c) instead of final_test (held-out frames
  are for method-level dev60 adoption only); output goes to a NEW namespace D/aligned_r3ref/ARM/KEY (+ D/regression15_r3ref/), the old
  D/aligned/ is never written.  If the old aligned/ARM/KEY was made from the same SCENE, its R3-independent step outputs (g/t/p scenes,
  eval/check/pc json, dlr) are copied instead of re-run (they do not depend on R3).  Unset / DSL_R3=final_test -> old behaviour, byte-identical."""
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
P = os.environ["V2B_PROJ"]
G = f"{P}/blockout/gold_seqrun_v20"
D = f"{P}/blockout/lowcost_v21/ds_loop_v22"
CB = f"{P}/code/blockout_gold"
HERE = os.path.dirname(os.path.abspath(__file__))
PHMR = os.environ.get("PV_PY_V2B_PHMR", sys.executable)
ODM = os.environ.get("PV_PY_MAIN", sys.executable)
LAB = f"{P}/labels/_tc_v17b_ad_v22"
R3MODE = os.environ.get("DSL_R3", "final_test") or "final_test"   # frame set of the R3 check
assert R3MODE in ("final_test", "referee"), f"DSL_R3={R3MODE}"
ALN = "aligned" if R3MODE == "final_test" else "aligned_r3ref"
REG = "regression15" if R3MODE == "final_test" else "regression15_r3ref"
ENV = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", V2B_TORCH_THREADS="4", CUDA_VISIBLE_DEVICES="")


def run(cmd, log, step, rec):
    t0 = time.time(); os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.run(["nice", "-n", "10"] + cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
    tail = open(log).read().strip().splitlines()[-1:] if os.path.exists(log) else []
    rec.append(dict(step=step, rc=rc, sec=round(time.time() - t0, 1), log=log, tail=(tail[0][:300] if tail else "")))
    return rc


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def pick_rules(eb, ea, ck, pc):
    """pick_final.py rule block verbatim (s['before'] = eb['row'], s['v2'] = ea['row']); R10 skipped"""
    fails, n = [], {}
    if not (eb and ea and pc and ck):
        return ["R0"], n, None
    b, v = eb["row"], ea["row"]
    n["reg_cells_v2"] = ck["v2"]["reg_cells"]; n["marks_below_dl_v2"] = [ck["delivered"]["marks"]["below"], ck["v2"]["marks"]["below"]]
    n["dz_p90_cm_dl_v2"] = [ck["delivered"]["dz_p90_cm"], ck["v2"]["dz_p90_cm"]]
    n["err_c_dl_v2"] = [round(b["err_c"], 4), round(v["err_c"], 4)]; n["ad_dl_v2"] = [b["ad"], v["ad"]]
    n["side_iou_1m_dl_v2"] = [b["side_iou_1m"], v["side_iou_1m"]]
    n["pc_road_dl_v2"] = [round(pc["dl_road_all"], 3), round(pc["v2_road_all"], 3)]; n["pc_side_dl_v2"] = [round(pc["dl_sidewalk_all"], 3), round(pc["v2_sidewalk_all"], 3)]
    n["pc_edge_near_px_dl_v2"] = [round(pc["dl_edge_near"]["px"], 1), round(pc["v2_edge_near"]["px"], 1)]
    dr = pc["v2_road_all"] - pc["dl_road_all"]; dsw = pc["v2_sidewalk_all"] - pc["dl_sidewalk_all"]; de = pc["v2_edge_near"]["px"] - pc["dl_edge_near"]["px"]
    n["pc_d_road"], n["pc_d_sum"], n["pc_d_edge_px"] = round(dr, 4), round(dr + dsw, 4), round(de, 2)
    if ck["v2"]["reg_cells"] > 0: fails.append("R1")
    if ck["v2"]["marks"]["below"] > ck["delivered"]["marks"]["below"]: fails.append("R2")
    if R3MODE == "referee":   # per-scene decision on referee frames (threshold unchanged)
        n["err_c_ref_dl_v2"] = [round(eb["score"]["referee"]["err_c"], 4), round(ea["score"]["referee"]["err_c"], 4)]
        if ea["score"]["referee"]["err_c"] - eb["score"]["referee"]["err_c"] > 0.005: fails.append("R3")
    elif v["err_c"] - b["err_c"] > 0.005: fails.append("R3")
    for c, R in (("g", "R4"), ("t", "R5")):
        if b["ad_pass"].get(c) is True and v["ad_pass"].get(c) is False: fails.append(R)
    if b["side_iou_1m"] is not None and v["side_iou_1m"] is not None and b["side_iou_1m"] >= 0.75 and v["side_iou_1m"] < 0.75: fails.append("R6")
    strict = bool(b["side_iou_1m"] is not None and v["side_iou_1m"] is not None and v["side_iou_1m"] < b["side_iou_1m"] - 0.02)
    if dr <= -0.02: fails.append("R7")
    if dr + dsw <= -0.02: fails.append("R8")
    if de >= 2.0: fails.append("R9")
    return fails, n, strict


NAMES = dict(R0="v2 missing data", R1="regression cells > 0", R2="more markings covered", R3="err_c worse > 0.005", R4="(g) new FAIL", R5="(t) new FAIL", R6="AD sidewalk IoU below 0.75",
             R7="projected carriageway IoU drop >= 0.02", R8="projected carriageway+sidewalk IoU drop >= 0.02", R9="projected curb deviation worse >= 2px")


def isp(o):
    c = str(o.get("category", "")).lower()
    return ("person" in c or "pedestrian" in c) and "boxes" in o


def person_cmp(sc, gold):
    """person boxes of the aligned scene vs gold: ids, frame sets, centre xy, size (must match), centre z / R / poses (may differ)"""
    a = {str(o["id"]): o for o in sc["objects"] if isp(o)}; g = {str(o["id"]): o for o in gold["objects"] if isp(o)}
    r = dict(n_scene=len(a), n_gold=len(g), only_scene=sorted(set(a) - set(g))[:20], only_gold=sorted(set(g) - set(a))[:20], frames_diff=[], xy_size_diff=[],
             z_diff_cm=None, R_same_frac=None, poses_same=0, n_common=0)
    import numpy as np
    dz, rs, nb = [], 0, 0
    for i in sorted(set(a) & set(g)):
        r["n_common"] += 1; ba = {b["frame"]: b for b in a[i]["boxes"]}; bg = {b["frame"]: b for b in g[i]["boxes"]}
        if set(ba) != set(bg):
            r["frames_diff"].append(i)
        for f in set(ba) & set(bg):
            x, y = ba[f], bg[f]; nb += 1
            if max(abs(x["center"][0] - y["center"][0]), abs(x["center"][1] - y["center"][1])) > 1e-4 or max(abs(p - q) for p, q in zip(x["size"], y["size"])) > 1e-4:
                r["xy_size_diff"].append([i, f]) if len(r["xy_size_diff"]) < 20 else None
            dz.append(x["center"][2] - y["center"][2]); rs += int(np.allclose(np.asarray(x["R"]), np.asarray(y["R"]), atol=1e-4))
        r["poses_same"] += int(json.dumps(a[i].get("poses"), sort_keys=True) == json.dumps(g[i].get("poses"), sort_keys=True))
    if dz:
        d = np.abs(np.array(dz)) * 100; r["z_diff_cm"] = dict(p50=round(float(np.median(d)), 2), p90=round(float(np.percentile(d, 90)), 2), max=round(float(d.max()), 2), n=len(d))
        r["R_same_frac"] = round(rs / nb, 4)
    r["boxes_xy_size_identical"] = not r["frames_diff"] and not r["xy_size_diff"] and not r["only_scene"] and not r["only_gold"]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("arm"); ap.add_argument("scene"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", help="override gold121 set (fixv2 / b50)"); ap.add_argument("--pc-device", default="cpu")
    a = ap.parse_args(); k, arm, src = a.key, a.arm, os.path.abspath(a.scene); ds, seq = k.split("_", 1)
    g121 = json.load(open(f"{D}/gold121.json")) if os.path.exists(f"{D}/gold121.json") else {}; gi = g121.get(k)
    if gi is None:   # NG: key outside gold121 -> per-key manifest (ALIGN_MANIFEST json {key: {set, ds}}), no gold scene; keys missing there: set fixv2
        mf = os.environ.get("ALIGN_MANIFEST", "")
        gi = dict((json.load(open(mf)) if mf and os.path.exists(mf) else {}).get(k) or dict(set="fixv2", ds=ds), gold=None)
    st = a.set or gi["set"]
    OUT = f"{D}/{ALN}/{arm}/{k}"; W = f"{OUT}/work"; L = f"{W}/logs"
    if os.path.exists(f"{OUT}/align.json") and not a.force:
        print("exists", OUT); return
    os.makedirs(L, exist_ok=True); t0 = time.time(); steps = []
    rec = dict(key=k, arm=arm, src=src, set=st, gold=gi["gold"], version="align_post", steps=steps, started=(time.strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
    if R3MODE != "final_test":
        rec["version"] += " +R3=" + R3MODE; rec["r3"] = R3MODE
    base = src
    reuse = None
    if st == "fixv2" and R3MODE != "final_test":   # copy the R3-independent outputs of the old namespace (same src) instead of re-running
        OW = f"{D}/aligned/{arm}/{k}/work"; orec = jl(f"{D}/aligned/{arm}/{k}/align.json") or {}
        need = ["eval_before.json", "eval_after.json", "check_v2.json", "pc/pc_summary.json", "v2/scene.json", "g/edges.json"]
        if orec.get("src") == src and orec.get("set") == "fixv2" and all(os.path.exists(f"{OW}/{x}") for x in need):
            for x in need + ["dlr/scene.json", "t/tree_fix.json", "v2/reland.json"]:
                if os.path.exists(f"{OW}/{x}"):
                    os.makedirs(os.path.dirname(f"{W}/{x}"), exist_ok=True); shutil.copy2(f"{OW}/{x}", f"{W}/{x}")
            reuse = OW; rec["reused_work"] = OW
    if st == "fixv2" and reuse:
        v2 = f"{W}/v2/scene.json"
        rec["finish_v2_delete_skipped"] = "finish_v2 DELETE (waymo 14964 lidar_tree_trunk_024, Expert object id) not applied"
        eb, ea, ck, pc = jl(f"{W}/eval_before.json"), jl(f"{W}/eval_after.json"), jl(f"{W}/check_v2.json"), jl(f"{W}/pc/pc_summary.json")
        fails, nums, strict = pick_rules(eb, ea, ck, pc)
        pick = "delivered" if fails else "v2"
        rec["pick"] = dict(pick=pick, fails=fails, why="; ".join(NAMES[f] for f in fails) or "nothing worse than the delivered version", nums=nums, strict_side_delta_fail=strict,
                           skipped=["R10 (final expert pass: not applicable to a new run)"], r3=R3MODE)
        if pick == "v2":
            base = v2
        else:
            dlr = f"{W}/dlr/scene.json"
            base = dlr if os.path.exists(dlr) else src
            rec["pick"]["delivered_reland"] = os.path.exists(dlr)
    elif st == "fixv2":
        rc = run([PHMR, f"{CB}/fix_all_v2_v21/fix_ground_v2.py", "--key", k, "--out", f"{W}/g", "--src", src], f"{L}/g.log", "g fix_ground_v2", steps)
        if rc == 0:
            rc = run([PHMR, f"{CB}/tree_fix_v21/tree_fix.py", "--in", f"{W}/g/scene.json", "--out", f"{W}/t/scene.json", "--key", k, "--report", f"{W}/t/tree_fix.json"],
                     f"{L}/t.log", "t tree_fix", steps)
        if rc == 0:
            os.makedirs(f"{W}/v2", exist_ok=True)
            rc = run([PHMR, f"{CB}/fix_all_v21/reland.py", "--in", f"{W}/t/scene.json", "--out", f"{W}/v2/scene.json", "--report", f"{W}/v2/reland.json",
                      "--poses-in", os.path.dirname(src)], f"{L}/p.log", "p reland (finish_v2)", steps)
        rec["finish_v2_delete_skipped"] = "finish_v2 DELETE (waymo 14964 lidar_tree_trunk_024, Expert object id) not applied"
        v2 = f"{W}/v2/scene.json"; os.makedirs(f"{W}/dlr", exist_ok=True); os.makedirs(f"{W}/pc", exist_ok=True)
        jobs = [([ODM, f"{HERE}/ap_eval.py", "--key", k, "--scene", src, "--out", f"{W}/eval_before.json"], f"{L}/eval_before.log", "eval before (=eval_v2)"),
                ([PHMR, f"{HERE}/dlr.py", "--key", k, "--scene", src, "--out", f"{W}/dlr"], f"{L}/dlr.log", "delivered_reland (reland_tri)")]
        if rc == 0 and os.path.exists(v2):
            jobs += [([ODM, f"{HERE}/ap_eval.py", "--key", k, "--scene", v2, "--out", f"{W}/eval_after.json", "--edges", f"{W}/g/edges.json"], f"{L}/eval_after.log", "eval after (=eval_v2)"),
                     ([PHMR, f"{HERE}/ap_check.py", "--key", k, "--dl", src, "--v2", v2, "--out", f"{W}/check_v2.json"], f"{L}/check.log", "check_v2"),
                     ([PHMR, f"{HERE}/ap_pc.py", "--key", k, "--dl", src, "--v2", v2, "--out", f"{W}/pc", "--device", a.pc_device], f"{L}/pc.log", "proj_check (cpu)")]
        with ThreadPoolExecutor(len(jobs)) as ex:
            list(ex.map(lambda j: run(j[0], j[1], j[2], steps), jobs))
        eb, ea, ck, pc = jl(f"{W}/eval_before.json"), jl(f"{W}/eval_after.json"), jl(f"{W}/check_v2.json"), jl(f"{W}/pc/pc_summary.json")
        fails, nums, strict = pick_rules(eb, ea, ck, pc)
        pick = "delivered" if fails else "v2"
        rec["pick"] = dict(pick=pick, fails=fails, why="; ".join(NAMES[f] for f in fails) or "nothing worse than the delivered version", nums=nums, strict_side_delta_fail=strict,
                           skipped=["R10 (final expert pass: not applicable to a new run)"],
                           ground_note="v2 = fix_ground_v2 measures heights from LiDAR, falls back to the INPUT scene's ground where no LiDAR (so DS ground still matters)")
        if R3MODE != "final_test":
            rec["pick"]["r3"] = R3MODE
        if pick == "v2":
            base = v2
        else:
            dlr = f"{W}/dlr/scene.json"
            base = dlr if os.path.exists(dlr) else src
            rec["pick"]["delivered_reland"] = os.path.exists(dlr)
    elif st == "b50":
        rec["pick"] = dict(pick="input", why="b50: gold has no ground fix v2 (base = Expert final/fbfix); fbfix pass not reproduced")
    else:
        raise SystemExit(f"unknown set {st}")
    rec["base"] = base
    # people: ad_attach on the chosen base (same code + labels as gold ad_smpl_v22)
    labels = f"{LAB}/{ds}/{seq}"
    if os.path.exists(f"{labels}/humans_tc_v17b.json") and os.path.getsize(f"{labels}/humans_tc_v17b.json") > 0:
        rc = run([ODM, f"{P}/code/labelpack/tc_v17b_ad_v22/ad_attach.py", "--key", k, "--scene", base, "--labels", labels, "--out", OUT], f"{L}/attach.log", "ad_attach", steps)
        if rc != 0:
            shutil.copy(base, f"{OUT}/scene.json"); rec["attach"] = "ATTACH_FAIL -> base copied"
        else:
            rec["attach"] = "ad_attach ok"
    else:
        shutil.copy(base, f"{OUT}/scene.json"); rec["attach"] = "no tc_v17b layer -> base copied (gold post_one.sh does the same: NO_LAYER)"
    sc = json.load(open(f"{OUT}/scene.json"))
    rec["person_vs_gold"] = person_cmp(sc, json.load(open(gi["gold"]))) if gi.get("gold") else dict(boxes_xy_size_identical=None, note="NG: no gold for this key (eval-only field)")
    rp = f"{OUT}/attach_report.json"
    if os.path.exists(rp):
        r = jl(rp) or {}; ps = r.get("persons") or {}
        rec["attach_summary"] = dict(persons=len(ps), matched=sum(1 for v in ps.values() if v.get("label") is not None))
    # regression v1.5
    os.makedirs(f"{D}/{REG}/{k}", exist_ok=True); ro = f"{D}/{REG}/{k}/{arm}.json"
    run([ODM, f"{CB}/regression_v22/regression_check.py", "--scene", f"{OUT}/scene.json", "--pack", f"{G}/v2far/_staging/{k}", "--dataset", ds, "--out", ro],
        f"{L}/reg15.log", "regression v1.5", steps)
    rec["regression15"] = ro
    rr = jl(ro)
    if rr:
        rec["regression15_summary"] = {c: (v.get("status") if isinstance(v, dict) else v) for c, v in (rr.get("checks") or {}).items()}
    rec["sec"] = round(time.time() - t0, 1); rec["finished"] = (time.strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)
    json.dump(rec, open(f"{OUT}/align.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(k, arm, st, (rec.get("pick") or {}).get("pick"), (rec.get("pick") or {}).get("fails"), rec["attach"], "persons_ok", rec["person_vs_gold"]["boxes_xy_size_identical"], rec["sec"], "s", flush=True)


if __name__ == "__main__":
    main()
