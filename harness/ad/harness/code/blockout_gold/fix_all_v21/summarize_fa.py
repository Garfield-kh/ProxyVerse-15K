#!/usr/bin/env python
"""fix_all_v21 before / after table -> fix_all_v21/summary.json (+ summary_table.md) and stdout totals"""
import glob, json, os, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/ground_fix_v21'))
import gf_common as C
O = f"{C.G0}/fix_all_v21"; ITEMS = "abcdefgt"


def g(r):
    ft = r["score"]["final_test"]; ad = r["ad"]; P = ad["pass"]; gq = ad.get("gq") or {}; t = ad.get("tree") or {}
    return dict(err_c=ft["err_c"], absrel=ft["absrel"], hole=ft["hole"],
                ad="".join("-" if P.get(c) is None else (c if P[c] else c.upper()) for c in ITEMS),      # lower = PASS, UPPER = FAIL, - = N/A
                ad_pass={c: P.get(c) for c in ITEMS}, ad_all=ad["all_pass"], a_old=ad.get("pass_a_old"),
                road_iou=round(ad["road_iou"], 3), side_iou_plain=round(ad["sidewalk_iou"], 3), side_iou_1m=ad.get("sidewalk_iou_tol") and round(ad["sidewalk_iou_tol"], 3),
                gnd_p50=round(ad["gnd_p50"], 3), gnd_p90=round(ad["gnd_p90"], 3), gnd_side=ad["gnd_side"] and round(ad["gnd_side"], 3),
                flat_bump_frac=ad.get("flat_bump_frac"), g_status=ad.get("gq_status"), far_unsup_m2=gq.get("far_unsup_m2"), side_bump=gq.get("side_bump"),
                ragged_side=gq.get("ragged_side"), ragged_curb=gq.get("ragged_curb"), tree_n=t.get("n_trees"), tree_counts=t.get("counts"),
                ppl_frames=r["people_all"].get("n"), ppl_float15=r["people_all"].get("float_gt15"), ppl_sink10=r["people_all"].get("sink_gt10"),
                posed_float=r["people"]["float_frames"], posed_sink=r["people"]["sink_frames"], posed_clip=r["people"]["clip_frames"],
                edge_wobble_p50_cm=(r.get("edges") or {}).get("wobble_p50_cm"), frag=r["counts"]["frag_obj_5cm_1L"], objects=r["counts"]["objects"])


rows = []
for k in sorted(os.path.basename(d) for d in glob.glob(f"{O}/*") if os.path.isdir(d) and not os.path.basename(d).startswith("_")):
    b, a = C.jl(f"{O}/{k}/eval_before.json"), C.jl(f"{O}/{k}/eval_after.json")
    if not (b and a):
        rows.append(dict(key=k, err="eval missing")); continue
    L = C.jl(f"{O}/{k}/g/fix_log.json") or {}; T = C.jl(f"{O}/{k}/t/tree_fix.json") or {}; R = C.jl(f"{O}/{k}/reland.json") or {}
    rows.append(dict(key=k, before_scene=b["scene"], after_scene=a["scene"], before=g(b), after=g(a),
                     ground=dict(new_m2=L.get("new_m2"), step=L.get("step"), dropped_runs=len(L.get("dropped_runs") or [])),
                     trees=dict(n_in=T.get("n_tree_objects_in"), notes=len(T.get("notes") or [])),
                     reland=dict(people=R.get("n_people"), frames=R.get("n_frames"), moved=R.get("moved"), no_ground=R.get("not_moved_no_ground"),
                                 big_gt50cm=R.get("n_big_shift_gt50cm"), on_solid=R.get("on_solid"), shift_cm=R.get("shift_summary_cm"))))
json.dump(rows, open(f"{O}/summary.json", "w"), indent=1, default=float)
ok = [r for r in rows if "err" not in r]
tot = {}
for tag in ("before", "after"):
    tot[tag] = {c: (sum(1 for r in ok if r[tag]["ad_pass"][c]), sum(1 for r in ok if r[tag]["ad_pass"][c] is not None)) for c in ITEMS}
    tot[tag]["all"] = sum(r[tag]["ad_all"] for r in ok); tot[tag]["a_old"] = sum(bool(r[tag]["a_old"]) for r in ok)
md = ["| scene | err_c before->after | hole before->after | AD before | AD after | sidewalk IoU 1m (old) after | person floating/sinking frames before->after | edge jitter cm before->after |", "|---|---|---|---|---|---|---|---|"]
for r in ok:
    b, a = r["before"], r["after"]
    md.append(f"| {r['key'][:28]} | {b['err_c']:.4f}→{a['err_c']:.4f} | {b['hole']:.4f}→{a['hole']:.4f} | {b['ad']} | {a['ad']} | {a['side_iou_1m']} ({a['side_iou_plain']}) | "
              f"{b['ppl_float15']}/{b['ppl_sink10']}→{a['ppl_float15']}/{a['ppl_sink10']} | {b['edge_wobble_p50_cm']}→{a['edge_wobble_p50_cm']} |")
open(f"{O}/summary_table.md", "w").write("\n".join(md) + "\n")
import numpy as np
for ds in ("nuscenes", "waymo"):
    rr = [r for r in ok if r["key"].startswith(ds)]
    if rr:
        d = np.array([r["after"]["err_c"] - r["before"]["err_c"] for r in rr]); h = np.array([r["after"]["hole"] - r["before"]["hole"] for r in rr])
        print(ds, len(rr), "err_c delta p10/p50/p90", np.percentile(d, [10, 50, 90]).round(4), "worse>0.005:", int((d > 0.005).sum()), "hole delta p50", round(float(np.median(h)), 4))
print("pass counts", json.dumps(tot)); print("missing", [r["key"] for r in rows if "err" in r])
