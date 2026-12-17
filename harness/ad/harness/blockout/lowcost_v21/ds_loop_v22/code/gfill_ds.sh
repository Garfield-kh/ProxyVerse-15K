#!/bin/bash
# gfill_ds.sh (R8B gfill step): the G2 gold's 4th layer "ground_fill" (v10 = gf_v10.sh + gf_eval_stage.sh + ground_fill.py, same code,
# same defaults / conservative fallback / gates) applied to a DS scene, so DS results and gold get the same post-processing.
#   bash gfill_ds.sh KEY GPU BASE FINAL OUTDIR
#     BASE  = the DS scene BEFORE vt/ot (aligned/<ARM>/<KEY>/scene.json) -- like the gold, where ground_fill ran on the same base as vt/ot
#     FINAL = the DS scene after vt/ot/tmpl_guard; the gf layer (diff BASE -> scene_filled: gfill_ pieces + moved marks/islands) is merged onto it
#             (merge_gold3 semantics) and FINAL is rewritten in place (pre-gf copy kept as OUTDIR/final_nogf.json).
# Note: DS arms that ran ground_fill themselves already carry gfill_ ids; ground_fill.py (gold code, unchanged) then emits colliding ids inside
# scene_filled (only seen by the gates); gfill_merge.py renames the added pieces to gfill_g2_NNNN.
# Inputs used by ground_fill: --scene BASE (DS ground polys, cameras, contact objects), --bld BASE (DS's own building/wall footprints; the
# default would be the GOLD building layer, so it is always passed), LiDAR ground _adref/<KEY>/ground.npz.  Gates use regression_check
# (sensor/label pack v2far/_staging/<KEY>, base = BASE) and gf_errc (err_c vs sensor depth, base = BASE).  No gold scene content is read.
# Gate fail on normal AND conservative run -> no gf (as gn_merge does for the gold); OUTDIR/GF_STATUS says which.
P=${V2B_PROJ}; G=$P/blockout/gold_seqrun_v20; C=$P/code/blockout_gold/gold_seqrun_v20/ground_fill
D=$P/blockout/lowcost_v21/ds_loop_v22; PY=${PV_PY_MAIN:-python}; RG=$P/code/blockout_gold/regression_v22
k=$1; GPU=$2; S=$(readlink -f $3); FIN=$4; OUT=$5; ds=${k%%_*}; mkdir -p $OUT
[ -f $S ] && [ -f $FIN ] || { echo "GF_NOINPUT $k"; exit 1; }
# rerun-safe: v10/v10c stage dirs and final_nogf.json are rewritten every run (FINAL is re-made by post_g2.sh before this is called)
rm -f "$OUT"/final_nogf.json "$OUT"/GF_STATUS
if [ ! -f $OUT/base_regression.json ]; then
  (cd $RG && CUDA_VISIBLE_DEVICES= nice -n 10 $PY regression_check.py --scene $S --pack $G/v2far/_staging/$k --dataset $ds --out $OUT/base_regression.json > $OUT/reg_base.log 2>&1)
fi
# DSL_R3=referee -> the eok gate compares REFEREE-frame err_c (as eval_v2/post/gfill_ds_ref.sh); unset -> final_test (old)
gate() { GF_R3=${DSL_R3:-final_test} $PY - "$1" "$OUT/base_regression.json" <<'PYE'
import json, os, sys
O = sys.argv[1]; R3 = os.environ.get("GF_R3", "final_test")
try:
    b = json.load(open(sys.argv[2])); n = json.load(open(f"{O}/regression.json")); r = json.load(open(f"{O}/report.json"))
    e = json.load(open(f"{O}/eval_errc.json")); eok = e[R3]["new"] - e[R3]["base"] <= 0.001
    print(int(not (set(n["summary"]["fail"]) - set(b["summary"]["fail"])) and eok and r["pieces_lt_0p5m2"] == 0))
except Exception:
    print(0)
PYE
}
stage() {   # $1 = out dir, $2 = extra ground_fill args  (gf_eval_stage.sh loop, scene = BASE)
  O=$1; EXTRA=$2; mkdir -p $O/logs; DROP=""; rm -f "${O:?}"/logs/iter.log "${O:?}"/logs/errc_retry.log; cp $OUT/base_regression.json $O/base_regression.json
  rm -f "${O:?}"/regression.json "${O:?}"/report.json "${O:?}"/eval_errc.json "${O:?}"/fill.json "${O:?}"/scene_filled.json    # own stage outputs of an earlier run: never gate on stale files
  for it in 1 2 3 4; do
    cd $C; nice -n 10 $PY ground_fill.py --key $k --scene $S --bld $S --out $O $EXTRA --drop "$DROP" > $O/logs/fill.log 2>&1 || { echo "FAIL_FILL" >> $O/logs/iter.log; return 1; }
    rm -f "$O"/regression.json; cd $RG; CUDA_VISIBLE_DEVICES= nice -n 10 $PY regression_check.py --scene $O/scene_filled.json --pack $G/v2far/_staging/$k --dataset $ds --out $O/regression.json > $O/logs/reg_new.log 2>&1
  ND=$($PY - <<PYE
import json, numpy as np
b = json.load(open("$O/base_regression.json")); n = json.load(open("$O/regression.json")); pj = json.load(open("$O/fill.json"))["objects"]
new = set(n["summary"]["fail"]) - set(b["summary"]["fail"]); drop = [x for x in "$DROP".split(",") if x]
OBJ = {o.get("id"): o for o in json.load(open("$O/scene_filled.json"))["objects"] if not str(o.get("id", "")).startswith("gfill_")}
for c in new:
    v = n["checks"][c].get("violators") or []
    v = v if isinstance(v, list) else []
    for x in v:
        if isinstance(x, dict) and str(x.get("id", "")).startswith("gfill_"):
            drop.append(x["id"])
        elif isinstance(x, dict) and (x.get("id") in OBJ or any(i in OBJ for i in (x.get("ids") or []))):
            # a person / tree flagged against the new ground: leave the fill pieces under it out (keeps its base state)
            for oid in [x.get("id")] + list(x.get("ids") or []):
                o = OBJ.get(oid)
                if not o:
                    continue
                if o.get("parts"):
                    pts = np.array([p["center"][:2] for p in o["parts"]], float)
                else:
                    pts = np.array([b["center"][:2] for b in (o.get("boxes") or [])], float).reshape(-1, 2)
                for p in pj:
                    q = np.array(p["poly"])[:, :2]
                    if len(pts) and np.min(np.linalg.norm(q[None, :, :] - pts[:, None, :], axis=2)) < 3.0:
                        drop.append(p["id"])
        elif isinstance(x, dict) and x.get("at") is not None:
            at = np.array(x["at"][:2], float)
            for p in pj:
                q = np.array(p["poly"])[:, :2]
                if np.min(np.linalg.norm(q - at, axis=1)) < 4:
                    drop.append(p["id"])
print(",".join(sorted(set(drop))))
PYE
)
    NEW=$($PY -c "import json;b=json.load(open('$O/base_regression.json'));n=json.load(open('$O/regression.json'));print(','.join(sorted(set(n['summary']['fail'])-set(b['summary']['fail']))))")
    echo "iter $it new_fail [$NEW] drop [$ND]" >> $O/logs/iter.log
    [ -z "$NEW" ] && break
    [ "$ND" = "$DROP" ] && { echo "NEWFAIL_NOT_FROM_FILL $k $NEW" >> $O/logs/iter.log; break; }
    DROP=$ND
  done
  # errc = gate input; on a shared box it can die of CUDA OOM -> retry on the card with most free memory (GF_GPUS, default the job card);
  # still failing -> ERRC_FAIL (the caller exits non-zero, so post_g2 writes no POST_DONE and the job is redone) instead of a silent "not used"
  rm -f "$O"/eval_errc.json
  for t in 1 2 3 4 5; do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | awk -F", " -v L=",${GF_GPUS:-$GPU}," 'index(L, ","$1",") {print $2, $1}' | sort -rn | head -1 | cut -d" " -f2); g=${g:-$GPU}
    CUDA_VISIBLE_DEVICES=$g nice -n 10 $PY $C/gf_errc.py --key $k --base $S --new $O/scene_filled.json --out $O/eval_errc.json > $O/logs/errc.log 2>&1 && [ -f $O/eval_errc.json ] && break
    echo "errc try $t failed on card $g: $(tail -n1 $O/logs/errc.log | cut -c1-120)" >> $O/logs/errc_retry.log; sleep $((20 * t))
  done
  [ -f $O/eval_errc.json ] || { echo "errc failed" >> $O/logs/iter.log; return 2; }
}
USE=""
stage $OUT/v10 ""; [ $? = 2 ] && { echo "GF_ERRC_FAIL $k (normal) $(tail -n1 $OUT/v10/logs/errc_retry.log)"; exit 2; }
if [ "$(gate $OUT/v10)" = 1 ]; then USE=$OUT/v10; ST="V10_NORMAL"
else stage $OUT/v10c "--island_off 99 --mark_tol 99 --mark_lift 0"; [ $? = 2 ] && { echo "GF_ERRC_FAIL $k (cons) $(tail -n1 $OUT/v10c/logs/errc_retry.log)"; exit 2; }
  if [ "$(gate $OUT/v10c)" = 1 ]; then USE=$OUT/v10c; ST="V10_CONS"; else ST="NOT_USED (gates failed: normal [$(tail -n1 $OUT/v10/logs/iter.log)] cons [$(tail -n1 $OUT/v10c/logs/iter.log)])"; fi
fi
[ -f $OUT/final_nogf.json ] || cp $FIN $OUT/final_nogf.json
if [ -n "$USE" ]; then
  $PY $D/code/gfill_merge.py --base $S --gf $USE/scene_filled.json --fill $USE/fill.json --final $OUT/final_nogf.json --out $FIN.gftmp > $OUT/merge.log 2>&1 && mv $FIN.gftmp $FIN || { echo "GF_MERGE_FAIL $k"; exit 1; }
else cp $OUT/final_nogf.json $FIN; fi
echo "$ST $(date +%H:%M:%S)$([ "${DSL_R3:-final_test}" = referee ] && echo " R3=referee")" > $OUT/GF_STATUS; echo "GF $k $ST"
