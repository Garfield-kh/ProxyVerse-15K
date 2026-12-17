#!/bin/bash
# READINESS FULL copy: ARM FULL1, align manifest / VT_W / logs under g4/full; otherwise identical to val64/post_v64.sh
# VAL64 post_v64.sh KEY GPU (NG: align_post_ng + ALIGN_MANIFEST, vt_ng + VT_W, offline object votes) : gold-free copy of the g3/code/post_g3.sh "all" chain for a DS sample (what made aligned_g3/R18A for the new16 nuScenes keys):
#   align_post (referee) -> tmpl_guard split -> vt_post v4 -> ot_post (Qwen3-VL votes via resident OT_VLM_URL) -> tmpl_guard restore -> gfill_ds (G2_GFILL=1)
#   -> aligned_g3/VAL64/KEY/scene.json.  Differences vs post_g3.sh: no gold121 lookup (GS) and no scoring (no gold for these keys).  Same env caliber.
P=${V2B_PROJ}; D=$P/blockout/lowcost_v21/ds_loop_v22; CD=$D/code; PY=${PV_PY_MAIN:-python}
K=$1; GPU=${2:-0}; ARM=FULL1; NS=_g3
export DSL_NS=_g3 DSL_R3=referee G2_GFILL=1 VT_VER=v4 DSL_BLD_FACADE_ONLY=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 V2B_TORCH_THREADS=4 ALIGN_MANIFEST=$D/g4/full/align_manifest_full.json VT_W=$D/g4/full/vtcache
unset OT_VLM_URL   # NG: object-template votes offline on this GPU (vlm_ot.py OT_VLM=30b), no resident server
VT=$D/harness_gold_v3/ds/veh/vt_ng/vt_post.sh; OC=$P/code/blockout_gold/gold_seqrun_v20/object_tmpl
ALN=aligned_r3ref; L=$D/g4/full/logs_post; mkdir -p $L
W=$D/aligned$NS/$ARM/$K; A=$W/scene.json; [ -f $A ] && { echo "POST_FULL_DONE_ALREADY $K"; exit 0; }
A0=$D/$ALN/$ARM/$K/scene.json
if [ ! -f $A0 ]; then S=$D/$ARM/$K/std/scene.json; [ -f $S ] || { echo "NO_SCENE $K"; exit 1; }
  bash $CD/align_post_ng.sh $K $ARM $S > $L/align_$K.log 2>&1; [ -f $A0 ] || { echo "ALIGN_FAIL $K"; exit 1; }; fi
mkdir -p $W/vt $W/obj
VIN=$A0; $PY $CD/tmpl_guard.py split $A0 $W/in_tmplguard.json $W/tmpl_kept.json > $L/tg_$K.log 2>&1; rc=$?
if [ $rc = 0 ]; then VIN=$W/in_tmplguard.json; elif [ $rc != 10 ]; then echo "TMPLGUARD_FAIL $K"; exit 1; fi
bash $VT $K $VIN $W/vt v4 > $L/vt_$K.log 2>&1 && [ -f $W/vt/scene.json ] || { echo "VT_FAIL $K"; exit 1; }
OT_MEM=0.55 bash $OC/ot_post.sh $K $W/vt/scene.json $W/obj $GPU > $L/ot_$K.log 2>&1 && [ -f $W/obj/scene.json ] || { echo "OT_FAIL $K"; exit 1; }
SRC=$W/obj/scene.json; T=$W/pre_gf.json
if [ -f $W/tmpl_kept.json ] && grep -q "\"kept\"" $W/tmpl_kept.json; then $PY $CD/tmpl_guard.py restore $SRC $W/tmpl_kept.json $T >> $L/tg_$K.log 2>&1 || { echo "TMPLGUARD_RESTORE_FAIL $K"; exit 1; }
else cp $SRC $T; fi
bash $CD/gfill_ds.sh $K $GPU $D/$ALN/$ARM/$K/scene.json $T $W/gf > $L/gf_$K.log 2>&1 || { echo "GFILL_FAIL $K $(tail -n1 $L/gf_$K.log)"; exit 1; }
cp $T $A; echo "POST_FULL_OK $K $(head -1 $W/gf/GF_STATUS 2>>$L/err.log)"
