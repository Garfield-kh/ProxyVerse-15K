#!/bin/bash
# object_tmpl post-process for ANY scene (gold or DS result), same form as vt_post.sh:
#   bash ot_post.sh KEY IN_SCENE.json OUT_DIR [GPU=6] [TAG]
# -> OUT_DIR/scene.json (+ object_report.json, subtypes.json, logs/).  Trees / signs / light heads / street furniture only; vehicles,
# buildings, ground and every non-replaced object stay byte-identical (guarded in replace_objects.py), so it can run before or after vt_post.
# Steps: collect_ot.py (CPU, crops + LiDAR measures -> object_tmpl/crops/KEY/TAG) -> vlm_ot.py (Qwen3-VL-30B votes, GPU, vLLM env,
# -> object_tmpl/vlm_30b/KEY/TAG.json) -> replace_objects.py v_v23b (CPU, deterministic).
# Votes are per item of THIS scene (items follow the scene's objects), so a DS result needs its own collect + VLM pass (TAG keeps them apart).
# Reuse: if crops/KEY/TAG/index.json and vlm_30b/KEY/TAG.json already exist for the same IN_SCENE, steps 1-2 are skipped.
set -e
# R8B scoring: default = the gold G2 object layer v_v23f/g "keep as is" subtypes (12); an explicitly set OT_KEEP_SUBS (even empty) wins
export OT_KEEP_SUBS=${OT_KEEP_SUBS-light.v3,furniture.barrier_water,furniture.cone,furniture.utility_pole,furniture.barrier_fence,furniture.bin,sign.circle,sign.crossbuck,sign.triangle,sign.triangle_down,sign.pentagon,tree.palm}
P=${V2B_PROJ}; W=$P/blockout/gold_seqrun_v20/object_tmpl; C=$P/code/blockout_gold/gold_seqrun_v20/object_tmpl
PY=${PV_PY_MAIN:-python}; VPY=${PV_PY_V2B_VLLM:-python}
k=$1; IN=$(readlink -f $2); O=$3; GPU=${4:-6}; TAG=${5:-p$(echo -n "$IN" | md5sum | cut -c1-10)}
mkdir -p $O/logs; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2; cd $C
same=0; [ -f $W/crops/$k/$TAG/index.json ] && [ -f $W/vlm_30b/$k/$TAG.json ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$W/crops/$k/$TAG/index.json'))['scene']=='$IN' else 1)" && same=1
if [ $same = 0 ]; then
  CUDA_VISIBLE_DEVICES= nice -n 10 $PY collect_ot.py --key $k --scene $IN --tag $TAG > $O/logs/collect.log 2>&1
  echo "$k $TAG" > $O/logs/vlm_job.txt
  OT_VLM=30b OT_MEM=${OT_MEM:-0.55} CUDA_VISIBLE_DEVICES=$GPU PATH=${PV_BIN_V2B_VLLM:+$PV_BIN_V2B_VLLM:}$PATH nice -n 10 $VPY vlm_ot.py $O/logs/vlm_job.txt > $O/logs/vlm.log 2>&1
fi
CUDA_VISIBLE_DEVICES= OT_VLMDIR=vlm_30b $PY replace_objects.py --key $k --scene $IN --tag $TAG --out $O > $O/logs/replace.log 2>&1
echo "OT_POST $k $TAG -> $O/scene.json $(tail -n1 $O/logs/replace.log | cut -c1-200)"
