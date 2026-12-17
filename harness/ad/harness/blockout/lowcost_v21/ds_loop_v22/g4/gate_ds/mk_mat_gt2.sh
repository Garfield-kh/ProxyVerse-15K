#!/bin/bash
# GATE-DS GT2 mk_mat_gt2.sh KEY [START_SCENE] : hard-check mat for ANY key (gold keys included) = VAL64 mk_mat_v64 recipe (gold40 prep_data.py),
# start scene = fixed per-key DS scene: g4/gate_ds/mat_start.tsv (earliest DS sample of the key), else START_SCENE (the DS base of the first
# GT2 gate call on that key).  Built once, then frozen (same mat for every later candidate).  Never gold scene data.
K=$1; P=${V2B_PROJ}; D=$P/blockout/lowcost_v21/ds_loop_v22; G=$D/g4/gate_ds; A=$P/code/blockout_gold/gold_v2_bld/v3/blk_b
OPY=${PV_PY_MAIN:-python}; M=$G/mat/$K/mat
[ -s $M/data/zone.npz ] && exit 0
S=$(awk -F'\t' -v k=$K '$1==k{print $2}' $G/mat_start.tsv | head -1); [ -s "$S" ] || S=$2
[ -s "$S" ] || { echo "no DS start $K"; exit 1; }
case "$S" in */gold_seqrun_v20/*|*GOLD*) echo "refuse gold start $S"; exit 1;; esac
mkdir -p $M/start $G/logs; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
cp $S $M/start/scene.json && echo "$S" > $M/start/SOURCE.txt && cp $A/kit/bldkit.py $M/ && (cd $A && $OPY prep_data.py $K $S $M) > $G/logs/mat_$K.log 2>&1 && [ -s $M/data/zone.npz ] && echo "ok $K" || echo "FAIL $K"
