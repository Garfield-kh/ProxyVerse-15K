#!/bin/bash
# READINESS FULL copy: start = aligned_g3/FULL_IN, mat -> g4/full/mat, logs g4/full/logs
# VAL64 mk_mat_v64.sh KEY : gate "hard" mat for a non-gold key (= gold40 mk_mat.sh recipe, start scene = the DS sample VAL64_IN, never gold) -> val64/mat/KEY/mat
K=$1; P=${V2B_PROJ}; D=$P/blockout/lowcost_v21/ds_loop_v22; V=$D/g4/full; A=$P/code/blockout_gold/gold_v2_bld/v3/blk_b
OPY=${PV_PY_MAIN:-python}; S=$D/aligned_g3/FULL_IN/$K/scene.json; M=$V/mat/$K/mat
[ -s $M/data/zone.npz ] && exit 0; [ -s $S ] || { echo "no sample $K"; exit 1; }
mkdir -p $M/start; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
cp $S $M/start/scene.json && cp $A/kit/bldkit.py $M/ && (cd $A && $OPY prep_data.py $K $S $M) > $V/logs/mat_$K.log 2>&1 && [ -s $M/data/zone.npz ] && echo "ok $K" || echo "FAIL $K"
