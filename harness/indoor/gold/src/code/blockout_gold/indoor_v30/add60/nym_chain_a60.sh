#!/bin/bash
G=$1; SEQ=$2; K=$3; T0=$4; C=$V2B_PROJ/code/blockout_gold/indoor_v30/nymeria; cd $C
PY=${PV_PY_RGBD:-python}
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 $PY nym_prep.py $SEQ $K $T0 62 > logs/prep_$K.log 2>&1 || { echo "CHAIN rc=99 $K PREP FAIL"; exit 1; }
GPU=$G bash run_chain.sh $K; echo "CHAIN rc=$? $K"
