#!/bin/bash
s=$1; t=$2; o=$3; C=$V2B_PROJ/data/_scout/static_dynamic_v30/code; mkdir -p $o
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd $C
${PV_PY_RGBD:-python} chk_sep.py $s --json $o/W110_sep.json
CUDA_VISIBLE_DEVICES=${GPU:-0} ${PV_PY_MAIN:-python} chk_static_v2.py $s --tag $t --json $o/W111_114_static.json
${PV_PY_RGBD:-python} chk_dyn.py $s --json $o/W115_117_dyn.json
