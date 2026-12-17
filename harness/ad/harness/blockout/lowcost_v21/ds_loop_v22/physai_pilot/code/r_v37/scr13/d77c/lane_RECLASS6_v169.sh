#!/bin/bash
# [V169 copy: R = ${D77_RN:-PHYSAI_D77}_A6]
# A6 lane RECLASS6: m_reclass_a6_v8 on the current A6 scene; parts without own photo evidence inherit the photo decision of their
# own object (earlier pass RECLASS5* + this pass), only when that object has no part kept as structure and the part has no structure label.
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; R=$PP/../harness_gold_v3/ds/runs/${D77_RN:-PHYSAI_D77}_A6
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
ST=$(grep -P "\tRECLASS5(_C|_NV)?\tPASS" $R/$K/chain.tsv | tail -1 | cut -f2)
X=""; [ "$ST" = RECLASS5_C ] && X=--conservative
[ "$ST" = RECLASS5_NV ] && export A6_ONLY=delete,pole,sign,fence
$GPY $PP/code/a6/m_reclass_a6_v8.py --key $K --scene $IN --out $O --prior $R/$K/$ST/lane/reclass.json $X > $O/reclass.log 2>&1 || exit 1
