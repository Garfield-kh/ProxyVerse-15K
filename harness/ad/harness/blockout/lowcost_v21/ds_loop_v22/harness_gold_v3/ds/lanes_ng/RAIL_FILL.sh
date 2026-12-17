#!/bin/bash
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
bash $H/ds/fill/fill_lane.sh RAIL_FILL rail "$1" "$2" "$3"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= \
  ${PV_PY_GEOMCHK:-python} $H/ds/fill/rail_retry_g18_ng.py "$1" "$2" "$3" >> "$3/retry_g18.log" 2>&1
tail -1 "$3/retry_g18.log"
exit 0
