#!/bin/bash
ORIG=${G2L_ORIG:-$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes/GROUND2_LANE_physai.sh}
N=${G2L_TOKENS:-2}; D="${PV_LOCAL_DIR:-/tmp}/v2b_g2l_tok"; mkdir -p "$D"
while :; do for i in $(seq 1 $N); do exec 9>$D/$i.lock; if flock -n 9; then export GATE_PAR=${G2L_GATE_PAR:-6}; o=${G2L_OMP:-2}; export OMP_NUM_THREADS=$o OPENBLAS_NUM_THREADS=$o MKL_NUM_THREADS=$o; exec bash $ORIG "$@"; fi; exec 9>&-; done; python3 -c 'import time;time.sleep(20)'; done
