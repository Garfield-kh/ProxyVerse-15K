#!/bin/bash
# VAL64 chain_v64.sh = copy of g4/g19/chain_new.sh with input arm VAL64_IN (2e0 zero-shot recipe). chain_new.sh KEY TAG STAGE : G19 zero-shot harness on a new key (new16).  Inputs: aligned_g3/${V64IN:-VAL64_IN}/<k> (DS R18A sample, no gold).
#   STAGE rs   : rider + shelter (g12_v2chain, ORDER_RS as G15 chain_one / base_fast16) -> g4/v2c/${TAG}_rs/<k>/<k>/final
#   STAGE h    : run_harness default chain (GR13|GR5, BLD, GR4, POLE, GS; GV skipped = replaced by TREE_REFIT) + POST lanes -> runs/TAG/<k>
#   STAGE all  : both
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; GPY=${PV_PY_GEOMCHK:-python}
K=$1; T=$2; ST=${3:-all}; RS=$D/g4/v2c/${T}_rs/$K
POST=${POST:-SHEET,RAIL_FILL,PAINT,SHELTER_FILL,ROAD_PILLAR,TREE_REFIT,SHEET_MOUNT}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
mkdir -p $RS $H/ds/runs/$T/_logs; echo $K > $RS/k.txt
if [ $ST = rs ] || [ $ST = all ]; then
  if [ ! -f $RS/$K/final/scene.json ]; then ORDER=$D/g4/g15/r18/ORDER_RS.txt bash $D/g4/g12/g12_v2chain_ng.sh ${V64IN:-VAL64_IN} $RS/k.txt ${T}_rs/$K 6 2 > $RS/chain.log 2>&1; fi
  [ -f $RS/$K/final/scene.json ] || { echo "NO_RS_FINAL $K" >> $H/ds/runs/$T/_logs/done.txt; exit 3; }
  echo "rs $K $(date +%H:%M)" >> $H/ds/runs/$T/_logs/rs_done.txt
fi
if [ $ST = h ] || [ $ST = all ]; then
  cd $H/ds && $GPY run_harness_ng.py --key $K --base $RS/$K/final/scene.json --out $H/ds/runs/$T/$K --reuse_dev 0 --skip GV --lane_root $H/ds/lanes_ng --post_lanes $POST > $H/ds/runs/$T/_logs/$K.log 2>&1
  echo "done $K rc=$? $(date +%H:%M)" >> $H/ds/runs/$T/_logs/done.txt
fi
