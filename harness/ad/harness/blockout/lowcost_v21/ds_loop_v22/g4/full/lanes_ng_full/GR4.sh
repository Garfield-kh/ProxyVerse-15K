#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh GR4 "$1" "$2" "$3"
run_variant isl $GPY $H/ds/mods/tail_ds.py gr4 $KEY $IN $OUT/isl
$GPY $H/ds/mods/lane_sum.py GR4 $KEY $IN $OUT $T0 isl isl_noshrub
exit 0
