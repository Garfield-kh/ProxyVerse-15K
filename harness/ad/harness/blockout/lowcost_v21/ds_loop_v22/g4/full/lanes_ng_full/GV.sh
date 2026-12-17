#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh GV "$1" "$2" "$3"
run_variant veg $GPY $H/ds/mods/tail_ds.py gv $KEY $IN $OUT/veg
$GPY $H/ds/mods/lane_sum.py GV $KEY $IN $OUT $T0 veg
exit 0
