#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh GS "$1" "$2" "$3"
VS="trunk_sig trunk_only sig_only trunkB_sig trunkB_only"
for V in $VS; do run_variant $V $GPY $H/ds/mods/tail_ds.py gs $KEY $IN $OUT/$V --variant $V & done; wait
$GPY $H/ds/mods/lane_sum.py GS $KEY $IN $OUT $T0 $VS
exit 0
