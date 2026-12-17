#!/bin/bash
# seg8c/a6_segsw.sh = seg8b version, dispatch to seg8c / default seg6c
# seg8b/a6_segsw.sh = seg8/a6_segsw.sh; seg8 list segments -> seg8b/a6_seg2.sh, default fallback -> seg6b
# seg8/a6_segsw.sh: segment script dispatch wrapper. After conf/segsh points to this file:
#   if the segment name is in $A/conf/seg8_list (one segment name per line) -> exec seg8/a6_seg2.sh; otherwise -> exec the default script (conf/segsh_default, fallback seg6/a6_seg2.sh if unreadable).
#   exec replaces this process, so process name, arguments, exit code, and A6_PHASE environment are the same as calling the segment script directly (scheduler and pgrep still recognize a6_seg2.sh).
#   rollback: change conf/segsh back to the path in .bak_p18_seg8; or clear seg8_list (all use default).
A=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41
CA=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41
K=$1
DEF=$(head -1 $A/conf/segsh_default 2>&-); [ -n "$DEF" ] && [ -f "$DEF" ] || DEF=$CA/seg6e/a6_seg2.sh
if [ -n "$K" ] && [ -f $A/conf/seg8_list ] && grep -qx "$K" $A/conf/seg8_list; then exec bash $CA/seg8c/a6_seg2.sh "$@"; fi
exec bash $DEF "$@"
