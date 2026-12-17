#!/bin/bash
# pack3.sh KEY GPU: pool copies + home-first start; pick start by guard (home-first unless clearly worse on err/hole). Logs choice.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/env.sh
K=$1; GP=$2; St=$T/ds3/starts/$K; Sh=$T/cands/ds3/examples/$K/same_home
cp -n $St/start.json $St/start_gh.json; cp $St/start_gh.json $Sh/gold_help.json
for f in $(sed 1d $St/pool.txt); do n=$(echo $f | awk -F/ '{print $(NF-2)}'); cp $f $Sh/pool_$n.json; done
export DSH_OUT=$T/ws DSH_SID=$K DSH_SNAP=$DI/p1snap_f4n/lib PATH=${V2B_CONDA}/envs/geomchk/bin:$PATH CUDA_VISIBLE_DEVICES=$GP
g=$(python3 $DI/tools/gi.py metrics $St/start_gh.json | head -1 | sed 's/ ([0-9]* s)$//'); c=gh; h=none
if python3 $X/mk_start2.py $K > /dev/null; then h=$(python3 $DI/tools/gi.py metrics $St/start_home.json | head -1 | sed 's/ ([0-9]* s)$//')
  c=$(python3 -c "
import json;g=json.loads('$g');h=json.loads('$h');print('home' if h['err_c_approx']<=g['err_c_approx']+.02 and h['hole']<=g['hole']+.01 else 'gh')"); fi
[ "$h" != none ] && c=home; [ $c = home ] && cp $St/start_home.json $St/start.json || cp $St/start_gh.json $St/start.json
cp $St/start.json $T/ws/$K/start.json; [ $c = home ] && m=$h || m=$g; echo "$m" > $St/start_metric.json; cp $St/start_metric.json $T/ws/$K/start_metric.json
echo "$K choose=$c gh=$g home=$h" | tee -a $R3/choose.log
