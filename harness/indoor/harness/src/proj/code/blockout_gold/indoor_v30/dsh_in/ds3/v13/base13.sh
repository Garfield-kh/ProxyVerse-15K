#!/bin/bash
# base11.sh GPU KEY: base3 with prep11 (prep3 minus _fbh homes: those are teacher output on another recording).
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
G=$1; K=$2; export DSH_OUT=$T/ws DSH_SNAP=$DI/p1snap_f4n/lib PATH=${V2B_CONDA}/envs/geomchk/bin:$PATH CUDA_VISIBLE_DEVICES=$G DSH_SID=$K; mkdir -p $R3/logs; t0=$(date +%s)
python3 $V/prep13.py $K > $R3/logs/${K}_prep.log 2>&1 || { echo "PREP_FAIL $K" >> $R3/base.log; exit 1; }
python3 $DI/tools/gi.py base > $R3/logs/${K}_base.log 2>&1 || { echo "BASE_FAIL $K" >> $R3/base.log; exit 1; }
python3 $DI/tools/gi.py metrics $T/ws/$K/start.json | head -1 | sed 's/ ([0-9]* s)$//' > $T/ws/$K/start_metric.json; cp $T/ws/$K/start_metric.json $T/ds3/starts/$K/start_metric.json
echo "BASE_OK $K $(( $(date +%s)-t0 ))s v13 $(cut -c1-120 $T/ws/$K/start_metric.json)" >> $R3/base.log
