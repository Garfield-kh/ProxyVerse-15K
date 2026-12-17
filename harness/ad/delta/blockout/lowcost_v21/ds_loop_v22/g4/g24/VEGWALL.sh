#!/bin/bash
# VEGWALL.sh KEY IN OUT (FREEZE6-2) : FREEZE6 final post stage (after PAINT_v2). UF-B class VEGWALL:
#   g4/g24/vegwall_fz6.py (= ufb/vegwall_uf.py fix + 'seq:' wall exclusion). removed > 0 -> variant 'vw' (gated by asm as any stage), 0 -> NOOP.
#   module failure / missing sensor staging -> OUT/LOUD + exit 2 (asm aborts the key FAIL_LOUD).
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=4
$GPY -W ignore ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/g24/vegwall_fz6.py $K $IN $O/vw > $O/vw.log 2>&1; rc=$?
[ $rc = 0 ] || { echo "LOUD VEGWALL $K: rc=$rc $(grep -m1 MISSING_INPUT $O/vw.log) (see $O/vw.log)" > $O/LOUD; exit 2; }
n=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['removed']))" $O/vw/log.json) || { echo "LOUD VEGWALL $K: no log" > $O/LOUD; exit 2; }
if [ "$n" -gt 0 ]; then echo vw > $O/variants.txt; else : > $O/variants.txt; fi
echo "{\"lane\":\"VEGWALL\",\"key\":\"$K\",\"removed\":$n}" > $O/lane.json
