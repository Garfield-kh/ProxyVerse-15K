#!/bin/bash
# GSPIKE.sh KEY IN OUT (GROUND-2): lane = m_ground_spike_g2.py, two passes (pass 2 re-estimates the field from the pass-1 ground)
#   terrain vertices > 1.5 m off the robust staging-LiDAR / ground field and terrain tiles spanning > 3 m vertically (VAL64 TS1 tents)
#   clamped onto the field; ISLAND re-drape opt-in GSPIKE_ISLAND=1.  Vertex z only.
#   -> OUT/gspike/scene.json, OUT/variants.txt (= gspike), OUT/scene.json, OUT/p1|p2/spike_log.json.  On error: variants.txt empty.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; GPY=${PV_PY_GEOMCHK:-python}
M=$D/harness_gold_v3/ds/lanes/m_ground_spike_g2.py; mkdir -p $3; : > $3/variants.txt; export OMP_NUM_THREADS=4
# default = tile-span rule only (GSPIKE_DZ=999): the 1.5 m vertex clamp touched 1426 pieces on 13064 and failed GT2b (D45/D46/POKE); span-only passes
export GSPIKE_DZ=${GSPIKE_DZ:-999}
if $GPY $M --in $2 --key $1 --out $3/p1 > $3/log1.txt 2>&1 && $GPY $M --in $3/p1/scene.json --key $1 --out $3/p2 > $3/log2.txt 2>&1; then
  mkdir -p $3/gspike; cp $3/p2/scene.json $3/gspike/scene.json; cp $3/p2/scene.json $3/scene.json; echo gspike > $3/variants.txt
fi
exit 0
