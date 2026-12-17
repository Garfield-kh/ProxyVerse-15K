#!/bin/bash
# [scr13 copy of code/r_v37/v13/prep13.sh] usage prep_s13.sh KEY IN OUTDIR: input/output via parameters, output OUTDIR/entry.json.
# prep13.sh KEY: v13 entry preparation step (before DeepSeek, deterministic, no API calls); each step's output is kept as a snapshot:
#   entry13e/K (rf+fx1, new entry for segments passed by the new road gate) -> [terrain_patch (when TERRAIN=1)] -> crosswalks cw_zebra (white stripes in photos, 0 false positives on 50 gold segments)
#   -> branch_thin (branch narrowing) -> entry13f/K/scene.json. If any step fails the previous result is used and FAIL is recorded. Rerunnable (always starts from entry13e).
P=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; WW=$3; cd $P
G="${PV_PY_GEOMCHK:-python} -W ignore"; export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
W=$WW; mkdir -p $W; L=$W/prep.log; : > $L
C=$(realpath $IN); echo "in $C" >> $L
if [ "${TERRAIN:-0}" = 1 ]; then
  $G code/r_v37/v13x/terrain_patch.py --key $K --in $C --out $W/t.json --rep $W/terrain_rep.json >> $L 2>&1 && [ -s $W/t.json ] && C=$W/t.json && echo "terrain ok" >> $L || echo "terrain FAIL_OR_NONE" >> $L
fi
BV=r_v37/v13x/cw2/$K/bev.npz
[ -s $BV ] || { BV=$W/bev.npz; [ -s $BV ] || $G code/r_v37/v13x/cw_photo_bev.py --key $K --in $C --out $BV >> $L 2>&1; }
if [ -s $BV ]; then mkdir -p $W/cz; $G code/r_v37/v13x/cw_zebra.py --key $K --in $C --bev $BV --out $W/cz >> $L 2>&1 && [ -s $W/cz/scene.json ] && C=$W/cz/scene.json && echo "crosswalk ok" >> $L || echo "crosswalk FAIL" >> $L; else echo "crosswalk NO_BEV" >> $L; fi
$G code/r_v37/v13/branch_thin.py $C $W/bt.json >> $L 2>&1 && C=$W/bt.json || echo "branch_thin FAIL" >> $L
cp $C $W/entry.json && echo "PREP_DONE $K" >> $L
