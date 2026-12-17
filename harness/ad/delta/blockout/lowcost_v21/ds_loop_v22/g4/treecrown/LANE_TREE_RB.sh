#!/bin/bash
# LANE_TREE_RB.sh KEY IN OUT  (TREE-REBUILD2, lane TREE_RB = m_tree_rebuild_ds_rb4.py)
#   IN  = input scene.json (any DS base; BLD/ground lanes should run first: buildings in IN are excluded from tree columns)
#   OUT = output directory -> OUT/scene.json + OUT/rebuild_log.json
# Clears ALL DS vegetation and rebuilds trees/shrubs/hedges from LiDAR + camcache evidence (no gold input). geomchk env, ~15-60 s/key,
# 6 threads.  Exit 0 and prints one JSON line on success.
set -e
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22
K=$1; IN=$2; OUT=$3; [ -n "$K" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: LANE_TREE_RB.sh KEY IN OUT"; exit 2; }
W=$(mktemp -d $D/g4/treecrown/_lanework/${K}_XXXX 2>/dev/null || { mkdir -p $D/g4/treecrown/_lanework; mktemp -d $D/g4/treecrown/_lanework/${K}_XXXX; })
cd $D/g4/treecrown
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 ${PV_PY_GEOMCHK:-python} $D/g4/treecrown/m_tree_rebuild_ds_rb4_lane.py --key $K --in $IN --outdir $W | grep '^{'
mkdir -p $OUT; cp $W/rb/scene.json $OUT/scene.json; cp $W/rb/rebuild_log.json $OUT/rebuild_log.json
