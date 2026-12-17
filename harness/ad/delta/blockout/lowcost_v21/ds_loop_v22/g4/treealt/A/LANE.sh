#!/bin/bash
# LANE.sh KEY IN OUT  (TREE-ALT-A, m_tree_blk_A.py): IN = dir with scene.json (or a scene.json path), any DS base.
# Force-clears ALL non-dynamic vegetation of IN and rebuilds trees from real LiDAR (camera-labelled) + trunk support
# (Waymo seg16 / LiDAR trunk proxy / camera trunk-base rays) + camera crown top where LiDAR is truncated. No gold input.
# geomchk env, ~20-60 s/key, 4 threads. Writes OUT/scene.json + OUT/expertA_log.json, prints one JSON line.
set -e
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22
K=$1; IN=$2; OUT=$3; [ -d "$IN" ] && IN=$IN/scene.json
[ -n "$K" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: LANE.sh KEY IN OUT"; exit 2; }
mkdir -p $OUT; cd $D/g4/treealt
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ${PV_PY_GEOMCHK:-python} $D/g4/treealt/m_tree_blk_A.py --key $K --in $IN --outdir $OUT | grep '^{'
