#!/bin/bash
# LANE.sh KEY IN OUT   (TREE-ALT-B: camera-first tree identities + template fit; code _code/treealt_B.py)
#   IN  = base scene: a scene.json file OR a directory containing scene.json (any base: 2g, 2h ground->reland->buildings, ...)
#   OUT = output directory -> OUT/scene.json + OUT/log.json
# Force-clears ALL vegetation of the base and rebuilds trees/shrubs from camcache SAM3 instances (trunk-base rays -> LiDAR ground,
# DBSCAN 1.5 m) + camtop sizes + dense veg points; constraints: ego sweep box + GT vehicle boxes only. No gold input.
# TB_FIT=0 (default, B: best gap/laser). TB_FIT=1 adds the LiDAR free-space fit of crown base / plan scale (B2). geomchk env, 6 threads, ~20-60 s/key.
set -e
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22
K=$1; IN=$2; OUT=$3; [ -d "$IN" ] && IN=$IN/scene.json
[ -n "$K" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: LANE.sh KEY IN OUT"; exit 2; }
TB_FIT=${TB_FIT:-0} OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 ${PV_PY_GEOMCHK:-python} $D/g4/treealt/B/_code/treealt_B.py --key $K --in $IN --out $OUT | grep '^{'
