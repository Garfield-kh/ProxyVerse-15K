#!/bin/bash
# LANE_TREE_RBF_FINAL_v2.sh KEY IN OUT  (TREECOUNT, fix A): = LANE_TREE_RBF_FINAL.sh but fuse_rbF_final_v2.py
#   (camera-unseen rb-only LiDAR trees kept without the 6 m gate). Optional RBF_REUSE_RUN=<runs dir>/<RUN>: when that run has
#   s5_LANE_TREE_RBF_FINAL/_rb and _B for KEY and its in_s5 scene is byte-identical to IN, the two sub-lanes are copied, not rerun.
set -e
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; T=$D/g4/treefinal
K=$1; IN=$2; OUT=$3; [ -d "$IN" ] && IN=$IN/scene.json
[ -n "$K" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: LANE_TREE_RBF_FINAL_v2.sh KEY IN OUT"; exit 2; }
export RBF_FREEH_T=${RBF_FREEH_T:-0.32} RBF_RBONLY_H=${RBF_RBONLY_H:-6.0} RBF_UNSEEN=${RBF_UNSEEN:-1}
mkdir -p $OUT
SRC=""; if [ -n "$RBF_REUSE_RUN" ] && [ -f $RBF_REUSE_RUN/$K/in_s5.txt ]; then
  SIN=$(if [ -n "${PV_PATH_ALIAS:-}" ]; then sed "s#$PV_PATH_ALIAS#${PV_PATH_ALIAS_TO:-}#" $RBF_REUSE_RUN/$K/in_s5.txt; else cat $RBF_REUSE_RUN/$K/in_s5.txt; fi); S5=$RBF_REUSE_RUN/$K/s5_LANE_TREE_RBF_FINAL
  [ -f $S5/_rb/scene.json ] && [ -f $S5/_B/scene.json ] && cmp -s "$IN" "$SIN" && SRC=$S5; fi
if [ -n "$SRC" ]; then cp -r $SRC/_rb $OUT/_rb; cp -r $SRC/_B $OUT/_B; echo "reused $SRC" > $OUT/REUSED
else
bash $D/g4/treecrown/LANE_TREE_RB.sh $K $IN $OUT/_rb > $OUT/_rb.out
TB_FIT=0 bash $D/g4/treealt/B/LANE.sh $K $IN $OUT/_B > $OUT/_B.out
fi
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 ${PV_PY_GEOMCHK:-python} $T/final/fuse_rbF_final_v2.py --key $K --rb $OUT/_rb/scene.json --b $OUT/_B/scene.json --in $IN --out $OUT | grep "^{"
