#!/bin/bash
# lane67.sh KEY ENTRY_SCENE OUTDIR: full single-segment lane-line flow (flatten -> 3 DeepSeek road-condition questions -> measure and replace lines). No per-segment special cases, does not read gold. ENTRY is not modified.
# needs _staging/KEY/materials (frames_all, labels/seg; runs without seg too: no vehicle mask), aspect169/KEY/cams169.json. When DeepSeek is unreachable vis is empty and the segment gate falls back to the brightness rule.
P=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; C=$P/code/r_v34/d67; PY=${PV_PY_MAIN:-python}
K=$1; IN=$2; O=$3; mkdir -p $O/m; export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; t0=$(date +%s)
$PY $C/lane_mosaic4.py --key $K --in $IN --out $O/m > $O/m.log 2>&1 || { echo FAIL mosaic $K; exit 1; }; t1=$(date +%s)
[ -s $O/vis.jsonl ] || $PY $C/lane_vis_ds.py $O/vis.jsonl $K > $O/vis.log 2>&1; t2=$(date +%s)
$PY $C/m_lane_fit3.py --key $K --in $IN --mosaic $O/m/mosaic.npz --vis $O/vis.jsonl --out $O > $O/f.log 2>&1 || { echo FAIL fit $K; exit 1; }; t3=$(date +%s)
echo "LANE67 $K mosaic $((t1-t0))s ds $((t2-t1))s fit $((t3-t2))s total $((t3-t0))s"
