#!/bin/bash
# GATE-DS GT2 mk_mat_gt2b.sh KEY [START_SCENE] : the GT2 hard-check mat of ANY key (gold keys included), frozen after first build.
#  1. mat/<k>/mat = VAL64 mk_mat_v64 recipe (gold40 prep_data.py) on a fixed per-key DS scene (mat_start.tsv: earliest DS sample; else
#     START_SCENE = DS base of the first GT2 call on that key)  -> cams / others / bld_pts / ground_pts
#  2. mat_fp/<k>/mat = copy + zone.npz/forbid.json recomputed by fpzone_gt2.py: corridor / sidewalk truncated at PUBLIC footprints
#     (Overture / OSM, as BLD_RB) + LiDAR facade footprints, not at any scene's buildings.  GT2 reads mat_fp.  Never gold scene data.
K=$1; P=${V2B_PROJ}; D=$P/blockout/lowcost_v21/ds_loop_v22; G=$D/g4/gate_ds
F=$G/mat_fp/$K/mat; M=$G/mat/$K/mat
[ -s $F/start/ZONE_FOOTPRINTS.txt ] && exit 0
[ -s $M/data/zone.npz ] || bash $G/mk_mat_gt2.sh $K $2 || exit 1
mkdir -p $G/mat_fp/$K && cp -r $M $G/mat_fp/$K/ && ${PV_PY_GEOMCHK:-python} $G/fpzone_gt2.py $K $F > $G/logs/fpz_$K.log 2>&1 && echo "fpok $K" || echo "FPFAIL $K"
