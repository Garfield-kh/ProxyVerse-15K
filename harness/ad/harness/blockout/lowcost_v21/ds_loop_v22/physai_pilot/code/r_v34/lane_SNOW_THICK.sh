#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O/w; G=${PV_PY_GEOMCHK:-python}; SC=$PP/gold/snowlane_v34/code; cd $PP
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 CUDA_VISIBLE_DEVICES= SR_THICK_ONLY=1
grep -qx "${K#physai_}" ${SNOW_LIST:-$PP/code/r_v34/snow_auto.txt} || { echo NOT_SNOW; exit 0; }
CH=$(dirname $(dirname $O))/chain.tsv; grep -qP "\tSNOW_ROAD\tPASS\t" $CH && { echo SNOW_ROAD_PASSED; exit 0; }
$G -W ignore $SC/m_road_snow.py --in $IN --out $O/w > $O/w.log 2>&1 0<&- || { echo LANE_FAILED; exit 1; }
cp $O/w/scene.json $O/scene.json
