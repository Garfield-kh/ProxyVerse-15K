#!/bin/bash
# ds_trial: build the DS input pack without any gold run: dry mode of a copy of the original pack driver (pack_dry.py). usage: mk_pack.sh KEY GPU. Out: ds/packs/runs/src-a/KEY
T=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial; P=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; G=$2
PY=${PV_PY_V2B_PHMR:-python}
export PYTHONNOUSERSITE=1
export PATH=$T/ds/bin:$PATH PYTHONUNBUFFERED=1 BLK_HOST=selfloop BLK_SELF=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
cd $P/code/ds_tools
exec nice -n 5 $PY -u $T/ds/pack_dry.py --acct src-a --key $K --host selfloop --gpu $G --init $P/$K/init_scene.json --dry
