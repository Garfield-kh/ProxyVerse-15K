#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O/xs; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
GP=${PV_PY_GEOMCHK:-python}
$GP $PP/code/road45/m_road_xsec_v5.py --in $IN --key $K --out $O/xs > $O/xs/xs.log 2>&1 0<&- || exit 1
python3 -c "import json,sys;sys.exit(1 if json.load(open(\"$O/xs/xsec.json\")).get(\"skip\") else 0)" || exit 0
$GP $PP/code/a5/bld/m_ground_skirt_physai.py --key $K --in $O/xs/scene.json --out $O > $O/skirt.log 2>&1 0<&- || exit 1
cp $O/xs/xsec.json $O/xsec.json
