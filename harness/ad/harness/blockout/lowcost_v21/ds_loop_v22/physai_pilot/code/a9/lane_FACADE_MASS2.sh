#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
${PV_PY_GEOMCHK:-python} $PP/code/a9/m_facade_mass_v2.py --key $K --in $IN --out $O --thr $PP/code/a7/gold_thick.json > $O/fm.log 2>&1 0<&- || exit 1
python3 -c "import json,sys;sys.exit(0 if json.load(open('$O/m_facade_mass_log.json'))['n_changed'] else 1)" || mv $O/scene.json $O/scene_nochange.json
