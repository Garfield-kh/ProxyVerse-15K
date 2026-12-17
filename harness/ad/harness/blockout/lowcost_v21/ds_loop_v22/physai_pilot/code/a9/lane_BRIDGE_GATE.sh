#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
${PV_PY_GEOMCHK:-python} $PP/code/a9/m_bridge_gate.py --key $K --in $IN --out $O > $O/bg.log 2>&1 0<&- || exit 1
python3 -c "import json,sys;sys.exit(0 if json.load(open('$O/m_bridge_gate_log.json'))['removed'] else 1)" || mv $O/scene.json $O/scene_nochange.json
