#!/bin/bash
# FACADE_SOLID_v1 (physai r2, A3): frozen m_facade_solid_v1 as an A lane after BLD_RB2k_physai, before the BEST tree stage.
# usage: FACADE_SOLID_v1.sh KEY IN OUT -> OUT/scene.json only if the module changed something (else no output = NOOP). Never deletes.
k=$1; IN=$2; O=$3; mkdir -p $O; G=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
$G ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes/m_facade_solid_v1.py --in $IN --out $O/fs --key $k > $O/fs.log 2>&1 0<&- || exit 1
cmp -s $O/fs/scene.json $IN || cp $O/fs/scene.json $O/scene.json
exit 0
