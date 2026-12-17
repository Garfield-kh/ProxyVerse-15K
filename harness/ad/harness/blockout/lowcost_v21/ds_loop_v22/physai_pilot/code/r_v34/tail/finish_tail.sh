#!/bin/bash
# physai automation chain tail: finish_tail.sh KEY INPUT_SCENE OUT_DIR. Tape + window sealing; every newly generated segment goes through here. Idempotent.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full; G=${PV_PY_GEOMCHK:-python}
export NUMPY_MADVISE_HUGEPAGE=0; K=$1; I=$2; O=$3; mkdir -p $O
n=$($G - "$I" <<Q
import json,sys
s=json.load(open(sys.argv[1])); print(sum(1 for o in s["objects"] if any(q.get("tag")=="front_tape" for q in (o.get("lparts") or []))))
Q
)
if [ "$n" = 0 ]; then $G $D/tape_v36/m_person_tape5.py --key $K --in $I --out $O || exit 1; else cp $I $O/scene.json; fi
$G $D/seal_v36/m_seal_glass.py $O/scene.json $O/scene.json.t && mv $O/scene.json.t $O/scene.json
