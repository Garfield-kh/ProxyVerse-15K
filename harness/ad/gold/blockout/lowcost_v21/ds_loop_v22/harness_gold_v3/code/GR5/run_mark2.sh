#!/bin/bash
# run_mark.sh KEY SRC_SCENE : final paint pass m_gr5_mark -> quick abs ground -> buried-marking check -> strict gate (patched, fresh dir)
G5=${V2B_PROJ}/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/GR5; K=$1; SRC=$2
GPY=${PV_PY_GEOMCHK:-python}
mkdir -p $G5/mk2/logs; cd $G5
$GPY m_gr5_mark.py --in $SRC --out $G5/mk2/$K > mk2/logs/$K.mark.log 2>&1 || exit 1
(cd $G5/../C7 && $GPY $G5/quick_chk.py $K $G5/mk2/$K/scene.json > $G5/mk2/$K/quick.json 2> $G5/mk2/logs/$K.quick.err) &
$GPY bm_chk.py $K $G5/mk2/$K/scene.json > $G5/mk2/$K/bm.json 2> mk2/logs/$K.bm.err &
$GPY bm_chk.py $K $SRC > $G5/mk2/$K/bm_src.json 2> mk2/logs/$K.bmsrc.err &
$GPY $G5/../FM/gate_one.py $K $G5/mk2/$K/scene.json $G5/mk2/gate/$K > mk2/logs/$K.gate.log 2>&1
wait; echo done $K
