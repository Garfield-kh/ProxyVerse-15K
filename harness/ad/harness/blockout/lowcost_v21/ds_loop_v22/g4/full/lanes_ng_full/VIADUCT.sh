#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh VIADUCT "$1" "$2" "$3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
VM=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds/m_viaduct_ds.py
[ -f $OUT/vd/scene.json ] && mv $OUT/vd $OUT/vd.bak_$(date +%H%M%S)
run_variant vd bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $VM --in $IN --out $OUT/vd --key $KEY"
[ -f $OUT/vd/scene.json ] && $GPY $H/ds/pillar/vd_slab_ds.py $OUT/vd/scene.json $OUT/vds > $OUT/vds.log 2>&1
$GPY -c "
import json
d=json.load(open('$OUT/vd/m_viaduct_ds_log.json')); n=len((d.get('fix') or {}).get('decks') or [])
open('$OUT/variants.txt','w').write('vds\nvd\n' if n else ''); print('VIADUCT decks',n,'piers',(d.get('fix') or {}).get('piers'))" 2>/dev/null || : > $OUT/variants.txt
exit 0
