#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh TREE_POS "$1" "$2" "$3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
M=${TP_MOD:-$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/treepos/m_tree_pos_ds.py}
[ -z "$TP_ONLY" -o "$TP_ONLY" = tp ] && run_variant tp  bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $M --key $KEY --in $IN --outdir $OUT/tp"
[ -z "$TP_ONLY" -o "$TP_ONLY" = tpn ] && run_variant tpn bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $M --key $KEY --in $IN --outdir $OUT/tpn --no_add"
[ -z "$TP_ONLY" -o "$TP_ONLY" = tpr ] && run_variant tpr bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $M --key $KEY --in $IN --outdir $OUT/tpr --no_add --no_furn"
$GPY -c "
import json,os
v=[]
for b in ('tp','tpn','tpr'):
    try: d=json.load(open('$OUT/'+b+'/pos_log.json'))
    except Exception: continue
    if (d['snapped'] or d['removed'] or d['added'] or d['furn']) and os.path.exists('$OUT/'+b+'/scene.json'): v.append(b)
open('$OUT/variants.txt','w').write(''.join(x+'\n' for x in v)); print('TREE_POS',v)" 2>/dev/null || : > $OUT/variants.txt
exit 0
