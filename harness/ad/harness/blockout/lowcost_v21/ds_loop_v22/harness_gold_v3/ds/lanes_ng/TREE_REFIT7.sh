#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh TREE_REFIT7 "$1" "$2" "$3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 RE3_THREADS=3
OPY=${PV_PY_MAIN:-python}
run_variant rf bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $H/ds/veg/m_tree_refit_ds_v7.py --key $KEY --in $IN --outdir $OUT"
run_variant rf2 bash -c "cd ${PV_RUN_CWD:-/tmp} && $OPY $H/ds/veg/m_refit_float_ds.py --key $KEY --in $OUT/rf/scene.json --base $IN --out $OUT/rf2"
$GPY -c "
import json,os
d=json.load(open('$OUT/rf/refit_log.json')); v=[]
if d['n_ds_trees'] or d['n_refit']:
    if os.path.exists('$OUT/rf2/scene.json'): v.append('rf2')
    v.append('rf')
open('$OUT/variants.txt','w').write(''.join(x+'\n' for x in v)); print('TREE_REFIT',d['n_ds_trees'],d['n_refit'],v)" 2>/dev/null || : > $OUT/variants.txt
exit 0
