#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh TREE_REFIT2 "$1" "$2" "$3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 RE3_THREADS=3
OPY=${PV_PY_MAIN:-python}
M=${RF_MOD:-$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/treer/m_tree_refit_ds_v8.py}
run_variant rf bash -c "cd ${PV_RUN_CWD:-/tmp} && RF_RESIDUAL=1 $GPY $M --key $KEY --in $IN --outdir $OUT/_rf && mv $OUT/_rf/rf/* $OUT/rf/"
run_variant rf2 bash -c "cd ${PV_RUN_CWD:-/tmp} && $OPY $H/ds/veg/m_refit_float_ds.py --key $KEY --in $OUT/rf/scene.json --base $IN --out $OUT/rf2"
run_variant rfn bash -c "cd ${PV_RUN_CWD:-/tmp} && RF_RESIDUAL=0 $GPY $M --key $KEY --in $IN --outdir $OUT/_rfn && mv $OUT/_rfn/rf/* $OUT/rfn/"
run_variant rfn2 bash -c "cd ${PV_RUN_CWD:-/tmp} && $OPY $H/ds/veg/m_refit_float_ds.py --key $KEY --in $OUT/rfn/scene.json --base $IN --out $OUT/rfn2"
$GPY -c "
import json,os
v=[]
for a,b in (('rf','rf2'),('rfn','rfn2')):
    try:
        d=json.load(open('$OUT/'+a+'/refit_log.json'))
    except Exception:
        continue
    if d['n_ds_trees'] or d['n_refit']:
        if os.path.exists('$OUT/'+b+'/scene.json'): v.append(b)
        v.append(a)
open('$OUT/variants.txt','w').write(''.join(x+'\n' for x in v)); print('TREE_REFIT2',v)" 2>/dev/null || : > $OUT/variants.txt
exit 0
