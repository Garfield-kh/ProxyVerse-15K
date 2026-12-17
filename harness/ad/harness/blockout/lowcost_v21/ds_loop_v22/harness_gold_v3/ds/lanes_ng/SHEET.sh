#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh SHEET "$1" "$2" "$3"
for V in rail nosheet; do run_variant $V $GPY $H/ds/sheet/m_sheet_filter_ds.py --in $IN --out $OUT/$V --mode $V; done
$GPY - "$IN" "$OUT" "$KEY" <<'PY'
import json,sys,os
inp,out,key=sys.argv[1:4]; vs=[]; L={}
for v in ('rail','nosheet'):
    lg=f'{out}/{v}/m_sheet_filter_log.json'; L[v]=json.load(open(lg)) if os.path.exists(lg) else {}
    if L[v].get('removed',0)+L[v].get('to_railing',0)>0: vs.append(v)
open(f'{out}/variants.txt','w').write(''.join(v+'\n' for v in vs))
json.dump(dict(lane='SHEET',key=key,inp=inp,variants=vs,log={v:{k:L[v].get(k) for k in ('removed','to_railing')} for v in L}),open(f'{out}/lane.json','w'),indent=1)
print('SHEET',key,vs)
PY
exit 0
