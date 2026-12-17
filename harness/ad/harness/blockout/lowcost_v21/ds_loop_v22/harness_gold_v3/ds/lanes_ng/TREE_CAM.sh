#!/bin/bash
KEY=$1; IN=$2; OUT=$3
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
mkdir -p "$OUT"
INSHA=$(cat "$IN" $H/ds/treecam/m_tree_cam_ds.py $H/ds/lanes/TREE_CAM.sh $H/ds/fill/m_fill_ds.py | sha256sum | cut -c1-64)
if [ -f "$OUT/IN.sha" ] && [ "$(cat $OUT/IN.sha)" == "$INSHA" ] && [ -f "$OUT/lane.json" ]; then echo "reuse $OUT"; exit 0; fi
if [ -f "$OUT/IN.sha" ] || [ -f "$OUT/lane.json" ]; then mv "$OUT" "$OUT.bak_g18t_$(date +%H%M%S)"; mkdir -p "$OUT"; fi
echo "$INSHA" > "$OUT/IN.sha"; T0=$(date +%s)
cd ${PV_RUN_CWD:-/tmp} && $GPY $H/ds/treecam/m_tree_cam_ds.py --key "$KEY" --in "$IN" --outdir "$OUT" > "$OUT/run.log" 2>&1
RC=$?
$GPY - "$OUT" "$IN" "$RC" "$T0" "$KEY" <<'PY'
import json, sys, os, time
out, inp, rc, t0, key = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
lg = f'{out}/treecam/fill_log.json'; L = json.load(open(lg)) if os.path.exists(lg) else {}
vs = ['treecam'] if rc == 0 and L.get('n_added', 0) > 0 and os.path.exists(f'{out}/treecam/scene.json') else []
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in vs))
json.dump(dict(lane='TREE_CAM', key=key, inp=inp, rc=rc, secs=int(time.time()) - t0, variants=vs, module='ds/treecam/m_tree_cam_ds.py',
               before=L.get('before'), after=L.get('after'), n_added=L.get('n_added'), gate_drop=L.get('gate_drop'), logs={'treecam': lg}),
          open(f'{out}/lane.json', 'w'), indent=1)
print('TREE_CAM', key, 'rc', rc, 'added', L.get('n_added'), 'variants', vs)
PY
exit 0
