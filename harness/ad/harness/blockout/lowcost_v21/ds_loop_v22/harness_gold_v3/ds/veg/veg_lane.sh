#!/bin/bash
LANE=$1; KEY=$2; IN=$3; OUT=$4
D=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3
GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
case "$LANE" in
  TREE_HEIGHT) MOD=$H/ds/veg/m_tree_height_ds.py; V=th;;
  SHELTER_FILL) MOD=$H/ds/veg/m_shelter_fill_ds.py; V=shelter;;
  *) echo "unknown lane $LANE"; exit 2;;
esac
mkdir -p "$OUT"
INSHA=$(cat "$IN" $MOD $H/ds/veg/m_tree_height_ds.py $D/g4/code/modules_ds/m_open_shelter_ds.py $H/ds/veg/veg_lane.sh | sha256sum | cut -c1-64)
if [ -f "$OUT/IN.sha" ] && [ "$(cat $OUT/IN.sha)" == "$INSHA" ] && [ -f "$OUT/lane.json" ]; then echo "reuse $OUT"; exit 0; fi
if [ -f "$OUT/IN.sha" ] || [ -f "$OUT/lane.json" ]; then mv "$OUT" "$OUT.bak_g17v_$(date +%H%M%S)"; mkdir -p "$OUT"; fi
echo "$INSHA" > "$OUT/IN.sha"
T0=$(date +%s)
cd ${PV_RUN_CWD:-/tmp}
if [ $V = th ]; then $GPY $MOD --key "$KEY" --in "$IN" --outdir "$OUT" > "$OUT/run.log" 2>&1
else $GPY $MOD --in "$IN" --key "$KEY" --out "$OUT/$V" > "$OUT/run.log" 2>&1; fi
RC=$?
$GPY - "$OUT" "$IN" "$RC" "$T0" "$KEY" "$LANE" "$V" "$MOD" <<'PY'
import json, sys, os, time
out, inp, rc, t0, key, lane, v, mod = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8]
lg = f"{out}/{v}/th_log.json" if v == "th" else f"{out}/{v}/m_shelter_fill_ds_log.json"
L = json.load(open(lg)) if os.path.exists(lg) else {}
n = L.get('n_changed', 0) if v == 'th' else len(L.get('changes') or [])
vs = [v] if rc == 0 and n > 0 and os.path.exists(f'{out}/{v}/scene.json') else []
open(f'{out}/variants.txt', 'w').write(''.join(x + '\n' for x in vs))
summ = dict(low_before=L.get('n_low'), low_after=L.get('n_low_after'), reverted=len(L.get('reverted') or [])) if v == 'th' else \
       dict(detect_before=L.get('detect_before'), detect_after=L.get('detect_after'), skipped=[s.get('why') for s in L.get('skipped') or []])
json.dump(dict(lane=lane, key=key, inp=inp, rc=rc, secs=int(time.time()) - t0, variants=vs, module=mod, n_changed=n, logs={v: lg}, **summ),
          open(f'{out}/lane.json', 'w'), indent=1)
print(lane, key, 'rc', rc, 'changed', n, 'variants', vs, summ)
PY
exit 0
