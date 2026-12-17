#!/bin/bash
# G14-tail shared lane runner: lane_common.sh LANE KEY IN_SCENE OUTDIR  (sourced by GV.sh / GR4.sh / GS.sh)
# writes OUTDIR/<variant>/scene.json, OUTDIR/variants.txt (preferred first, only variants that change the input), OUTDIR/lane.json
LANE=$1; KEY=$2; IN=$3; OUT=$4
H=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$OUT"
INSHA=$(sha256sum "$IN" | cut -c1-64)
T0=$(date +%s)
run_variant() {   # run_variant NAME CMD...
  local V=$1; shift; local VD=$OUT/$V
  if [ -f "$VD/IN.sha" ] && [ "$(cat $VD/IN.sha)" != "$INSHA" ]; then mv "$VD" "$VD.bak_g14_$(date +%H%M%S)"; fi
  if [ -f "$VD/tail_log.json" ] && [ -f "$VD/IN.sha" ]; then echo "reuse $V"; return 0; fi
  mkdir -p "$VD"; echo "$INSHA" > "$VD/IN.sha"
  local t=$(date +%s)
  "$@" > "$VD/run.log" 2>&1; echo "rc=$? secs=$(( $(date +%s) - t ))" >> "$VD/run.log"
}
