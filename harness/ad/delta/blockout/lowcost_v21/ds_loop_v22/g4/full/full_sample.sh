#!/bin/bash
# full_sample.sh KEY GPU : Waymo / nuScenes scene building (DeepSeek sample) for one key, the input of k2g_one_v4.sh.
#   1. input pack (once): ds_trial/ds/pack_dry.py --dry, start = $V2B_PROJ/blockout/gold_seqrun_v20/v2far/KEY/init_scene.json
#      (prep_far.sh output) -> physai_pilot/code/r_v34/ds_trial/ds/packs/runs/src-a/KEY
#   2. DeepSeek run: dsf_full.py (arm FULL1; profile_R12C.json + the FULL1 job settings below) -> $DL/FULL1/KEY/final
#      (ROUNDS_UPLOAD_DONE + scene.json), std/scene.json; run dir $LC_RUNS/b30/FULL1/KEY (default $PV_LOCAL_DIR/dsloop_full).
# Needs the variables of ../README.md (V2B_DS_BASE + V2B_DSFWD_TOKEN_FILE for the relay, LC_NO_KEY=1) and the sandbox settings of
# ad/README.md (LC_SANDBOX=setpriv as root, PV_CONDA_ROOT, optional LC_SETPRIV_USERNS / LC_ISOLATE). Logs: $DL/g4/full/logs/sample/KEY.*
# A rerun refuses an existing output dir: move $DL/FULL1/KEY and the run dir away first.
K=${1:?KEY}; G=${2:?GPU}
DL=${V2B_PROJ:?}/blockout/lowcost_v21/ds_loop_v22; F=$DL/g4/full; T=$DL/physai_pilot/code/r_v34/ds_trial; ARM=FULL1
INIT=$V2B_PROJ/blockout/gold_seqrun_v20/v2far/$K/init_scene.json; OUT=$DL/$ARM/$K; PACK=$T/ds/packs/runs/src-a/$K
LR=${LC_RUNS:-${PV_LOCAL_DIR:-/tmp}/dsloop_full}; LG=$F/logs/sample; mkdir -p $LG $LR; chmod 755 $LR
PY=${PV_PY_V2B_PHMR:-python}
[ -s $INIT ] || { echo "SAMPLE_FAIL no start scene $INIT (run v2far/prep_far.sh $K first)"; exit 2; }
[ -e $OUT ] && { echo "SAMPLE_FAIL preexisting output dir $OUT (move it away before a rerun)"; exit 8; }
[ -e $LR/b30/$ARM/$K ] && { echo "SAMPLE_FAIL preexisting run dir $LR/b30/$ARM/$K"; exit 8; }
t0=$(date +%s)
if ! [ -e $PACK/inputs_manifest.txt -a -e $PACK/std/prompt_std1.txt -a -e $PACK/work/points.npz ]; then
  ( export PATH=$T/ds/bin:$PATH PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 BLK_HOST=selfloop BLK_SELF=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    cd $DL/physai_pilot/code/ds_tools && exec timeout 1800 nice -n 5 $PY -u $T/ds/pack_dry.py --acct src-a --key $K --host selfloop --gpu $G --init $INIT --dry ) > $LG/$K.pack.log 2>&1 0<&-
  [ -e $PACK/inputs_manifest.txt ] || { echo "PACK_FAIL $(tail -n 1 $LG/$K.pack.log | cut -c1-200)"; exit 3; }
fi
API=${LC_API_URL:-$V2B_DS_BASE/$(cat ${V2B_DSFWD_TOKEN_FILE:?})/v1/chat/completions}
( export PATH=$T/ds/bin:$PATH LC_API_URL=$API LC_NO_KEY=${LC_NO_KEY:-1} LC_MAX_CNY=${LC_MAX_CNY:-3} LC_MIN_BALANCE=0 PYTHONUNBUFFERED=1 LC_SANDBOX=${LC_SANDBOX:-setpriv}
  export LC_RUNS=$LR BLK_HOST=selfloop BLK_SELF=1 PYTHONNOUSERSITE=1 DS_ARM=$ARM
  export LC_METHOD=METHOD_R1B.md LC_SNIPPETS=SNIPPETS_R1B.md LOOP_TOOLS=shape_tools.py,v4/sil_check.py,v4/obj_alarm.py,v4/eave_check.py,dsutil.py,r5g5/astra_lib LC_STAGE_SCALE=0.5
  eval "$(python3 -c "import json,shlex;d=json.load(open('$T/ds/profile_R12C.json'));print(' '.join('export %s=%s'%(k,shlex.quote(v)) for k,v in d.items()))")"
  cd ${PV_WORK:?}/ext/pv_src/v2b_dsloop/code_seqrun_v20/lowcost/ds_loop
  exec timeout 28800 nice -n 5 $PY -u $F/dsf_full.py --key $K --gpu $G --arm $ARM ) > $LG/$K.run.log 2>&1 0<&-
rc=$?
for i in $(seq 60); do [ -e $OUT/final/ROUNDS_UPLOAD_DONE ] && [ -s $OUT/final/scene.json ] && break; sleep 10; done
[ -e $OUT/final/ROUNDS_UPLOAD_DONE ] && [ -s $OUT/final/scene.json ] || { echo "SAMPLE_FAIL rc=$rc no final ($(tail -n 1 $LG/$K.run.log | cut -c1-200))"; exit 5; }
# box schema check of the DeepSeek scenes (production D_BOXSCHEMA): malformed boxes fixed in place, original kept as *.pre_boxschema.json
for s in $OUT/std/scene.json $OUT/final/scene.json; do [ -f $s ] || continue
  n=$(${PV_PY_MAIN:-python} $F/tools/box_schema_fix.py check $s 0<&-) || { echo "SAMPLE_FAIL box schema check $s"; exit 6; }
  if [ "$n" != 0 ]; then cp -p $s ${s%.json}.pre_boxschema.json
    ${PV_PY_MAIN:-python} $F/tools/box_schema_fix.py fix ${s%.json}.pre_boxschema.json $s ${s%.json}.BOXSCHEMA.json >> $LG/$K.boxschema.log 2>&1 0<&- || { echo "SAMPLE_FAIL box schema fix $s"; exit 6; }; fi
  echo "$s malformed_boxes=$n" >> $LG/$K.boxschema.log; done
echo "SAMPLE_DONE $K $(( $(date +%s) - t0 ))s rc=$rc"
