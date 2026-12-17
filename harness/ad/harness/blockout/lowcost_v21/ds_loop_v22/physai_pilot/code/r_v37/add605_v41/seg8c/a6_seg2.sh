#!/bin/bash
# seg8c/a6_seg2.sh = seg8b/a6_seg2.sh with further changes: grun runs lw before acq; tail13.sh -> tail13_p21.sh, tail_rd13.sh -> tail_rd13_p21.sh (old chain load1 gate -> cgroup)
# seg8b/a6_seg2.sh = seg8/a6_seg2.sh with only the dd call changed: seg13.sh -> seg13_cg.sh (cgroup gate)
# seg8/a6_seg2.sh = seg6/a6_seg2.sh with two changes: (1) move the 16:9 camera (cams169) before the fixed chain -- the 6 in-chain image questions (BARE_A POLE_A SIGN_A FENCE_A TREE_A SIGN_VER) read aspect169/<K>/cams169.json, which was previously generated after the chain and caused FileNotFoundError; keep the original cams169 step (skipped when done_cams169 exists). (2) after the fixed chain run seg8/a6_askcount.py to record execution counts for the 6 questions (ask/answer/error), writing W/ask6.json, W/ask6.txt, $A/state/ask6.tsv; read-only, does not affect exit code. Only for segments in conf/seg8_list (dispatched by seg8/a6_segsw.sh).
# seg3/a6_seg2.sh = new version of a6_seg2.sh (a6_seg3): the filename stays a6_seg2.sh so a6_sched3 self-check and existing tool pgrep patterns still recognize it. Two differences: before the fixed chain export G2L_TOKENS (conf/g2l, default 4) and G2L_LANE_TO (conf/lane_to, default 14400); the fixed chain calls chain77_p10.sh (which calls asm2h_v15_physai_v3_p10.sh, LANE_TO reads G2L_LANE_TO).
# seg4/a6_seg2.sh = seg3/a6_seg2.sh plus one change: after each step's touch stamp, sleep 1.1. Reason: shared-disk mtime has 1-second precision; steps that finish in under 1 second (newgate etc.) have output files and stamp in the same second; the -nt acceptance check evaluates false -> rc=97 false failure (measured 20/20 false).
# a6_seg2.sh (two-gate version; a6_seg.sh original unchanged, running old segments still use the original). Only three differences from the original:
#   1) wait before a step no longer uses load average; use actual busy cores on the host (/proc/stat), threshold from conf/cpuhard (default 108); pack and sample steps do not wait for cores (scene building is controlled by the scheduler's scene-building gate).
#   2) after scene building and before the fixed chain, pass the "fixed-chain gate": after mkdir $A/state/gate/<host>/want/<segment>, only sleep until scheduler a6_sched2.sh creates go/<segment>, then continue; waiting does not use cores.
#   3) when pack/sample wait for a GPU slot, leave a marker at local ${PV_LOCAL_DIR:-/tmp}/a6_acqwait/<segment>; the scheduler uses it to control queue length. State files, done_ markers, end records, and exit codes are unchanged.
# Original description below. a6_seg.sh KEY (add605, driving): full pipeline for one new data segment. Copied from new20's n20_seg.sh + n20_stage.sh (originals unchanged) and merged into one file.
#  Scene building (pack->sample) -> fixed chain (chain->cams169->tail->fix1->newgate->prep13) -> DeepSeek fix (detfix->dd, TAG _a6) -> first four steps + new nine steps (final chain run_chain_v4.sh, Qwen via VLM_EP, including no-tree-species-change control 14_tcnots). Rendering is done separately by render_a6.sh.
#  A6_PHASE=sample: exit after scene building only (exit code 8), for "run scene building first". Exit codes: 0 whole pipeline succeeded; 7 stopped by STOP/STOP_DS (not a failure); 8 sample phase complete; other = failure.
#  Changes from the new20 version (verified):
#   - GPU table read per host from $A/conf/gpus.<host>; GPU slots and ask slots locks in local /tmp (shared-disk flock does not work across hosts); slots per GPU conf/slots (default 4).
#   - before start: if the shared directory already has old artifacts for this segment not created by this pipeline -> refuse to run (do not overwrite old artifacts).
#   - fix1 cannot read steps.tsv = failure (previously treated as skip); fix1/newgate/newgate_tail nonzero = failure (previously not checked).
#   - detfix removes trailing "; true": nonzero = segment failure.
#   - dd requires exit code 0 and scene_final newer than this run's start (previously only checked file existence).
#   - each step marks done_ only when exit code 0 and acceptance passes; before retry move that step's old output to $W/_trash; fix1/detfix with no output = failure; re-check GPU memory after acquiring a GPU slot.
#   - scene building uses a6_sample.sh (detect empty DeepSeek response + 3 backoff retries; still empty = failure).
#   - post stage: segments already chain_done are not rerun (retry only failed segments; rerunning will not overwrite rendered results by changing tree species).
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/sb_v36/env_sb.sh
source $P/code/r_v37/add605_v41/a6_env.sh
# seg5 = seg4 + fixed chain uses chain77_p13.sh (wait before each chain step uses actual busy cores < conf/chaincpu.<host>)
# seg6 (driving CPU evaluation) = seg5 + ground lane uses code/lanes_noad_cut (= lanes_cut, only the candidate AD record ad_chk_ds is no longer computed and writes empty fields; this record only goes into lane.json and does not affect candidate selection). Implementation: G2L_CUT=0 + preset G2L_ORIG (asm overwrites G2L_ORIG only when G2L_CUT=1), token wrapper as before exec G2L_ORIG.
export A6_HS=$HS A6_CONF=$A/conf
now() { date +%m-%d_%H:%M:%S; }
K=$1; S=$A; C=$P/code/r_v37/scr13; W=$S/seg/$K; GS="${PV_LOCAL_DIR:-/tmp}/a6_gslot"; mkdir -p $W "$GS"; export S13SB=$W/sb; mkdir -p $S13SB
grep -qx "$K" $A/list_all.txt || { echo "not in list: $K"; exit 2; }
export S13_GW=$(a6conf s13_gw ${V2B_QWEN_BASE})   # read conf/s13_gw
GPY=${PV_PY_GEOMCHK:-python}; LOG=$S/steps.$HS.tsv; TAG=_a6; ARM=PHYSAI_DSF_A6
gsel() { a6gpus; }
[ -n "$(gsel)" ] || { echo "no GPUs: set PV_GPUS or conf/gpus"; exit 2; }
export S13_GPUS=$(gsel)
pick() { S13_GPUS=$(gsel) A6_MINFREE=$(a6conf minfree 26000) $GPY $CA/gpu_pick_a6.py ${1:-15000}; }
# actual busy cores on the host (two /proc/stat samples; everything except idle+iowait counts as busy)
cpuused() { local a b i ta=0 tb=0; a=($(head -1 /proc/stat)); sleep ${1:-2}; b=($(head -1 /proc/stat)); for i in 1 2 3 4 5 6 7 8; do ta=$((ta+a[i])); tb=$((tb+b[i])); done
  local tot=$((tb-ta)) idle=$(( b[4]+b[5]-a[4]-a[5] )); [ $tot -gt 0 ] || tot=1; echo $(( (tot-idle)*$(nproc)/tot )); }
lw() { while [ "$(cpuused 2)" -ge "$(a6conf cpuhard 108)" ]; do sleep $((20 + RANDOM % 20)); done; }
AW=${PV_LOCAL_DIR:-/tmp}/a6_acqwait; mkdir -p $AW; AWON=0
fail() { echo -e "$K\tFAIL\t$(now)\t$1\t$HS" >> $S/seg_done.txt; echo "$(now) FAIL $1" >> $W/status; exit 1; }
stopped() { echo "$(now) stopped before $1" >> $W/status; exit 7; }
# GPU: acq NEED_MB -> pick GPU, take that GPU's slot (local /tmp flock, conf/slots slots per GPU); after getting the slot, re-check actual free GPU memory (take slot then check memory); if insufficient release slot and repick. Result in $G; rel releases the slot.
GFD=""; G=""
acq() { local need=$1 ns thr fr j; [ $AWON = 1 ] && mkdir -p $AW/$K; while :; do G=$(pick $need); ns=$(a6conf slots 5); thr=$(a6conf minfree 26000); [ $need -gt $thr ] && thr=$need
    for j in $(seq $ns); do exec {GFD}>"$GS/g$G.$j"; if flock -n $GFD; then
        fr=$(nvidia-smi -i $G --query-gpu=memory.free --format=csv,noheader,nounits | tr -d " "); [ "${fr:-0}" -ge $thr ] && { [ -d $AW/$K ] && rmdir $AW/$K; return 0; }
        flock -u $GFD; exec {GFD}>&-; GFD=""; break; fi; exec {GFD}>&-; GFD=""; done
    sleep $((15 + RANDOM % 20)); done; }
rel() { [ -n "$GFD" ] && { flock -u $GFD; exec {GFD}>&-; GFD=""; }; }
# run NAME GPU CMD...: run one step. OLD="path..." = old outputs of this step; move them into $W/_trash before start (files left by a previous failed retry must not pass as current);
#   CHK='command' = acceptance after the run; mark done_ only when exit code is 0 and acceptance passes.
run() { local n=$1 g=$2; shift 2; [ -e $W/done_$n ] && { OLD=""; CHK=""; return 0; }; [ -e $S/STOP ] && { rel; stopped $n; }; [ $n = pack -o $n = sample ] || lw
  export S13_GPUS=$(gsel); export D77_GPUS=$S13_GPUS GPU_ALLOW=$S13_GPUS; local o
  for o in ${OLD:-}; do [ -e $o ] && { mkdir -p $W/_trash/$n.$$; mv $o $W/_trash/$n.$$/$(basename $o).$(date +%s%N); }; done
  touch $W/stamp_$n; sleep 1.1; echo "$(now) start $n gpu=$g" >> $W/status; python3 $C/run13.py $LOG $K $n $g -- "$@"; local rc=$?
  if [ $rc = 0 ] && [ -n "${CHK:-}" ]; then eval "$CHK" || rc=97; fi
  echo "$(now) end $n rc=$rc$([ $rc = 97 ] && echo ' (exit code 0 but acceptance failed)')" >> $W/status; OLD=""; CHK=""
  [ $rc = 0 ] && touch $W/done_$n; return $rc; }
# grun NAME NEED_MB 'CMD (write GPU number as @G@)': steps needing a GPU = acq -> run -> rel
grun() { local n=$1 need=$2 cmd=$3; [ -e $W/done_$n ] && { OLD=""; CHK=""; return 0; }; lw; acq $need; run $n $G bash -c "${cmd//@G@/$G}"; local rc=$?; rel; return $rc; }
newer() { [ -s "$1" ] && [ "$1" -nt "$2" ]; }
HR=$H; PACK=$T/ds/packs/runs/src-a/$K
# 0 do not overwrite old artifacts: on first entry for this segment, its artifacts must not already exist in the shared directory
if [ ! -e $W/begun ]; then
  for d in $HR/PHYSAI_S13_A9/$K $HR/PHYSAI_S13_E/$K $P/r_v37/rec/$K$TAG $T/ds/out/$ARM/$K $OA/final/$K $OA/state/$K; do
    [ -e $d ] && { echo "$(now) PREEXIST $d" >> $W/status; fail preexist; }; done
  touch $W/begun; fi
echo "$(now) begin $HS phase=${A6_PHASE:-full}" >> $W/status
# fixed-chain gate marker directory (shared disk, mkdir atomic); move old markers left by the previous run away first; retried segments must pass the gate again
GATE=$A/state/gate/$HS; mkdir -p $GATE/want $GATE/go $A/_trash/gate
for d in $GATE/want/$K $GATE/go/$K; do [ -e $d ] && mv $d $A/_trash/gate/$K.$(basename $(dirname $d)).$(date +%s%N); done
[ -d $AW/$K ] && rmdir $AW/$K
AWON=1
# 1 pack
[ -e $PACK/inputs_manifest.txt -a -e $PACK/std/prompt_std1.txt -a -e $PACK/work/points.npz ] && touch $W/done_pack
CHK='[ -e $PACK/inputs_manifest.txt -a -e $PACK/std/prompt_std1.txt -a -e $PACK/work/points.npz ]' grun pack 20000 "timeout 1800 bash $T/ds/mk_pack.sh $K @G@ > $W/pack.log 2>&1" || fail pack
# 2 sample (DeepSeek flash scene building)
if [ ! -e $W/done_sample ]; then
  [ -e $S/STOP_DS ] && stopped sample_STOP_DS; [ -e $S/STOP_SAMPLE ] && stopped sample_STOP_SAMPLE
  CHK='tail -1 $W/sample.out | grep -q "^SAMPLE_DONE" && [ -s $T/ds/out/$ARM/$K/final/scene.json ]' grun sample 20000 "A6_LEAK_HARD=$(a6conf leak_hard 1) bash $CA/a6_sample.sh $K @G@ > $W/sample.out 2>&1" || fail sample
  echo -e "$K\tSAMPLE_DONE\t$(now)\t\t$HS" >> $S/seg_done.txt
fi
AWON=0
[ "${A6_PHASE:-full}" = sample ] && exit 8
# fixed-chain gate: wait for scheduler release (go/<segment>). Only sleep, does not use cores. On STOP exit as "stopped" (exit code 7; scheduler puts it back).
if [ "$(cat $OA/state/$K 2>&-)" != chain_done ]; then
  mkdir -p $GATE/want/$K; echo "$(now) wait gate" >> $W/status
  while [ ! -e $GATE/go/$K ]; do [ -e $S/STOP ] && { mv $GATE/want/$K $A/_trash/gate/$K.want.$(date +%s%N); stopped gate; }; sleep $((8 + RANDOM % 8)); done
  mv $GATE/want/$K $A/_trash/gate/$K.want.$(date +%s%N); echo "$(now) go gate" >> $W/status
fi
# image questions: fixed chain and dd both use the VLM_EP gateway (gateway limits in-flight to <=8)
HR=$H; k=${K#physai_}
export SB_ASK_EP=$S13_GW/$K/c_other/v1/chat/completions RO_EP=$S13_GW/$K/c_other/v1/chat/completions
export SB_DSARM=$ARM D77_RN=PHYSAI_S13 R9=PHYSAI_S13_A9 D77_CACHE=1 D77_SKIP=1 D77_ASKPAR=1 D77_CACHE_DIR=$S13SB/detcache ASKROOT=$S13SB/ask D77_ASKLOG=$S13SB/ask_log \
  D77_REVIEWQ=$S13SB/REVIEW_QUEUE.tsv D77_ASK_LOCKDIR="${PV_LOCAL_DIR:-/tmp}/a6_askslots" D77_ASK_SLOTS=8 D77_WETDIR=$S13SB/ask/wet \
  G2L_CUT=0 G2L_ORIG=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes_noad_cut/GROUND2_LANE_physai.sh G2L_TOK=1 G2L_TOKENS=$(a6conf g2l 4) G2L_LANE_TO=$(a6conf lane_to 14400) R_DEFER=1 R26_ON=1 H3_TJ=0 H3_CR=0 H3_RB=0 H3_VR=0 GPU_ALLOW=$S13_GPUS D77_GPUS=$S13_GPUS
mkdir -p $D77_WETDIR "${PV_LOCAL_DIR:-/tmp}/a6_askslots"
# [seg8] move the 16:9 camera before the fixed chain (the 6 in-chain image questions read it); mk_cams169 only reads raw/<K>/meta0.json, cams.json, and original video frames; does not depend on fixed-chain artifacts
run cams169 - bash -c "[ -s $P/aspect169/$K/cams169.json ] || OMP_NUM_THREADS=2 ${PV_PY_MAIN:-python} $P/code/aspect169/mk_cams169.py $K > $W/cams169.log 2>&1; [ -s $P/aspect169/$K/cams169.json ]" || fail cams169
# 3 fixed chain
# the fixed chain uses a GPU briefly for internal rendering only and does not hold a GPU slot; success only when exit code is 0 and A9 cur.txt and final were newly written by this run (chain77 also exits 0 when stopped by a STOP file, so files must be checked)
G=$(pick); OLD="$HR/PHYSAI_S13_A9/$K" CHK='newer $HR/PHYSAI_S13_A9/$K/cur.txt $W/stamp_chain && newer $HR/PHYSAI_S13_A9/$K/final/scene.json $W/stamp_chain' run chain $G bash -c "bash $C/d77c/chain77_p13.sh $K $G > $W/chain.out 2>&1" || fail chain
# [seg8] execution counts for the 6 questions (read-only, does not affect exit code)
python3 $CA/seg8/a6_askcount.py $K $ASKROOT $D77_ASKLOG $W > $W/ask6.out 2>&1 0<&- || true
# 4 16:9 camera
run cams169 - bash -c "[ -s $P/aspect169/$K/cams169.json ] || OMP_NUM_THREADS=2 ${PV_PY_MAIN:-python} $P/code/aspect169/mk_cams169.py $K > $W/cams169.log 2>&1; [ -s $P/aspect169/$K/cams169.json ]" || fail cams169
# 5 chain tail to entry
OLD="$HR/PHYSAI_S13_E/$K" CHK='newer $HR/PHYSAI_S13_E/$K/final/scene.json $W/stamp_tail' grun tail 15000 "bash $C/tail13_p21.sh $K @G@ > $W/tail.out 2>&1" || fail tail
CUR=$HR/PHYSAI_S13_E/$K/final/scene.json; [ -s $CUR ] || fail tail_nofinal
# 6 fix1: rerun r / lane / ed in tail if they did not complete; cannot read steps.tsv = failure
TS=$S13SB/w/PHYSAI_S13_E/$K/steps.tsv
if [ ! -e $W/done_fix1 ]; then
  [ -s $TS ] || fail fix1_nosteps
  if grep -qP "\t(r|lane|ed)\t[0-9]+s\tnone" $TS; then OLD="$W/fix1" CHK='newer $W/fix1/scene.json $W/stamp_fix1' grun fix1 8000 "bash $C/fix13.sh $K @G@ $CUR $W/fix1" || fail fix1
    CUR=$W/fix1/scene.json
  else echo -e "$K\tfix1\t$(now)\t-\t0\t0\t-\t0\t0\t0\t-\tskip_all_ok" >> $LOG; touch $W/done_fix1; fi
else [ -s $W/fix1/scene.json ] && CUR=$W/fix1/scene.json; fi
# 7 new road surface gate
OLD="$W/newgate.json" CHK='newer $W/newgate.json $W/stamp_newgate' run newgate - $GPY -W ignore $C/ng13.py $K $W/newgate.json || fail newgate
[ -s $W/newgate.json ] || fail newgate_nojson
if grep -q '"new": "PASS"' $W/newgate.json; then
  CAND=$(python3 -c "import json;print(json.load(open('$W/newgate.json'))['cand_path'])") || fail newgate_cand; [ -n "$CAND" ] && [ -s "$CAND" ] || fail newgate_cand_missing
  OLD="$W/ngtail" CHK='newer $W/ngtail/final.json $W/stamp_newgate_tail' grun newgate_tail 8000 "bash $C/tail_rd13_p21.sh $K @G@ $CAND $W/ngtail > $W/ngtail.out 2>&1" || fail newgate_tail
  CUR=$W/ngtail/final.json
fi
echo "$CUR" > $W/entry_pre.txt
# 8 prep13
OLD="$W/prep13" CHK='newer $W/prep13/entry.json $W/stamp_prep13' run prep13 - env TERRAIN=1 bash $C/prep_s13.sh $K $CUR $W/prep13 || fail prep13
[ -s $W/prep13/entry.json ] || fail prep13_noentry
# 9 DeepSeek fix
peak() { [ "${PV_OFFPEAK_WAIT:-0}" = 1 ] && [ -n "${PV_PEAK_HOURS:-}" ] || return 1; local d=$(${PV_OFFPEAK_TZ:+env TZ=$PV_OFFPEAK_TZ} date +%u) h=$(${PV_OFFPEAK_TZ:+env TZ=$PV_OFFPEAK_TZ} date +%H) w; h=$((10#$h)); [ $d -le 5 ] || return 1; for w in ${PV_PEAK_HOURS//,/ }; do [ $h -ge $((10#${w%-*})) ] && [ $h -lt $((10#${w#*-})) ] && return 0; done; return 1; }   # PV_PEAK_HOURS e.g. START-END,START-END (local hours, weekdays)
# mandatory 605 segments (batch/B*) do not wait at peak (when conf/NO_PEAK_WAIT exists); extra-run segments (X*) keep waiting
{ [ -e $A/conf/NO_PEAK_WAIT ] && cat $A/batch/B*.txt | grep -qx "$K"; } || while peak; do sleep 120; done
FN=$P/r_v37/rec/$K$TAG/scene_final.json
if [ ! -e $W/done_dd ]; then
  [ -e $S/STOP_DS ] && stopped dd_STOP_DS
  E=$W/prep13/entry.json
  if [ -e $P/r_v37/b4/USE_DETFIX ]; then
    OLD="$W/detfix" CHK='newer $W/detfix/out.json $W/stamp_detfix' grun detfix 8000 "VLM_EP2=$S13_GW/$K/d_dd/v1/chat/completions VLM_MODEL=qwen3.8 VLM_PAR=2 timeout 3600 $GPY -W ignore $P/code/r_v37/v13x/detfix13.py $K $E $W/detfix/out.json $W/detfix/rec @G@ > $W/detfix.log 2>&1" || fail detfix
    E=$W/detfix/out.json; fi
  # dd: exit code 0 and scene_final newly written by this run; move the old rec directory (left by the previous failure) away first
  OLD="$P/r_v37/rec/$K$TAG" CHK='newer $FN $W/stamp_dd' grun dd 15000 "bash $C/seg13_cg.sh $K @G@ $TAG $E > $W/dd.out 2>&1" || fail dd
  echo -e "$K\tDD_DONE\t$(now)\t\t$HS" >> $S/seg_done.txt; echo "$(now) DD_DONE" >> $W/status
fi
[ -s $FN ] || fail dd_nofinal
# 10 first four steps + new nine steps (final chain). Segments already chain_done are not rerun.
mkdir -p $OA/lists; [ -s $OA/VLM_EP ] || fail post_no_VLM_EP
if [ "$(cat $OA/state/$K 2>&-)" != chain_done ]; then
  [ -e $S/STOP ] && stopped post; lw
  echo "$K $FN" > $OA/lists/$K.txt; t0=$(date +%s); echo "$(now) start post" >> $W/status
  QWEN_LOCK="${PV_LOCAL_DIR:-/tmp}/a6_qwen.lock" QSLOT=$((RANDOM % $(a6conf qslots 2))) META=0 bash $F4/run_chain_v4.sh $OA/lists/$K.txt $OA 1 > $W/post.out 2>&1 0<&-; rc=$?
  echo -e "$K\tpost\t$(( $(date +%s)-t0 ))\trc=$rc\t$(cat $OA/state/$K 2>&-)\t$HS" >> $S/post_times.tsv; echo "$(now) end post rc=$rc" >> $W/status
  [ $rc = 0 ] && [ "$(cat $OA/state/$K 2>&-)" = chain_done ] || fail post
fi
echo -e "$K\tPOST_DONE\t$(now)\t\t$HS" >> $S/seg_done.txt; echo "$(now) POST_DONE" >> $W/status; exit 0
