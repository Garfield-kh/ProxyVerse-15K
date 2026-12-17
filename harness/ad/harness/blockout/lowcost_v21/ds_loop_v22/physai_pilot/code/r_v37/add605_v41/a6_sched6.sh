#!/bin/bash
# a6_sched6.sh = a6_sched5.sh plus a fixed-chain-only mode: when conf/chainonly=1 do not claim segments whose scene is not built, do not pre-build scenes, and stop claiming once the segments waiting at the gate >= conf/maxwait (default 4) (prevents piling up segments other hosts could run in front of this host's gate). Stop with STOP_SCHED6.<host>.
# a6_sched5.sh = a6_sched4.sh with: segment script path read from conf/segsh (default $CA/seg4/a6_seg2.sh, later segment script swaps only change conf, not the scheduler); stop with STOP_SCHED6.<host>; log name sched5.
# a6_sched4.sh = a6_sched3.sh with only three changes: segment script $CA/seg3/a6_seg2.sh; stop file STOP_SCHED6.<host>; log name sched4.
# a6_sched3.sh (two-gate version; a6_sched.sh and a6_sched2.sh unchanged). Uses segment script a6_seg2.sh. Stop: touch $A/STOP_SCHED6.<host> = no new segments, but keep releasing segments at the gate until all self-started segments finish, then exit.
#  changes: 1) after stop enter drain mode (previously segments at the gate waited forever once the loop exited) 2) a segment counts as in-chain as soon as go is created 3) skip any segment that still has a run marker on any host before claiming (prevents markers being moved during a scheduler handover) 4) clear a segment's GPU-slot wait marker when it ends.
#  scene-build gate (start new segment): machine actual cores in use < conf/cpumax_s (default 100) and free memory >= conf/minmem G (default 150) and running segments not yet scene-built < conf/maxs (default 60) and new segments waiting for a GPU slot (in local ${PV_LOCAL_DIR:-/tmp}/a6_acqwait and still running) < conf/sq (default 4).
#     actual concurrency is determined by GPU slots (conf/slots x number of GPUs) and free VRAM (conf/minfree); fixed-chain segments do not take scene-build slots.
#  fixed-chain gate (release segments waiting at the gate): machine actual cores in use < conf/cpumax (default 88) and free memory >= minmem and past-gate running segments < conf/maxchain (default 45) and time since last release >= conf/chaingap seconds (default 20); release in waiting order.
#     release = mkdir $A/state/gate/<host>/go/<segment>. Segments started by the old a6_seg.sh do not pass the gate, but count toward past-gate running segments once scene-built.
#  cores in use sampled from /proc/stat over 3 s (no load average); each round writes local ${PV_LOCAL_DIR:-/tmp}/a6_cpu.now and the scheduler log (one gate status line per minute). conf changes take effect next round.
#  this script no longer reads the old maxj and lmax configs.
# below is the original description. a6_sched.sh (add605 dispatch, one per host); approach copied from new20/n20_sched.sh (original unchanged), claiming and gates rewritten.
#  lists: $A/batch/B1.txt (50 segments) B2... (about 100 segments per batch) = the required 605 segments minus new20's 20; $A/batch/X*.txt = extra 392 segments, only considered when $A/EXTRA_OK exists. Never go outside the lists.
#  switches (all files under $A):
#    GO            without it no segment starts (touch to start).
#    release/Bn    touched after batch Bn is released. Rule one batch out, one batch checked, at most one batch ahead:
#                  Bn's fixed chain and later (the part that runs) starts when B(n-2) is released and B(n-1) has fully ended (every segment wrote end, success or failure counts as ended) and B(n-1) failure rate <= conf/failline (default 10%); B1 only needs GO.
#    scene building is by default only one batch ahead: when Bn can run, B(n+1) may scene-build only (no run). With the SAMPLE_AHEAD file present, all required-segment batches may pre-build.
#    GPU list conf/gpus.<host> is read before each GPU use: removing a GPU from the file = that GPU takes no new work and exits after its current job, no scheduler restart (except short renders inside the fixed chain).
#    STOP_SAMPLE   starts no new scene builds (scene-built segments continue as usual).
#    STOP          no new segments, running segments stop before their next step (does not kill processes). STOP_DS = do not enter the DeepSeek step. STOP_NEW.<host> = no new segments on this host only.
#  claim: mkdir $A/claim/c/<segment> (full) or $A/claim/s/<segment> (scene build only); mkdir is atomic and works on a shared disk across hosts. On segment end write $A/state/end/<segment> (exit code, stage, later-stage status).
#  failed segments are not rerun automatically; retry with a6_retry.sh (moves end and claim into _trash; completed steps have done_ markers and are not redone; later stages already chain_done are not rerun).
#  conf/max_claims: global cap on claimed segments (set 3 for a smoke test; move the file away to lift it).
#  concurrency: conf/maxj.<host> (max concurrent segments), conf/lmax (1-minute load cap, default 100); at most 1 segment started per 20 s. Config changes take effect next round, no restart needed.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/a6_env.sh
[ -n "$(a6gpus)" ] || { echo "no GPUs: set PV_GPUS or conf/gpus"; exit 2; }
T_START=$(date +%s); RUN=$A/state/run/$HS; mkdir -p $RUN $A/state/end $A/claim/c $A/claim/s $A/log $A/release $A/_trash $OA
[ -s $OA/VLM_EP ] || echo ${V2B_QWEN_BASE}/v1/chat/completions > $OA/VLM_EP
SL=$A/sched.$HS.log; echo "$(a6now) sched6 start pid $$ host=$HS gpus=$(a6gpus)" >> $SL
GATE=$A/state/gate/$HS; AW=${PV_LOCAL_DIR:-/tmp}/a6_acqwait; mkdir -p $GATE/want $GATE/go $AW $A/_trash/gate
cpuused() { local a b i ta=0 tb=0; a=($(head -1 /proc/stat)); sleep ${1:-3}; b=($(head -1 /proc/stat)); for i in 1 2 3 4 5 6 7 8; do ta=$((ta+a[i])); tb=$((tb+b[i])); done
  local tot=$((tb-ta)) idle=$(( b[4]+b[5]-a[4]-a[5] )); [ $tot -gt 0 ] || tot=1; echo $(( (tot-idle)*$(nproc)/tot )); }
# count local running segments: NS = not yet scene-built; NH = scene-built and not waiting at the gate (in the fixed chain or later); NW = waiting at the gate
count() { local k; NS=0; NH=0; NW=0; NA=0; for k in $(ls $AW 2>&-); do [ -e $RUN/$k ] && NA=$((NA+1)); done; local w=" $(ls $GATE/want 2>&- | tr '\n' ' ') " g=" $(ls $GATE/go 2>&- | tr '\n' ' ') "
  for k in $(ls $RUN); do if [ ! -e $A/seg/$k/done_sample ]; then NS=$((NS+1)); elif [[ "$g" == *" $k "* ]]; then NH=$((NH+1)); elif [[ "$w" == *" $k "* ]]; then NW=$((NW+1)); else NH=$((NH+1)); fi; done; }
# the segment that has waited longest at the gate (want dir by creation time); must still be running locally and not yet released
firstwait() { local k; for k in $(ls -tr $GATE/want 2>&-); do [ -e $RUN/$k ] || continue; [ -e $GATE/go/$k ] && continue; echo $k; return 0; done; return 1; }
one() { local K=$1 PH=$2; echo "$(a6now) $PH" > $RUN/$K
  A6_PHASE=$PH bash $(a6conf segsh $CA/seg6e/a6_seg2.sh) $K >> $A/log/$K.$PH.out 2>&1 0<&-; local rc=$?
  case $rc in
    8) echo "$(a6now) sample_done $K" >> $SL;;
    7) mkdir -p $A/_trash/claim_stopped; [ $PH = full ] && mv $A/claim/c/$K $A/_trash/claim_stopped/$K.c.$(date +%s); [ -e $A/seg/$K/done_sample ] || mv $A/claim/s/$K $A/_trash/claim_stopped/$K.s.$(date +%s);;
    *) echo "$(a6now) rc=$rc phase=$PH host=$HS last=$(tail -1 $A/seg/$K/status 2>&- | cut -c1-80) post=$(cat $OA/state/$K 2>&-)" > $A/state/end/$K.tmp && mv $A/state/end/$K.tmp $A/state/end/$K;;
  esac
  [ -d $AW/$K ] && rmdir $AW/$K
  mkdir -p $A/_trash/run; mv $RUN/$K $A/_trash/run/$K.$HS.$(date +%s); }
bsize() { awk 'NF' $1 | wc -l; }
bdone() { local n=0 k; for k in $(awk 'NF{print $1}' $1); do [ -e $A/state/end/$k ] && n=$((n+1)); done; echo $n; }
bfail() { local n=0 k; for k in $(awk 'NF{print $1}' $1); do [ -e $A/state/end/$k ] && ! grep -q "^[^ ]* rc=0 " $A/state/end/$k && n=$((n+1)); done; echo $n; }
peak() { [ "${PV_OFFPEAK_WAIT:-0}" = 1 ] && [ -n "${PV_PEAK_HOURS:-}" ] || return 1; local d=$(${PV_OFFPEAK_TZ:+env TZ=$PV_OFFPEAK_TZ} date +%u) h=$(${PV_OFFPEAK_TZ:+env TZ=$PV_OFFPEAK_TZ} date +%H) w; h=$((10#$h)); [ $d -le 5 ] || return 1; for w in ${PV_PEAK_HOURS//,/ }; do [ $h -ge $((10#${w%-*})) ] && [ $h -lt $((10#${w#*-})) ] && return 0; done; return 1; }   # PV_PEAK_HOURS e.g. START-END,START-END (local hours, weekdays)
alert() { echo "$(date '+%m-%d %H:%M') [sched $HS] $1" >> $A/ALERT.txt; echo "$(a6now) ALERT $1" >> $SL; }
# per-round self-check (check items 4 and 6): monitor heartbeat not updated for over 25 min -> STOP; shared disk or local /tmp space below the threshold -> STOP; local run marker present but process gone -> alert
selfcheck() { local hb=$A/patrol_heartbeat t=$(date +%s) k
  if [ -e $A/GO ] && [ ! -e $A/STOP ]; then
    if [ ! -e $hb ] && [ $((t - T_START)) -gt 1500 ] || { [ -e $hb ] && [ $((t - $(stat -c %Y $hb))) -gt 1500 ]; }; then echo "$(a6now) patrol heartbeat stale" >> $A/STOP; alert "patrol heartbeat not updated for over 25 min, STOP set"; fi
    local a=$(df -BG --output=avail $A | tail -1 | tr -dc 0-9) b=$(df -BG --output=avail ${PV_LOCAL_DIR:-/tmp} | tail -1 | tr -dc 0-9)
    if [ "${a:-0}" -lt $(a6conf mindisk_shared_gb 500) ] || [ "${b:-0}" -lt $(a6conf mindisk_tmp_gb 100) ]; then echo "$(a6now) disk low shared=${a}G tmp=${b}G" >> $A/STOP; alert "disk space low: shared disk has ${a}G left, /tmp on $HS has ${b}G left, STOP set"; fi
  fi
  for k in $(ls $RUN); do [ $((t - $(stat -c %Y $RUN/$k 2>&- || echo $t))) -gt 120 ] || continue; pgrep -f "a6_seg2?\.sh $k" > $RUN/../.pg.$HS 2>&1 || { sleep 5; [ -e $RUN/$k ] && [ ! -e $RUN/../.orph.$HS.$k ] && { touch $RUN/../.orph.$HS.$k; alert "segment $k still has its run marker but the process is gone (hung/killed), needs manual check"; }; }; done; }
batches() { ls $A/batch/B*.txt 2>&- | sort -V; [ -e $A/EXTRA_OK ] && ls $A/batch/X*.txt 2>&- | sort -V; }
# gate_ok i: whether batch i (1-based) in batches order may run
gate_ok() { local i=$1; shift; local arr=("$@"); [ $i -le 1 ] && return 0
  [ -e $A/NO_GATE ] && return 0   # checks run in parallel, no longer released batch by batch before running; $A/NO_GATE present = all batches run straight through in list order (required first, extra after). Removing NO_GATE restores the per-batch gate
  local prev=${arr[$((i-2))]}
  [ "$(bdone $prev)" -ge "$(bsize $prev)" ] || return 1                                   # previous batch fully ended (success or failure both write end; failures counted separately by bfail)
  awk -v f=$(bfail $prev) -v s=$(bsize $prev) -v l=$(a6conf failline 0.10) 'BEGIN{exit !(f<=l*s)}' || return 1   # previous batch failure rate over the line -> do not release the next batch (the monitor reports it)
  [ $i -le 2 ] && return 0
  [ -e $A/release/$(basename ${arr[$((i-3))]} .txt) ]; }
cap() { CO=$(a6conf chainonly 0); [ "$CO" = 1 ] && [ "$NW" -ge "$(a6conf maxwait 4)" ] && return 1; [ -e $A/STOP ] && return 1; [ -e $A/STOP_NEW.$HS ] && return 1; [ -e $A/GO ] || return 1
  [ $(( $(ls $A/claim/c | wc -l) + $(ls $A/claim/s | wc -l) )) -ge $(a6conf max_claims 99999) ] && return 1   # conf/max_claims: max total claimed segments (for smoke test / brake; rough c+s count, on the conservative side)
  [ "$U" -lt "$(a6conf cpumax_s 100)" ] && [ "$MEM" -ge "$(a6conf minmem 150)" ] && [ "$NS" -lt "$(a6conf maxs 60)" ] && [ "$NA" -lt "$(a6conf sq 4)" ]; }
# find the next segment: first one that can run fully, then one for scene build only. Output "KEY PHASE"
next() { local B=($(batches)) i=0 b k
  for b in "${B[@]}"; do i=$((i+1)); gate_ok $i "${B[@]}" || continue
    case $(basename $b) in X*) peak && continue;; esac   # do not claim extra segments at peak hours (their DeepSeek repair step waits at peak, claiming them just wastes slots)
    for k in $(awk 'NF{print $1}' $b); do [ -e $A/state/end/$k ] && continue; [ -e $A/claim/c/$k ] && continue
      [ -n "$(ls $A/state/run/*/$k 2>&-)" ] && continue   # still has a run marker (previous scheduler did not finish cleanup) -> do not claim this round
      [ "$CO" = 1 ] && [ ! -e $A/seg/$k/done_sample ] && continue
      if [ ! -e $A/seg/$k/done_sample ]; then [ -e $A/STOP_SAMPLE -o -e $A/STOP_DS ] && continue; mkdir $A/claim/s/$k 2>&- || continue; fi   # someone else is building its scene -> skip
      mkdir $A/claim/c/$k 2>&- || continue; echo "$k full"; return 0; done; done
  # pre-build scenes (scene build only, no run). Default strict rule: only one batch ahead - only the batch whose previous batch can already run (entered the fixed chain) may pre-build;
  #  with $A/SAMPLE_AHEAD present, all required-segment batches may pre-build. Extra segments (X*) never pre-build.
  [ "$CO" = 1 ] && return 1
  [ -e $A/STOP_DS -o -e $A/STOP_SAMPLE ] && return 1
  local pok=1; i=0
  for b in "${B[@]}"; do i=$((i+1)); case $(basename $b) in X*) continue;; esac
    if gate_ok $i "${B[@]}"; then pok=1; continue; fi
    if [ $pok = 1 ] || [ -e $A/SAMPLE_AHEAD ]; then
      for k in $(awk 'NF{print $1}' $b); do [ -e $A/state/end/$k ] && continue; [ -e $A/seg/$k/done_sample ] && continue
        mkdir $A/claim/s/$k 2>&- || continue; echo "$k sample"; return 0; done; fi
    pok=0; done
  return 1; }
DRAIN=0; LASTG=0; LASTSC=0; LASTLOG=0; U=999; MEM=0; NS=0; NH=0; NW=0; NA=0
while :; do
  if [ -e $A/STOP_SCHED6.$HS ]; then [ $DRAIN = 0 ] && { DRAIN=1; echo "$(a6now) sched6 STOP_SCHED6: no new segs, draining (still granting gate)" >> $SL; }; [ -z "$(jobs -rp)" ] && break; fi
  t=$(date +%s); if [ $((t-LASTSC)) -ge 60 ]; then selfcheck; LASTSC=$t; fi
  U=$(cpuused 3); MEM=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); count; t=$(date +%s); echo "$U $MEM $NS $NH $NW $t" > ${PV_LOCAL_DIR:-/tmp}/a6_cpu.now
  if [ $((t-LASTLOG)) -ge 60 ]; then echo "$(a6now) gate cores=$U mem=${MEM}G sampling=$NS inchain=$NH gatewait=$NW acqwait=$NA" >> $SL; LASTLOG=$t; fi
  # fixed-chain gate
  if [ ! -e $A/STOP ] && [ "$NW" -gt 0 ] && [ "$U" -lt "$(a6conf cpumax 88)" ] && [ "$MEM" -ge "$(a6conf minmem 150)" ] && [ "$NH" -lt "$(a6conf maxchain 45)" ] && [ $((t-LASTG)) -ge "$(a6conf chaingap 20)" ]; then
    if w=$(firstwait); then mkdir $GATE/go/$w 2>&- && { LASTG=$t; echo "$(a6now) gate_go $w cores=$U inchain=$NH" >> $SL; }; fi
  fi
  # scene-build gate
  if [ $DRAIN = 0 ] && cap; then
    if r=$(next); then set -- $r; one $1 $2 & echo "$(a6now) launch $1 $2" >> $SL; sleep $(a6conf launch_gap 20); continue; fi
  fi
  sleep 6
done
echo "$(a6now) sched6 loop exit (STOP_SCHED6, all own segs ended)" >> $SL; wait; echo "$(a6now) sched6 end" >> $SL
