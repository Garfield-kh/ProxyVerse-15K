#!/bin/bash
# [v3 r2: copy of asm2h_v15_physai_v2.sh: GATE_PY -> gate_physai_v3.py (adds the FACADE_SOLID whole-layer rule), no device-path redirects] [v2: copy of asm2h_v15_physai.sh, only GATE_PY -> gate_physai_v2.py (whole-layer absolute)] [physai pilot copy of g4/g24/asm2h_v15.sh: only the LOUD.tsv / chain_RUN.tsv paths -> physai_pilot (no shared file is appended); chain logic unchanged]
# v15 (FREEZE6-2): = v14 + review VETO BLD also applies to BLD_RB2* lanes (BLD_RB2k = BLDKEEP)
#   + NO-VERDICT guard: a gate call that leaves no readable verdict (gate process died / OOM / file missing) -> LOUD row + one retry;
#     still none -> the key aborts FAIL_LOUD (never NOOP/OUT). Lane-internal retries (lane writes LOUD_RETRY) are copied to LOUD.tsv (non-fatal).
# v14 (FREEZE6): = v13 + NON-BLOCKING building LOUD after the BLD_RB2 stage (LOUD only, human review queue, never reject):
#   gate_ds/bld_loud.py KEY IN CAND -> FP_MISSING (no public footprint) / BLD_LOST (bldlost frac > gold p90) / BLD_COVDROP (LiDAR bld cov drop > 0.25);
#   each LOUD line -> ${LOUD_NB_TSV:-g4/full/LOUD.tsv} + ${BLD_REVIEW_Q:-g4/full/REVIEW_QUEUE_BLD.tsv} + chain note "LOUD_NB[...]". Stage verdict / CUR unchanged.
#   gate wall time per call -> $R/gate_times.tsv (KEY RUN accdir secs host time; timing only, verdict untouched). asm log names: LOUD_FAIL asm2h_v15. Everything else identical to v13.
# v13: GATE_PY=accept_gt2n.py (GT2n on whole-layer stages GROUND2_LANE*/BLD_RB2/tree BEST lanes, GT2b+LOUD elsewhere, mode by stage dir);
#   verdict-read stderr -> $R/gate_read.err (no /dev redirect), gate LOUD lines appended to the chain note; mat_fp prebuilt once per key under flock before any lane;
#   VETO_TSV (key<TAB>GROUND|BLD|TREE<TAB>why): that stage is forced OUT (review veto) -- presentation runs only, never holdout.
# v12: a lane killed by timeout (rc 124, LANE_TO) aborts the key LOUD instead of a silent NOOP/OUT (GROUND2_LANE_v2 hit 1500 s under load: FZ 3711/7950, V64H2h 6 keys); default LANE_TO 3600
# v11: a lane that writes OUT/LOUD (e.g. GROUND2_LANE_v2: no gate verdict) aborts the key LOUD instead of a silent NOOP
# v10 (INTEGRATOR-2): GROUND_MODE=lane -> skip ground_mod; the base (2g / BASEMAP scene) goes straight into STAGES (first stage = GROUND2_LANE, which rebuilds the ground itself)
# v9 (INTEGRATOR-2): ground_mod_v4 (GUARD_ROOT/GSEL/GATE_PY env); token FP:LANE = gate every variant of variants.txt in order, take the first that passes (SMALLOBJ, GDEBRIS)
# v8 (INTEGRATOR-2): gate $GATE_PY (default GT1b accept_gt_gt1b.py); ground_mod_v3; BEST = first passing lane in PREFER_ORDER (names) when set
# INTEGRATOR-2 asm2h_v7.sh KEY RUN [BASEMAP] : DS 2h chain for one key, every layer a rebuilt module, LOUD on any missing input.
#  v7: ground_mod_v2 (mk_select pick first).  v6: ground = g4/g24/ground_mod_v4.sh (gguard-ordered GSYNC1 variants -> GCLIP -> RELAND v7 -> GT1 vs 2g base; GCLIP_REF=RELAND_REF=2g base)
#      no silent fallback: missing base / lane / candidate -> exit 2 + row in g4/g24/LOUD.tsv; ground fail -> explicit OUT row (base = 2g).
#  STAGES (after ground): LANE | LANE@k1,k2 | BEST:L1,L2 (PREFER=name taken when it passes).  GATE=gt1 per stage vs previous.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; GPY=${PV_PY_GEOMCHK:-python}
# physai: dataset dispatch for the ground lane + count-gate fallback when the frozen gate gives no verdict (no official map)
export PHYSAI_INNER_GATE=${GATE_PY:-$D/g4/bldkeep/gate_bldmiss.py}; export GATE_PY=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/gate_physai_v3.py
STAGES="$(echo " $STAGES " | sed -e "s# ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full/lanes_thr/GROUND2_LANE_v6gv.sh # ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes/GROUND2_LANE_physai.sh #" -e "s# ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/groundveh/bldlb3/BLD_RB2k.sh # ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes/BLD_RB2k_physai.sh #" -e "s#^ ##; s# \$##")"   # the line had a NUL byte (sed error -> STAGES empty -> A 2h would run no stage); + physai buildings lane (D77 n/a w/o official map)
if [ "$G2L_TOK" = 1 ]; then STAGES="${STAGES//physai_pilot\/code\/lanes\/GROUND2_LANE_physai.sh/physai_pilot\/code\/lanes_tok\/GROUND2_LANE_physai.sh}"; export LANE_TO=${G2L_LANE_TO:-7200}; fi   # queue timeout can be adjusted by the segment script via G2L_LANE_TO
if [ "$G2L_CUT" = 1 ]; then if [ "$G2L_TOK" = 1 ]; then export G2L_ORIG=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes_cut/GROUND2_LANE_physai.sh; else STAGES="${STAGES//physai_pilot\/code\/lanes\/GROUND2_LANE_physai.sh/physai_pilot\/code\/lanes_cut\/GROUND2_LANE_physai.sh}"; fi; fi
K=$1; RUN=$2; BM=${3:-$D/g4/g22/map_2gF.txt}; R=$H/ds/runs/$RUN/$K; mkdir -p $R/final $D/g4/g24; CT=$R/chain.tsv; [ -f $CT ] && mv $CT $CT.old_$(date +%H%M%S); : > $CT
loud() { echo "LOUD_FAIL asm2h_v15 $K $RUN: $*" >&2; echo -e "$K\t$RUN\t$*" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/LOUD_asm.tsv; echo -e "X\tLOUD\t-\tFAIL\t$*" >> $CT; exit 2; }
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 NUMPY_MADVISE_HUGEPAGE=0 GATE_PAR=${GATE_PAR:-3} CUDA_VISIBLE_DEVICES=
# ds_trial: GROUND2_LANE bursts (24 candidates x full gate stack): GATE_PAR 3, <=2 keys per node in this step, no new one at load>=85. flock slot held by fd 9 (freed on exit).
G2L=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/g2_slots
g2_acquire() { mkdir -p $G2L; while true; do if awk '{exit !($1<85)}' /proc/loadavg; then for s in 1 2; do exec 9>$G2L/$(hostname | cut -c1-40).$s; flock -n 9 && return 0; exec 9>&-; done; fi; sleep 30; done; }
g2_release() { exec 9>&-; }
[ -f "$BM" ] || loud "basemap missing $BM"
B2G=$(grep "^$K " $BM | awk '{print $2}' | { if [ -n "${PV_PATH_ALIAS:-}" ]; then sed "s#$PV_PATH_ALIAS#${PV_PATH_ALIAS_TO:-}#"; else cat; fi; }); [ -n "$B2G" ] && [ -f "$B2G" ] || loud "2g base missing for $K in $BM ($B2G)"
export GCLIP_REF=$B2G RELAND_REF=$B2G
mkdir -p $D/g4/gate_ds/locks; flock $D/g4/gate_ds/locks/mat_$K.lock bash $D/g4/gate_ds/mk_mat_gt2b.sh $K $B2G > $R/mat_prebuild.log 2>&1 0<&-; [ -s $D/g4/gate_ds/mat_fp/$K/mat/start/ZONE_FOOTPRINTS.txt ] || loud "mat_fp prebuild failed for $K (see $R/mat_prebuild.log)"
veto() { [ -n "$VETO_TSV" ] && awk -F"\t" -v k=$K -v l=$1 '$1==k&&$2==l{f=1}END{exit !f}' $VETO_TSV; }
lpath() { [ -f "$1" ] && echo $1 || echo $H/ds/lanes/$1.sh; }
for T in $STAGES; do if [ "${T:0:5}" = BEST: ]; then for L in $(echo ${T:5} | tr , ' '); do [ -f "$(lpath $L)" ] || loud "lane missing $L"; done
  else L=${T#FP:}; L=${L%%@*}; [ -f "$(lpath $L)" ] || loud "lane missing $L"; fi; done
if [ -n "$START" ]; then SC=$(grep "^$K " $START | awk '{print $2}'); [ -n "$SC" ] && [ -f "$SC" ] || loud "START set but no scene for $K in $START"
  CUR=$SC; echo -e "0\tSTART\t-\tIN\tresume from $CUR (${START_NOTE:-})" >> $CT
elif [ "$GROUND_MODE" = lane ]; then CUR=$B2G; echo -e "0\tBASE\t-\tIN\tGROUND_MODE=lane: base = $(basename $BM) scene; ground rebuilt by the first stage" >> $CT
elif echo " $GROUND_EXCL " | grep -q " $K "; then CUR=$B2G; echo -e "0\tGROUND\t-\tOUT\texcluded by GROUND_EXCL; base = 2g" >> $CT
else GO=$R/s0_ground; bash $D/g4/g24/ground_mod_v4.sh $K $B2G $GO > $R/ground_mod.out 2>&1 0<&-; rc=$?
  [ $rc = 2 ] && loud "ground_mod input missing: $(tail -1 $R/ground_mod.out)"
  if [ $rc = 0 ] && [ -f "$(cat $GO/PICK)" ]; then CUR=$(cat $GO/PICK); echo -e "0\tGROUND\t$(cut -f1,2 $GO/PICK.line | tr '\t' /)\tIN\tground_mod GT1 PASS vs 2g" >> $CT
  else CUR=$B2G; echo -e "0\tGROUND\t-\tOUT\tground_mod: no candidate passed GT1 (see $GO/PICK.tsv); base = 2g (explicit)" >> $CT; fi; fi
gate1() { local t0=$(date +%s)
  if [ "${GATE:-gt1}" = gt1 ]; then ( cd $H/ds; $GPY ${GATE_PY:-$D/g4/gate_rl/accept_gt_gt1b.py} $K $1 $2 $3 --ground > $3.log 2>&1 0<&- ); VJ=$3/verdict_gt.json
  else ( cd $H/ds; $GPY accept.py $K $1 $2 $3 --ground > $3.log 2>&1 0<&- ); VJ=$3/verdict.json; fi
  echo -e "$K\t$RUN\t${3#$R/}\t$(( $(date +%s) - t0 ))\t$(hostname)\t$(date +%H:%M)" >> $R/gate_times.tsv
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));L=d.get('LOUD') or [];print(('PASS' if d['passed'] is True else 'FAIL '+';'.join(map(str,d.get('reasons',[])))[:200])+(' LOUD['+';'.join(L)[:160]+']' if L else ''))" $VJ 2>>$R/gate_read.err || { echo "LOUD gate no verdict $VJ" >&2; echo "NOVERDICT"; }; }
gate() { local r=$(gate1 "$@"); [ "$r" != NOVERDICT ] && { echo "$r"; return 0; }
  echo -e "$K\t$RUN\tLOUD gate no verdict (retry 1) ${3#$R/}\t$(date +%m-%d_%H:%M)" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/LOUD_asm.tsv
  [ -d $3 ] && mv $3 ${3}._noverdict_$(date +%H%M%S); r=$(gate1 "$@"); [ "$r" != NOVERDICT ] && { echo "$r LOUD[gate retried once: first call left no verdict]"; return 0; }
  echo "${3#$R/}" >> $R/NOVERDICT; echo "FAIL NOVERDICT after retry (LOUD)"; }
nvchk() { [ -s $R/NOVERDICT ] && loud "gate left no verdict after one retry: $(tr '\n' ' ' < $R/NOVERDICT)"
  for f in $R/s*_*/LOUD_RETRY; do [ -f "$f" ] && [ ! -f "$f.seen" ] && { echo -e "$K\t$RUN\tLOUD lane gate retry ${f#$R/}: $(head -c 200 $f | tr '\n' ' ')\t$(date +%m-%d_%H:%M)" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/LOUD_asm.tsv; touch $f.seen; }; done; return 0; }
BLN=""
bloud() { local o=$3/bld_loud; mkdir -p $o; $GPY $D/g4/gate_ds/bld_loud.py $K $1 $2 $o > $o/out.txt 2>$o/err.txt 0<&-
  local LT=${LOUD_NB_TSV:-$D/g4/full/LOUD.tsv} Q=${BLD_REVIEW_Q:-$D/g4/full/REVIEW_QUEUE_BLD.tsv} ts=$(date +%m-%d_%H:%M) n=0
  while IFS= read -r l; do n=$((n+1)); echo -e "$K\t$RUN\tBLD_RB2\tLOUD_NB\t${l#LOUD_NB $K }\t$ts" >> $LT; echo -e "$K\t$RUN\t${l#LOUD_NB $K }\t$2\t$ts" >> $Q; done < <(grep -s '^LOUD_NB' $o/out.txt)
  grep -qs '^BLD_LOUD_OK\|^LOUD_NB' $o/out.txt || { echo -e "$K\t$RUN\tBLD_RB2\tLOUD_NB\tbld_loud produced no result (see $o)\t$ts" >> $LT; n=$((n+1)); }
  [ $n -gt 0 ] && BLN=" LOUD_NB[$(grep -s '^LOUD_NB' $o/out.txt | sed "s/^LOUD_NB $K //" | cut -c1-60 | tr '\n' ';' | cut -c1-200)]"; return 0; }
runlane() { timeout ${LANE_TO:-3600} bash $1 $K $CUR $2 > $2/lane.out 2>&1 0<&-; echo $? > $2/RC
  local v=$(head -1 $2/variants.txt 2>>$R/asm_err.log); [ -z "$v" ] && [ ! -f $2/variants.txt ] && [ -f $2/scene.json ] && v=.
  [ -n "$v" ] && [ -f $2/$v/scene.json ] && readlink -f $2/$v/scene.json; }
i=0; bn=""
[ -f $R/NOVERDICT ] && mv $R/NOVERDICT $R/NOVERDICT.old_$(date +%H%M%S)
for T in $STAGES; do nvchk; i=$((i+1)); echo "$CUR" > $R/in_s${i}.txt
  if [ "${T:0:5}" = BEST: ] && veto TREE; then echo -e "$i\tBEST\t-\tOUT\tVETO TREE ($VETO_TSV)" >> $CT; continue; fi
  if [ "${T:0:5}" = BEST: ]; then best=""; bs=""; bn=""; note=""
    for L in $(echo ${T:5} | tr , ' '); do S=$(lpath $L); n=$(basename $L .sh); [ $n = LANE ] && n=$(basename $(dirname $L)); O=$R/s${i}_$n
      [ -d $O ] && mv $O $R/_old_s${i}_${n}_$(date +%H%M%S); mkdir -p $O; echo $n > $O/NAME
      ( c=$(runlane $S $O); [ -z "$c" ] && { echo "noop" > $O/RES; exit; }
        p=$(gate $c $CUR $O/acc); [ "${p:0:4}" = PASS ] || { echo "${p:0:80}" > $O/RES; exit; }
        sc=0; [ -n "$SCORECMD" ] && sc=$($SCORECMD $K $c 2>$O/score.err | tail -1); echo "$c" > $O/CAND; echo "pass(score=$sc)" > $O/RES; echo "$sc" > $O/SCORE ) &
    done; wait
    for L in $(echo ${T:5} | tr , " "); do n=$(basename $L .sh); [ $n = LANE ] && n=$(basename $(dirname $L)); [ "$(cat $R/s${i}_$n/RC 2>>$R/rc.err)" = 124 ] && loud "lane $n timeout ${LANE_TO:-3600}s"; done
    LL=$(echo ${T:5} | tr , ' '); if [ -n "$PREFER_ORDER" ]; then LL=$(for p in $(echo $PREFER_ORDER | tr , ' '); do for L in $LL; do n=$(basename $L .sh); [ $n = LANE ] && n=$(basename $(dirname $L)); [ "$n" = "$p" ] && echo $L; done; done); fi
    for L in $LL; do n=$(basename $L .sh); [ $n = LANE ] && n=$(basename $(dirname $L)); O=$R/s${i}_$n; note="$note $n:$(cat $O/RES 2>>$R/asm_err.log)"
      [ -f $O/CAND ] || continue; sc=$(cat $O/SCORE); c=$(cat $O/CAND)
      if [ -n "$PREFER_ORDER" ]; then [ -n "$best" ] && continue; best=$c; bs=$sc; bn=$n; continue; fi
      [ -n "$PREFER" ] && [ "$bn" = "$PREFER" ] && continue
      if [ -n "$PREFER" ] && [ "$n" = "$PREFER" ]; then best=$c; bs=$sc; bn=$n; continue; fi
      if [ -z "$best" ] || python3 -c "import sys;sys.exit(0 if float('$sc')<float('$bs') else 1)" 2>>$R/asm_err.log; then best=$c; bs=$sc; bn=$n; fi
    done
    if [ -n "$best" ]; then CUR=$best; echo -e "$i\tBEST\t$bn\tIN\twinner;$note" >> $CT; else echo -e "$i\tBEST\t-\tOUT\tnone passed, keep previous;$note" >> $CT; fi
    continue; fi
  if [ "${T:0:3}" = FP: ]; then L=${T:3}; L=${L%%@*}; N=$(basename $L .sh); S=$(lpath $L); O=$R/s${i}_$N; [ -d $O ] && mv $O $R/_old_s${i}_${N}_$(date +%H%M%S); mkdir -p $O
    timeout ${LANE_TO:-3600} bash $S $K $CUR $O > $O/lane.out 2>&1 0<&-; [ $? = 124 ] && loud "lane $N timeout ${LANE_TO:-3600}s"; got=""; note=""
    [ -f $O/LOUD ] && loud "lane $N: $(head -1 $O/LOUD)"
    VS=$(cat $O/variants.txt 2>>$R/asm_err.log); [ -z "$VS" ] && [ ! -f $O/variants.txt ] && [ -f $O/scene.json ] && VS=.
    for v in $VS; do c=$(readlink -f $O/$v/scene.json); [ -f "$c" ] || { note="$note $v:missing"; continue; }; p=$(gate $c $CUR $O/acc_$(echo $v | tr ./ __)); note="$note $v:${p:0:60}"; [ "${p:0:4}" = PASS ] && { got=$c; gv=$v; break; }; done
    if [ -n "$got" ]; then CUR=$got; echo -e "$i\t$N\t$gv\tIN\tfirst passing variant;$note" >> $CT; elif [ -z "$VS" ]; then echo -e "$i\t$N\t-\tNOOP\tlane made no change" >> $CT; else echo -e "$i\t$N\t-\tOUT\tno variant passed;$note" >> $CT; fi
    continue; fi
  L=${T%%@*}; N=$(basename $L .sh)
  case $N in BLD_RB2*) veto BLD && { echo -e "$i\t$N\t-\tOUT\tVETO BLD ($VETO_TSV)" >> $CT; continue; };; GROUND2_LANE*) veto GROUND && { echo -e "$i\t$N\t-\tOUT\tVETO GROUND ($VETO_TSV)" >> $CT; continue; };; esac
  if [ "$T" != "$L" ] && ! echo ",${T#*@}," | grep -q ",$K,"; then continue; fi
  S=$(lpath $L); O=$R/s${i}_$N; [ -d $O ] && mv $O $R/_old_s${i}_${N}_$(date +%H%M%S); mkdir -p $O
  [ "$G2L_TOK" = 1 ] || case $N in GROUND2_LANE*) g2_acquire;; esac
  c=$(runlane $S $O); [ "$(cat $O/RC)" = 124 ] && loud "lane $N timeout ${LANE_TO:-3600}s"; [ -f $O/LOUD ] && loud "lane $N: $(head -1 $O/LOUD)"
  [ "$G2L_TOK" = 1 ] || case $N in GROUND2_LANE*) g2_release;; esac
  [ -z "$c" ] && { echo -e "$i\t$N\t-\tNOOP\tlane made no change" >> $CT; continue; }
  p=$(gate $c $CUR $O/acc)
  case $N in BLD_RB2*) bloud $CUR $c $O;; esac
  if [ "${p:0:4}" = PASS ]; then CUR=$c; echo -e "$i\t$N\t$(basename $(dirname $c))\tIN\tgate(${GATE:-gt1}) vs prev $p$BLN" >> $CT
  else echo -e "$i\t$N\t$(basename $(dirname $c))\tOUT\t$p$BLN" >> $CT; fi; BLN=""
done
nvchk
[ -f "$CUR" ] || loud "final scene missing $CUR"
ln -sfn $CUR $R/final/scene.json
awk -v k=$K '{print k"\t"$0}' $CT >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/asm_$RUN.tsv
echo "ASM_DONE $K $(date +%H:%M)"
