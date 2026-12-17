#!/bin/bash
# cv2 keeps its own pool (getNumThreads = all cores of the machine) and ignores OMP_NUM_THREADS; numexpr too. Every process under this chain inherits these limits
export NUMPY_MADVISE_HUGEPAGE=0 OPENCV_FOR_THREADS_NUM=2 NUMEXPR_NUM_THREADS=2 NUMEXPR_MAX_THREADS=2 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
# r_v34 A9 phase + new stages, gate_r. usage: chain_r_a9.sh KEY GPU(ignored, gpu_pick 0-5). env R9 (run name, default PHYSAI_R_v34_A9). seed = A8 SHRUB_FILL if passed, else A7 final (same start as dev A9N).
# stages: env R_STAGES overrides. BLD_ENT falls back BLD_BLOCK then BLD_BLOCK2. resume: stages already in chain.tsv are skipped. stop: touch STOP_R_v34
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; H=$PP/../harness_gold_v3/ds/runs; cd $PP
K=$1; G=${2:-0}; R9=${R9:-PHYSAI_R_v34_B}; D=$H/$R9/$K; mkdir -p $D ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/r_v34; T0=$(date +%s)
tm() { echo -e "$K\t$1\t$2\t$(( $(date +%s) - T0 ))s\t$(date +%m-%d_%H:%M)" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/r_v34/times_a9.tsv; }
# lw (_p13): previously started the next step only when the 1-minute load average (including NFS D state) < V169_LMAX; now uses actual busy cores (/proc/stat over 2 seconds, logical CPU count convention, same as scheduler gate) < conf/chaincpu.<host> (or conf/chaincpu if absent); reread conf each round; if unreadable or not an integer in 50-120, fall back to the original load criterion; if sampling is abnormal, wait one round and resample. Wait sleep random seconds.
lw() { local m a b i ta tb tot id u n; n=$(grep -c "^cpu[0-9]" /proc/stat) || n=0
  while :; do m=$(cat "${A6_CONF:-/nonexist}/chaincpu.${A6_HS:-x}" 2>&- || cat "${A6_CONF:-/nonexist}/chaincpu" 2>&-) || m=""; m="${m%$'\n'}"; m="${m%$'\r'}"
    if [[ ! "$m" =~ ^([5-9][0-9]|1[01][0-9]|120)$ ]] || [ "$n" -le 0 ]; then awk -v m=${V169_LMAX:-85} '{exit !($1>m)}' /proc/loadavg || return 0; sleep 20; continue; fi
    a=($(head -1 /proc/stat)); sleep 2; b=($(head -1 /proc/stat)); ta=0; tb=0
    if [ ${#a[@]} -ge 9 ] && [ ${#b[@]} -ge 9 ]; then for i in 1 2 3 4 5 6 7 8; do ta=$((ta+a[i])); tb=$((tb+b[i])); done
      tot=$((tb-ta)); id=$((b[4]+b[5]-a[4]-a[5]))
      if [ $tot -gt 0 ] && [ $id -ge 0 ] && [ $id -le $tot ]; then u=$(( (tot-id)*n/tot )); [ $u -lt $m ] && return 0; fi; fi
    sleep $((10 + RANDOM % 21)); done; }
if [ ! -s $D/cur.txt ]; then
  for A in ${D77_RN:-PHYSAI_D77}_A8 PHYSAI_A8; do [ -d $H/$A/$K ] && break; done; A8=$H/$A/$K; A7=$H/${A/A8/A7}/$K
  # same start as the current best version: the SHRUB_FILL candidate unless it failed on err_c. A7 fallback lost the shrubs on 9 of 64 dev segments (err_c up to +0.30); veg_blob 133 is nus/waymo gold, physai gold max is 1914
  if [ -s $A8/SHRUB_FILL/lane/scene.json ] && ! grep -q '"err_c' $A8/SHRUB_FILL/gate/verdict.json; then echo $A8/SHRUB_FILL/lane/scene.json > $D/cur.txt; echo $A8/SHRUB_FILL/gate/raw_cand > $D/cur_raw.txt
  else F7=$(readlink -f $A7/final/scene.json); echo $F7 > $D/cur.txt; echo $(dirname $(dirname $F7))/gate/raw_cand > $D/cur_raw.txt; fi
fi
ST() { [ -e $PP/STOP_R_v34 ] && { tm STOPPED $1; exit 0; }; grep -qP "\t$1\t" $D/chain.tsv 2>/dev/null && return 0; lw; RUNB=$R9 GPU=$G bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run_stage_r77.sh $1 $K; }
ok() { grep -qP "\t$1\tPASS\t" $D/chain.tsv; }
base_phase() { for x in ${R_STAGES:-GHOST_VEH BRIDGE_GATE CM_WS2 CROWN_LIDAR ROAD45_v5 GROUND_INTERIOR4Z WALL_FILL FACADE_MASS FAR_CONSOLIDATE FAR_TERRAIN FACADE_MASS2 ROAD45_v10 WALL_FAR9 ROAD_CARR7 XSEC6 MARK_DEDUP BLD_ENT}; do ST $x; done
ok BLD_ENT || { ST BLD_BLOCK; ok BLD_BLOCK || ST BLD_BLOCK2; }; }
base_phase
# deferred fragment items: final check after the building stages (code/r_v34/final_bld.py). FAIL -> back to before WALL_FILL, redo without deferral (= version without those buildings). final_check.txt keeps the result across resumes.
if [ "$R_DEFER" = 1 ] && [ ! -s $D/final_check.txt ]; then
  r=$(python3 $PP/code/r_v34/final_step.py $D $K check | tail -n1); echo "$r" > $D/final_check.txt
  # r20: on FAIL, first do a local fix (fc_step; a 3.2 m^2 small block in n29b/n4fed caused the whole segment to be rejected; facets 1/23 -> 8/473); reject only if the fix fails
  case "$r" in FAIL*) f=$(python3 $PP/code/r_v34/fc_step.py $D $K | tail -n1); case "$f" in PASS*) echo "$f" > $D/final_check.txt;; *) echo "$r | $f" > $D/final_check.txt; python3 $PP/code/r_v34/final_step.py $D $K rollback; export R_DEFER=0; base_phase;; esac;; esac
elif [ "$R_DEFER" = 1 ]; then case "$(cat $D/final_check.txt)" in FAIL*) export R_DEFER=0; base_phase;; esac; fi
tm BASE done
# r26: all new chain-tail layers are triggered automatically; no segment list. Before an ASK layer, r26m/ask_hook.sh asks flash using the current scene. When R26_ON=0, only the old chain tail runs.
T_OLD="TREE_CHAIN CARVE CROWN_SHAPE PHANTOM SNOW_ROAD ROAD_SMOOTH SNOW_THICK SLAB_FIX SKY_FIX VEH_ZTRACK TRAJ_CONT TREE_SHAPE3 SIGNAL_ARM2"
T_NEW="WALL_TREE2 HEDGE_TALL ARM_LEVEL2 GANTRY BRIDGE3 BARE_A POLE_A LANE_LINE EGO_CLEAR SIGN_A SIGN_FIT2 VEG_FIX POLE_EGO VEG_FIX2 GANTRY_END2 BRIDGE_LIFT6 FENCE_A ROAD_NIGHT2 TREE_A CAT_COLOR SIGN_POST2 SIGN_VER BOARD_POLE"
[ "${H3_TJ:-0}" = 1 ] && T_OLD=${T_OLD/VEH_ZTRACK/TRACK_JOIN VEH_ZTRACK}
[ "${H3_CR:-0}" = 1 ] && T_NEW=${T_NEW/TREE_A/TREE_A CROWN_ROAD}
[ "${H3_RB:-0}" = 1 ] && T_NEW="$T_NEW ROAD_BLOCK"
[ "${H3_VR:-0}" = 1 ] && { T_NEW="$T_NEW VEH_ROAD2"; export R28_VROAD_CAND=1; }
[ "${R26_ON:-0}" = 1 ] && T_DEF="$T_OLD $T_NEW" || T_DEF="$T_OLD"
AH() { grep -qP "\t$1\t" $D/chain.tsv 2>/dev/null && return 0; case "$1" in BARE_A|POLE_A|SIGN_A|SIGN_VER|FENCE_A|TREE_A|LANE_LINE) bash $PP/code/r_v37/scr13/d77c/ask_hook77.sh $1 $K $D;; esac; }
for x in ${R_TAIL:-$T_DEF}; do AH $x; ST $x
  case $x in
    LANE_LINE) grep -qP "\tLANE_LINE_ADOPT\t" $D/chain.tsv || python3 $PP/r_v34/r22/ll_adopt.py $R9 $K >> $D/ll_adopt.log 2>&1 0<&-;;
    BARE_A) if grep -qP "\tBARE_A\tFAIL\t" $D/chain.tsv; then export BT_MAX=$(python3 -c "import json,os;d=json.load(open(os.environ.get('ASKROOT','$PP/r_v34/r26/ask')+'/bare/$K.json'));print(int(sum(v=='B' for v in d.values())*.8))"); ST BARE_A2; unset BT_MAX; fi;;
  esac
done
mkdir -p $D/final; ln -sfn $(cat $D/cur.txt) $D/final/scene.json; tm A9_DONE ok
# r13 block_det (slab_fix, gold 25 segments 0 hits): record only, do not judge; rc 3=hit 0=none 2=census error; does not change cur. Decide whether to judge after the fix is integrated.
${PV_PY_GEOMCHK:-python} -W ignore $PP/code/r_v34/slab_fix/block_det.py scene $R9 $K "$(cat $D/cur.txt)" > $D/block_det.json 2> $D/block_det.err 0<&-; bdrc=$?; tm BLOCK_DET rc=$bdrc
# r14: after the fix is integrated, chain-tail hit count must not increase (not required to be absolutely 0). Candidates are rejected in lane_SLAB_FIX by this rule; here record the absolute count; if it still increases at the chain tail, write LOUD.
python3 - "$D" "$K" "$PP" <<'BDP'
import json,sys
D,K,PP=sys.argv[1:4]
try: n1=json.load(open(D+'/block_det.json'))['n']
except Exception: n1=None
try: n0=json.load(open(D+'/SLAB_FIX/lane/block_cmp.json'))['n_pre']
except Exception: n0=n1
open(D+'/block_tail.tsv','w').write(f"{K}\t{n0}\t{n1}\n")
if n1 is None or (n0 is not None and n1>n0): open(PP+'/r_v37/scr13/d77c/BLOCK_LOUD.tsv','a').write(f"{K}\t{D}\t{n0}\t{n1}\n")
BDP
