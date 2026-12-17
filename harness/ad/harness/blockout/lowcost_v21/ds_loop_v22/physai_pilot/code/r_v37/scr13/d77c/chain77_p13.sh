#!/bin/bash
# [D77 speedup copy of full_d75/chain_r.sh: paths/run names changed to d77, D77_RN run name prefix (default PHYSAI_D77); switches D77_CACHE/D77_SKIP/D77_ASKPAR see gate_r77.py, ask_hook77.sh; layers, gates, thresholds, order unchanged; gate_r77 like the exam copy cuts off gold]
# [r_v34: chain_ho up to A8 (holdout = what 04 froze), then code/r_v34/chain_r_a9.sh with gate_r. A3..A8 run names unchanged ${D77_RN:-PHYSAI_D77}_*, gates there unchanged]
# [v169b: + A8 phase SHRUB_FILL -> GROUND_INTERIOR; eval/render/preshow on A8] V169 full A chain for one new 16:9 key. usage: chain_v169.sh KEY GPU   (GPU = card for errc gates / ab_eval / render on this host)
# order (= what PHYSAI_A..A7 ran on the pilot, in one pass, new run names ${D77_RN:-PHYSAI_D77}_*):
#   pre: a6/pts cache + night flag (tree carve)  ->  wait VT ok  ->  2g (v169/k2g_v169.sh, ${D77_RN:-PHYSAI_D77}_AH/AP)
#   -> 2h FREEZE7 chain with FACADE_SOLID_v1 after BLD_RB2k (= A2 gate v3 + A3 lane; asm2h_v15_physai_v3.sh, run ${D77_RN:-PHYSAI_D77}_A3)
#   -> A4 ROAD45_v3 (v169/a4_v169.sh, ${D77_RN:-PHYSAI_D77}_A4)
#   -> A5: VEH_v4b|VEH_v4 -> BLD_CM5|BLD_CM6 -> TREE_v5 -> GROUND_SKIRT -> TRAJ_BLD -> WALL_V7C            (${D77_RN:-PHYSAI_D77}_A5)
#   -> A6: RECLASS5|_C|_NV -> TREE_FILL6 -> COPLANAR|COPLANAR_K -> RECLASS6                                 (${D77_RN:-PHYSAI_D77}_A6)
#   -> A7: WALL_SOLID|WALL_SOLID_F -> BRIDGE -> PERSON_LAND -> TILT_V -> CM_FL                             (${D77_RN:-PHYSAI_D77}_A7)
#   -> ab_eval V169 + 16:9 cells (photo | A7, orbit) + preshow QA.   every stage gate = code/a5/gate_a5.py (unchanged).
# stop: touch STOP_R_v34 (checked between stages).  times -> logs/v169/times.tsv
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; D=$PP/..; H=$D/harness_gold_v3; C=$PP/code
K=$1; G=$2; s=${K#physai_}; GPY=${PV_PY_GEOMCHK:-python}; RPY=${PV_PY_RGBD:-python}
cd $PP; L=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/r_v34/$K; mkdir -p $L ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/r_v34; T0=$(date +%s)
tm() { echo -e "$K\t$1\t$2\t$(( $(date +%s) - T0 ))s\t$(hostname | cut -c1-30)\t$(date +%m-%d_%H:%M)" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/r_v34/times.tsv; }
stop() { [ -e $PP/STOP_R_v34 ] && { tm STOPPED "$1"; exit 0; }; }
# lw (_p13): previously started the next step only when the 1-minute load average (including NFS D state) < V169_LMAX; now uses actual busy cores (/proc/stat over 2 seconds, logical CPU count convention, same as scheduler gate) < conf/chaincpu.<host> (or conf/chaincpu if absent); reread conf each round; if unreadable or not an integer in 50-120, fall back to the original load criterion; if sampling is abnormal, wait one round and resample. Wait sleep random seconds.
lw() { local m a b i ta tb tot id u n; n=$(grep -c "^cpu[0-9]" /proc/stat) || n=0
  while :; do m=$(cat "${A6_CONF:-/nonexist}/chaincpu.${A6_HS:-x}" 2>&- || cat "${A6_CONF:-/nonexist}/chaincpu" 2>&-) || m=""; m="${m%$'\n'}"; m="${m%$'\r'}"
    if [[ ! "$m" =~ ^([5-9][0-9]|1[01][0-9]|120)$ ]] || [ "$n" -le 0 ]; then awk -v m=${V169_LMAX:-85} '{exit !($1>m)}' /proc/loadavg || return 0; sleep 20; continue; fi
    a=($(head -1 /proc/stat)); sleep 2; b=($(head -1 /proc/stat)); ta=0; tb=0
    if [ ${#a[@]} -ge 9 ] && [ ${#b[@]} -ge 9 ]; then for i in 1 2 3 4 5 6 7 8; do ta=$((ta+a[i])); tb=$((tb+b[i])); done
      tot=$((tb-ta)); id=$((b[4]+b[5]-a[4]-a[5]))
      if [ $tot -gt 0 ] && [ $id -ge 0 ] && [ $id -le $tot ]; then u=$(( (tot-id)*n/tot )); [ $u -lt $m ] && return 0; fi; fi
    sleep $((10 + RANDOM % 21)); done; }
# D77: when D77_FROM_A5=1 skip pre/2g/2h/A4; A5 starts from ${D77_RN}_A4/KEY/final/scene.json (for acceptance: old and new versions start from the same point)
if [ "${D77_FROM_A5:-0}" != 1 ]; then
# ---- pre
[ -s $PP/a6/pts/$K.npz ] || { OMP_NUM_THREADS=2 $RPY $C/a6/cache_pts.py $K > $L/pts.log 2>&1 0<&-; tm pts $([ -s $PP/a6/pts/$K.npz ] && echo ok || echo FAIL); }
BJ=$C/a5/tree/brightness_night_physai.json
[ -s $BJ ] || { mkdir -p $C/a5/tree; echo '{}' > $BJ; }; [ -s ${BJ%.json}_info.json ] || echo '{}' > ${BJ%.json}_info.json   # brightness tables start empty
_P=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; mkdir -p $_P/logs/v169 $_P/r_v37/scr13/d77c $_P/code/r_v37/scr13/d77c/run/logs/v169 $_P/road45/bev $_P/ab   # output, log and alert folders of the A4..A9 steps
grep -q "\"$K\"" $BJ || ( flock 9; echo $K > $L/bkey.txt; $RPY $C/a5/bright_physai.py $L/bkey.txt $L/bright.json > $L/bright.log 2>&1 0<&-
  [ -e $BJ.bak_v169 ] || cp $BJ $BJ.bak_v169; [ -e ${BJ%.json}_info.json.bak_v169 ] || cp ${BJ%.json}_info.json ${BJ%.json}_info.json.bak_v169
  python3 - $BJ $L/bright.json <<'PY'
import json, sys
for a, b in ((sys.argv[1], sys.argv[2]), (sys.argv[1].replace('.json', '_info.json'), sys.argv[2].replace('.json', '_info.json'))):
    d = json.load(open(a)); d.update(json.load(open(b))); json.dump(d, open(a + '.tmp', 'w'), indent=0)
    import os; os.replace(a + '.tmp', a)
PY
) 9>$C/a5/tree/bright.lock
until grep -q "^$K ok" logs/vt/done.txt; do [ -e logs/vt/fail_$K ] && { tm VT FAIL; exit 3; }; stop vt; sleep 60; done; tm VT ok
# ---- 2g
stop 2g; lw; bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/k2g_v169.sh $s > $L/k2g.out 2>&1 0<&-; rc=$?; tm 2g rc=$rc; [ $rc = 0 ] || exit 4
# ---- 2h (+FACADE_SOLID)
stop 2h; lw
[ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A3/$K/final/scene.json ] && tm 2h resume_skip || ( source $D/g4/g24/launchFREEZE7_gveh_d_thr.env; set -- $STAGES; export STAGES="$1 $2 $3 $4 $C/lanes/FACADE_SOLID_v1.sh ${*:5}"
  export LOUD_NB_TSV=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/LOUD_nb_V169.tsv BLD_REVIEW_Q=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/REVIEW_Q_BLD.tsv PHYSAI_ERRC_GPU=$G
  bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/asm2h_v15_physai_v3_p10.sh $K ${D77_RN:-PHYSAI_D77}_A3 ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt > $L/asm.out 2>&1 0<&- ); rc=$?; [ -e $L/.2h_logged ] || { tm 2h rc=$rc; touch $L/.2h_logged; }
[ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A3/$K/final/scene.json ] || exit 5
# ---- bev (chain_v169b relied on bev_worker)
[ -s $PP/road45/bev/$K.npz ] || OMP_NUM_THREADS=4 $GPY $C/road45/r45_bev.py $K > $L/bev.log 2>&1 0<&-
# ---- A4
stop A4; lw; [ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A4/$K/final/scene.json ] || GPU=$G bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/a4_v169.sh $K > $L/a4.out 2>&1 0<&-; tm A4 "$(tail -1 $H/ds/runs/${D77_RN:-PHYSAI_D77}_A4/$K/chain.tsv | cut -f3,4)"
fi
# ---- A5..A7 (stage runner = code/{a5,a6,a7}/run_stage copy with V169 run names)
S="bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run_stage_v77.sh"
ok() { tail -1 $H/ds/runs/${D77_RN:-PHYSAI_D77}_$1/$K/chain.tsv | grep -qP "\tPASS\t"; }
st() { [ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_$1/$K/final/scene.json ] && return 0; stop $1_$2; lw; GPU=$G $S $1 $2 $K; ok $1; }   # resume: a finalized phase is skipped
st A5 VEH_v4b || st A5 VEH_v4
st A5 BLD_CM5 || st A5 BLD_CM6
for x in TREE_v5 GROUND_SKIRT TRAJ_BLD WALL_V7C; do st A5 $x; done
[ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A5/$K/final/scene.json ] || bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/fin77.sh A5 $K; tm A5 done
st A6 RECLASS5 || st A6 RECLASS5_C || st A6 RECLASS5_NV
st A6 TREE_FILL6
st A6 COPLANAR || st A6 COPLANAR_K
st A6 RECLASS6
[ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A6/$K/final/scene.json ] || bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/fin77.sh A6 $K; tm A6 done
st A7 WALL_SOLID || st A7 WALL_SOLID_F
for x in BRIDGE PERSON_LAND TILT_V CM_FL; do st A7 $x; done
[ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A7/$K/final/scene.json ] || bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/fin77.sh A7 $K; tm A7 done
st A8 SHRUB_FILL
st A8 GROUND_INTERIOR
[ -e $H/ds/runs/${D77_RN:-PHYSAI_D77}_A8/$K/final/scene.json ] || bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/fin77.sh A8 $K; tm A8 done
# ---- A9 with gate_r, modules, final
bash ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/chain_r_a9_77_p13.sh $K $G
tm CHAIN_DONE ""
