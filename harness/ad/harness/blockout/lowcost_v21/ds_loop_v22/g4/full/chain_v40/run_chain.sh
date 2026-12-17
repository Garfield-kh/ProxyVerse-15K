#!/bin/bash
# run_chain.sh LIST  -- v2b driving 13-class repair chain (chain_v40). See CHAIN.md.
#  LIST one "key scene_path" per line (scene_path omitted = v6_v36 final). Per-segment pipeline: steps sequential within a segment, segments parallel via xargs.
#  Each step outputs $OUT/<step>/<key>/scene.json (unchanged = symlink to input), diff check $OUT/<step>/<key>/check.json.
#  Any step failure: that segment stops at the previous step output, recorded in $OUT/fail.tsv. Resume: steps with .done are skipped.
#  All writes go to .new then mv; do not modify any original script (modified copies live in chain_v40/lib/).
# Parameters (environment variables):
#   OUT=$G4/chain_v40/out      output root
#   NPAR=12                     number of segments run concurrently on this host (driving CPU ~30 load -> 12 segments)
#   VLM_EP=${V2B_QWEN_BASE}/v1/chat/completions   Qwen endpoint (full runs use the host-dedicated ${V2B_QWEN_BASE}/v1/chat/completions)
#   VLM_SLOTS=6                 total Qwen concurrency on this host (each Qwen step takes 1 slot, VLM_PAR=1 inside the script); for multi-host runs, sum slots per host <= endpoint cap
#   STEPS="..."                 run only these steps (default all, fixed order)
#   RENDER=1  RENDER_GPUS="1 2 3 4 5 6"  GPU_JOBS=1  GPU_MAXUSED_MB=50000   render switch/GPU IDs/per-GPU concurrency/max used memory before render
#   R52=1                       ground r5.2 small-block cleanup (enabled by default)
#   Multi-host: the work tree is shared; each host runs a disjoint sub-list; hosts without GPUs use RENDER=0; afterwards run STEPS=none RENDER=1 on a GPU host with the same list to catch up rendering
set -u
G4=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full
D0=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22
CH=$G4/chain_v40; LIB=$CH/lib; GD=$G4/ground_frag_v39; CS=$G4/curb_slope_v40
P=${PV_PY_GEOMCHK:-python}; PO=${PV_PY_MAIN:-python}
V13=$D0/physai_pilot/code/r_v37/v13
export OUT=${OUT:-$CH/out} NPAR=${NPAR:-12} VLM_EP=${VLM_EP:-${V2B_QWEN_BASE}/v1/chat/completions} VLM_SLOTS=${VLM_SLOTS:-6}
export RENDER=${RENDER:-1} RENDER_GPUS=${RENDER_GPUS:-"1 2 3 4 5 6"} GPU_JOBS=${GPU_JOBS:-1} GPU_MAXUSED_MB=${GPU_MAXUSED_MB:-50000} R52=${R52:-1}
ALL="01_gr1 02_isl 03_med 04_ter 05_reland 06_mk 07_bldg 08_frag 09_extra 10_wall 11_polemiss 12_pole 13_sign 14_treesp 15_palm 16_treedel 17_treemiss 18_car 19_oh 20_rs 21_treegeo"
export STEPS=${STEPS:-$ALL}
export G4 D0 CH LIB GD CS P PO V13
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export VLM_MODEL=qwen3.8 VLM_PAR=1 VLM_EP2=$VLM_EP
export LK=${PV_LOCAL_DIR:-/tmp}/chain_v40_locks_$(echo $OUT | md5sum | cut -c1-8); mkdir -p $LK $OUT/final $OUT/render/log
GR51=$GD/list_r51_full.tsv; TMISS=$G4/treepos_v40/miss/tree_missing_keys.txt; export GR51 TMISS

# ---------- Qwen slots / GPU slots (local flock) ----------
vlm_acquire() { while :; do for i in $(seq 0 $((VLM_SLOTS-1))); do exec {VFD}>$LK/vlm.$i; if flock -n $VFD; then return 0; fi; exec {VFD}>&-; done; sleep 2; done; }
vlm_release() { flock -u $VFD; exec {VFD}>&-; }
vlm() { vlm_acquire; "$@"; local rc=$?; vlm_release; return $rc; }
export -f vlm_acquire vlm_release vlm

# ---------- Per step: st_<step> IN DIR KEY ORIG ; rc 0=ran (DIR/scene.json optional), 3=not applicable, other=failure ----------
st_01_gr1()  { grep -q "^$3	" $GR51 || return 3; cd $GD && timeout 3600 nice -n 10 $P m_ground_gr1_full_r51.py --in $1 --key $3 --out $2; }
st_02_isl()  { [ "$R52" = 1 ] && grep -q "^$3	" $GR51 || return 3; cd $GD && timeout 1800 nice -n 10 $P m_ground_island_clean.py --in $1 --out $2; }
st_03_med()  { cd $CS && PYTHONPATH=$CS${PYTHONPATH:+:$PYTHONPATH} vlm timeout 3600 nice -n 10 $P $LIB/m_median_fill3_ep.py --in $1 --key $3 --out $2; }
st_04_ter()  { [ -n "$GCHG" ] || return 3; cd $GD && timeout 3600 nice -n 10 $P m_terrain_refit_r4.py --in $1 --key $3 --out $2; }
st_05_reland(){ [ -n "$GCHG" ] || return 3; cd $GD && timeout 1800 nice -n 10 $P m_footing_reland.py --before $4 --in $1 --out $2; }
st_06_mk()   { timeout 1800 nice -n 10 $P $G4/markings_v39/code/mk_fix_v3.py $3 $1 $2/scene.json --report $2/report.json; }
st_07_bldg() { cd $G4/bldg_v40 && timeout 1800 nice -n 10 $P fp_refit.py $1 $2/scene.json $3 --log $2/log.json; }
st_08_frag() { cd $G4/frag_v40 && timeout 1800 nice -n 10 $P frag_fix.py $1 $2/scene.json $3 --log $2/log.json; }
st_09_extra(){ cd $G4/extra_v40 && timeout 1800 nice -n 10 $P extra_det.py $1 $3 $2/det.json || return 1
               PYTHONPATH=$G4/extra_v40/lib${PYTHONPATH:+:$PYTHONPATH} vlm timeout 1800 $P $LIB/vlm_extra_r5view.py $1 $3 $2/det.json $2/vlm.jsonl --crops $2/crops || return 1   # r5 view selection (relaxed version r5)
               timeout 900 $P $LIB/extra_fix_r5gate.py $1 $3 $2/det.json $2/vlm.jsonl $2/scene.json --log $2/log.json; }
st_10_wall() { cd $G4/wall_v40 && timeout 1800 nice -n 10 $P wall_cut.py $1 $2/scene.json $3 --log $2/log.json; }
st_11_polemiss(){ cd $G4/pole_miss_v40 && timeout 1800 nice -n 10 $P pm_detect.py $1 $3 $2/det.json || return 1
               vlm timeout 1800 $P pm_vlm.py $1 $2/det.json $2/vlm.jsonl --crops $2/crops || return 1
               timeout 900 $P pm_fix.py $1 $3 $2/det.json $2/vlm.jsonl $2/scene.json; }
st_12_pole() { cd $G4/pole_v39 && vlm timeout 2400 $P pole_vlm.py $1 $2/vlm.jsonl --crops $2/crops || return 1
               timeout 900 $P pole_fix.py $1 $2/vlm.jsonl $2/scene.json; }
st_13_sign() { cd $G4/pole_v39 && timeout 900 $P sign_fix.py $1 $2/scene.json $3; }
st_14_treesp(){ # = logic of tree_v39/tree_run.sh (original script hardcodes v6, here reads IN); Qwen tree species -> m_v37 template swap
               cd $2 && vlm timeout 2400 $P $V13/vlm_tree.py $1 $3 $2/vlm.jsonl --frames $2/vlm_frames.json --crops $2/crops --max 60 --dist 40 || return 1
               [ -f $2/vlm.jsonl ] && [ -s $2/vlm_frames.json ] || return 1
               $P -c "import json;f='$2/vlm_frames.json';d=json.load(open(f));v=d.get('season_votes',[]);d.setdefault('season_orig',d.get('season'));d['season']='mixed' if any(x in('mixed','all_bare') for x in v) else d.get('season');json.dump(d,open(f+'.new','w'))" && mv $2/vlm_frames.json.new $2/vlm_frames.json || return 1
               local cur=$1 n=0 pair a op ids chunk
               for pair in palm:tree_palm bare:tree_bare bare_narrow:tree_bare conifer:tree_conifer tall_pine:tree_pine; do
                 a=${pair%%:*}; op=${pair##*:}
                 ids=$($P -c "import json;print(','.join(r['id'] for r in map(json.loads,open('$2/vlm.jsonl')) if r['ans']=='$a'))") || return 1
                 [ -z "$ids" ] && continue
                 for chunk in $(echo $ids | tr ',' '\n' | split -l 40 --filter='paste -sd,' -); do
                   n=$((n+1)); timeout 1800 $P $V13/m_v37.py $op $cur $2/s$n.json $3 ids=$chunk vlm=$2/vlm.jsonl >> $2/m_v37.log 2>&1 && [ -s $2/s$n.json ] || return 1
                   cur=$2/s$n.json
                 done
               done
               [ $n -gt 0 ] && { cp $cur $2/scene.json.new && mv $2/scene.json.new $2/scene.json && rm -f "$2"/s[0-9]*.json; } || return 0
               $P $CH/chain_guard.py tree_move $1 $2/scene.json $2/guard.json; }   # guard: after template swap, revert if tree trunk moves >3 m (see conflict table in CHAIN.md)
st_15_palm() { cd $G4/tree_v39 && timeout 900 $P palm2.py $1 $2/scene.json; }
st_16_treedel(){ local v=$OUT/14_treesp/$3/vlm.jsonl; [ -s $v ] || return 3; cd $G4/treepos_v40 && timeout 900 $P tree_nonexist.py $1 $v $2/scene.json $3; }
st_17_treemiss(){ grep -qx "$3" $TMISS || return 3; cd $G4/treepos_v40/miss && vlm timeout 2400 $P tree_miss.py $1 $2/scene.json $3 --crops $2/crops; }
st_18_car()  { cd $G4/car_v40 && vlm timeout 1800 $PO car_vlm.py $1 $2/vlm.jsonl --crops $2/crops || return 1
               timeout 900 $P car_fix.py $3 $1 $2 --vlm $2/vlm.jsonl; }   # car_fix out is a directory (writes out/scene.json)
st_19_oh()   { cd $G4/overhead_v40 && timeout 1800 nice -n 10 $P oh_detect.py $1 $3 $2/det.json || return 1
               vlm timeout 1800 $P oh_vlm.py $1 $2/det.json $2/vlm.json --crops $2/crops || return 1
               timeout 900 $P oh_fix.py $1 $3 $2/det.json $2/vlm.json $2/scene.json; }
st_20_rs()   { cd $G4/roadside_v40 && vlm timeout 2400 $PO rs_wvlm.py $3 $1 $2/types.json --crops $2/crops || return 1
               timeout 900 $P rs_fix.py $3 $1 $2/scene.json --types $2/types.json --report $2/report.json || return 1
               [ -s $2/scene.json ] || return 0; $P $CH/chain_guard.py cone_dyn $1 $2/scene.json $2/guard.json; }   # guard: if a new cone overlaps dynamic vehicle/person in any frame -> delete
st_21_treegeo(){ cd $G4/treegeo_v40 && timeout 900 $P treegeo.py $1 $2/scene.json $3 --ops float,offset,clear --log $2/log.json; }
export -f st_01_gr1 st_02_isl st_03_med st_04_ter st_05_reland st_06_mk st_07_bldg st_08_frag st_09_extra st_10_wall st_11_polemiss st_12_pole st_13_sign st_14_treesp st_15_palm st_16_treedel st_17_treemiss st_18_car st_19_oh st_20_rs st_21_treegeo

render_one() { # key orig final
  local k=$1 B=$2 A=$3 g used
  while :; do
    for g in $RENDER_GPUS; do for j in $(seq 1 $GPU_JOBS); do
      exec {GFD}>$LK/gpu.$g.$j
      if flock -n $GFD; then
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>&- | tr -d ' ')
        if [ -n "$used" ] && [ "$used" -lt "$GPU_MAXUSED_MB" ]; then
          ( export CUDA_VISIBLE_DEVICES=$g HG_TORCH_GPUS=$g OMP_NUM_THREADS=3
            cd $D0/g4/val64 && timeout 1800 nice $PO $G4/markings_v39/code/render_mk.py render_nup.py --key $k --photo 1 --scenes "$B,$A" --names "v6|chain" --w 480 --out $OUT/render/$k.cmp.mp4
            cd $G4/frag_v40 && timeout 900 $PO snap.py --key $k --scenes "$B,$A" --names "v6|chain" --pcts 26,58,90 --out $OUT/render/$k.jpg ) >> $OUT/render/log/$k.log 2>&1 0<&-
          local rc=$?; flock -u $GFD; exec {GFD}>&-; echo "$k render rc=$rc gpu=$g $(date +%H:%M)" >> $OUT/render/done.txt; return $rc
        fi
        flock -u $GFD
      fi
      exec {GFD}>&-
    done; done; sleep 5
  done; }
export -f render_one

seg() { # key [scene]
  local k=$1 s=${2:-}; [ -z "$s" ] && s=$(grep -m1 "^$k " $G4/final_map_full_v6.txt | cut -d' ' -f2)
  [ -s "$s" ] || { echo -e "$k\tinput\tno_scene" >> $OUT/fail.tsv; return; }
  local orig=$(readlink -f $s) cur=$(readlink -f $s) st Dd rc t0 status; GCHG=""; export GCHG
  if [ "$STEPS" = none ] && ! grep -sq "^$k chain_done" $OUT/done.txt; then return; fi   # render catch-up only: do not touch segments whose chain is not finished
  for st in $ALL; do
    Dd=$OUT/$st/$k
    if [ ! -f $Dd/.done ]; then case " $STEPS " in *" $st "*) ;; *) continue;; esac; fi   # steps already run are kept regardless of STEPS (STEPS=none RENDER=1 = render catch-up only)
    mkdir -p $Dd
    if [ -f $Dd/.done ]; then
      status=$(cut -d' ' -f1 $Dd/.done)
      [ "$status" = fail ] && { echo $cur > $OUT/final/$k; return; }
      [ "$status" = changed ] && { cur=$(readlink -f $Dd/scene.json); case $st in 0[1-3]_*) GCHG=1;; esac; }
      continue
    fi
    rm -f "$Dd"/*.new "$Dd"/scene.json; t0=$(date +%s)
    ( st_$st $cur $Dd $k $orig ) > $Dd/run.log 2>&1 0<&-; rc=$?
    if [ $rc = 3 ]; then status=skip
    elif [ $rc != 0 ]; then status=fail
    elif [ ! -s $Dd/scene.json ] || cmp -s $Dd/scene.json $cur; then status=same
    else
      $P $CH/chain_check.py $cur $Dd/scene.json $st $Dd/check.json >> $Dd/run.log 2>&1; case $? in 0) status=changed;; 4) status=same;; *) status=fail;; esac
    fi
    if [ $status = fail ]; then
      echo -e "$k\t$st\trc=$rc\t$(tail -c 300 $Dd/run.log | tr '\n\t' '  ')" >> $OUT/fail.tsv
      [ -f $Dd/scene.json ] && [ ! -L $Dd/scene.json ] && mv $Dd/scene.json $Dd/scene.failed.json
      echo "fail $(( $(date +%s)-t0 ))" > $Dd/.done; echo $cur > $OUT/final/$k; return
    fi
    if [ $status = changed ]; then cur=$(readlink -f $Dd/scene.json); case $st in 0[1-3]_*) GCHG=1;; esac
    else [ -f $Dd/scene.json ] && [ ! -L $Dd/scene.json ] && mv $Dd/scene.json $Dd/scene.same.json; ln -sfn $cur $Dd/scene.json; fi
    echo "$status $(( $(date +%s)-t0 ))" > $Dd/.done
  done
  echo $cur > $OUT/final/$k
  echo "$k chain_done $(date +%H:%M)" >> $OUT/done.txt
  if [ "$RENDER" = 1 ] && [ "$cur" != "$orig" ] && [ ! -s $OUT/render/$k.cmp.mp4 ]; then render_one $k $orig $cur; fi
}
export -f seg; export ALL

echo "start $(hostname) $(date '+%m-%d %H:%M') NPAR=$NPAR VLM=$VLM_EP x$VLM_SLOTS GPUS=$RENDER_GPUS" >> $OUT/runs.log
xargs -P $NPAR -L 1 bash -c 'seg "$0" "${1:-}"' < $1
echo "end $(hostname) $(date '+%m-%d %H:%M')" >> $OUT/runs.log
