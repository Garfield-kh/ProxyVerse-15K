#!/bin/bash
# READINESS-2 k2g_one_v4.sh (v4: lanechk -> g4/full/lanechk_v1.py (v3 inline heredoc had lost all quotes -> SyntaxError -> false LOUD on every key);
#   nus OT GPU: per-host per-GPU flock while post_full runs (two keys picked the same GPU); ot_post vLLM start-up OOM (Free memory / no cache blocks) -> exit 5 WAIT, obj moved to _trash/ot_oom)
# was: k2g_one_v3.sh
#   (v3: nus post GPU chosen by free memory from the GPU list, exit 5 = wait)
# was: k2g_one.sh KEY GPU : FULL 2g chain for one new key = the VAL64 NG recipe with all caches present up front
#   (nus: post_full.sh [align_post_ng -> tmpl_guard -> vt_post v4 -> ot_post (30B offline on GPU) -> gfill_ds]; waymo: DS final as is)
#   -> aligned_g3/FULL_IN/K -> mk_mat_full -> chain_v64.sh (rs NG + run_harness_ng --skip GV + POST) = runs/FULLH
#   v2: P lane_root = g4/full/lanes_ng_full (= lanes_ng with RIDER -> RIDER_v2, LOUD on missing log); lane rc!=0/timeout/LOUD in H or P HARNESS.json -> LOUD
#   -> run_harness_ng P lanes (PLINTH,SHRUB_FIT,BARE_TREE2,OVERHEAD_CLEAR,VEH_TMPL,RIDER,SMALLBLK,TREE_POS; VT_W/MV_ROOT ready) = runs/FULLP
#   -> accept_ng P vs H (facc, record only) -> final_map_full.txt row "KEY SCENE FULLP".
#   Every stage stamps $F/state/K.tsv (stage start/end/rc); any missing output -> LOUD row in $F/LOUD.tsv, exit != 0 (never a silent fallback).
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; F=$D/g4/full; V=$D/g4/val64
GPY=${PV_PY_GEOMCHK:-python}; K=$1; GPU=${2:-0}; ST=$F/state/$K.tsv; mkdir -p $F/state $F/logs/k2g
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export DS_KEYROOT=$F/inputs DS_MATROOT=$F/mat VT_W=$F/vtcache MV_ROOT=$F/mvcache RIDER_OCC_CACHE=$F/rider_occ_cache ALIGN_MANIFEST=$F/align_manifest_full.json
mkdir -p $RIDER_OCC_CACHE
now() { date +%m-%d_%H:%M:%S; }
stamp() { echo -e "$K\t$1\t$2\t$(now)\t$3" >> $ST; }
loud() { echo -e "$K\t$1\t$(now)\t$2" >> $F/LOUD.tsv; stamp $1 LOUD "$2"; echo "LOUD $K $1: $2" >&2; exit 2; }
L=$F/logs/k2g/$K; mkdir -p $L
# 0. inputs that must exist before anything (cache workers build them; this script never builds them silently)
[ -e $D/FULL1/$K/final/ROUNDS_UPLOAD_DONE ] || loud SAMPLE "no ROUNDS_UPLOAD_DONE in $D/FULL1/$K/final"
[ -f $D/FULL1/$K/std/scene.json ] || loud SAMPLE "no std/scene.json"
[ -f $F/inputs/$K/inputs.json ] || loud INPUTS "no stub inputs.json"
ds=${K%%_*}; cl=${K#*_}; [ -f $F/mvcache/$ds/$cl/objects_gt_360.json ] || loud MV "no objects_gt_360.json"
grep -q "^$K ok" $F/logs/vt/done.txt || loud VT "VT cache not complete (not ok in logs/vt/done.txt)"
# 1. post (nus) / as-is (waymo) -> FULL_IN
I=$D/aligned_g3/FULL_IN/$K; mkdir -p $I
if [ ! -s $I/scene.json ]; then stamp POST start ""
  if [[ $K == nuscenes* ]]; then
    # v3: ot_post loads the 30B VLM offline (OT_MEM 0.55 ~ 44 GB): pick the GPU of the list $GPU (comma) with most free memory; < 50 GB free -> exit 5 = WAIT (worker re-queues, not LOUD)
    mkdir -p $F/gpulock; HN=$(hostname -s); G1=""
    for c in $(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F", " -v L=",$GPU," 'index(L, ","$1",") {print $3-$2"_"$1}' | sort -t_ -k1,1 -rn); do
      [ ${c%%_*} -ge 50000 ] || break; exec 8>$F/gpulock/${HN}_g${c##*_}.lock; flock -n 8 && { G1="${c%%_*} ${c##*_}"; break; }; exec 8>&-; done
    [ -n "$G1" ] || { stamp POST wait "no unlocked GPU in [$GPU] with >=50GB free"; exit 5; }
    GPU=${G1##* }; stamp POST gpu "$GPU free=${G1%% *}MiB (flock)"
    bash $F/post_full.sh $K $GPU > $L/post.log 2>&1 0<&-; exec 8>&-; S=$D/aligned_g3/FULL1/$K/scene.json
    if [ ! -f $S ] && grep -q "^OT_FAIL" $L/post.log && grep -qE "Free memory on device|No available memory for the cache blocks|CUDA out of memory" $D/aligned_g3/FULL1/$K/obj/logs/vlm.log 2>>$L/post.log; then
      mkdir -p $F/_trash/ot_oom; mv $D/aligned_g3/FULL1/$K/obj $F/_trash/ot_oom/${K}_$(date +%H%M%S); stamp POST wait "OT vLLM start-up OOM on GPU $GPU -> retry"; exit 5; fi
    [ -f $S ] || loud POST "post_full failed: $(tail -n1 $L/post.log | cut -c1-200)"
  else S=$D/FULL1/$K/final/scene.json; fi
  cp $S $I/scene.json.tmp && mv $I/scene.json.tmp $I/scene.json; echo $S > $I/SRC.txt; stamp POST end "$S"; fi
# 2. mat (gate hard mat, start = FULL_IN)
if [ ! -s $F/mat/$K/mat/data/zone.npz ]; then stamp MAT start ""; bash $F/mk_mat_full.sh $K > $L/mat.log 2>&1 0<&-
  [ -s $F/mat/$K/mat/data/zone.npz ] || loud MAT "mk_mat_full: $(tail -n1 $L/mat.log)"; stamp MAT end ""; fi
# 3. H stage (rs + run_harness_ng default chain + POST lanes)
HF=$H/ds/runs/FULLH/$K/final/scene.json
if [ ! -f $HF ]; then stamp H start ""; V64IN=FULL_IN bash $V/chain_v64.sh $K FULLH all > $L/h.log 2>&1 0<&-
  [ -f $HF ] || loud H "chain_v64 FULLH no final ($(tail -n1 $H/ds/runs/FULLH/_logs/done.txt 2>&1 | cut -c1-120))"; stamp H end ""; fi
GOK=$($GPY -c "import json;print(1 if json.load(open('$H/ds/runs/FULLH/$K/HARNESS.json')).get('ground_ok') else 0)") || loud H "HARNESS.json unreadable"
lanechk() { # $1 = run dir with HARNESS.json, $2 = stage tag
  $GPY $F/lanechk_v1.py "$1" > $L/lanechk_$2.txt 2>&1 || loud $2 "lane failure(s): $(head -c 300 $L/lanechk_$2.txt)"
}
lanechk $H/ds/runs/FULLH/$K H
# 4. P stage
LP=PLINTH,SHRUB_FIT,BARE_TREE2,OVERHEAD_CLEAR,VEH_TMPL,RIDER,SMALLBLK,TREE_POS
PF=$H/ds/runs/FULLP/$K/final/scene.json; mkdir -p $H/ds/runs/FULLP/_logs
if [ ! -f $PF ]; then stamp P start "gok=$GOK"; ( cd $H/ds && $GPY run_harness_ng.py --key $K --base $(readlink -f $HF) --out $H/ds/runs/FULLP/$K --lane_root $F/lanes_ng_full --lanes $LP --ground_ok $GOK --reuse_dev 0 > $L/p.log 2>&1 0<&- )
  [ -f $PF ] || loud P "run_harness_ng P no final: $(tail -n1 $L/p.log | cut -c1-200)"; stamp P end ""; fi
lanechk $H/ds/runs/FULLP/$K P
# lanes that NOOPed / errored inside P are recorded (status per lane) so the full run can count them
$GPY -c "import json;d=json.load(open('$H/ds/runs/FULLP/$K/HARNESS.json'));print(' '.join(l['lane']+':'+str(l.get('status')) for l in d.get('lanes',[])))" > $L/p_lanes.txt 2>&1
# 5. facc (record only, as VAL64)
O=$F/facc/$K; mkdir -p $O; G=""; [ $GOK = 1 ] && G=--ground
( cd $H/ds && CUDA_VISIBLE_DEVICES= $GPY accept_ng.py $K $(readlink -f $PF) $(readlink -f $HF) $O/acc $G > $O/acc.log 2>&1 0<&- )
( flock 9; touch $F/final_map_full.txt; grep -v "^$K " $F/final_map_full.txt > $F/final_map_full.txt.tmp_$$; echo "$K $(readlink -f $PF) FULLP" >> $F/final_map_full.txt.tmp_$$; mv $F/final_map_full.txt.tmp_$$ $F/final_map_full.txt ) 9>$F/state/final_map.lock
stamp 2G done "gok=$GOK facc=$(grep -o '"passed": [a-z]*' $O/acc/verdict.json 2>&1 | head -1 | cut -d' ' -f2) lanes=$(cat $L/p_lanes.txt | tr '\n' ' ' | cut -c1-200)"
echo "K2G_DONE $K $(now)"
