#!/bin/bash
# [ds_trial copy of v169/k2g_v169.sh: base = DS-flash sample instead of init_scene; outputs PHYSAI_S13_*; logic unchanged]
# [V169 copy: run names PHYSAI_S13_AH/AP/IN, map final_map_full_d77.txt; logic unchanged]
# physai pilot A arm: 2g for one key = g4/full/k2g_one_v5.sh recipe with
#   (1) base = automatic init scene ($PP/physai_<seq>/init_scene.json) INSTEAD of the DS-flash FULL1 sample (DS services not available; recorded gap)
#   (2) all per-key outputs/logs in physai_pilot or new run names: aligned_g3/PHYSAI_S13_IN, runs/PHYSAI_S13_AH, runs/PHYSAI_S13_AP, v2c/PHYSAI_S13_AH_rs
#   (3) waymo-type branch (no nuScenes post_full / 30B OT).  Everything else (mat recipe, chain_v64, P lanes, lanechk, facc) unchanged.
# usage: k2g_physai.sh SEQ
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; F=$D/g4/full; V=$D/g4/val64
GPY=${PV_PY_GEOMCHK:-python}; OPY=${PV_PY_MAIN:-python}
s=$1; K=physai_$s; ST=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/state/$K.tsv; mkdir -p $PP/state ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/state ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/k2g/$K; L=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/k2g/$K
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 NUMPY_MADVISE_HUGEPAGE=0
export DS_KEYROOT=$F/inputs DS_MATROOT=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/mat VT_W=$PP/vtcache MV_ROOT=$F/mvcache RIDER_OCC_CACHE=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/rider_occ_cache ALIGN_MANIFEST=$PP/align_manifest_physai.json
mkdir -p $RIDER_OCC_CACHE
now() { date +%m-%d_%H:%M:%S; }
stamp() { echo -e "$K\t$1\t$2\t$(now)\t$3" >> $ST; }
loud() { echo -e "$K\t$1\t$(now)\t$2" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/LOUD.tsv; stamp $1 LOUD "$2"; echo "LOUD $K $1: $2" >&2; exit 2; }
B=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/out/${SB_DSARM:-PHYSAI_DSF}/$K/final/scene.json; [ -e ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/out/${SB_DSARM:-PHYSAI_DSF}/$K/final/ROUNDS_UPLOAD_DONE ] || loud SAMPLE "no ROUNDS_UPLOAD_DONE"; [ -s $B ] || loud BASE "no DS sample"
[ -f $F/inputs/$K/inputs.json ] || loud INPUTS "no stub inputs.json"
[ -f $F/mvcache/physai/$s/objects_gt_360.json ] || loud MV "no objects_gt_360.json"
grep -q "^$K ok" $PP/logs/vt/done.txt 2>/dev/null || loud VT "VT cache not complete"
I=$D/aligned_g3/PHYSAI_S13_IN/$K; mkdir -p $I
[ -s $I/scene.json ] || { $GPY ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/ds_p2b.py $B $I/scene.json.tmp > $L/p2b.log 2>&1 && mv $I/scene.json.tmp $I/scene.json; echo $B > $I/SRC.txt; stamp POST end "base=DS-flash FULL1 recipe"; }
# mat (= mk_mat_full.sh recipe, start = PHYSAI_IN)
M=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/mat/$K/mat; A=${V2B_PROJ}/code/blockout_gold/gold_v2_bld/v3/blk_b
if [ ! -s $M/data/zone.npz ]; then stamp MAT start ""; mkdir -p $M/start; cp $I/scene.json $M/start/scene.json && cp $A/kit/bldkit.py $M/ && (cd $A && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= $OPY prep_data.py $K $I/scene.json $M) > $L/mat.log 2>&1 0<&-
  [ -s $M/data/zone.npz ] || loud MAT "prep_data: $(tail -n1 $L/mat.log)"; stamp MAT end ""; fi
HF=$H/ds/runs/PHYSAI_S13_AH/$K/final/scene.json
if [ ! -f $HF ]; then stamp H start ""; V64IN=PHYSAI_S13_IN bash $V/chain_v64.sh $K PHYSAI_S13_AH all > $L/h.log 2>&1 0<&-
  [ -f $HF ] || loud H "chain_v64 no final ($(tail -n1 $H/ds/runs/PHYSAI_S13_AH/_logs/done.txt 2>&1 | cut -c1-120))"; stamp H end ""; fi
GOK=$($GPY -c "import json;print(1 if json.load(open('$H/ds/runs/PHYSAI_S13_AH/$K/HARNESS.json')).get('ground_ok') else 0)") || loud H "HARNESS.json unreadable"
$GPY $F/lanechk_v1.py $H/ds/runs/PHYSAI_S13_AH/$K > $L/lanechk_H.txt 2>&1 || stamp H lanechk "$(head -c 300 $L/lanechk_H.txt)"
LP=PLINTH,SHRUB_FIT,BARE_TREE2,OVERHEAD_CLEAR,VEH_TMPL,RIDER,SMALLBLK,TREE_POS
PF=$H/ds/runs/PHYSAI_S13_AP/$K/final/scene.json; mkdir -p $H/ds/runs/PHYSAI_S13_AP/_logs
if [ ! -f $PF ]; then stamp P start "gok=$GOK"; ( cd $H/ds && $GPY run_harness_ng.py --key $K --base $(readlink -f $HF) --out $H/ds/runs/PHYSAI_S13_AP/$K --lane_root $F/lanes_ng_full --lanes $LP --ground_ok $GOK --reuse_dev 0 > $L/p.log 2>&1 0<&- )
  [ -f $PF ] || loud P "run_harness_ng P no final: $(tail -n1 $L/p.log | cut -c1-200)"; stamp P end ""; fi
$GPY $F/lanechk_v1.py $H/ds/runs/PHYSAI_S13_AP/$K > $L/lanechk_P.txt 2>&1 || stamp P lanechk "$(head -c 300 $L/lanechk_P.txt)"
$GPY -c "import json;d=json.load(open('$H/ds/runs/PHYSAI_S13_AP/$K/HARNESS.json'));print(' '.join(l['lane']+':'+str(l.get('status')) for l in d.get('lanes',[])))" > $L/p_lanes.txt 2>&1
O=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/facc/$K; mkdir -p $O; G=""; [ $GOK = 1 ] && G=--ground
( cd $H/ds && CUDA_VISIBLE_DEVICES= $GPY accept_ng.py $K $(readlink -f $PF) $(readlink -f $HF) $O/acc $G > $O/acc.log 2>&1 0<&- )
( flock 9; touch ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt; grep -v "^$K " ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt > ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt.tmp_$$; echo "$K $(readlink -f $PF) PHYSAI_S13_AP" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt.tmp_$$; mv ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt.tmp_$$ ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/final_map_full_d77.txt ) 9>${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/state/final_map_v169.lock
stamp 2G done "gok=$GOK facc=$(grep -o '"passed": [a-z]*' $O/acc/verdict.json 2>&1 | head -1 | cut -d' ' -f2) lanes=$(cat $L/p_lanes.txt | tr '\n' ' ' | cut -c1-200)"
echo "K2G_DONE $K $(now)"
