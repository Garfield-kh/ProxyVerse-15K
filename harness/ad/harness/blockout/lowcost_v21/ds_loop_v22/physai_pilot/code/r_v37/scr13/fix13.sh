#!/bin/bash
# [scr13 copy of code/r_v37/fix1/fix1_seg.sh] usage fix13.sh KEY GPU IN OUTDIR: input via parameters, VLM via the gateway.
# fix1_seg.sh KEY GPU (R_v37 generic item 1): 49 regular segments of the small batch lacked cams169 at the time, so the r step of tail (m_road_obj) and lane67 failed silently. On the rf output, rerun r -> lane67 -> ed (m_road_edge69) in tail order. Each failing step writes FAIL into steps.tsv (not silent). Output r_v37/fix1/KEY/scene.json.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/sb_v36/env_sb.sh
K=$1; GPU=$2; IN=$3; OO=$4; export RO_EP=${S13_GW:?}/$1/c_roadobj/v1/chat/completions; G=${PV_PY_GEOMCHK:-python}; O=$OO; mkdir -p $O; export CUDA_VISIBLE_DEVICES=$GPU NUMPY_MADVISE_HUGEPAGE=0
: > $O/steps.tsv; st(){ echo -e "$K\t$1\t$2" >> $O/steps.tsv; }
[ -s $P/aspect169/$K/cams169.json ] || { st pre "FAIL no cams169"; exit 1; }
C=$IN; cp $C $O/scene_in.json
cd $P
$G -W ignore code/r_v34/d56m/m_road_obj.py --key $K --in $C --out $O/r --cache $O/r_ask.jsonl > $O/r.log 2>&1 0<&-; if [ -s $O/r/scene.json ]; then C=$O/r/scene.json; st r ok; else st r "FAIL $(tail -1 $O/r.log|cut -c1-120)"; fi
RO_EP=$S13_GW/$K/y_lanevis/v1/chat/completions bash code/r_v34/d67/lane67.sh $K $C $O/lane > $O/lane.log 2>&1 0<&-; if [ -s $O/lane/scene.json ]; then C=$O/lane/scene.json; st lane "ok $(tail -1 $O/lane.log|cut -c1-80)"; else st lane "FAIL $(tail -1 $O/lane.log|cut -c1-120)"; fi
$G -W ignore code/r_v34/d69/m_road_edge69.py --key $K --in $C --out $O/ed > $O/ed.log 2>&1 0<&-; if [ -s $O/ed/scene.json ]; then C=$O/ed/scene.json; st ed ok; else st ed "FAIL $(tail -1 $O/ed.log|cut -c1-120)"; fi
cp $C $O/scene.json; st DONE "$(date +%H:%M)"
