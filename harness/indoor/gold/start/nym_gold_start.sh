#!/bin/bash
# Start scene of the indoor (Nymeria) gold branch for one 62 s window, from the raw recordings (same steps as production):
#   frame-time alignment (nym_align) -> window screening (nym_select) -> window frames / cameras / points (nym_prep)
#   -> mesh chain (run_chain.sh: MoGe-2 depth scaled by MPS points, TSDF structure, SAM3 objects to templates, PromptHMR people,
#      material pack, conversion, start entry)
#   -> whole-house MPS points of every recording of the location (prep_loc_a60.sh / st_prep.py)
#   -> observer glasses head track when the observer recording is present (nym_observer)
#   -> person detection + PromptHMR v2 people layer (hp_detect, phmr_nym_v2.sh, nym_humans_v2)
#   -> room shell from the whole-house points (st_run.sh) -> merge of shell and people into the start (merge_layers_d10.py)
#   -> scene description (Qwen-VL, desc_nym_a60) and start entry with the teacher note (nym_entry_a60 / nym_entry)
# usage: GPU=N bash nym_gold_start.sh KEY SEQ LOC [T0_VIDEO_S|auto] [RENDER_FRAMES]
#   KEY  segment key (nym_<loc>_<tag>), SEQ  Nymeria sequence, LOC  location (Loc_04), T0  window start in the preview video
#   (auto = best window of nym_select), RENDER_FRAMES  frames for the shell check render (default 0,100,200,300)
# Needs $V2B_PROJ/data/nymeria/raw/<seq>/ (metadata, recording_head.zip, preview_rgb.mp4 for SEQ; metadata + recording_head.zip
# for every other recording of LOC listed in add60/structure/locs.json), MoGe-2 / PromptHMR / SAM3 (see README).
# Result: $V2B_PROJ/data/indoor_v30/gold/starts/KEY/init_scene.json (+ start_entry.json) and the material pack _pkgs/KEY.
set -eo pipefail
K=$1; SEQ=$2; L=$3; T0=${4:-auto}; FR=${5:-0,100,200,300}; G=${GPU:-0}
P=${V2B_PROJ:?}; C=$P/code/blockout_gold/indoor_v30; T=$C/add60; WK=$P/data/indoor_v30/nymeria_work; O=$P/data/indoor_v30/gold
PY=${PV_PY_RGBD:-python}; PYG=${PV_PY_V2B_PHMR:-python}; PH=$P/third_party/PromptHMR
export PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0
mkdir -p $C/nymeria/logs $T/logs $T/structure/logs $O/_status $O/_staging $O/_pkgs $O/starts $WK/segs $WK/struct
log() { echo "== $1 (${SECONDS} s)"; }
cd $C/nymeria
[ -f $WK/raw/$SEQ/align.json ] || { log align; CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY nym_align.py $SEQ | tail -n 2; }
if [ "$T0" = auto ]; then
  [ -f $WK/raw/$SEQ/windows.json ] || { log select; CUDA_VISIBLE_DEVICES= $PY nym_select.py $SEQ | tail -n 2; }
  T0=$($PY -c "import json;print(json.load(open('$WK/raw/$SEQ/windows.json'))['windows'][0]['t0_video_s'])")
fi
echo "window $SEQ t0 $T0"
[ -f $WK/segs/$K/seg.json ] || { log prep; CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 $PY nym_prep.py $SEQ $K $T0 62 | tail -n 1; }
if [ -s $WK/segs/$K/blk_auto.json ] && grep -q " $K done" $C/nymeria/logs/chain.tsv; then echo "mesh chain already done for $K"
else log mesh_chain; GPU=$G bash run_chain.sh $K || { echo "run_chain failed rc=$? (logs in $C/nymeria/logs/*_$K.log)"; exit 2; }; fi
if [ ! -f $T/structure/logs/prep_done_$L ]; then
  log house_points; bash $T/prep_loc_a60.sh $L | tail -n 1
  if grep -q -i "error\|Traceback" $T/structure/logs/prep_$L.log; then
    rm -f $T/structure/logs/prep_done_$L; echo "house points failed, see $T/structure/logs/prep_$L.log"; exit 3
  fi
fi
if ls $P/data/nymeria/raw/$SEQ/*recording_observer.zip $WK/dl/$SEQ/*recording_observer.zip > /dev/null 2>&1; then
  log observer
  ( cd $C/nymeria && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY nym_observer.py $SEQ 2>&1 | tail -n 2 )
  ( cd $T/structure && OMP_NUM_THREADS=2 $PY st_prep.py $SEQ recording_observer | tail -n 1 )
else
  echo "no observer recording for $SEQ: other people are scaled by the floor only"
fi
log hp_detect; ( cd $PH && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2 $PYG -u $C/humans/hp_detect.py $K 2>&1 | grep -v -i warn | tail -n 1 )
log phmr_v2; echo $K > $T/logs/phmr2_list_$K.txt; ( cd $C/nymeria && GPU=$G bash phmr_nym_v2.sh $T/logs/phmr2_list_$K.txt 2>&1 | tail -n 3 )
log humans_v2; ( cd $C/nymeria && OMP_NUM_THREADS=2 $PY nym_humans_v2.py $K 2>&1 | tail -n 2 )
log shell; bash $T/structure/st_run.sh $K $L "$FR" 2>&1 | tail -n 8
log merge; H=""; [ -s $WK/segs/$K/humans_v2.json ] && H="--humans $WK/segs/$K/humans_v2.json"
$PY $C/dev10/merge_layers_d10.py $K $H --shell $WK/struct/$K/structure_fix.json
log entry
( cd $T && [ -s desc/$K.json ] || $PY desc_nym_a60.py $K | tail -n 1 )   # frame-numbered scene description from the Qwen-VL server
( cd $T && $PY nym_entry_a60.py $K | tail -n 2 )                          # start_entry.json: note for the teacher, GT layers, scan check
test -s $O/starts/$K/init_scene.json && test -s $O/starts/$K/start_entry.json
echo "NYM_GOLD_START_OK $K $O/starts/$K/init_scene.json"
