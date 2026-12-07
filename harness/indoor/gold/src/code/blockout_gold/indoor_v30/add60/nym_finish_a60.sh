#!/bin/bash
K=$1; L=$2; G=$3; FR=$4; PT2=$5; P=$V2B_PROJ; C=$P/code/blockout_gold/indoor_v30; T=$C/add60
WK=$P/data/indoor_v30/nymeria_work; O=$P/data/indoor_v30/gold; PH=$P/third_party/PromptHMR
PYG=${PV_PY_V2B_PHMR:-python}; PY=${PV_PY_RGBD:-python}
until grep -q "CHAIN rc=0 $K" $T/chain_$K.log 2>/dev/null; do grep -q "CHAIN rc=[1-9]" $T/chain_$K.log 2>/dev/null && { echo "chain failed"; exit 1; }; sleep 30; done
SEQ=$(python3 -c "import json;print(json.load(open('$WK/segs/$K/seg.json'))['seq'])")
echo "== observer $(date +%T)"; for i in $(seq 1 240); do ls $WK/dl/$SEQ/*recording_observer.zip.ok > /dev/null 2>&1 && break; sleep 60; done
( cd $C/nymeria && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY nym_observer.py $SEQ 2>&1 | tail -2 )
( cd $T/structure && OMP_NUM_THREADS=2 $PY st_prep.py $SEQ recording_observer | tail -1 )
if [ -n "$PT2" ]; then echo "== pt2 $(date +%T)"; for i in $(seq 1 240); do [ -f $WK/raw/$PT2/body/xdata.npz ] && break; sleep 60; done
  ( cd $C/nymeria && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY $T/nym_pt2_a60.py $SEQ $PT2 2>&1 | tail -3 ); fi
[ "$G" = auto ] && G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$1>=4{print $2, $1}' | sort -n | head -n 1 | cut -d" " -f2); echo "gpu $G"
echo "== hp_detect $(date +%T)"; ( cd $PH && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2 $PYG -u $C/humans/hp_detect.py $K 2>&1 | grep -v -i warn | tail -1 )
echo "== phmr_v2 $(date +%T)"; echo $K > $T/logs/phmr2_list_$K.txt; ( cd $C/nymeria && GPU=$G bash phmr_nym_v2.sh $T/logs/phmr2_list_$K.txt 2>&1 | tail -3 )
echo "== humans_v2 $(date +%T)"; ( cd $C/nymeria && OMP_NUM_THREADS=2 $PY nym_humans_v2.py $K 2>&1 | tail -2 )
echo "== shell $(date +%T)"; until [ -f $T/structure/logs/prep_done_$L ]; do sleep 30; done
bash $T/structure/st_run.sh $K $L "$FR" 2>&1 | tail -8
echo "== merge $(date +%T)"; H=""; [ -s $WK/segs/$K/humans_v2.json ] && H="--humans $WK/segs/$K/humans_v2.json"
$PY $C/dev10/merge_layers_d10.py $K $H --shell $WK/struct/$K/structure_fix.json
echo "NYM_FINISH_DONE $K $(date +%T)"
