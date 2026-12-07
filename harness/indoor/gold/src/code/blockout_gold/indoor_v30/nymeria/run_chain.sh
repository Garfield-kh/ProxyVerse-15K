#!/bin/bash
k=$1; g=${GPU:-1}; C=$V2B_PROJ/code/blockout_gold/indoor_v30/nymeria; cd $C
PY=${PV_PY_RGBD:-python}; WK=$V2B_PROJ/data/indoor_v30/nymeria_work
OUT=$V2B_PROJ/data/indoor_v30/gold
set -o pipefail
step() { echo "$(TZ=Asia/Singapore date +%T) $k $1" >> logs/chain.tsv; }
[ -f $WK/segs/$k/geom_qc.json ] || { step geom; CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 $PY nym_geom.py $k > logs/geom_$k.log 2>&1 || exit 2; }
step structure; (cd meshcode && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY structure_mesh.py $k) > logs/struct_$k.log 2>&1 || exit 3
step snap; $PY nym_snap.py $k > logs/snap_$k.log 2>&1 || exit 12
step sam; (cd meshcode && CUDA_VISIBLE_DEVICES=$g ${PV_PY_SAM3:-python} sam_tracks.py $k) > logs/sam_$k.log 2>&1 || exit 4
step objects; (cd meshcode && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $PY objects_video.py $k 4) > logs/obj_$k.log 2>&1 || exit 5
step assemble; (cd meshcode && CUDA_VISIBLE_DEVICES= $PY assemble.py $k) > logs/asm_$k.log 2>&1 || exit 6
step phmr; echo $k > logs/phmr_list_$k.txt; GPU=$g bash phmr_nym.sh $C/logs/phmr_list_$k.txt > logs/phmr_$k.log 2>&1 || echo "phmr failed (no humans)" >> logs/phmr_$k.log
step humans; $PY nym_humans.py $k > logs/humans_$k.log 2>&1 || exit 8
step pack; CUDA_VISIBLE_DEVICES= $PY nym_pack.py $k > logs/pack_$k.log 2>&1 || exit 9
step conv; CUDA_VISIBLE_DEVICES= $PY conv_auto.py $k $WK/segs/$k/scene.json $WK/segs/$k/blk_auto.json > logs/conv_$k.log 2>&1 || exit 10
step start; $PY nym_start.py $k $WK/segs/$k/blk_auto.json > logs/start_$k.log 2>&1 || exit 11
step done
