#!/bin/bash
P=$V2B_PROJ; V2=$P/blockout/gold_seqrun_v20/v2far; C=$P/code/blockout_gold/gold_seqrun_v20/v2far
PY=${PV_PY_MAIN:-python}; K=$1; cd $C; mkdir -p $V2/_logs $V2/$K
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
t=$(date +%s); [ -s $V2/_staging/$K/PACK_v20.json ] || nice -n 19 $PY -u seqpack3.py $K >> $V2/_logs/pack_$K.log 2>&1 || exit 2
echo "pack $(( $(date +%s)-t )) s $(date +%T)" >> $V2/$K/times.txt
t=$(date +%s); nice -n 19 $PY -u adref3.py --key $K >> $V2/_logs/adref_$K.log 2>&1 || exit 3
echo "adref $(( $(date +%s)-t )) s $(date +%T)" >> $V2/$K/times.txt
t=$(date +%s); nice -n 19 $PY -u init3.py --key $K --pipe far --install >> $V2/_logs/init_far_$K.log 2>&1 || exit 4
echo "init $(( $(date +%s)-t )) s $(date +%T)" >> $V2/$K/times.txt
test -s $V2/$K/init_scene.json && echo "PREP_OK $K"
