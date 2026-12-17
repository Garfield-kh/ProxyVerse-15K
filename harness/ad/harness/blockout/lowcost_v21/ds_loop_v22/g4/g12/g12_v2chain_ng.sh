#!/bin/bash
# NG (non-gold key support, VAL64): versioned copy of g4/g12/g12_v2chain.sh; only change: inputs.json from DS_KEYROOT for keys outside FINAL121; v2_modules_g12_ng.py. Gold121 keys -> identical behaviour.
# G12mods copy of g4_v2chain3.sh (staged g12/mods modules first). g4_v2chain.sh SRC_ARM KEYFILE TAG [JM] [RB]   (G4 DS-line lead): v2 module chain (no f16v2 re-run) on top of aligned_g3/<SRC_ARM>/<k>/scene.json.
#   RD = g4/v2c/<TAG>/<k>/{base,f16v2} = copies of the DS scene; inputs.json = FINAL121 copy (traj_replay needs trajectories only; never read as scene).
#   frozen = none (DS buildings are its own), PATCH_DIR = empty (no FINAL121 patch ids).  Output RD/<k>/final/scene.json -> aligned_g3/<TAG>/<k>/scene.json
#   (NOT done here; g4_publish.sh).  CPU only.
set -u
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; P=${V2B_PROJ}
C2=$P/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2; R0=$P/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_expertb
PY=${PV_PY_MAIN:-python}
SRC=$1; KF=$2; TAG=$3; JM=${4:-6}; RB=${5:-2}; RD=$D/g4/v2c/$TAG; ORDER=${ORDER:-$D/g4/code/ORDER_DS3.txt}
mkdir -p $RD/_drv; cp $ORDER $RD/_drv/ORDER.txt; : > $RD/keys.txt
for k in $(cat $KF); do S=$D/aligned_g3/$SRC/$k/scene.json; [ -f $S ] || { echo "NO_SRC $k"; continue; }
  mkdir -p $RD/$k/base $RD/$k/f16v2; [ -f $RD/$k/base/scene.json ] || cp $S $RD/$k/base/scene.json; [ -f $RD/$k/f16v2/scene.json ] || cp $S $RD/$k/f16v2/scene.json
  echo $S > $RD/$k/base/SRC.txt; [ -f $RD/$k/inputs.json ] || { if [ -f $R0/$k/inputs.json ]; then cp $R0/$k/inputs.json $RD/$k/inputs.json; elif [ -n "${DS_KEYROOT:-}" ]; then cp $DS_KEYROOT/$k/inputs.json $RD/$k/inputs.json; fi; }; echo $k >> $RD/keys.txt; done
md5sum $C2/*.py $C2/modules/*.py > $RD/_drv/CODE_MD5.txt 2>/dev/null
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PATCH_DIR=$D/g4/_empty_patches
mkdir -p $PATCH_DIR   # must exist and stay empty
cd $C2; echo "$(date +%m-%d_%H:%M:%S) start $SRC -> $TAG keys=$(wc -l < $RD/keys.txt)" >> $RD/_drv/run.log
$PY ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/g12/v2_modules_g12_ng.py --rd $RD --keys $RD/keys.txt -j 6 --jm $JM --jr 16 --jrb 10 --order $RD/_drv/ORDER.txt --frozen $D/g4/frozen_none.txt --host g4 --rb_rounds $RB
echo "$(date +%m-%d_%H:%M:%S) done rc=$?" >> $RD/_drv/run.log
