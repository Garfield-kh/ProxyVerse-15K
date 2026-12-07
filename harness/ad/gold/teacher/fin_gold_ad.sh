#!/bin/bash
# Finish of the driving gold branch (production ad_smpl post_one.sh + render_list.sh): hang the temporal multi-person SMPL skeletons of
# the sequence people layer (labels/_tc_v17b_ad_v22/<ds>/<seq>/humans_tc_v17b.json) on the GT person boxes of the delivered scene
# (tc_v17b_ad_v22/ad_attach.py; every non-person object stays byte-identical), run the regression check on the delivered and on the
# finished scene (regression_v22/regression_check.py, report only) and render the row video photo | delivered | finished.
#   GPU=N bash fin_gold_ad.sh KEY DELIVERED_SCENE OUT
#   DELIVERED_SCENE = final/scene.json of the feedback round (or of round 1 when no feedback round ran);
#   OUT gets ad_smpl/{scene.json (the gold scene), attach_report.json, regression_v15.json}, base_regression_v15.json, video/row.mp4, logs/.
set -e
K=$1; S=$2; O=$3; P=${V2B_PROJ:?}; PY=${PV_PY_MAIN:-python}; G=${GPU:-0}; DS=${K%%_*}; SEQ=${K#*_}
LBL=$P/labels/_tc_v17b_ad_v22/$DS/$SEQ; PK=$P/blockout/gold_seqrun_v20/v2far/_staging/$K
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
[ -n "$FFMPEG" ] && export PATH="$(dirname "$FFMPEG"):$PATH"
test -s $LBL/humans_tc_v17b.json
mkdir -p $O/ad_smpl $O/logs
# shipped sample scenes keep the portable "$V2B_PROJ" prefix in frames[].image; the steps read a copy with it expanded
sed "s#\$V2B_PROJ#$P#g" "$S" > $O/logs/delivered_scene.json; S=$O/logs/delivered_scene.json
CUDA_VISIBLE_DEVICES= $PY $P/code/labelpack/tc_v17b_ad_v22/ad_attach.py --key $K --scene $S --labels $LBL --out $O/ad_smpl > $O/logs/attach.log 2>&1
tail -n 1 $O/logs/attach.log
cd $P/code/blockout_gold/regression_v22
CUDA_VISIBLE_DEVICES= $PY regression_check.py --scene $S --pack $PK --dataset $DS --out $O/base_regression_v15.json > $O/logs/reg_base.log 2>&1
CUDA_VISIBLE_DEVICES= $PY regression_check.py --scene $O/ad_smpl/scene.json --pack $PK --dataset $DS --out $O/ad_smpl/regression_v15.json > $O/logs/reg_new.log 2>&1
tail -n 1 $O/logs/reg_base.log; tail -n 1 $O/logs/reg_new.log
CUDA_VISIBLE_DEVICES=$G $PY -u $P/code/labelpack/tc_v17b_ad_v22/render_ad_smpl.py --key $K --base $S --new $O/ad_smpl/scene.json --out $O/video > $O/logs/render.log 2>&1
test -s $O/video/row.mp4
echo "FIN_GOLD_AD_OK $K $O"
