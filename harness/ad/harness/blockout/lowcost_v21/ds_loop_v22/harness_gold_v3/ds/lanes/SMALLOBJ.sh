#!/bin/bash
# SMALLOBJ lane (SMALLOBJ, defect class "missing small objects": cones / water barriers drawn as white boxes / bollards / side-camera-only signs).
# module ds/smallobj/m_smallobj_ds.py (rules in its docstring): R plain-box barriers + bare cones -> gold barrier_water / cone templates;
# C/B static GT cones/barriers missing from the scene -> gold templates at the GT box; P short pole entities -> gold bollard template,
# V residual shrub blobs on those bollards removed; S Waymo static GT signs missing -> gold sign.rect panel (+ post), then the
# gold W3 mounting fixer m_lamp_attach (gate/final121_v2/modules, run unchanged) attaches the added panels; only added entities merged.
# DS scene + dataset GT boxes (objects_gt_360, DS mv cache) + staging LiDAR only.  usage: SMALLOBJ.sh KEY IN OUT
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh SMALLOBJ "$1" "$2" "$3"
OPY=${PV_PY_MAIN:-python}; export CUDA_VISIBLE_DEVICES=
VARS=${SMALLOBJ_VARIANTS:-all:R,C,B,S,P,V nos:R,C,B,P,V nov:R,C,B,P so:S cb:C,B r:R}
for V in $VARS; do
  N=${V%%:*}; O=${V#*:}
  case "$O" in
    *S*) run_variant ${N}_pre $GPY $H/ds/smallobj/m_smallobj_ds.py --in $IN --key $KEY --out $OUT/${N}_pre --only $O
         touch $OUT/${N}_pre/tail_log.json
         # mounting: gold W3 m_lamp_attach fixer (attach to the nearest support / mast / post) run on the lane output; only the
         # entities this lane added (smallobj:*) are taken from its result (ds/smallobj/merge_new.py), everything else stays as IN
         run_variant ${N}_la $OPY $H/gate/final121_v2/modules/m_lamp_attach.py --in $OUT/${N}_pre/scene.json --out $OUT/${N}_la --key $KEY
         touch $OUT/${N}_la/tail_log.json; mkdir -p $OUT/$N
         if [ -f $OUT/${N}_la/scene.json ]; then $GPY $H/ds/smallobj/merge_new.py $OUT/${N}_pre/scene.json $OUT/${N}_la/scene.json $OUT/$N/scene.json > $OUT/$N/merge.log 2>&1
         else cp $OUT/${N}_pre/scene.json $OUT/$N/scene.json; fi
         cp $OUT/${N}_pre/m_smallobj_log.json $OUT/$N/ ;;
    *)   run_variant $N $GPY $H/ds/smallobj/m_smallobj_ds.py --in $IN --key $KEY --out $OUT/$N --only $O ;;
  esac
  touch $OUT/$N/tail_log.json
done
: > $OUT/variants.txt
for V in $VARS; do
  N=${V%%:*}
  $GPY -c "import json,sys;d=json.load(open(\"$OUT/$N/m_smallobj_log.json\"));print(\"SMALLOBJ\",\"$N\",d[\"n_fix\"],d[\"by_action\"]);sys.exit(0 if d[\"n_fix\"] else 1)" 2>/dev/null && echo $N >> $OUT/variants.txt
done
exit 0
