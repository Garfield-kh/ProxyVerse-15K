#!/bin/bash
# ad_filter.sh K IN O : AD record (G14-gr5): run the scorer's AD check on IN and every variant; a variant with MORE
# failed AD flags than IN (e.g. road/sidewalk IoU vs the map falls under its threshold) is only RECORDED (variants.txt unchanged).
K=$1; IN=$2; O=$3; OPY=${PV_PY_MAIN:-python}; M=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/gr5/mods
mkdir -p $O/chk; cp -a $O/variants.txt $O/logs/variants_preAD.txt
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $OPY $M/ad_chk_ds.py $K $IN > $O/chk/base.ad.json 2> $O/logs/base.ad.err &
for v in $(cat $O/variants.txt); do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $OPY $M/ad_chk_ds.py $K $O/$v/scene.json > $O/chk/$v.ad.json 2> $O/logs/$v.ad.err & done; wait
nb=$(python3 -c "import json;print(json.loads(open('$O/chk/base.ad.json').read().strip().splitlines()[-1])['n_fail'])" 2>/dev/null)
# decision: RECORD ONLY. The AD reference (fc_eval.adref = v2far/_adref) is the evaluator's; selecting variants on it inside a
# generator lane would tune on the score. variants.txt is left unchanged; counts are reported to the driver (lane.json / chk/*.ad.json).
for v in $(cat $O/logs/variants_preAD.txt); do
  nv=$(python3 -c "import json;print(json.loads(open('$O/chk/$v.ad.json').read().strip().splitlines()[-1])['n_fail'])" 2>/dev/null)
  echo "$v ad_fail base=$nb variant=$nv" >> $O/logs/ad_record.txt
done
