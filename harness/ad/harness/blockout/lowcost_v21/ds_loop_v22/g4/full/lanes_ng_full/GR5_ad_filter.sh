#!/bin/bash
K=$1; IN=$2; O=$3; OPY=${PV_PY_MAIN:-python}; M=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/gr5/mods
mkdir -p $O/chk; cp -a $O/variants.txt $O/logs/variants_preAD.txt
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $OPY $M/ad_chk_ds.py $K $IN > $O/chk/base.ad.json 2> $O/logs/base.ad.err &
for v in $(cat $O/variants.txt); do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $OPY $M/ad_chk_ds.py $K $O/$v/scene.json > $O/chk/$v.ad.json 2> $O/logs/$v.ad.err & done; wait
nb=$(python3 -c "import json;print(json.loads(open('$O/chk/base.ad.json').read().strip().splitlines()[-1])['n_fail'])" 2>/dev/null)
for v in $(cat $O/logs/variants_preAD.txt); do
  nv=$(python3 -c "import json;print(json.loads(open('$O/chk/$v.ad.json').read().strip().splitlines()[-1])['n_fail'])" 2>/dev/null)
  echo "$v ad_fail base=$nb variant=$nv" >> $O/logs/ad_record.txt
done
