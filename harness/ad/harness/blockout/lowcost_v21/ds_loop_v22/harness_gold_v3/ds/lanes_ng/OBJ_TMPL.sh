#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh OBJ_TMPL "$1" "$2" "$3"
P=$V2B_PROJ; C=$P/code/blockout_gold/gold_seqrun_v20/object_tmpl; W=$P/blockout/gold_seqrun_v20/object_tmpl
OPY=${PV_PY_MAIN:-python}; VPY=${PV_PY_V2B_VLLM:-python}
export OT_KEEP_SUBS=${OT_KEEP_SUBS-light.v3,furniture.barrier_water,furniture.cone,furniture.utility_pole,furniture.barrier_fence,furniture.bin,sign.circle,sign.crossbuck,sign.triangle,sign.triangle_down,sign.pentagon,tree.palm}
export OT_KEEP_SUBS="$OT_KEEP_SUBS,tree.broadleaf,tree.conifer,tree.bare,tree.shrub,tree.hedge"   # FURN2: trees belong to the TREE lanes -> kept as they are here
URL=${OT_VLM_URL:-${V2B_QWEN_VL_BASE}}
TAG=f2$(echo -n "$(readlink -f $IN)" | md5sum | cut -c1-10)
VD=$OUT/ot; mkdir -p $VD/logs; echo "$INSHA" > $VD/IN.sha
cd $C
if ! { [ -f $W/crops/$KEY/$TAG/index.json ] && [ -f $W/vlm_30b/$KEY/$TAG.json ]; }; then
  CUDA_VISIBLE_DEVICES= $OPY collect_ot.py --key $KEY --scene $(readlink -f $IN) --tag $TAG > $VD/logs/collect.log 2>&1
  echo "$KEY $TAG" > $VD/logs/vlm_job.txt
  OT_VLM=30b OT_VLM_URL=$URL OT_VLM_PAR=16 CUDA_VISIBLE_DEVICES= $VPY vlm_ot.py $VD/logs/vlm_job.txt > $VD/logs/vlm.log 2>&1
fi
CUDA_VISIBLE_DEVICES= OT_VLMDIR=vlm_30b $OPY replace_objects.py --key $KEY --scene $(readlink -f $IN) --tag $TAG --out $VD > $VD/logs/replace.log 2>&1
echo "rc=$? tag=$TAG" >> $VD/logs/replace.log
$GPY - "$OUT" "$IN" <<'PY'
import json, sys, os, hashlib
out, inp = sys.argv[1], sys.argv[2]
p = f'{out}/ot/scene.json'
ok = os.path.exists(p) and hashlib.sha256(open(p, 'rb').read()).hexdigest() != hashlib.sha256(open(inp, 'rb').read()).hexdigest()
open(f'{out}/variants.txt', 'w').write('ot\n' if ok else '')
print('OBJ_TMPL', 'ot' if ok else 'no change')
PY
exit 0
