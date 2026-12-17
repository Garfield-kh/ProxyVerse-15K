#!/bin/bash
# ppw.sh KEY T0 T1 GPU: pp10.sh copy without the render. Status d22/w_done.txt, d22/w_fail.txt
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/env.sh
K=$1;T0=$2;T1=$3;GP=$4; H=${V2B_HV}/help9; N=$H/pp10/${K}_${T0}_${T1}; X=${V2B_HV}/pp_v35/code; St=$T/ds3/starts/$K; mkdir -p $N
SW=${SRCWIN:-}; [ -n "$SW" ] && for f in cameras.json frames sam sam_phone phmr.pkl tracks.json tracks.npz PHONE_OK PHMR_OK; do [ -e $SW/$f ] && [ ! -e $N/$f ] && cp -r $SW/$f $N/; done; [ -d $N/sam ] && touch $N/SAM_OK
cp $H/h3/$K/paint.json $N/in_scene.json; [ -n "$SWL" ] && cp $SWL/scene_pp.json $SWL/now.json $N/
export PP_GPU=$GP CUDA_VISIBLE_DEVICES=$GP HG_TORCH_GPUS=$GP OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0
t0=$(date +%s); cd ${V2B_HV}/pp_v35
if [ ! -s $N/scene_pp.json ] || [ -n "$RELAYER" ]; then $PY $X/pp_layer.py $K $N/in_scene.json $T0 $T1 $N > $N/layer.log 2>&1 || { echo "$K $T0 $T1 layer FAIL $(tail -n 1 $N/layer.log | cut -c1-150)" >> $H/d22/w_fail.txt; exit 1; }; fi
$PY $H/pp_dedup.py $N/scene_pp.json > $N/dedup.log 2>&1
[ -s $N/wearer_gt.npz ] && bash $H/ego_hand.sh $N $K > $N/ego_hand.log 2>&1
$PY $H/pp_tint.py $N/scene_pp.json $N/scene_t.json > $N/tint.log 2>&1 || cp $N/scene_pp.json $N/scene_t.json
$PY $H/pp_cloth.py $N/scene_t.json > $N/cloth.log 2>&1
$PY $X/old/dn_scene.py $St/start_gh.json $N/gh.json $N hold > $N/gh.log 2>&1
$PY - $N <<PY
import json,sys
N=sys.argv[1]; s=json.load(open(N+"/scene_t.json")); C={str(o.get("id")):o.get("color") for o in json.load(open(N+"/in_scene.json"))["objects"]}
for o in s["objects"]:
    if str(o.get("id")) in C and C[str(o.get("id"))]: o["color"]=C[str(o.get("id"))]
for o in s["objects"]:
    c=o.get("color")
    if isinstance(c,str) and c.startswith("#") and o.get("kind")!="human" and not str(o.get("id")).startswith(("pp_","wearer_")): o["category"]=str(o.get("category"))+"__#"+c.lstrip("#")
json.dump(s,open(N+"/scene_r.json","w"))
PY
echo "$K $T0 $T1 $(( $(date +%s)-t0 ))s" >> $H/d22/w_done.txt
