#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; D=$PP/..; K=$1; IN=$2; O=$3; mkdir -p $O/gs; export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 CUDA_VISIBLE_DEVICES=
cd $D/harness_gold_v3/ds; bash $D/g4/full/lanes_ng_full/GS.sh $K $IN $O/gs > $O/gs.log 2>&1 0<&-
S=$O/gs/sig_only/scene.json; [ -s $S ] || { echo NO_SIG; exit 0; }
python3 - "$IN" "$S" "$O" <<'PY'
import json,sys
a,b,o=sys.argv[1:4]; SA=json.load(open(a)); A={x.get('id'):x for x in SA['objects']}; B=json.load(open(b))['objects']
cat=lambda x:str(x.get('category')).lower()
up=[x for x in B if x.get('id') in A and A[x['id']]!=x and cat(A[x['id']])=='pole' and cat(x)=='traffic light']; new=[x for x in B if x.get('id') not in A]
skip=[x['id'] for x in B if x.get('id') in A and A[x['id']]!=x and x not in up]
U={x['id']:x for x in up}; SA['objects']=[U.get(x.get('id'),x) for x in SA['objects']]+new
json.dump(dict(upgraded=list(U),new=[x['id'] for x in new],skipped=skip),open(o+'/sig.json','w')); print(len(up),len(new),len(skip))
if up or new: json.dump(SA,open(o+'/scene.json','w'))
PY
