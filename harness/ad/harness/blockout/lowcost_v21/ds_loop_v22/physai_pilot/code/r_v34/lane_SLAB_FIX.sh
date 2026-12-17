#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O; G=${PV_PY_GEOMCHK:-python}; F=$PP/code/r_v34/slab_fix
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 CUDA_VISIBLE_DEVICES=
if grep -q '"slab_x_' "$IN"; then echo "ALREADY slab_x in input, skip"; exit 0; fi
$G -W ignore $F/slab_fix_v5c.py fix $K $IN $O > $O/fix.out 2> $O/fix.err 0<&- || { echo "FIX_FAILED rc=$?"; rm -f $O/scene.json; exit 1; }
[ -s $O/scene.json ] || { echo NO_CHANGE; exit 0; }
$G -W ignore $F/block_det.py scene SLABPRE $K $IN > $O/bd_pre.json 2> $O/bd_pre.err 0<&-; r0=$?
$G -W ignore $F/block_det.py scene SLABPOST $K $O/scene.json > $O/bd_post.json 2> $O/bd_post.err 0<&-; r1=$?
python3 - "$O" "$K" $r0 $r1 <<'P'
import json,os,sys
O,K,r0,r1=sys.argv[1:5]; bad=None
if r0 not in('0','3') or r1 not in('0','3'): bad='block_det_error'; n0=n1=None
else:
    n0=json.load(open(O+'/bd_pre.json'))['n']; n1=json.load(open(O+'/bd_post.json'))['n']
    if n1>n0: bad='block_increase'
json.dump(dict(key=K,n_pre=n0,n_post=n1,reject=bad),open(O+'/block_cmp.json','w')); print('BLOCK',n0,n1,bad)
if bad: os.replace(O+'/scene.json',O+'/scene.rejected.json')
P
exit 0
