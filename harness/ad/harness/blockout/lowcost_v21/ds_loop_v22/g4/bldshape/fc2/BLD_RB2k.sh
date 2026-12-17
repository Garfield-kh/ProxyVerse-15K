#!/bin/bash
D=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; F=$D/g4/bldrb/frozen_R5; G=${PV_PY_GEOMCHK:-python}
k=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; cd ${PV_RUN_CWD:-/tmp}
RB_THINW=1 RB_CLIPBUF=0.8 $G $F/m_bldrebuild_ds.py --in $IN --out $O/rb --key $k --steps fp,run,far,resid,arcade,roof > $O/mod.log 2>&1 || exit 1
$G $F/m_streetbox_ds.py --in $O/rb/scene.json --out $O/sb --key $k > $O/sb.log 2>&1 || exit 1
$G $F/m_rbfix_ds.py --in $O/sb/scene.json --out $O/fx --key $k > $O/fx.log 2>&1 || exit 1
$G $D/g4/bldshape/m_bldshape_ds_v2.py --in $O/fx/scene.json --out $O/bs1 --key $k > $O/bs1.log 2>&1 || exit 1
$G $D/g4/bldkeep/m_bldkeep_ds.py --base $IN --cand $O/bs1/scene.json --rblog $O/rb/rb_log.json --out $O/kp --key $k > $O/kp.log 2>&1 || exit 1
$G $D/g4/bldshape/m_bldshape_ds_v2.py --in $O/kp/scene.json --out $O/bs2 --key $k --kplog $O/kp/kp_log.json > $O/bs2.log 2>&1 || exit 1
mkdir -p $O/k; cp $O/bs2/scene.json $O/k/scene.json
lgate() { ( cd $H/ds; $G ${GATE_PY:-$D/g4/gate_rl/accept_gt_gt1b.py} $k $1 $IN $2 --ground > $2.log 2>&1 0<&- )
  $G -c "import json,sys;d=json.load(open(sys.argv[1]));print('PASS' if d['passed'] is True else 'FAIL')" $2/verdict_gt.json 2>>$O/lgate.err || echo NOVERDICT; }
pk=$(lgate $O/k/scene.json $O/lacc_k); echo "k $pk" > $O/lgate.txt
if [ "$pk" = FAIL ]; then
  $G $D/g4/bldshape/m_bldk3_ds.py --in $O/bs1/scene.json --out $O/k3 --key $k > $O/k3.log 2>&1 || { cp $O/k/scene.json $O/scene.json; echo "k(fallthrough k3 error)" > $O/PICK; exit 0; }
  mkdir -p $O/r2; cp $O/k3/scene.json $O/r2/scene.json; pr=$(lgate $O/r2/scene.json $O/lacc_r2); echo "r2 $pr" >> $O/lgate.txt
  if [ "$pr" = PASS ]; then cp $O/r2/scene.json $O/scene.json; echo r2 > $O/PICK; exit 0; fi
fi
cp $O/k/scene.json $O/scene.json; [ "$pk" = PASS ] && echo k > $O/PICK || echo "k(fallthrough $pk)" > $O/PICK
