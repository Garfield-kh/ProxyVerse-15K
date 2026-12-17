#!/bin/bash
# physai copy: m_bldrebuild_ds runs through nomap_d77.py (D77 not evaluated without an official map, like the A arm gate); else identical
# GROUNDVEH bldlb3/BLD_RB2k.sh (gveh_d) = bldlb2 with bldtally_d.py (gold keys gold-tally; others worst-gold count/covdrop thresholds) -- bldlb/BLD_RB2k.sh = g4/bldshape/fc2/BLD_RB2k.sh with BLD_LOST / BLD_COVDROP (gate_ds/bld_loud.py, gold-calibrated:
#   lost frac > gold p90, LiDAR coverage drop > 0.25) BLOCKING per candidate: a candidate that passes the gate but fires either is LOUDBLOCK = FAIL ->
#   next candidate (k -> r2); k LOUDBLOCK and r2 not PASS -> no lane output (asm NOOP: the BLD layer stays as the previous state / 2g).  Else identical.
# FINAL_c BLD_RB2k.sh KEY IN OUT (FREEZE6-3: per-scene best-of, no gate loosened)
#   candidate k  = ds/lanes/BLD_RB2k.sh steps (rb -> sb -> fx) + SHAPE GUARD v2 (m_bldshape_ds_v2: trim to LiDAR-supported section, else reject) + BLDKEEP + SHAPE GUARD   (= g4/bldshape/fc/BLD_RB2k.sh)
#   candidate r2 = BLD_RB2 output (same rb -> sb -> fx) + SHAPE GUARD + BLDKEEP host only (track / road clip, m_bldk3_ds)
#   order: k gated first with the run's own gate ($GATE_PY, same call as asm gate1); k PASS -> k. k FAIL -> r2 gated on its own; r2 PASS -> r2.
#   both FAIL (or k gate gave no verdict) -> k is the lane output, so the asm stage gate decides (FAIL -> layer OUT, back to the previous state).
#   The asm stage gate always re-gates the lane output (never bypassed). PICK file = k | r2 | k(fallthrough). Basename kept (s<i>_BLD_RB2k).
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; F=$D/g4/bldrb/frozen_R5; G=${PV_PY_GEOMCHK:-python}
k=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; cd /tmp
RB_THINW=1 RB_CLIPBUF=0.8 $G ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes/nomap_d77.py $F/m_bldrebuild_ds.py --in $IN --out $O/rb --key $k --steps fp,run,far,resid,arcade,roof > $O/mod.log 2>&1 || exit 1
$G $F/m_streetbox_ds.py --in $O/rb/scene.json --out $O/sb --key $k > $O/sb.log 2>&1 || exit 1
$G $F/m_rbfix_ds.py --in $O/sb/scene.json --out $O/fx --key $k > $O/fx.log 2>&1 || exit 1
$G $D/g4/bldshape/m_bldshape_ds_v2.py --in $O/fx/scene.json --out $O/bs1 --key $k > $O/bs1.log 2>&1 || exit 1
$G $D/g4/bldkeep/m_bldkeep_ds.py --base $IN --cand $O/bs1/scene.json --rblog $O/rb/rb_log.json --out $O/kp --key $k > $O/kp.log 2>&1 || exit 1
$G $D/g4/bldshape/m_bldshape_ds_v2.py --in $O/kp/scene.json --out $O/bs2 --key $k --kplog $O/kp/kp_log.json > $O/bs2.log 2>&1 || exit 1
mkdir -p $O/k; cp $O/bs2/scene.json $O/k/scene.json
lgate() { ( cd $H/ds; $G ${GATE_PY:-$D/g4/gate_rl/accept_gt_gt1b.py} $k $1 $IN $2 --ground > $2.log 2>&1 0<&- )
  local v; v=$($G -c "import json,sys;d=json.load(open(sys.argv[1]));print('PASS' if d['passed'] is True else 'FAIL')" $2/verdict_gt.json 2>>$O/lgate.err || echo NOVERDICT)
  if [ "$v" = PASS ]; then mkdir -p $2/bld_loud; $G $D/g4/gate_ds/bld_loud.py $k $IN $1 $2/bld_loud > $2/bld_loud/out.txt 2>$2/bld_loud/err.txt 0<&-
    local tl; tl=$($G ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/groundveh/bldtally_d.py $2/bld_loud/bld_loud.json $k 2>>$O/lgate.err); echo "$tl" > $2/bld_loud/tally.txt
    case "$tl" in BLOCK*) echo LOUDBLOCK; return;; esac
    grep -qs '^BLD_LOUD_OK\|^LOUD_NB' $2/bld_loud/out.txt || { echo NOVERDICT; return; }; fi
  echo $v; }
pk=$(lgate $O/k/scene.json $O/lacc_k); echo "k $pk" > $O/lgate.txt
if [ "$pk" = FAIL ] || [ "$pk" = LOUDBLOCK ]; then
  $G $D/g4/bldshape/m_bldk3_ds.py --in $O/bs1/scene.json --out $O/k3 --key $k > $O/k3.log 2>&1 || { cp $O/k/scene.json $O/scene.json; echo "k(fallthrough k3 error)" > $O/PICK; exit 0; }
  mkdir -p $O/r2; cp $O/k3/scene.json $O/r2/scene.json; pr=$(lgate $O/r2/scene.json $O/lacc_r2); echo "r2 $pr" >> $O/lgate.txt
  if [ "$pr" = PASS ]; then cp $O/r2/scene.json $O/scene.json; echo r2 > $O/PICK; exit 0; fi
fi
if [ "$pk" = LOUDBLOCK ]; then   # GROUNDVEH: k blocked by BLD_LOST / BLD_COVDROP and r2 did not pass -> no lane output (asm NOOP = layer stays as before)
  [ -f $O/scene.json ] && mv $O/scene.json $O/scene_unpicked.json; echo "none(k LOUDBLOCK, r2 ${pr:-n/a})" > $O/PICK; exit 0; fi
cp $O/k/scene.json $O/scene.json; [ "$pk" = PASS ] && echo k > $O/PICK || echo "k(fallthrough $pk)" > $O/PICK
