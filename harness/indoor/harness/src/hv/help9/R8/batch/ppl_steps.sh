#!/bin/bash
# ppl_steps.sh WIN IN OUT LOG: fix steps applied by rwin.sh right before render.
#  1) smallfloat whitelist (floor-standing small items, floor support, drop 0.08-0.30 m; exam 1/11/0)  2) people gap fill + wearer-as-person removal v10 (exams gap 3/7/0, wear 6/6/0, sit 0/10/0 frames; pelvis drift 0.16-0.76 m locked)
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=${V2B_CONDA}/envs/main/bin/python; R8=${V2B_HV}/help9/R8; w=$1; I=$2; O=$3; L=$4; T=${O%.json}
$PY $R8/smallfloat.py $I $T.sf.json ${L%.json}.sf.json || exit 1
$PY $R8/fix_v38/ppl_step_v10.py $w $T.sf.json $O ${L%.json}.gap.json --steps gap,wear,sit || exit 1
# 3) class A people rescue v8 (fix_v38/fixA): puts back scene_r people deleted by later chain rules, ids ra_<id>; nothing removed.
N=${V2B_HV}/help9/pp10/$w; if [ -s $N/scene_r.json ] && [ -s $N/tracks.npz ] && [ -s $N/phmr.pkl ] && [ -s $N/cameras.json ]; then
  $PY $R8/fix_v38/fixA/ppl_rescue_v8.py $w $O $O.ra.json ${L%.json}.ra.json && mv $O.ra.json $O || exit 1; fi
[ -s $O ]
