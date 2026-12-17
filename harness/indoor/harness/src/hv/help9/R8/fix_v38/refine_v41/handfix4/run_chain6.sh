#!/bin/bash
# handfix4 run_chain6.sh (copy of run_chain4.sh -> xs_build_g6.py, out chain6/) WINLIST : site final -> xs_build_g6 -> hand_layer.py --mode on -> chain6/W/final.json (CPU)
D=${V2B_HV}/help9/R8/fix_v38/refine_v41/handfix4; D3=${V2B_HV}/help9/R8/fix_v38/refine_v41/handfix3; FX=${V2B_HV}/help9/R8/fix_v38/fix2_hand; Y=${V2B_CONDA}/envs/main/bin/python
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for w in $(cat $1); do C=$D/chain6/$w; [ -s $C/final.json ] && continue; mkdir -p $C
  B=$($Y -c "import sys; sys.path.insert(0,\"$D3/code\"); from xlib import site_final; print(site_final(\"$w\") or \"\")"); [ -n "$B" ] || { echo "FAIL nobase $w"; continue; }; echo $B > $C/base.txt
  nice -n 19 $Y $D/code/xs_build_g6.py $w $B $C/00_xs.json $C/00_xs.rep.json > $C/xs.out 2>&1 || { echo "FAIL xs $w $(tail -n 2 $C/xs.out)"; continue; }
  nice -n 19 $Y $FX/hand_layer.py $w $C/00_xs.json $C/final.tmp.json $C/18_hand.log.json --mode on > $C/18_hand.out 2>&1 || { echo "FAIL hl $w"; continue; }
  mv $C/final.tmp.json $C/final.json; echo "OK $(cat $C/xs.out)"
done
