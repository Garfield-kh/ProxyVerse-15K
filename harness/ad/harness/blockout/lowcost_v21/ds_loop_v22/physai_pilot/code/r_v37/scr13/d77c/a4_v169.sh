#!/bin/bash
# [V169 copy: run names PHYSAI_S13_A3 -> PHYSAI_S13_A4, times logs/v169/times_a4.tsv; logic unchanged]
# physai A4 driver v3 (r45: m_road45_v3 + gate_road45_v2 with ground absolute checks): A4 = A3 final + ROAD45_v2 whole-layer road lane.
# lane = m_road45_v2 (raised-cell exclusion, road surface from the LiDAR lower envelope) with two variants, like GROUND2_LANE's variant pick:
#   t1 = terrain lifted to the LiDAR ground TIN, t0 = terrain kept.  Each variant -> gate_road45 (owned: #45 count45, road_intrusion, err_c tol 0.005).
#   pick: passing variants, lowest count45, then lowest err_c.  None passes -> final = A3 (recorded).  usage: run_A4v2.sh KEY...  (env GPU)
P=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; H=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
GPY=${PV_PY_GEOMCHK:-python}; C=$P/code/road45; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PHYSAI_ERRC_GPU=${GPU:-3} R45_ZSRC=zlow
for K in "$@"; do
  [ -e $P/STOP_A4 ] && exit 0
  t1=$(date +%s); O=$H/ds/runs/PHYSAI_S13_A4/$K; L=$O/s1_ROAD45_v3; mkdir -p $L $O/final
  A3=$(readlink -f $H/ds/runs/PHYSAI_S13_A3/$K/final/scene.json)
  for t in 1 0; do ( mkdir -p $L/t$t
    $GPY $C/m_road45_v3.py --in $A3 --key $K --out $L/t$t --terrain $t > $L/t$t/lane.log 2>&1
    $GPY $C/gate_road45_v2.py $K $L/t$t/scene.json $A3 $L/t$t/gate > $L/t$t/gate.log 2>&1 ) & done; wait
  pick=$(python3 - $L <<'PY'
import json, sys, os
L = sys.argv[1]; C = []
for t in ("t1", "t0"):
    try: v = json.load(open(f"{L}/{t}/gate/verdict.json"))
    except Exception: continue
    if v.get("passed"): C.append((v["road45"]["cand"]["count45"], v["errc"]["cand"], t))
print(min(C)[2] if C else "NONE")
PY
)
  [ -e $O/final/scene.json ] && mv $O/final/scene.json $O/final/scene.json.bak_$(date +%H%M%S)
  if [ "$pick" != NONE ]; then ln -s $L/$pick/scene.json $O/final/scene.json; v=PASS; else ln -s $A3 $O/final/scene.json; v=FAIL; fi
  echo -e "$K\tROAD45_v3\t$v\tpick=$pick" >> $O/chain.tsv
  # [scr13] ab_eval only writes $P/ab/DSB_A4_KEY.json (nothing in the chain reads it; only summary/page scripts read it): timing recorded in r_v37/scr13/diag_times.tsv; skipped when S13_SKIP_AB=1
  ta=$(date +%s); [ "${S13_SKIP_AB:-0}" = 1 ] || CUDA_VISIBLE_DEVICES=${GPU:-3} $GPY $P/code/ab_eval.py DSB_A4 $K $O/final/scene.json > $L/ab_eval.log 2>&1; echo -e "$K\tA4_ab_eval\t$(( $(date +%s)-ta ))s" >> $P/r_v37/scr13/diag_times.tsv
  t2=$(date +%s); echo -e "$K\tA4v3(ROAD45_v3)\t$v\tpick=$pick\t$((t2-t1))s\t$(date +%m-%d_%H:%M)" >> $P/logs/v169/times_a4.tsv
done
