#!/bin/bash
# r15 fewer-candidates trial: drop the Hcamgf4gv and gf4gv lanes, _mk2 not gated. Not wired into the active chain.
# [physai pilot copy of g4/full/lanes_thr/GROUND2_LANE_v6gv.sh: physai* -> Waymo GR5v3 variants (physai-enabled copies in physai_pilot/code/lanes); gate = GATE_PY env (physai wrapper)]
# lanes_thr copy of harness_gold_v3/ds/lanes/GROUND2_LANE_v6gv.sh: only change = gate() waits while >= GATE_PAR (8) background jobs run. Stage name unchanged (asm uses basename).
# GROUND2_LANE_v6gv.sh (GROUNDVEH) = GROUND2_LANE_v5cr.sh with nuScenes lanes GR13Hcam_v4gv / GR13_v4gv + Waymo lanes GR5v3*gv (carry wrapped by m_carry_trk_post_gv); gate / pick unchanged
# GROUND2_LANE_v5cr.sh (FREEZE6-2 -> FREEZE6_final_b) = GROUND2_LANE_v5r.sh with pick: eligible gf4 (passed, above04 <= max(v2-only pick above04, 0.05))
#   ahead of all v2 (Hcam<G150<G inside each group); otherwise v2 as in v5r; non-eligible gf4 last. pass / guard / rl tiers unchanged. nuScenes unchanged (no gf4 tags -> same order).
# GROUND2_LANE_v5cr.sh (FREEZE6-2) = GROUND2_LANE_v4wr.sh with the Waymo candidate set = v2 (GR5v3Hcam/G150/GR5v3) UNION gf4 (USERFIX port of v4 rev d) -> same pick rule over the superset, never worse than v2 by that rule. nuScenes = v4 rev d (unchanged).
# GROUND2_LANE_v5cr.sh (FREEZE6-2) = GROUND2_LANE_v4w.sh + NO-VERDICT retry: every gated candidate (incl. RELAND/GCLIP pass 2) must have
#   gt_<tag>/verdict_gt.json and guard_<tag>.json; missing (gate process died / OOM / file missing) -> LOUD_RETRY note + one re-gate of those candidates;
#   still missing -> OUT/LOUD + exit 2 (asm aborts the key FAIL_LOUD; never a silent pick among the survivors).  Variants / pick rule unchanged.
# GROUND2_LANE_v4w.sh (USERFIX) = GROUND2_LANE_v4.sh with Waymo variants GR5v3Hcamgf4 / GR5v3G150gf4 / GR5v3gf4 (GROUNDFIX-2 v4 rev d port); nuScenes unchanged
# GROUND2_LANE_v4.sh (GROUNDFIX-2) = GROUND2_LANE_v2.sh with nuScenes variants GR13Hcam_v4 / GR13_v4 (raw v10 rebuild:
#   road field = road-LiDAR membrane, no old-surface fallback; unsupported terrain/sidewalk <= road + kerb).  Waymo variants unchanged.
# GROUND2_LANE_v2.sh KEY IN OUT (from GROUND2_LANE.sh: internal gate = $GATE_PY (default GT1b); LOUD (OUT/LOUD + exit 2) when no candidate got a verdict)
# GROUND2_LANE.sh (GROUND-2): DS ground lane with per-key variant choice (LiDAR guard + GT1b), no gold scene input.
#  1. ground variants in parallel: H-cam (GR5v3Hcam | GR13Hcam: GS_NOOLD + ROI150 + camcache ground samples where staging LiDAR is
#     sparse), G (GR5v3 | GR13: gold-exact port), waymo also G150 (gold port, ROI150: no rebuilt/old seam)
#  2. gguard (staging-independent AD LiDAR ground consistency; above04 = share > 0.4 m below the surface) + accept_gt_gt1b (--ground, base=IN)
#  3. pick: GT1b pass, guard pass (<=5 %), H-cam < G150 < G, lowest above04.  None passes GT1b -> GCLIP -> RELAND v7 on the guard-best
#     variant (RELAND_REF/GCLIP_REF = IN), gate again, same rule.  -> OUT/scene.json + OUT/pick.json (+ every candidate under OUT/)
K=$1; IN=$(realpath "$2"); O=$3; mkdir -p $O/logs
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; L=$H/ds/lanes; W=$D/g4/gate_rl
GPY=${PV_PY_GEOMCHK:-python}
case $K in waymo*|physai*) V="GR5v3Hcamgv GR5v3G150gv GR5v3gv GR5v3G150gf4gv";; *) V="GR13Hcam_v4gv GR13_v4gv";; esac
for l in $V; do ( unset GS_NOOLD GS_CAM GR_ROI_BUF; bash $( [ -f ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes_noad/$l.sh ] && echo ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes_noad || echo $L )/$l.sh $K $IN $O/$l > $O/logs/$l.log 2>&1 ) & done; wait
gate() { # SCENE TAG  (v4: nuScenes candidates first get m_assembly_comove_ds keep mode vs IN: re-landed poles keep their measured top,
  #   arm / heads stay at their IN height, only the foot is stretched -> no D31 floating heads / D64 arm off its LiDAR line)
  while [ $(jobs -rp | wc -l) -ge ${GATE_PAR:-8} ]; do sleep 2; done   # thr: cap concurrent gate jobs (was unbounded: 24 candidates x full gate stack at once -> 25-44 cores per job); same commands, same results
  local S=$1; echo "$1 $2" >> $O/gated.lst
  case $K in nuscenes*) local C=$(dirname $1)/cm; $GPY $H/ds/lanes/GR13camv4/mods/m_assembly_comove_ds.py --in $1 --ref $IN --out $C --mode keep > $O/logs/cm_$2.log 2>&1 && [ -s $C/scene.json ] && S=$C/scene.json;; esac
  $GPY $W/gguard.py $K $S $O/guard_$2.json > $O/logs/guard_$2.log 2>&1 &
  ( cd $W && $GPY ${GATE_PY:-$W/accept_gt_gt1b.py} $K $S $IN $O/gt_$2 --ground > $O/logs/gt_$2.log 2>&1 ) & }
for l in $V; do for v in $(cat $O/$l/variants.txt 2>/dev/null | grep -v _mk2); do [ -s $O/$l/$v/scene.json ] && gate $O/$l/$v/scene.json ${l}__$v; done; done; wait
regate() { local T=$O/regate_$(date +%H%M%S).lst; : > $T
  for t in $(awk '{print $2}' $O/gated.lst 2>/dev/null | sort -u); do [ -s $O/gt_$t/verdict_gt.json ] && [ -s $O/guard_$t.json ] && continue; echo $t >> $T; done
  [ -s $T ] || return 0
  echo "GROUND2_LANE_v6gv $K: no gate verdict/guard for: $(tr '\n' ' ' < $T)-> re-gated once $(date +%H:%M:%S)" >> $O/LOUD_RETRY
  for t in $(cat $T); do S=$(awk -v t=$t '$2==t{print $1; exit}' $O/gated.lst); [ -d $O/gt_$t ] && mv $O/gt_$t $O/_noverdict_gt_${t}_$(date +%H%M%S); gate $S $t; done; wait
  for t in $(cat $T); do if [ ! -s $O/gt_$t/verdict_gt.json ] || [ ! -s $O/guard_$t.json ]; then echo "LOUD GROUND2_LANE_v6gv $K: candidate $t has no gate verdict/guard after one retry (see $O/logs)" | tee $O/LOUD >&2; exit 2; fi; done; }
regate
pick() { $GPY - $O <<'PY'
import json, glob, os, sys
o = sys.argv[1]; C = []
for f in glob.glob(f'{o}/gt_*/verdict_gt.json'):
    t = f.split('/')[-2][3:]; x = json.load(open(f)); gp = f'{o}/guard_{t}.json'
    a = json.load(open(gp))['above04'] if os.path.exists(gp) else 1.0
    r = 0 if 'Hcam' in t else 1 if 'G150' in t else 2
    C.append((not x['passed'], a > 0.05, ('_rl' in t) * 1, r, a, t, x['candidate']))
if not C: print('NONE'); sys.exit()
# v5cr (FREEZE6_final_b): eligible gf4 = passed and above04 <= max(above04 of the v2-only pick, 0.05) -> ranked ahead of every v2
#   candidate (family order Hcam < G150 < G inside); non-eligible gf4 ranked after all v2. v2-only pick = original rule over non-gf4 candidates.
gf = lambda t: 'gf4' in t.split('__')[0]
V2 = [c for c in C if not gf(c[5])]; cap = max(min(V2)[4] if V2 else 0.0, 0.05)
C = [c[:3] + ((c[3] if (not c[0] and c[4] <= cap) else 6 + c[3]) if gf(c[5]) else 3 + c[3],) + c[4:] for c in C]
c = min(C); json.dump(dict(tag=c[5], scene=c[6], gt1b_pass=not c[0], guard_above04=c[4], guard_pass=not c[1], n_cand=len(C)), open(f'{o}/pick.json', 'w'), indent=1)
print(c[5], int(not c[0]))
PY
}
r=$(pick); echo "pass1 $r" >> $O/logs/pick.log
if [ "$r" = NONE ]; then echo "LOUD GROUND2_LANE_v6gv $K: no ground candidate got a gate verdict (gate ${GATE_PY:-gt1b}); see $O/logs" | tee $O/LOUD >&2; exit 2; fi
if [ "${r##* }" != 1 ] && [ "$r" != NONE ]; then
  B=$(python3 -c "import json;print(json.load(open('$O/pick.json'))['scene'])")
  RELAND_REF=$IN bash $L/RELAND.sh $K $B $O/rl > $O/logs/rl.log 2>&1
  for v in $(cat $O/rl/variants.txt 2>/dev/null); do gate $O/rl/$v/scene.json rl_$v; done
  GCLIP_REF=$IN bash $L/GCLIP.sh $K $B $O/gclip > $O/logs/gclip.log 2>&1
  if [ -s $O/gclip/variants.txt ]; then RELAND_REF=$IN bash $L/RELAND.sh $K $O/gclip/gc/scene.json $O/rlgc > $O/logs/rlgc.log 2>&1
    for v in $(cat $O/rlgc/variants.txt 2>/dev/null); do gate $O/rlgc/$v/scene.json rlgc_$v; done; fi
  wait; regate; r=$(pick); echo "pass2 $r" >> $O/logs/pick.log
fi
[ -f $O/pick.json ] && cp $(python3 -c "import json;print(json.load(open('$O/pick.json'))['scene'])") $O/scene.json
exit 0
