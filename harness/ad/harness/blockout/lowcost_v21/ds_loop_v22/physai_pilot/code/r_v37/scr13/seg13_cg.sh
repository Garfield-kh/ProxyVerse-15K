#!/bin/bash
# seg13_cg.sh = seg13.sh with one line changed: load1>=85 gate -> cg_wait (per-host core limit, overridable by conf/ddcg.<host>)
# [scr13 copy of code/r_v37/seg82_v13.sh] usage seg13.sh KEY GPU TAG ENTRY: full mode (not reduced, 90 rounds / 25 minutes as the original); VLM VLM_EP2 via gateway d_dd (qwen3.8); logs / completion records in r_v37/scr13; rec stays r_v37/rec/KEY+TAG (new name); ev75/det_v37 moved out.
# physai-R_v37-v13 (development version, v12 fixed): = v11 + road vegetation block check / Qwen / delete tool + hanging grass wall option + crown-trunk gap gate by id / tree_connect / template connected + crown lifting per the teacher contract + early stop on idle rounds; 90 rounds / 25 minutes per segment
# seg82_v6.sh (code v6/ from round 6 on) KEY GPU [TAG] (R_v37): one refine segment: wait for VLM -> dd82/dd_agent (entry = final of r_v34/sb_v36/vid/KEY/src.json) -> ev75 (three versions on gold segments) -> det_v37 before/after. Output r_v37/rec/KEY.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/sb_v36/env_sb.sh
K=$1; GPU=$2; TAG=${3:-}; ENTRY=$4; LITE=0; N8=$P/code/r_v37/v13; O=$P/r_v37; GPY=${PV_PY_GEOMCHK:-python}
export NUMPY_MADVISE_HUGEPAGE=0 VLM_EP=${VLM_EP:-${V2B_QWEN_BASE}/v1/chat/completions}
# narrow VLM questions all go to qwen3.8 (at most 4 streams per driving instance).
# segments use the assigned qwen3.8 instance; 1 stream per segment (at most 4 driving segments -> <= 4 streams per instance). If the assigned instance is down do not switch to the other one (would exceed 4 streams); the 30B model is retired, so wait for qwen3.8 to recover (wait / requeue logic below).
# DeepSeek only decides / picks tools (dd_agent unchanged). enable_thinking=false is added by vlm_tree.py from the model name. VLM_EP2 can override.
Q8A=${V2B_QWEN_BASE}/v1; Q8B=${V2B_QWEN_BASE}/v1
Q1=$Q8A
export VLM_EP2=${S13_GW:?}/$K/d_dd/v1/chat/completions VLM_MODEL=qwen3.8 VLM_PAR=2; [ -n "${VLM_EP2:-}" ] || export VLM_EP2=$Q1/chat/completions VLM_MODEL=qwen3.8 VLM_PAR=1
O2=$O; O=$P/r_v37/scr13; mkdir -p $O2/rec $O/log; L=$O/log/$K$TAG.log; echo "$(now) start gpu=$GPU" >> $L
VE=${VLM_EP2:-$VLM_EP}; echo "$(now) vlm=$VE" >> $L
for i in $(seq 1 60); do curl -s -m3 ${VE%/chat/completions}/models | grep -q qwen3.8 && break; echo "$(now) wait qwen3.8 $VE" >> $L; sleep 20; done
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/common/cg_ok.sh; _HS=${PV_HOST_TAG:-local}; _L=${DDCG_LIMIT:-$(pv_cap 100)}; _L=$(cat ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41/conf/ddcg.$_HS 2>&- || echo $_L); cg_wait $_L "seg13_cg $K"   # the old load1>=85 gate replaced by cgroup cores actually in use < per-host limit (overridable by conf/ddcg.<host>)
E=$(realpath $ENTRY)   # ENTRY_DIR=entry13e: use the new entry for segments passed by the new road gate   # v13: entry = rf output (49 regular segments plus the fix1 rerun in the pipeline)
if ! curl -s -m5 ${VE%/chat/completions}/models | grep -q qwen3.8; then echo "$(now) VLM_DOWN requeue" >> $L; sleep 120; mv $O/claim_none/$K $O/claim$TAG/.vlmdown_${K}_$(date +%s) 2>/dev/null; exit 3; fi
# v13i (reduced flow, LITE=1): all new checks (hard gate items) are 0 at entry -> no DeepSeek call, the entry is taken as the output; with alerts -> DeepSeek at most 3 rounds (45 calls / 15 minutes)
NODS=0; TURNS=90; MINS=25
LITE=0  # touch r_v37/FULL_DS: segments started afterwards run the full DeepSeek flow instead of the reduced one
if [ "${LITE:-0}" = 1 ]; then
  NA=$(DD82_REC= $GPY -W ignore $N8/det_v37.py $E $K 2>/dev/null | tail -1 | python3 -c "import json,sys; c=json.loads(sys.stdin.read()).get('counts',{}); H=('tree','bury','ego','spike','roof','photo_pending','hill_wall','crown_gap','road_veg','trunk_tilt'); print(sum(int(c.get(h) or 0) for h in H))" 2>/dev/null)
  echo "$(now) lite alarms=${NA:-ERR}" >> $L
  if [ "$NA" = 0 ]; then NODS=1; else export MAX_ROUNDS=3; TURNS=45; MINS=15; fi
fi
if [ $NODS = 1 ]; then R0=$O2/rec/$K$TAG; mkdir -p $R0; cp $E $R0/scene_start.json; cp $E $R0/scene_final.json; echo '{"p": 0, "c": 0, "calls": 0, "cached": 0, "no_ds": 1}' > $R0/usage.json; touch $R0/NO_DS; rc=0; echo "$(now) NO_DS" >> $L
else (cd $N8/dd82; $GPY -u dd_agent.py $K $E $GPU env --turns $TURNS --mins $MINS ${TAG:+--tag $TAG} > $O/log/dd_$K$TAG.out 2>&1 < /dev/null); rc=$?; fi; echo "$(now) dd_end rc=$rc" >> $L; if [ $rc = 4 ]; then echo "$(now) FAIL selfcheck $(head -c 300 $O/rec/$K$TAG/SELFCHECK_FAIL)" >> $L; echo "$K$TAG SELFCHECK_FAIL $(now)" >> $O/seg_done.txt; exit 4; fi; if grep -q VLM_DOWN $O/log/dd_$K$TAG.out; then mv $O/rec/$K$TAG $O/rec/.vlmdown_${K}${TAG}_$(date +%s); mv $O/claim$TAG/$K $O/claim$TAG/.vlmdown_${K}_$(date +%s); echo "$(now) VLM_DOWN requeued" >> $L; exit 3; fi
R=$O2/rec/$K$TAG; [ -s $R/scene_final.json ] || { echo "$(now) FAIL no scene_final" >> $L; exit 1; }
# [scr13] ev75 and det_v37 before/after (evaluation/diagnostic json only, not read downstream) moved to the separately timed diag step of scratch13
echo "$(now) DONE" >> $L; echo "$K$TAG DONE $(now)" >> $O/seg_done.txt
