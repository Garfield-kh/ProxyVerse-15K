#!/bin/bash
# a6_sample_xz.sh = a6_sample.sh with only PATH changed: prepend $CA/xzw/bin (xz wrapper: upload compression -T4 -> -T2 at finish, at most 2 concurrent compressions per host).
# a6_sample_xz2.sh = a6_sample_xz.sh with only the PATH prefix swapped to xzw2/bin (flock slot version).
# a6_sample.sh KEY GPU (add605 copy, copied from new20/n20_sample.sh; original unchanged). Changes: arm PHYSAI_DSF_A6; run our dsf_a6.py (= dsf_np.py + DeepSeek empty-response retry patch a6_dspatch.py);
#  Retry empty response 3 times; if still empty -> marker file -> SAMPLE_FAIL. Leak check scans all texts under std/, work/ in pack besides the original 3 texts (A6_LEAK_HARD=1: any hit fails; a6_seg.sh enables by default; hits recorded in leak_extra.txt). After run, use a6_sample_check.py for acceptance; do not reuse existing output dir; use an empty file for stdin.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/sb_v36/env_sb.sh
CA=$P/code/r_v37/add605_v41
SB=${S13SB:?}; K=$1; G=$2; ARM=PHYSAI_DSF_A6; OUT=$T/ds/out/$ARM/$K; LR=${PV_LOCAL_DIR:-/tmp}/dsloop_physai/b30/$ARM/$K; RUN=$T/ds/runs/b30/$ARM/$K; PACK=$T/ds/packs/runs/src-a/$K
done_() { [ -e $OUT/final/ROUNDS_UPLOAD_DONE ] && [ -s $OUT/final/scene.json ]; }
[ -e $RUN ] && { echo "SAMPLE_FAIL preexisting run dir $RUN"; exit 8; }
[ -e $OUT ] && { echo "SAMPLE_FAIL preexisting output dir $OUT (do not reuse, do not overwrite; before retry move it away with a6_retry.sh)"; exit 8; }
mkdir -p ${PV_LOCAL_DIR:-/tmp}/dsloop_physai/b30/$ARM $SB/slog; chmod 755 ${PV_LOCAL_DIR:-/tmp}/dsloop_physai ${PV_LOCAL_DIR:-/tmp}/dsloop_physai/b30 ${PV_LOCAL_DIR:-/tmp}/dsloop_physai/b30/$ARM
t0=$(date +%s); MARK=$SB/slog/$K.empty_mark; [ -e $MARK ] && mv $MARK $MARK.$(date +%s)
if ! [ -e $PACK/inputs_manifest.txt -a -e $PACK/std/prompt_std1.txt -a -e $PACK/work/points.npz ]; then
  timeout 1800 bash $T/ds/mk_pack.sh $K $G > $SB/slog/$K.pack.log 2>&1 < $CA/empty.txt || { echo "PACK_FAIL rc=$?"; exit 3; }; fi
python3 - $PACK $SB/slog/$K.leak_extra.txt <<'PY' || { echo LEAK; exit 4; }
import sys, os; from pathlib import Path
P=Path(sys.argv[1]); bad=[]; extra=[]; PATS=("gold_","physai_pilot/gold","hfinal","gold/runs","gold/expert")
core={P/"std/prompt_std1.txt", P/"work/TASK.md", P/"work/FORMAT.md"}
def hits(f):
    s=f.read_text(errors="replace").replace("gold_seqrun_v20","")
    return [pat for pat in PATS if pat in s]
for f in core:
    if f.exists(): bad += [f"{f.name}:{h}" for h in hits(f)]
for sub in ("std","work"):
    for f in (P/sub).rglob("*"):
        if f in core or not f.is_file() or f.suffix.lower() not in (".txt",".md",".json",".py",".yaml",".yml",".tsv",".csv") or f.stat().st_size>5_000_000: continue
        try: extra += [f"{f.relative_to(P)}:{h}" for h in hits(f)]
        except Exception as e: extra.append(f"{f.name}:ERR")
open(sys.argv[2],"w").write("\n".join(extra)+("\n" if extra else ""))
if os.environ.get("A6_LEAK_HARD")=="1": bad += extra
print("leak_check", bad or "clean", "extra", len(extra)); sys.exit(1 if bad else 0)
PY
PY=${PV_PY_V2B_PHMR:-python}
( export PATH=$CA/xzw2/bin:$T/ds/bin:$PATH LC_API_URL=$SB_API LC_MAX_CNY=3 LC_MIN_BALANCE=0 PYTHONUNBUFFERED=1 LC_ENDPOINT=$SB_EPN LC_SANDBOX=setpriv LC_RUNS=${PV_LOCAL_DIR:-/tmp}/dsloop_physai BLK_HOST=selfloop BLK_SELF=1 PYTHONNOUSERSITE=1 DS_ARM=$ARM
  export LC_METHOD=METHOD_R1B.md LC_SNIPPETS=SNIPPETS_R1B.md LOOP_TOOLS=shape_tools.py,v4/sil_check.py,v4/obj_alarm.py,v4/eave_check.py,dsutil.py,r5g5/astra_lib LC_STAGE_SCALE=0.5
  export A6_EMPTY_MARK=$MARK
  eval "$(python3 -c "import json,shlex;d=json.load(open('$T/ds/profile_R12C.json'));print(' '.join('export %s=%s'%(k,shlex.quote(v)) for k,v in d.items()))")"
  cd ${PV_WORK}/ext/pv_src/v2b_dsloop/code_seqrun_v20/lowcost/ds_loop
  exec timeout 28800 nice -n 5 $PY -u $CA/dsf_a6.py --key $K --gpu $G --arm $ARM ) > $SB/slog/$K.run.log 2>&1 < $CA/empty.txt
rc=$?
for i in $(seq 60); do done_ && break; sleep 10; done
[ -d $LR ] && [ ! -e $RUN ] && { mkdir -p $(dirname $RUN); mv $LR $RUN; }
[ -s $MARK ] && { echo "SAMPLE_FAIL empty_response rc=$rc"; exit 6; }
done_ || { echo "SAMPLE_FAIL rc=$rc no_final"; exit 5; }
# Acceptance: rc!=0, fatal/api_error in log, no end, too few reply rounds, scene same as initial -> always fail; do not proceed downstream
python3 $CA/a6_sample_check.py $K $ARM $rc > $SB/slog/$K.check.txt 2>&1 || { echo "SAMPLE_FAIL $(tail -1 $SB/slog/$K.check.txt | cut -c1-200)"; exit 7; }
echo "SAMPLE_DONE $(( $(date +%s)-t0 ))s"
