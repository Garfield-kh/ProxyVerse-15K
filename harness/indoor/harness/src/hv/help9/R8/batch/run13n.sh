#!/bin/bash
# run13n.sh (R8 batch copy of v13/run13.sh: same chain, post13 people layer NOT launched; people/render go to the main queue)
# run13.sh KEY GPU fwd [nobase] (v13 = run11 with decide13: every model call is official deepseek-flash through v13/dsfwd.py, token read inside python; per-call use in RV/use/KEY.tsv): frozen e12g recipe (decide8 move_guard4 size_guard, gate9 in place of gate8 because gate8 reads the reference's gap table), then clip and class. Round e18..e18g. Then post11 in background.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
K=$1; G=$2; U=$3; NB=$4; R=e18; t0=$(date +%s); mkdir -p $R3/dec; fail(){ echo "$(ts) E_FAIL $K $1" >> $L; exit 1; }
echo "$(ts) E_START $K g$G $(hostname | tail -c 6) $U" >> $L
if [ "$NB" != nobase ]; then bash $V/base13.sh $G $K; grep -q "BASE_OK $K .*v13" $R3/base.log || fail "base $(tail -1 $R3/logs/${K}_prep.log $R3/logs/${K}_base.log 2>&1 | tail -1 | cut -c1-120)"; bash $X/pack3f.sh $K $G >> $RV/after.log 2>&1 || fail pack; grep -q "_fbh" $R3/starts/$K/FROM && fail fbh_home; fi
tb=$(date +%s); export CUDA_VISIBLE_DEVICES=$G HG_TORCH_GPUS=$G OMP_NUM_THREADS=3
mkdir -p $RV/use; export DSFWD_USE=$RV/use/$K.tsv DSFWD_KEY=$K; timeout 3600 $PY $V/decide13.py $K $G $U $R > $R3/dec/${R}_$K.log 2>&1 || fail "decide: $(tail -1 $R3/dec/${R}_$K.log | cut -c1-120)"
td=$(date +%s)
$PY $X/move_guard4.py $K $R ${R}m > $R3/dec/mg_${R}_$K.log 2>&1 || fail mg
$PY $X/size_guard.py $K ${R}m ${R}s > $R3/dec/sg_${R}_$K.log 2>&1 || fail sg
$PY $X/v9/gate9.py $K ${R}s ${R}g > $R3/dec/g9_${R}_$K.log 2>&1 || fail "gate $(tail -1 $R3/dec/g9_${R}_$K.log | cut -c1-120)"
St=$R3/starts/$K; F0=$R3/runs/${R}g/ds3/out/ds/$K/final_scene.json; O=$R3/video/${R}g/$K; mkdir -p $O; F=$O/final_clip.json; S=$O/start_clip.json
[ -s $F0 ] || fail noscene
$PY $X/guard3.py $St/start.json $F0 $O/final_guard.json > $O/guard.log 2>&1 || cp $F0 $O/final_guard.json
$PY $X/storey_clip.py $K $O/final_guard.json $F > $O/clip.log 2>&1 || cp $O/final_guard.json $F
$PY $X/storey_clip.py $K $St/start.json $S > $O/clip_start.log 2>&1 || cp $St/start.json $S
$PY $X/eye_check.py $F > $O/eye.log 2>&1
$PY - "$F" "$O/final_class.json" <<'P'
import json,sys
s=json.load(open(sys.argv[1])); s["objects"]=[o for o in s["objects"] if o.get("kind")!="human"]
for o in s["objects"]: o["category"]=str(o.get("category")).split("__#")[0]
json.dump(s,open(sys.argv[2],"w"))
P
[ -s $O/final_class.json ] || fail noclass
tok=$($PY -c "import json;d=json.load(open('$R3/runs/${R}/ds3/out/ds/$K/DECIDE.json'));print(d.get('tok_in'),d.get('tok_out'),d.get('calls'))")
use=$(awk -F"\t" '{i+=$4;o+=$5;n++} END{print "in",i,"out",o,"calls",n}' $RV/use/$K.tsv)
echo "$(ts) E_DONE $K base=$((tb-t0))s decide=$((td-tb))s total=$(( $(date +%s)-t0 ))s tok=$tok use_all=[$use]" >> $L
