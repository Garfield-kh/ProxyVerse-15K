#!/bin/bash
# rwin.sh WIN MODE GPU : R8 batch render of one window, no orbit. MODE final: cell "gold help DeepSeek" = e42w/n6f/WIN/scene.json only -> final.mp4 (cell crop, 640 wide).
#  labels: final cell burned in as "latest" (was "gold help DeepSeek"), gold-house view as "init".
#  MODE cmp: cells before (e18w/WIN/scene.json) and after (final) -> cmp.mp4 = photo | before | after (one row), final.mp4 = after crop of the same render.
#  five-cell film: final/cmp also render cell "init" (view from the gold house) in the same pass -> gview.mp4. Source = WHOLE-HOME gold
#  ds3/starts/KEY/start_home.json put on this window's cameras (dn_scene.py hold, as ppw.sh does for gh.json) -> n6f/WIN/init_home.json.
#  Skipped when gview.mp4 is already newer than init_home.json (start_home does not change with our fixes, so pfre2 re-renders do not redo it).
#  MODE gv: backfill, "init" cell only -> gview.mp4 (final.mp4 / cmp.mp4 untouched; own render dir r_gv so it can run beside a pfre2 re-render).
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
w=$1; m=$2; g=$3; F5=$H/R8/five
#  MODE gv / orb (five-cell backfill, queued by five/lane5.sh): never exit non-zero, failures -> five/fail.txt (so glane does not re-queue or write rfail/ that kdrv watches).
#  MODE orb: WIN is a KEY -> five/orb5.sh (one orbit revolution looped to 4500 frames -> demo_ds3/e43v/orb/KEY.mp4).
if [ $m = orb ]; then bash $F5/orb5.sh $w $g > $F5/log/o_$w.log 2>&1 || echo "$(ts) orb $w" >> $F5/fail.txt; exit 0; fi
if [ $m = gv ]; then bash $0 $w gv1 $g || echo "$(ts) gv $w" >> $F5/fail.txt; exit 0; fi; [ $m = gv1 ] && m=gv
HV=${V2B_HV}; O=$HV/e42w/n6f/$w; Np=$H/pp10/$w; K=${w%_*_*}; FF=${FFMPEG:-${V2B_CONDA}/envs/magick/bin/ffmpeg}; FP=${FF%ffmpeg}ffprobe
[ -s $O/scene.json ] || { echo "FAIL noscene"; exit 1; }
#  optional fix steps applied right before render (batch/ppl_steps.sh WIN IN OUT LOG; absent = no-op). Marker O/ppl.ok.
#   Base = scene.json when it is newer than the marker (fresh upstream), else the saved scene.pre_ppl.json (only the step list changed).
SL=$H/R8/batch/ppl_steps.sh
if [ $m != gv ] && [ -s $SL ] && { [ ! -e $O/ppl.ok ] || [ $O/scene.json -nt $O/ppl.ok ] || [ $SL -nt $O/ppl.ok ]; }; then
  if [ ! -e $O/ppl.ok ] || [ $O/scene.json -nt $O/ppl.ok ] || [ ! -s $O/scene.pre_ppl.json ]; then cp $O/scene.json $O/scene.pre_ppl.json; fi
  bash $SL $w $O/scene.pre_ppl.json $O/scene.ppl.tmp.json $O/ppl_log.json > $O/ppl.out 2>&1 && mv $O/scene.ppl.tmp.json $O/scene.json && touch $O/ppl.ok || { echo "FAIL ppl"; exit 1; }
fi
HS=$R3/starts/$K/start_home.json; GH=$O/init_home.json
if [ -s $HS ] && { [ ! -s $GH ] || [ $HS -nt $GH ]; }; then $PY ${V2B_HV}/pp_v35/code/old/dn_scene.py $HS $GH.tmp $Np hold > $O/init_home.log 2>&1 && mv $GH.tmp $GH; fi
GV="init=$GH"; gv=0; [ -s $GH ] && { [ $O/gview.mp4 -nt $GH ] || gv=1; }; [ $m = gv ] && { [ -s $GH ] || { echo "FAIL nogh"; exit 1; }; gv=1; }
export CUDA_VISIBLE_DEVICES=$g HG_TORCH_GPUS=$g OMP_NUM_THREADS=2; Rd=$O/r; LG=$O/render.log; [ $m = gv ] && { Rd=$O/r_gv; LG=$O/render_gv.log; }; mkdir -p $Rd; cd $DI/eval
if [ $m = cmp ]; then CELLS=(--cell "before=$W/$w/scene.json" --cell "after=$O/scene.json"); X=1280
elif [ $m = gv ]; then CELLS=(); X=; else CELLS=(--cell "latest=$O/scene.json"); X=640; fi
[ $gv = 1 ] && { XG=$(( ${X:-0}+640 )); CELLS+=(--cell "$GV"); }
PP_LAYER=1 PP_TAPE=1 PP_TAPE_MOD=pp_tape2 timeout 1500 $PY $H/d17/render_person_sw.py "${CELLS[@]}" --ref $Np/now.json --out $Rd --tag $K --maxf 900 --fps 15 --cw 640 > $LG 2>&1 || { echo "FAIL render"; exit 1; }
cnt(){ $FP -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$1"; }
crop(){ $FF -nostdin -y -v error -threads 4 -i $Rd/row.mp4 -vf "crop=$1:ih:$2:0" -c:v libx264 -crf 18 -g 1 -pix_fmt yuv420p -movflags +faststart -an $3 || return 1; [ "$(cnt $3)" = "$n0" ]; }
n0=$(cnt $Rd/row.mp4); [ -n "$n0" ] || { echo "FAIL frames row"; exit 1; }
if [ -n "$X" ]; then crop 640 $X $O/final.tmp.mp4 || { echo "FAIL crop final"; exit 1; }; fi
if [ $gv = 1 ]; then crop 640 $XG $O/gview.tmp.mp4 || { echo "FAIL crop gview"; exit 1; }; fi
if [ $m = cmp ]; then if [ $gv = 1 ]; then crop 1920 0 $O/cmp.tmp.mp4 || { echo "FAIL crop cmp"; exit 1; }; mv $O/cmp.tmp.mp4 $O/cmp.mp4; else cp $Rd/row.mp4 $O/cmp.mp4; fi; fi
[ -n "$X" ] && mv $O/final.tmp.mp4 $O/final.mp4; [ $gv = 1 ] && mv $O/gview.tmp.mp4 $O/gview.mp4; echo "OK $w $m gv=$gv frames=$n0"
