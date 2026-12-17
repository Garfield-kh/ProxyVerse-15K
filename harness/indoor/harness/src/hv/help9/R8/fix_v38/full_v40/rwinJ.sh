#!/bin/bash
# rwinJ.sh WIN GPU: render the "latest" cell of full_v40/run/WIN/final.json -> full_v40/rend/WIN/final.mp4 (640 wide).
#  Renderer d17/render_person_sw.py with the person layer and floor tape (PP_LAYER=1 PP_TAPE=1 pp_tape2), maxf 900, fps 15.
#  "init" cell: reuse e42w/n6f/WIN/gview.mp4 when it is up to date (newer than its init_home.json, which is newer than
#  start_home.json); else build init_home.json here and render it in the same pass -> rend/WIN/gview.mp4.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
w=$1; g=$2; FD=$H/R8/fix_v38/full_v40; N=${V2B_HV}/e42w/n6f/$w; O=$FD/rend/$w; Np=$H/pp10/$w; K=${w%_*_*}
FF=${FFMPEG:-${V2B_CONDA}/envs/magick/bin/ffmpeg}; FP=${FF%ffmpeg}ffprobe; S=$FD/run/$w/final.json
[ -s $S ] || { echo "FAIL nofinal"; exit 1; }; mkdir -p $O
HS=$R3/starts/$K/start_home.json; gv=0
if ! { [ -s $N/gview.mp4 ] && [ $N/gview.mp4 -nt $N/init_home.json ] && [ $N/init_home.json -nt $HS ]; }; then
  GH=$O/init_home.json
  if [ -s $HS ] && { [ ! -s $GH ] || [ $HS -nt $GH ]; }; then $PY ${V2B_HV}/pp_v35/code/old/dn_scene.py $HS $GH.tmp $Np hold > $O/init_home.log 2>&1 && mv $GH.tmp $GH; fi
  [ -s $GH ] && { [ $O/gview.mp4 -nt $GH ] || gv=1; }
fi
export CUDA_VISIBLE_DEVICES=$g HG_TORCH_GPUS=$g OMP_NUM_THREADS=2; Rd=$O/r; rm -rf $Rd; mkdir -p $Rd; cd $DI/eval
CELLS=(--cell "latest=$S"); [ $gv = 1 ] && CELLS+=(--cell "init=$O/init_home.json")
PP_LAYER=1 PP_TAPE=1 PP_TAPE_MOD=pp_tape2 timeout 1500 $PY $H/d17/render_person_sw.py "${CELLS[@]}" --ref $Np/now.json --out $Rd --tag $K --maxf 900 --fps 15 --cw 640 > $O/render.log 2>&1 || { echo "FAIL render"; exit 1; }
cnt(){ $FP -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$1"; }
crop(){ $FF -nostdin -y -v error -threads 4 -i $Rd/row.mp4 -vf "crop=$1:ih:$2:0" -c:v libx264 -crf 18 -g 1 -pix_fmt yuv420p -movflags +faststart -an $3 || return 1; [ "$(cnt $3)" = "$n0" ]; }
n0=$(cnt $Rd/row.mp4); [ -n "$n0" ] || { echo "FAIL frames row"; exit 1; }
crop 640 640 $O/final.tmp.mp4 || { echo "FAIL crop final"; exit 1; }
if [ $gv = 1 ]; then crop 640 1280 $O/gview.tmp.mp4 || { echo "FAIL crop gview"; exit 1; }; mv $O/gview.tmp.mp4 $O/gview.mp4; fi
mv $O/final.tmp.mp4 $O/final.mp4; rm -rf $Rd; echo "OK $w gv=$gv frames=$n0"
