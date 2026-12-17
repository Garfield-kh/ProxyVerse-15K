#!/bin/bash
CODE=${V2B_CLEAN_CODE:-$(cd "$(dirname "$0")" && pwd)}   # [rel_pipe] code dir = this copy (override with V2B_CLEAN_CODE)
# rwin_clean_fast2.sh (R3): = rwin_clean_fast.sh + MAN env (manifest, default C/manifest.tsv).
# rwin_clean_fast.sh (R3): = rwin_clean.sh with render_person_sw_nolabel_fast.py (gpu_render_fast tile culling); OUTROOT env (default C/wm).
# rwin_clean.sh WIN GPU (clean_v43): re-render one p2v training white-model clip without the name box.
# Scene/options identical to the original render (rwinJ.sh / refine_roll.sh / rend6.sh / grender.sh / batch/rwin.sh final:
#  render_person_sw.py --cell "latest=SCENE" --ref help9/pp10/WIN/now.json --maxf 900 --fps 15 --cw 640, PP_LAYER=1 PP_TAPE=1 pp_tape2,
#  crop of the second cell), only renderer = code/render_person_sw_nolabel.py (no namebox on scene cells).
# Scene and n_input from manifest.tsv. Output wm/WIN/final.mp4; frame count must equal n_input and the source clip.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
C=${V2B_HV}/clean_v43; w=$1; g=$2; [ -n "$w" ] || exit 1
row=$(awk -F"\t" -v w=$w '$1==w' ${MAN:-$C/manifest.tsv} | head -n 1); [ -n "$row" ] || { echo "FAIL nomanifest"; exit 1; }
n=$(echo "$row" | cut -f3); SRC=$(echo "$row" | cut -f4); S=$(echo "$row" | cut -f5); K=${w%_*_*}; O=${OUTROOT:-$C/wm}/$w; Np=$H/pp10/$w
FF=${FFMPEG:-ffmpeg}; FP=${FF%ffmpeg}ffprobe
[ -s $S ] || { echo "FAIL noscene"; exit 1; }; mkdir -p $O
export CUDA_VISIBLE_DEVICES=$g HG_TORCH_GPUS=$g OMP_NUM_THREADS=2; Rd=$O/r; rm -rf "${Rd:?}"; mkdir -p $Rd; cd $DI/eval
PP_LAYER=1 PP_TAPE=1 PP_TAPE_MOD=pp_tape2 timeout 1500 nice -n 19 $PY $CODE/render_person_sw_nolabel_fast.py --cell "latest=$S" --ref $Np/now.json --out $Rd --tag $K --maxf 900 --fps 15 --cw 640 > $O/render.log 2>&1 0<&- || { echo "FAIL render"; exit 1; }
cnt(){ $FP -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$1" 0<&-; }
n0=$(cnt $Rd/row.mp4); [ "$n0" = "$n" ] || { echo "FAIL frames row=$n0 n_input=$n"; exit 1; }
nice -n 19 $FF -nostdin -y -v error -threads 2 -i $Rd/row.mp4 -vf "crop=640:ih:640:0" -c:v libx264 -crf 18 -g 1 -pix_fmt yuv420p -movflags +faststart -an $O/final.tmp.mp4 0<&- || { echo "FAIL crop"; exit 1; }
[ "$(cnt $O/final.tmp.mp4)" = "$n" ] || { echo "FAIL crop frames"; exit 1; }
mv $O/final.tmp.mp4 $O/final.mp4; rm -rf "${Rd:?}"; echo "OK $w frames=$n"
