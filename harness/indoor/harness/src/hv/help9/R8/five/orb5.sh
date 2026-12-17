#!/bin/bash
# orb5.sh KEY GPU : five-cell film orbit cell (orbit of the GOLD house). One revolution (450 frames = 30 s) of the recording WHOLE-HOME gold
#  start scene ds3/starts/KEY/start_home.json (static only; people dropped; one orbit per recording), extent + camera path of all windows -> demo_ds3/e43v/orb/KEY.rev.mp4, then looped x10 (stream copy)
#  -> demo_ds3/e43v/orb/KEY.mp4 = 4500 frames = 300 s, aligned with the film. Label "orbit".
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
K=$1; g=$2; N=$H/R8/batch; HV=${V2B_HV}; O=$HV/demo_ds3/e43v/orb; FF=${FFMPEG:-${V2B_CONDA}/envs/magick/bin/ffmpeg}; FP=${FF%ffmpeg}ffprobe; mkdir -p $O
WS=($(awk -F_ "{print \$(NF-1), \$0}" $N/wins/$K.txt | sort -n | cut -d" " -f2)); S=$T/ds3/starts/$K/start_home.json; M=start_home; [ -s $S ] || { echo "FAIL nostart $K"; exit 1; }
C=; for w in ${WS[@]}; do C=$C$H/pp10/$w/now.json,; done
export CUDA_VISIBLE_DEVICES=$g HG_TORCH_GPUS=$g PP_LAYER=1; cd $DI/eval
timeout 1800 $PY $H/R8/five/orbit5.py $S $O/$K.rev.mp4 --cams ${C%,} --n 450 --name orbit > $O/$K.log 2>&1 || { echo "FAIL orbit"; exit 1; }
$FF -nostdin -y -v error -stream_loop 9 -i $O/$K.rev.mp4 -c copy -movflags +faststart $O/.$K.tmp.mp4 || { echo "FAIL loop"; exit 1; }
n=$($FP -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 $O/.$K.tmp.mp4); [ "$n" = 4500 ] || { echo "FAIL frames $n"; exit 1; }
mv -f $O/.$K.tmp.mp4 $O/$K.mp4; echo "OK $K orbit win=$M frames=$n $(tail -n 1 $O/$K.log)"
