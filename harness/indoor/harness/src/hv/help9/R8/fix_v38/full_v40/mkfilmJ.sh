#!/bin/bash
# mkfilmJ.sh KEY: review film -> full_v40/film/KEY.mp4, one row of 640x480 cells, crf 30, GOP 15, 4500 frames checked:
#  input (pp10/WIN/frames) | latest (rend/WIN/final.mp4 concat) | init (e42w/n6f/WIN/gview.mp4, or rend/WIN/gview.mp4 when
#  re-rendered) | orbit (full_v40/orb/KEY.mp4). This film is the input of refine_v41/refine_roll.sh film.
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4
K=$1; H=${V2B_HV}/help9; WN=${RF_WINS:-$H/R8/batch/wins}; P=$H/pp10; FD=$H/R8/fix_v38/full_v40; O=$FD/film; F=${V2B_HV}/e42w/n6f
FF=${FFMPEG:-${V2B_CONDA}/envs/magick/bin/ffmpeg}; FP=${FF%ffmpeg}ffprobe; FT=${PV_FONT:-/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf}; T=$O/.tmp/$K; mkdir -p $O/.tmp
cnt(){ $FP -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 "$1"; }
OB=$FD/orb/$K.mp4
rm -rf $T; mkdir -p $T; i=0; : > $T/gv.list; : > $T/lt.list
for w in $(awk -F_ "{print \$(NF-1), \$0}" $WN/$K.txt | sort -n | cut -d" " -f2); do
  g=$FD/rend/$w/gview.mp4; [ -s $g ] && [ $g -nt $F/$w/gview.mp4 ] || g=$F/$w/gview.mp4
  [ -s $g ] || { echo "$K MISS gview $w"; exit 1; }; echo "file '$g'" >> $T/gv.list
  [ -s $FD/rend/$w/final.mp4 ] || { echo "$K MISS latest $w"; exit 1; }; echo "file '$FD/rend/$w/final.mp4'" >> $T/lt.list
  for f in $(ls $P/$w/frames | sort); do ln -s $P/$w/frames/$f $T/$(printf %05d $i).jpg; i=$((i+1)); done; done
[ $i = 4500 ] || { echo "$K FAIL photo frames $i"; exit 1; }
[ -s $OB ] && [ "$(cnt $OB)" = 4500 ] || { echo "$K FAIL orbit"; exit 1; }
lab(){ echo "scale=640:480,setsar=1,drawbox=x=0:y=0:w=iw:h=22:color=black:t=fill,drawtext=fontfile=$FT:text=$1:x=5:y=4:fontsize=14:fontcolor=0xffff00"; }
$FF -nostdin -y -v error -framerate 15 -i $T/%05d.jpg -f concat -safe 0 -i $T/lt.list -f concat -safe 0 -i $T/gv.list -i $OB -filter_complex \
  "[0:v]$(lab input)[a];[1:v]$(lab latest)[b];[2:v]$(lab init)[c];[3:v]$(lab orbit)[d];[a][b][c][d]hstack=inputs=4" \
  -frames:v 4500 -an -c:v libx264 -preset medium -crf 30 -g 15 -threads 4 -pix_fmt yuv420p -movflags +faststart $O/.tmp/$K.mp4 || { echo "$K FAIL encode"; exit 1; }
n=$(cnt $O/.tmp/$K.mp4); [ "$n" = 4500 ] || { echo "$K FAIL out frames $n"; exit 1; }
mv -f $O/.tmp/$K.mp4 $O/$K.mp4; rm -rf $T; echo "OK $K frames=$n MB=$(( $(stat -c %s $O/$K.mp4)/1000000 ))"
