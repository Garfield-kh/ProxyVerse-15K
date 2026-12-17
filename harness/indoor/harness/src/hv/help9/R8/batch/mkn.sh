#!/bin/bash
# mkn.sh KEY : R8 batch whole film = final.mp4 of every window in time order (frame count must equal the sum), < 60 MB -> demo_ds3/e43c/KEY.mp4;
#  sampled keys also cmp.mp4 rows -> demo_ds3/e43c/cmp/KEY.cmp.mp4. Lists for the push loop: batch/push_film.txt, batch/push_cmp.txt.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
K=$1; N=$H/R8/batch; HV=${V2B_HV}; Dm=$HV/demo_ds3/e43c; FF=${FFMPEG:-${V2B_CONDA}/envs/magick/bin/ffmpeg}; FP=${FF%ffmpeg}ffprobe; mkdir -p $Dm/cmp
cnt(){ $FP -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$1"; }
one(){ local nm=$1 out=$2 LS=$N/st/$K/$1.list sum=0 b; : > $LS
  for b in $(awk -F_ '{print $(NF-1), $0}' $N/wins/$K.txt | sort -n | cut -d" " -f2); do [ -s $HV/e42w/n6f/$b/$nm.mp4 ] || { echo "MISS $b $nm"; return 1; }; echo "file '$HV/e42w/n6f/$b/$nm.mp4'" >> $LS; sum=$((sum+$(cnt $HV/e42w/n6f/$b/$nm.mp4))); done
  local Fl=$N/st/$K/$nm.full.mp4 Tm=$Dm/.$K.$nm.tmp.mp4; $FF -nostdin -y -v error -f concat -safe 0 -i $LS -c copy -movflags +faststart $Fl || return 1
  local dur=$($FP -v error -show_entries format=duration -of csv=p=0 $Fl); local br=$(python3 -c "print(int(48e6*8/$dur/1000))")
  if [ $(stat -c %s $Fl) -lt 59000000 ]; then cp $Fl $Tm; else $FF -nostdin -y -v error -i $Fl -an -c:v libx264 -preset medium -threads 4 -b:v ${br}k -maxrate $((br*3/2))k -bufsize $((br*2))k -g 15 -pix_fmt yuv420p -movflags +faststart $Tm || return 1; fi
  local a=$(cnt $Tm) s=$(stat -c %s $Tm); rm -f "$Fl"
  [ "$a" = "$sum" ] && [ $s -lt 60000000 ] && mv -f $Tm $out && echo "OK $nm frames=$a MB=$((s/1000000))" || { echo "BAD $nm sum=$sum a=$a s=$s"; rm -f "$Tm"; return 1; }; }
one final $Dm/$K.mp4 || exit 1; echo "$K.mp4" >> $N/push_film.txt
if [ -e $N/cmp_keys/$K ]; then one cmp $Dm/cmp/$K.cmp.mp4 || exit 1; echo "$K.cmp.mp4" >> $N/push_cmp.txt; fi
