#!/bin/bash
# rendJ.sh KEY GPU [GPU...]: after the repair chain (chainJ.py per window + seampassJ.py), render every window of the recording
#  (rwinJ.sh, two windows per GPU at a time), the orbit cell (orbJ.sh) and the review film (mkfilmJ.sh).
#  A window whose rend/WIN/final.mp4 is newer than run/WIN/final.json is skipped. Logs in full_v40/log/.
K=$1; shift; GS=("$@"); [ ${#GS[@]} -gt 0 ] || { echo "usage: rendJ.sh KEY GPU [GPU...]"; exit 1; }
D=$(cd "$(dirname "$0")" && pwd); H=${V2B_HV}/help9; WN=${RF_WINS:-$H/R8/batch/wins}; FD=$H/R8/fix_v38/full_v40; mkdir -p $FD/log
E=$FD/log/.empty_stdin; : > $E      # child jobs get an empty stdin (ffmpeg must not read the terminal)
bash $D/orbJ.sh $K ${GS[0]} > $FD/log/o_$K.out 2>&1 < $E &
i=0; for w in $(cat $WN/$K.txt); do R=$FD/rend/$w/final.mp4
  [ -s $R ] && [ $R -nt $FD/run/$w/final.json ] && continue
  g=${GS[$(( i % ${#GS[@]} ))]}; i=$((i+1))
  bash $D/rwinJ.sh $w $g > $FD/log/r_$w.out 2>&1 < $E &
  [ $(( i % (${#GS[@]}*2) )) = 0 ] && wait
done; wait
bad=$(for w in $(cat $WN/$K.txt); do [ -s $FD/rend/$w/final.mp4 ] || echo $w; done)
[ -z "$bad" ] || { echo "FAIL render: $bad"; exit 1; }
tail -n 1 $FD/log/o_$K.out | grep -q ^OK || { echo "FAIL orbit: $(tail -n 1 $FD/log/o_$K.out)"; exit 1; }
bash $D/mkfilmJ.sh $K < $E
