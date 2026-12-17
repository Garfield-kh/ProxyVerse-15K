#!/bin/bash
# refine_roll.sh MODE STEP [ARGS]
#  One pass = chain result (full_v40/run, read only) -> guard (refine_v41/guard.py) -> wobfix v10 (WOB_ONLY=1) -> seamfix again -> re-render only the
#  windows whose scene changed -> three-panel film  input | auto | auto + fix  (only the right panel is new).
#  MODE = main : the 810 no-gold recordings (full_v40/run)        -> refine_v41/full/   film3/KEY.mp4 1920x480, 4500 frames
#         gold : the gold recordings of task B (full_v40/goldB/run) -> refine_v41/fullB/  film/KEY.mp4 (six-cell page film, 5th cell replaced)
#  Env overrides (trial runs): RF_XF=<push subdirectory under V2B_PUSH_DEST> RF_OUT=<out dir> RF_WINS=<dir of KEY.txt> RF_RLIST=<file: only these windows are rendered>
#  STEP:
#   cpu [NWORK=4] [NPAR=4]  per recording (claimed, resumable): guard on every window -> wobfix -> seamfix + check -> OUT/seam/KEY/{rerender.txt,done}.
#                           NWORK recordings at a time, NPAR windows each (NWORK*NPAR <= 16).  Ends with OUT/cpu.done when every recording is done.
#   render GPU...           one lane per argument (repeat a card for 2 lanes).  Stream: takes windows of finished recordings as they appear, ends when
#                           cpu.done exists and nothing is left.  Same renderer / options as rwinJ.sh -> OUT/rend/WIN/final.mp4.  May run on another node (shared work tree).
#   film [NPAR=8]           stream: a recording is cut as soon as all its re-rendered windows are there; recordings without a changed window get no film.
#   push                    loop, every 5 min rsync OUT/film3 -> $V2B_PUSH_DEST/$XF/ until cpu/render/film are finished (or OUT/PUSHSTOP).
#   lists | stat            aggregate rerender.txt / keys.txt ; counts.
#  Stop file: OUT/RSTOP (all steps stop taking new work).  Load >= 95: cpu / film wait.
MODE=$1; STEP=$2; shift 2
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
FD=$H/R8/fix_v38/full_v40; RD=$H/R8/fix_v38/refine_v41; FF=${FFMPEG:-${V2B_CONDA}/envs/magick/bin/ffmpeg}; FP=${FF%ffmpeg}ffprobe; FT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
case "$MODE" in
  main) SRC=$FD;       OUT=$RD/full;  WINS=$H/R8/batch/wins; XF=refine_3p ;;
  gold) SRC=$FD/goldB; OUT=$RD/fullB; WINS=$FD/goldB/wins;   XF=refine_6p ;;
  *) echo "usage: refine_roll.sh main|gold cpu|render|film|push|lists|stat [args]"; exit 1 ;;
esac
XF=${RF_XF:-$XF}; OUT=${RF_OUT:-$OUT}; WINS=${RF_WINS:-$WINS}; export RF_OUT=$OUT RF_WINS=$WINS
RUN=$SRC/run; mkdir -p $OUT/log $OUT/g $OUT/w $OUT/seam $OUT/kclaim $OUT/rclaim $OUT/fclaim; cd $RD || exit 1
cnt(){ $FP -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 "$1"; }
lab(){ echo "drawbox=x=0:y=0:w=iw:h=22:color=black:t=fill,drawtext=fontfile=$FT:text='$1':x=5:y=4:fontsize=14:fontcolor=0xffff00"; }
# harness (H3): CPU gate by cgroup cores instead of load average. On shared nodes load1 stays high (95-130) while the
# job's cgroup is far below its quota, so a load gate can wait forever. Used cores = delta of cgroup cpu.stat usage_usec over
# RF_CG_INT seconds (default 5); limit = cpu.max quota / period (no quota: nproc). Waits while used > RF_CG_PCT % of the limit
# (default 90) or > RF_CG_CORES cores when that is set. A wait longer than 15 min is written once to $OUT/log/waitload.log.
# cgroup v1 fallback: cpuacct.usage (ns) and cpu.cfs_quota_us / cpu.cfs_period_us. No cgroup files: no gate.
cgcores(){ local a b i=${RF_CG_INT:-5}   # used cores x 100 over the last i seconds
  if [ -f /sys/fs/cgroup/cpu.stat ]; then a=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep $i; b=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); echo $(( (b-a)/(i*10000) ))
  elif [ -f /sys/fs/cgroup/cpuacct/cpuacct.usage ]; then a=$(cat /sys/fs/cgroup/cpuacct/cpuacct.usage); sleep $i; b=$(cat /sys/fs/cgroup/cpuacct/cpuacct.usage); echo $(( (b-a)/(i*10000000) ))
  else echo 0; fi; }
cglimit(){ local q=max p=100000   # cgroup core limit x 100
  if [ -f /sys/fs/cgroup/cpu.max ]; then read q p < /sys/fs/cgroup/cpu.max
  elif [ -f /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); [ "$q" = -1 ] && q=max; fi
  if [ "$q" = max ]; then echo $(( $(nproc)*100 )); else echo $(( q*100/p )); fi; }
waitload(){ local lim u t0=$(date +%s) said=0
  if [ -n "$RF_CG_CORES" ]; then lim=$(( RF_CG_CORES*100 )); else lim=$(( $(cglimit)*${RF_CG_PCT:-90}/100 )); fi
  while u=$(cgcores); [ $u -gt $lim ]; do [ -e $OUT/RSTOP ] && exit 2
    if [ $said = 0 ] && [ $(( $(date +%s)-t0 )) -ge 900 ]; then echo "$(date +%m-%d_%H:%M) waitload: cgroup uses $((u/100)) cores > gate $((lim/100)) for 15 min" >> $OUT/log/waitload.log; said=1; fi
    sleep 25; done; }
keys(){ ls $WINS | grep '\.txt$' | sed 's/\.txt$//'; }
lists(){ cat $OUT/seam/*/rerender.txt 2>&- | grep . > $OUT/rerender.tmp; mv $OUT/rerender.tmp $OUT/rerender.txt; sed 's/_[0-9]*_[0-9]*$//' $OUT/rerender.txt | sort -u > $OUT/keys.txt; }

cpu_key(){ K=$1; NP=$2; ws=$(cut -d" " -f1 $WINS/$K.txt | grep .); n=0
  for w in $ws; do      # guard (needs the chain record; a window without one keeps its final.json)
    [ -s $RUN/$w/chain.jsonl ] || continue; [ -s $OUT/g/$w/log.json ] && continue; mkdir -p $OUT/g/$w
    ( $PY $RD/guard.py $w $OUT/g $RUN > $OUT/g/$w/out.txt 2>&1 || echo "FAIL guard $w" >> $OUT/fail.txt ) &
    n=$((n+1)); [ $((n % NP)) = 0 ] && wait
  done; wait; n=0
  for w in $ws; do      # wobfix on guard's scene when guard changed the window, else on the chain's final
    f=$OUT/g/$w/final.json; [ -s $f ] || f=$RUN/$w/final.json; [ -s $f ] || { echo $w >> $OUT/missing.txt; continue; }
    [ -s $OUT/w/$w/log.json ] && [ $OUT/w/$w/log.json -nt $f ] && continue; mkdir -p $OUT/w/$w
    ( WOB_ONLY=1 WOB_QUIET=1 $PY $RD/wobfix.py $f $OUT/w/$w/after.json $OUT/w/$w/log.tmp.json > $OUT/w/$w/out.txt 2>&1 && mv $OUT/w/$w/log.tmp.json $OUT/w/$w/log.json || echo "FAIL wobfix $w" >> $OUT/fail.txt
      grep -q '"changed": true' $OUT/w/$w/log.json 2>&1 || rm -f "$OUT"/w/"$w"/after.json ) &
    n=$((n+1)); [ $((n % NP)) = 0 ] && wait
  done; wait
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=$FD/pyhook${PYTHONPATH:+:$PYTHONPATH} $PY $RD/refine_seam.py $MODE $K >> $OUT/log/seam.out 2>&1 0<&-
}

case "$STEP" in
cpu)
  NW=${1:-4}; NP=${2:-4}; [ $((NW * NP)) -le 16 ] || { NW=4; NP=4; }; rm -f "$OUT"/cpu.done
  for i in $(seq $NW); do
    ( for K in $(keys); do [ -e $OUT/RSTOP ] && break; [ -e $OUT/seam/$K/done ] && continue; mkdir $OUT/kclaim/$K 2>&- || continue; waitload; cpu_key $K $NP; rmdir $OUT/kclaim/$K; done ) &
  done; wait
  nd=$(ls $OUT/seam/*/done 2>&- | wc -l); nk=$(keys | wc -l); lists
  [ $nd = $nk ] && touch $OUT/cpu.done; echo "cpu: recordings done $nd / $nk   re-render windows $(grep -c . $OUT/rerender.txt)   films to cut $(grep -c . $OUT/keys.txt)   FAIL $(grep -c . $OUT/fail.txt 2>&-)"
  ;;
render)
  G=("$@"); [ ${#G[@]} -ge 1 ] || { echo "usage: refine_roll.sh MODE render GPU..."; exit 1; }; HN=$(hostname)
  one(){ w=$1; g=$2; O=$OUT/rend/$w; S=$OUT/chain/$w/final.json; K=${w%_*_*}; [ -s $S ] || return 1
    [ -s $O/final.mp4 ] && [ $O/final.mp4 -nt $S ] && return 0
    mkdir -p $O; Rd=$O/r; rm -rf "${Rd:?}"; mkdir -p $Rd
    ( cd $DI/eval && CUDA_VISIBLE_DEVICES=$g HG_TORCH_GPUS=$g PP_LAYER=1 PP_TAPE=1 PP_TAPE_MOD=pp_tape2 timeout 1500 $PY $H/d17/render_person_sw.py --cell "latest=$S" --ref $H/pp10/$w/now.json --out $Rd --tag $K --maxf 900 --fps 15 --cw 640 > $O/render.log 2>&1 ) || { echo "FAIL render $w"; return 1; }
    n0=$(cnt $Rd/row.mp4); [ -n "$n0" ] || { echo "FAIL frames $w"; return 1; }
    $FF -nostdin -y -v error -threads 4 -i $Rd/row.mp4 -vf "crop=640:ih:640:0" -c:v libx264 -crf 18 -g 1 -pix_fmt yuv420p -movflags +faststart -an $O/final.tmp.mp4 && [ "$(cnt $O/final.tmp.mp4)" = "$n0" ] || { echo "FAIL crop $w"; return 1; }
    old=$SRC/rend/$w/final.mp4; [ -s $old ] && [ "$(cnt $old)" != "$n0" ] && { echo "FAIL framecount $w new=$n0"; return 1; }      # the film cell must stay frame-aligned
    mv $O/final.tmp.mp4 $O/final.mp4 && rm -rf "${Rd:?}" && echo "$(date +%H:%M:%S) OK $w frames=$n0"; }
  i=0
  for g in "${G[@]}"; do
    ( while :; do did=0; fin=0; [ -e $OUT/cpu.done ] && fin=1
        for d in $OUT/seam/*/; do [ -e $d/done ] || continue
          while read w; do [ -e $OUT/RSTOP ] && exit 0; [ -n "$w" ] || continue
            [ -n "$RF_RLIST" ] && ! grep -qx "$w" "$RF_RLIST" && continue
            [ -s $OUT/rend/$w/final.mp4 ] && [ $OUT/rend/$w/final.mp4 -nt $OUT/chain/$w/final.json ] && continue
            [ -e $OUT/rfail/$w ] && continue
            mkdir $OUT/rclaim/$w 2>&- || continue; one $w $g || { mkdir -p $OUT/rfail; touch $OUT/rfail/$w; }; rmdir $OUT/rclaim/$w; did=1
          done < $d/rerender.txt
        done
        [ $did = 0 ] && { [ $fin = 1 ] && break; sleep 60; }
      done ) > $OUT/log/render_${HN}_${g}_$i.log 2>&1 &
    i=$((i+1))
  done
  wait; echo "render lanes of $HN ended: OK $(cat $OUT/log/render_${HN}_*.log | grep -c ' OK ')  FAIL $(cat $OUT/log/render_${HN}_*.log | grep -c '^FAIL')"
  ;;
film)
  NPF=${1:-8}; FO=$OUT/film3; [ $MODE = gold ] && FO=$OUT/film; mkdir -p $FO/.tmp; LG=$OUT/log/film.log
  cut1(){ K=$1; o=$FO/$K.mp4; t=$FO/.tmp/$K.mp4; L=$FO/.tmp/$K.list; : > $L; newest=
    if [ $MODE = main ]; then order=$(awk -F_ '{print $(NF-1), $0}' $WINS/$K.txt | sort -n | cut -d" " -f2); else order=$(cat $WINS/$K.txt); fi
    for w in $order; do
      f=$SRC/rend/$w/final.mp4
      if grep -qx $w $OUT/seam/$K/rerender.txt; then f=$OUT/rend/$w/final.mp4; [ -s $f ] || return 3; [ -z "$newest" ] || [ $f -nt $newest ] && newest=$f; fi
      [ -s $f ] || return 3; echo "file '$f'" >> $L
    done
    [ -s $o ] && [ -n "$newest" ] && [ $o -nt $newest ] && return 0
    waitload
    if [ $MODE = main ]; then
      f=$FD/film/$K.mp4; b=${V2B_HV}/demo_ds3/e43w/$K.mp4; [ -s $f ] || { echo "$K FAIL no 4-cell film" >> $LG; return 1; }; n0=4500
      if [ -s $b ] && [ "$(cnt $b)" = 4500 ]; then
        $FF -nostdin -y -v error -i $f -i $b -f concat -safe 0 -i $L -filter_complex "[0:v]crop=640:480:0:0[a];[1:v]fps=15,crop=640:480:640:0,$(lab 'auto')[b];[2:v]fps=15,scale=640:480,setsar=1,$(lab 'auto + fix')[c];[a][b][c]hstack=inputs=3" \
          -frames:v 4500 -an -c:v libx264 -preset medium -crf 30 -g 15 -threads 4 -pix_fmt yuv420p -movflags +faststart $t; rc=$?
      else      # no film: two panels, as film3lane.sh
        $FF -nostdin -y -v error -i $f -f concat -safe 0 -i $L -filter_complex "[0:v]crop=640:480:0:0[a];[1:v]fps=15,scale=640:480,setsar=1,$(lab 'latest')[c];[a][c]hstack=inputs=2" \
          -frames:v 4500 -an -c:v libx264 -preset medium -crf 30 -g 15 -threads 4 -pix_fmt yuv420p -movflags +faststart $t; rc=$?
      fi
    else
      OLD=$(grep "^$K " $FD/goldB/oldfilm.txt | cut -d" " -f2); [ -s "$OLD" ] || { echo "$K FAIL no old film" >> $LG; return 1; }; n0=$(cnt $OLD)
      $FF -nostdin -y -v error -i $OLD -f concat -safe 0 -i $L -filter_complex \
        "[0:v]fps=15,split=3[p][q][r];[p]crop=1920:360:0:0[a];[q]crop=640:360:1920:0,$(lab 'auto')[b];[1:v]fps=15,scale=640:360,setsar=1,$(lab 'auto + fix')[c];[r]crop=640:360:2560:0[d];[a][b][c][d]hstack=inputs=4" \
        -frames:v $n0 -an -c:v libx264 -preset medium -crf 30 -g 15 -threads 4 -pix_fmt yuv420p -movflags +faststart $t; rc=$?
    fi
    if [ $rc = 0 ] && [ "$(cnt $t)" = "$n0" ]; then mv -f $t $o; echo "$(date +%m-%d_%H:%M) OK $K" >> $LG; else rm -f "$t"; echo "$(date +%m-%d_%H:%M) FAIL $K rc=$rc" >> $LG; return 1; fi; }
  for i in $(seq $NPF); do
    ( while :; do did=0; fin=0; [ -e $OUT/cpu.done ] && fin=1; left=0
        for d in $OUT/seam/*/; do [ -e $d/done ] || continue; [ -s $d/rerender.txt ] || continue; K=$(basename $d); [ -e $OUT/RSTOP ] && exit 0
          [ -n "$RF_RLIST" ] && ! grep -q "^${K}_" "$RF_RLIST" && continue
          [ -e $OUT/ffail/$K ] && continue
          [ -s $FO/$K.mp4 ] && [ $FO/$K.mp4 -nt $d/done ] && continue
          mkdir $OUT/fclaim/$K 2>&- || continue; cut1 $K; r=$?; rmdir $OUT/fclaim/$K
          [ $r = 0 ] && did=1; [ $r = 3 ] && left=1; [ $r = 1 ] && { mkdir -p $OUT/ffail; touch $OUT/ffail/$K; }
        done
        [ $did = 0 ] && { [ $fin = 1 ] && [ $left = 0 ] && break; [ -n "$RF_ONCE" ] && break; sleep 60; }
      done ) &
  done; wait
  echo "films $(ls $FO/*.mp4 2>&- | wc -l)   FAIL $(grep -c FAIL $LG 2>&-)"
  ;;
push)
  [ -n "${V2B_PUSH_DEST:-}" ] || { echo "push: V2B_PUSH_DEST is not set; nothing pushed" >&2; exit 2; }
  FO=$OUT/film3; [ $MODE = gold ] && FO=$OUT/film
  while [ ! -e $OUT/PUSHSTOP ]; do
    ${V2B_RSYNC} -a --partial --timeout=120 --include="*.mp4" --exclude="*" "$FO/" "${V2B_PUSH_DEST}/$XF/" >> $OUT/log/push.log 2>&1 && echo "$(date +%H:%M) pushed $(ls $FO/*.mp4 2>&- | wc -l)" >> $OUT/log/push.log
    [ -n "$RF_ONCE" ] && break; sleep 300
  done
  ;;
lists) lists; echo "rerender $(grep -c . $OUT/rerender.txt) keys $(grep -c . $OUT/keys.txt)" ;;
stat)
  lists; echo "recordings $(keys | wc -l)  cpu done $(ls $OUT/seam/*/done 2>&- | wc -l)  guard-changed $(grep -l '"changed": true' $OUT/g/*/log.json 2>&- | wc -l)  wob-changed $(ls $OUT/w/*/after.json 2>&- | wc -l)"
  echo "re-render $(grep -c . $OUT/rerender.txt)  rendered $(ls $OUT/rend/*/final.mp4 2>&- | wc -l)  render-fail $(ls $OUT/rfail 2>&- | wc -l)  films to cut $(grep -c . $OUT/keys.txt)  films $(ls $OUT/film3/*.mp4 $OUT/film/*.mp4 2>&- | wc -l)  FAIL $(grep -c . $OUT/fail.txt 2>&-)"
  ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
