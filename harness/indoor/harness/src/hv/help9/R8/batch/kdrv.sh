#!/bin/bash
# kdrv.sh KEY GPU : R8 batch post-decide chain for one recording (no DeepSeek anywhere here):
#  people (post13 logic: windows -> batch/pq.txt for the GPU lanes, then d22/full.sh) -> winscene (e18w/WIN/scene.json, no render)
#  -> W404 mirror_n -> pfix44 dup,sit,occ (W411a 60 %, W411b, W412 seat guard, W414) -> W351 carve35 -> r1b37 -> W391 wallocc_n + occrun -> W382 fixopen39
#  -> static_n (W391b pitch guard; W381/W383/W413/W371/W352 off) -> render jobs batch/rq.txt (final cell only; sampled keys photo|before|after) -> mkn.sh.
#  Each step retried once; second failure -> batch/fail.txt and stop. One line per step in R8/prod_batch.log.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
K=$1; G=$2; N=$H/R8/batch; R8=$H/R8; PL=$R8/prod_batch.log; E=${V2B_CONDA}/envs; HV=${V2B_HV}; hn=$(hostname | tail -c 6)
F=$R3/video/$RD/$K/final_class.json; LG=$N/klog/$K.log; mkdir -p $N/klog $N/wins $N/st/$K/occ $N/pfail $HV/e42w/n6c $HV/e42w/n6x; exec >> $LG 2>&1
plog(){ echo "$(ts) $K $1 $2 $3s g$G $hn ${4:-}" >> $PL; }
step(){ local nm=$1; shift; local t0 try rc; for try in 1 2; do t0=$(date +%s); echo "== $(ts) $nm try $try"; "$@"; rc=$?; [ $rc = 0 ] && { plog $nm OK $(( $(date +%s)-t0 )) "try=$try"; return 0; }; plog $nm FAIL $(( $(date +%s)-t0 )) "try=$try rc=$rc"; done; echo "$K $nm" >> $N/fail.txt; echo "$(ts) KDRV_FAIL $K $nm" >> $N/lanes.log; exit 1; }
wins(){ cut -d" " -f1 $N/wins/$K.txt; }
people(){ cd $H; [ -s $F ] || return 1; mkdir -p h3/$K; [ -s h3/$K/paint.json ] || cp $F h3/$K/paint.json
  local U=300 ls=() n=0 a b; for a in $(seq 0 24 $((U-1))); do b=$((a+24)); [ $b -gt $U ] && b=$U; n=$((n+1)); rm -f "$N"/pfail/"${K}"_"${a}"_"${b}"; [ -s pp10/${K}_${a}_${b}/scene_r.json ] || ls+=("$K $a $b"); done
  [ ${#ls[@]} -gt 0 ] && qadd $N/pq.txt "${ls[@]}"; local end=$(( $(date +%s)+8*3600 ))
  until [ $(ls pp10/${K}_*_*/scene_r.json 2>>$N/err.log | wc -l) -ge $n ]; do [ $(date +%s) -gt $end ] && return 1; ls $N/pfail/${K}_* > $N/st/$K/pf.txt 2>>$N/st/$K/pf.err && return 1; sleep 30; done
  grep -q "^$K END" d22/full.done || { export CUDA_VISIBLE_DEVICES=$G HG_TORCH_GPUS=$G; bash d22/full.sh $K; grep -q "^$K END" d22/full.done || return 1; }
  : > $N/wins/$K.txt; for d in pp10/${K}_*_*; do b=$(basename $d); [[ $b =~ _[0-9]+_[0-9]+$ ]] && echo "$b" >> $N/wins/$K.txt; done; [ -s $N/wins/$K.txt ]; }
wscene(){ local w N_ S n; for w in $(wins); do N_=$H/pp10/$w; S=; for n in scene_d23_r scene_d22_r scene_d21_r scene_pf4; do [ -s $N_/$n.json ] && { S=$N_/$n.json; break; }; done; [ -n "$S" ] || return 1
  mkdir -p $W/$w; echo "$S" > $W/$w/people.txt; $PY $X/v7/winscene.py $S $F $W/$w/scene.json > $W/$w/ws.log 2>&1 || return 1; done; }
mirror(){ cd $R8; $E/main/bin/python $N/mirror_n.py $N/wins/$K.txt $N/st/$K/mirror.json; }
pfix(){ local w b; cd $R8; for w in $(wins); do b=$HV/e42w/n6m/$w; [ -s $b/scene.json ] || b=$W/$w; [ -s $HV/e42w/n6/$w/fix.json ] && continue
  $E/v2b_phmr/bin/python $R8/pfix44.py $w $b $H/pp10/$w/sam $HV/e42w/n6/$w > $N/st/$K/pfix_$w.log 2>&1 || return 1; done; }
carve(){ cd $R8; $E/main/bin/python $H/d35/carve35.py $F $HV/e42w/n6c/$K.json $K $HV/e42w/n6c/$K.carve.json || return 1; [ -s $HV/e42w/n6c/$K.json ] || cp $F $HV/e42w/n6c/$K.json; }
w382(){ local S0=$HV/e42w/n6c/$K.json; cd $H/d40; FCDIRS=$HV/e42w/n6c $E/v2b_phmr/bin/python $H/d37/r1b37.py ds $N/st/$K/r1b.json $K || return 1
  cd $N/st/$K; rm -f occ/*.json; WO_SCENE=$S0 WO_RUNS=$N/st/$K/r1b.json $E/v2b_phmr/bin/python $N/wallocc_n.py $K occ/$K.json || return 1
  $E/v2b_phmr/bin/python $H/d39/occrun.py .008 runs.json || return 1
  if [ "$(cat runs.json | tr -d "[] \n")" = "" ]; then echo "no wall runs"; rm -f "$HV"/e42w/n6x/"$K".json "$HV"/e42w/n6x/"$K".fix.json; return 0; fi
  $E/v2b_phmr/bin/python $H/d39/fixopen39.py $S0 $HV/e42w/n6x/$K.json $K runs.json $HV/e42w/n6x/$K.fix.json; }
static(){ cd $R8; $E/main/bin/python $N/static_n.py $K; }
physfix(){ local w f; cd $R8; for w in $(wins); do f=$HV/e42w/n6f/$w; [ -s $f/scene.json ] || continue; cp $f/scene.json $f/scene_static.json; $E/main/bin/python $R8/phys_fix.py $f/scene_static.json $f/scene.json $N/st/$K/phys_$w.json --steps ff,pen,cam || return 1; $E/main/bin/python $R8/sd_step.py $w $f/scene.json $f/scene.sd.json $N/st/$K/sd_$w.json > $N/st/$K/sd_$w.out 2>&1 && mv $f/scene.sd.json $f/scene.json; done; }   # ff,pen,cam (furniture interpen, person out of furniture, camera inside object)
render(){ local w m=final c=0; [ -e $N/cmp_keys/$K ] && m=cmp; local js=(); for w in $(wins); do [ -s $HV/e42w/n6f/$w/$m.mp4 ] || js+=("$w $m"); done
  rm -f "$N"/rfail/"${K}"_*; [ ${#js[@]} -gt 0 ] && qadd $N/rq.txt "${js[@]}"; local end=$(( $(date +%s)+8*3600 ))
  until [ $(for w in $(wins); do [ -s $HV/e42w/n6f/$w/final.mp4 ] && echo y; done | wc -l) = $(wins | wc -l) ]; do [ $(date +%s) -gt $end ] && return 1; ls $N/rfail/${K}_* > $N/st/$K/rf.txt 2>>$N/st/$K/rf.err && return 1; sleep 30; done; }
film(){ bash $N/mkn.sh $K; }
mkdir -p $N/rfail $N/cmp_keys; echo "$(ts) KDRV_START $K g$G $hn" >> $N/lanes.log
step people people; step winscene wscene; step mirror mirror; step pfix pfix; step carve carve; step w382 w382; step static static; step physfix physfix; step render render; step film film
echo "$K" >> $N/film_done.txt; echo "$(ts) KDRV_DONE $K" >> $N/lanes.log
