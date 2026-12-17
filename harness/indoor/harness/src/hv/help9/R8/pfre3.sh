#!/bin/bash
# pfre3.sh PART NPART: replaces pfre2 (do NOT run pfre2 any more: it rewrites scene.json without the batch/ppl_steps.sh fixes).
#  For filmed keys (batch/film_done.txt) that are not being rebuilt by R8/apply: per window
#   pre = sd_step(phys_fix(scene_static, ff,pen,cam)); fin = ppl_steps(pre). If fin objects == current scene.json objects -> unchanged, skip.
#   Else write pre to scene.json (rwin.sh applies ppl_steps right before render) and queue the window. When all queued windows have a final/cmp mp4
#   newer than the key mark -> mkn.sh, old web copy moved aside. Keys split by PART/NPART (cksum). Done: R8/pfre3/done.txt. Stop: R8/pfre3/STOP.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PT=$1; NP=$2; R8=${V2B_HV}/help9/R8; N=$R8/batch; P=$R8/pfre3; A=$R8/apply; F=${V2B_HV}/e42w/n6f; PY=${V2B_CONDA}/envs/main/bin/python
mkdir -p $P/out $P/oldweb; touch $P/done.txt $P/pending.txt $P/skip.txt; ts(){ date +%H:%M; }
mine(){ [ $(( $(echo $1 | cksum | cut -d" " -f1) % NP )) = $PT ]; }
rebuilt(){ grep -qx "$1" $A/q.txt || grep -q "^$1 " $A/done.txt || [ -e $A/log/$1.log ]; }
same(){ $PY $R8/objsame.py $1 $2; }   # was a[objects] (unquoted) -> NameError -> every window queued
skiploc(){ grep -qx "$(echo $1 | cut -d_ -f2)" $P/skip_locs.txt; }   # houses waiting for a rebuild (e.g. Loc30 fbr10c): render once after apply
while [ ! -e $P/STOP ]; do
  la=$(cut -d" " -f1 /proc/loadavg); [ ${la%.*} -ge 95 ] && { sleep 60; continue; }
  K=; for k in $(grep -vxFf $P/done.txt $N/film_done.txt | grep -vxFf $P/pending.txt); do mine $k && { K=$k; break; }; done
  if [ -n "$K" ]; then
    if rebuilt $K || skiploc $K; then echo $K >> $P/done.txt; echo "$K rebuilt-by-apply" >> $P/skip.txt; continue; fi
    : > $P/$K.wins; m=final; [ -e $N/cmp_keys/$K ] && m=cmp; bad=0
    for w in $(cut -d" " -f1 $N/wins/$K.txt); do f=$F/$w; [ -s $f/scene.json ] || continue
      [ -s $f/scene_static.json ] || cp $f/scene.json $f/scene_static.json
      $PY $R8/phys_fix.py $f/scene_static.json $P/out/$w.pf.json $P/out/$w.pf.log.json --steps ff,pen,cam > $P/out/$w.pf.out 2>&1 || { echo "$(ts) PFERR $w" >> $P/log; bad=1; continue; }
      $PY $R8/sd_step.py $w $P/out/$w.pf.json $P/out/$w.pre.json $P/out/$w.sd.json > $P/out/$w.sd.out 2>&1 || { echo "$(ts) SDERR $w" >> $P/log; bad=1; continue; }
      bash $N/ppl_steps.sh $w $P/out/$w.pre.json $P/out/$w.fin.json $P/out/$w.ppl.json > $P/out/$w.ppl.out 2>&1 || { echo "$(ts) PPLERR $w" >> $P/log; bad=1; continue; }
      same $P/out/$w.fin.json $f/scene.json; rc=$?; [ $rc = 0 ] && continue; [ $rc = 2 ] && { echo "$(ts) CMPERR $w" >> $P/log; bad=1; continue; }
      cp $P/out/$w.pre.json $f/scene.json && echo $w >> $P/$K.wins; done
    if [ -s $P/$K.wins ]; then touch $P/$K.mark; sleep 1; sed "s/\$/ $m/" $P/$K.wins > $P/$K.rq; mapfile -t L < $P/$K.rq; qadd $N/rq.txt "${L[@]}"; echo $K >> $P/pending.txt; echo "$(ts) QUEUED $K $(wc -l < $P/$K.wins) bad=$bad" >> $P/log
    else echo $K >> $P/done.txt; echo "$(ts) NOCHANGE $K bad=$bad" >> $P/log; fi; fi   # no continue -> pending keys are harvested every pass
  for K in $(grep -vxFf $P/done.txt $P/pending.txt); do mine $K || continue; ok=1
    for w in $(cat $P/$K.wins); do m=final; [ -e $N/cmp_keys/$K ] && m=cmp; [ $F/$w/$m.mp4 -nt $P/$K.mark ] || { ok=0; break; }; done
    [ $ok = 1 ] || continue
    if bash $N/mkn.sh $K >> $P/film.log 2>&1; then [ -e ${V2B_HV}/demo_ds3/e43w/$K.mp4 ] && mv ${V2B_HV}/demo_ds3/e43w/$K.mp4 $P/oldweb/; [ -d ${V2B_HV}/demo_ds3/e43w/.claim/$K ] && rmdir ${V2B_HV}/demo_ds3/e43w/.claim/$K; echo $K >> $P/done.txt; echo "$(ts) REFILM $K" >> $P/log
    else echo "$(ts) FILMFAIL $K" >> $P/log; echo $K >> $P/filmfail.txt; echo $K >> $P/done.txt; fi
  done; sleep 30
done
