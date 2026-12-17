#!/bin/bash
# full.sh KEY [FROM]: new recording, all windows have scene_r -> scene_d22_r.json (people, hands). Old window names up to y7 are safe only because these windows are new (full.sh refuses windows of the 21 finished keys). End: "KEY END" in d22/full.done.
cd ${V2B_HV}/help9; . d13/env.sh; k=$1; F=${2:-link}; export D22K=$k PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 HB_BIG=400; L=d22/c_$k.log; echo "== $(date +%H:%M) start $k from $F" >> $L
grep -qx $k d12/keys.txt && { echo "$k REFUSED old key" >> d22/full.done; exit 1; }
R(){ n=$1; shift; "$@" >> $L 2>&1; rc=$?; echo "-- $n rc=$rc $(date +%H:%M)" >> $L; [ $rc = 0 ] || { echo "$k FAIL $n" >> d22/full.done; exit 1; }; }
for d in pp10/${k}_*_*; do [ -s $d/scene_r.json ] && [ ! -e $d/row.mp4 ] && : > $d/row.mp4; done   # older scripts find windows by row.mp4; ppw.sh does not render, empty marker
NW=$(ls pp10/${k}_*_*/row.mp4 | wc -l); echo "windows $NW" >> $L; [ $NW -gt 0 ] || { echo "$k FAIL no windows" >> d22/full.done; exit 1; }
P="$PY -W ignore"; on=0; [ $F = link ] && on=1
if [ $on = 1 ]; then
R link $P pp_link.py $k
R seam3 $P d22/seam3.py $k
R hold $P d22/hold7.py $k
R armfake $P d22/armfake.py --fix $k
R pq5 $P d10/pq5.py $k
R idm $P d10/idm.py scene_q5.json scene_r5.json $k
R fk env FK_OUT=scene_f6.json $P d11/fk.py scene_r5.json $k
R pfit $P d11/pfit.py scene_f6.json scene_u6.json $k
fi
[ $F = gthand ] && on=1
if [ $on = 1 ]; then
R gthand $P d11/gthand.py scene_u6.json scene_s6.json $k
R handfix $P d11/handfix.py scene_s6.json scene_v6.json $k
R tail $P d12/tail.py scene_v6.json scene_t7.json $k
R physfit $P d12/physfit.py scene_t7.json scene_w7.json $k
R armside $P d12/armside.py scene_w7.json scene_y7.json $k
R chain17 bash d22/chain17.sh $k d22_
[ $(ls pp10/${k}_*_*/scene_d22_4.json | wc -l) = $NW ] || { echo "$k FAIL chain17 windows" >> d22/full.done; exit 1; }
grep -q "$k END d22_" d22/chain17.log || { echo "$k FAIL chain17" >> d22/full.done; exit 1; }
case $k in
ego_*) for f in pp10/${k}_*_*/scene_d22_4.json; do cp $f ${f%scene_d22_4.json}scene_d22_r.json; done;;
*) S=scene_d22_4.json
R av $P d20/av.py $S $k
R gap $P d20/gap.py $S $k
R hpull $P d20/hpull.py $S scene_d22_h1.json $k
R handout $P d20/handout.py scene_d22_h1.json scene_d22_h5.json $k
R hbig $P d20/hbig.py scene_d22_h5.json scene_d22_h6.json $k
R pback $P d22/pback.py scene_d22_h6.json scene_d22_q.json $k
R phdet $P d21/phdet2.py scene_d22_q.json $k
R phfix $P d21/phfix2.py scene_d22_q.json scene_d22_r.json $k;;
esac
fi
R cdet $P d8/cdet.py d22/cd_$k.json scene_d22_r.json $k
R phys $P d12/phys.py scene_d22_r.json $k
echo "$k END $(date +%H:%M)" >> d22/full.done
