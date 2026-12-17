#!/bin/bash
# usage v6w.sh GPU worker_id: 1653 segments, tape (tape5) + sealed vehicle windows, written to a new directory and rendered to video. The old final_map_full_v5.txt and old directories are untouched.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full; V=$D/v6_v36; T=$D/tape_v36; W=$D/seal_v36
G=${PV_PY_GEOMCHK:-python}; O=${PV_PY_MAIN:-python}
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=$1 HG_TORCH_GPUS=$1 OMP_NUM_THREADS=2
while read K S TAG; do
  [ -e $V/STOP ] && exit 0
  mkdir $V/claim/$K 2>/dev/null || continue
  o=$V/final/$K; mkdir -p $o
  { $G $T/m_person_tape5.py --key $K --in $S --out $o && $G $W/m_seal_glass.py $o/scene.json $o/scene.json.t && mv $o/scene.json.t $o/scene.json \
    && cd $D/../val64 && timeout 1800 $O $T/render_tape.py render_nup.py --key $K --scenes $o/scene.json --names tape --w 640 --out $V/vid/$K.mp4; } > $V/log/$K.log 2>&1
  r=$?; if [ $r = 0 ] && [ -s $V/vid/$K.mp4 ]; then echo "$K $o/scene.json $TAG+tape+seal" >> $V/done.txt; else echo "$K $r" >> $V/fail.txt; fi
done < $V/queue.txt
