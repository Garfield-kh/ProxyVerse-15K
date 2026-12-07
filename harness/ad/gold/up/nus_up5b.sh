#!/bin/bash
# driving shared upstream, sequence level, one nuScenes scene (production seqrun order, z-corrected clip packs):
#   build_seq (SEQRUN_ZFIX=post) -> pipe_ad gpu (inst_ad_split GPU part) -> pipe_ad cpu (CPU part + tc) -> finalize_seq
#   -> post_lidar_fix --write -> points_after_lidar_fix -> farbld_sem (far buildings + semantic static points) -> merge_humans_v2 -> qc_seq
#   output: labels/_seqrun_v19/nuscenes/SCENE
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-7}
export SEQRUN_OUT=$V2B_PROJ/labels/_seqrun_v19 SEQRUN_ZFIX=post SEQRUN_CACHE=$TMPDIR/seqrun_cache TQDM_DISABLE=1
T=$N/work/up_$S; mkdir -p $T $SEQRUN_OUT/_logs; echo "nuscenes $S" > $T/jobs_seq.txt; echo $S > $T/seqs.txt
D=$SEQRUN_OUT/nuscenes/$S
cd $V2B_PROJ/code/labelpack/seqrun
echo "== build (${SECONDS} s)"
if [ ! -f $D/BUILD_DONE ]; then CUDA_VISIBLE_DEVICES= $PV_PY_MAIN build_seq.py nuscenes $S 2>&1 | tail -n 3; fi
echo "== inst gpu (${SECONDS} s)"
if [ ! -f $D/GPU_DONE ]; then CUDA_VISIBLE_DEVICES=$G $PV_PY_SAM3 pipe_ad.py gpu --jobs $T/jobs_seq.txt 2>&1 | grep -v -i warn | tail -n 3; fi
test -f $D/GPU_DONE
echo "== inst cpu + tc (${SECONDS} s)"
if [ ! -f $D/SEQRUN_DONE ]; then CUDA_VISIBLE_DEVICES= $PV_PY_SAM3 pipe_ad.py cpu --jobs $T/jobs_seq.txt --procs 2 2>&1 | tail -n 3; fi
test -f $D/SEQRUN_DONE
echo "== finalize (${SECONDS} s)"
if [ ! -f $D/FINALIZE_DONE ]; then CUDA_VISIBLE_DEVICES= $PV_PY_MAIN finalize_seq.py nuscenes $S 2>&1 | tail -n 3; fi
test -f $D/FINALIZE_DONE
echo "== lidar post fix (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= $PV_PY_MAIN post_lidar_fix.py --write nuscenes $S --procs 2 2>&1 | tail -n 2
CUDA_VISIBLE_DEVICES= $PV_PY_MAIN points_after_lidar_fix.py nuscenes --jobs $T/seqs.txt --procs 2 2>&1 | tail -n 2
echo "== far buildings + semantic points (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= $PV_PY_MAIN farbld_sem.py --ds nuscenes --seq $S --workers 4 2>&1 | tail -n 3
echo "== people v2 merge (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= $PV_PY_MAIN merge_humans_v2.py nuscenes $S 2>&1 | tail -n 3
echo "== qc (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= $PV_PY_MAIN qc_seq.py nuscenes $S 2>&1 | tail -n 3
ls $D
echo "NUS_UP5_DONE $S"
