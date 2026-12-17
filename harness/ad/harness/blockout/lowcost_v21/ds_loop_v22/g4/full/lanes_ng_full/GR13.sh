#!/bin/bash
K=$1; IN=$2; O=$3
D=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; L=$H/ds/lanes/GR13; LM=$L/mods
MDS=$D/g4/code/modules_ds; GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
VERS=${GR13_VERS:-"v14k v14ng v10"}
mkdir -p $O/logs $O/st; date +%s > $O/logs/t0
case "$K" in nuscenes_*) ;; *) : > $O/variants.txt; echo '{"lane":"GR13","key":"'$K'","skipped":"nuScenes lane only"}' > $O/lane.json; exit 0;; esac
step() { # NAME OUTDIR cmd... : skip when OUTDIR/scene.json exists (idempotent)
  local n=$1 od=$2; shift 2
  [ -s $od/scene.json ] && return 0
  local t=$(date +%s); "$@" > $O/logs/$n.log 2>&1; local r=$?
  echo "$n rc=$r secs=$(( $(date +%s) - t ))" >> $O/logs/steps.txt; return $r; }
branch() { # VER
  local V=$1 S=$O/st/$1 G=""; case $V in v14|v14k) G=--guard;; esac; [ $V = v10 ] && RV=v10 || RV=v14
  step $V.raw $S/raw $GPY $L/gr13_step.py raw --ver $V --in $IN --key $K --out $S/raw $G || return 1
  ( # GR1 only
    step $V.carry1 $S/c1 $GPY $L/gr13_step.py carry1 --in $S/raw/scene.json --ref $IN --out $S/c1 &&
    step $V.reland1 $S/rl1 $GPY $L/gr13_step.py reland --in $S/c1/scene.json --ref $IN --key $K --out $S/rl1 $G &&
    md2 $V $S/rl1/scene.json 1 & md2 $V $S/rl1/scene.json 0 & wait ) &
  ( # GR3 p2
    if [ ! -s $S/gf/scene.json ]; then
      step $V.gf $S/gfn $GPY $LM/m_ground_lidar_fix_next_ds.py --in $S/raw/scene.json --key $K --out $S/gfn &&
      if $GPY -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d['final_d45']+d['final_d46']==0 else 1)" $S/gfn/m_ground_lidar_fix_log.json; then
        mkdir -p $S/gf && cp $S/gfn/scene.json $S/gf/scene.json && echo next > $S/gf/which
      else
        step $V.gf_plain $S/gf $GPY $MDS/m_ground_lidar_fix_ds.py --in $S/raw/scene.json --key $K --out $S/gf && echo plain > $S/gf/which
      fi
    fi &&
    step $V.carry3 $S/c3 $GPY $L/gr13_step.py carry3 --in $S/gf/scene.json --ref $IN --out $S/c3 &&
    step $V.reland3 $S/rl3 $GPY $L/gr13_step.py reland --in $S/c3/scene.json --ref $IN --key $K --out $S/rl3 $G &&
    step $V.rc $S/rc $GPY $MDS/m_road_clear_ds.py --in $S/rl3/scene.json --out $S/rc &&
    step $V.hc $S/hc $GPY $MDS/m_hole_close_ds.py --in $S/rc/scene.json --out $S/hc &&
    step $V.md $S/md $GPY $MDS/m_mark_drape_ds.py --in $S/hc/scene.json --out $S/md &&
    step $V.fl $S/fl $GPY $MDS/m_float_land_ds.py --in $S/md/scene.json --key $K --out $S/fl &&
    md2 ${V}_p2 $S/fl/scene.json 1 & md2 ${V}_p2 $S/fl/scene.json 0 & wait ) &
  wait; }
md2() { # VARIANT SRC F3(0|1) : DS residue pass (gold-code m_ground_tri + m_slab_thin D46 on old base ground, then GR3 lidar_fix on the D46 slabs left) -> both mark_drape2 versions + checks
  local VA=$1 SRC=$2 F3=${3:-1}; local P=$O/st/md2u_$1; [ $F3 = 0 ] && P=$O/st/md2t_$1
  step $VA.residue $P/res $GPY $L/gr13_step.py residue --in $SRC --key $K --out $P/res || return 1
  step $VA.res2 $P/res2 $GPY $LM/m_ground_lidar_fix_res_ds.py --in $P/res/scene.json --key $K --out $P/res2 --extra $P/res/extra_ids.json || return 1
  if [ $F3 = 1 ]; then step $VA.fix3 $P/fix3 $GPY $L/gr13_step.py fix3 --in $P/res2/scene.json --ref $IN --key $K --out $P/fix3 || return 1
  else [ -s $P/fix3/scene.json ] || { mkdir -p $P/fix3 && cp $P/res2/scene.json $P/fix3/scene.json; }; fi
  ( export DP_ALL=1; step $VA.md2gold $P/gold $GPY $LM/m_mark_drape2_gold_ds.py --in $P/fix3/scene.json --out $P/gold ) &
  step $VA.md2g13 $P/g13 $GPY $MDS/m_mark_drape2_ds.py --in $P/fix3/scene.json --out $P/g13 &
  wait
  for w in gold g13; do [ -s $P/$w/scene.json ] || continue
    [ -s $P/$w/quick.json ] || $GPY $LM/quick_chk_ds.py $K $P/$w/scene.json $IN > $P/$w/quick.json 2> $O/logs/$VA.$w.quick.err &
    [ -s $P/$w/paint.json ] || $GPY $LM/paint_chk_ds.py $P/$w/scene.json $IN > $P/$w/paint.json 2> $O/logs/$VA.$w.paint.err &
  done; wait; }
for V in $VERS; do branch $V & done; wait
$GPY $L/gr13_finalize.py $K $IN $O > $O/logs/finalize.log 2>&1 || { [ -f $O/variants.txt ] || : > $O/variants.txt; }
exit 0
