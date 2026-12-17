#!/bin/bash
# run_full.sh VER KEY : GR5 full chain  m_gr5_rebuild -> m_gr5_plinth -> m_gr5_gfix -> m_gr5_carry -> m_ground_reland -> m_gr5_cluster
#                       -> m_gr5_evalland -> quick abs ground + strict gate
R=${V2B_PROJ}/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2; G5=$R/GM/GR5; G1=$R/GM/GR1; V=$1; K=$2
M=${V2B_PROJ}/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules
GPY=${PV_PY_GEOMCHK:-python}; OPY=${PV_PY_MAIN:-python}
B=$($GPY -c "import json;print(json.load(open('$R/CANDIDATE/$K/inputs.json'))['new'])")
export OMP_NUM_THREADS=4
mkdir -p $G5/$V/logs $G5/$V/$K; L=$G5/$V/logs/$K
cd $G5
[ -f $G5/$V/raw/$K/scene.json ] || $GPY m_gr5_rebuild.py --in $B --key $K --out $G5/$V/raw/$K > $L.build.log 2>&1 || exit 1
$GPY m_gr5_plinth.py --in $G5/$V/raw/$K/scene.json --base $B --out $G5/$V/pl/$K > $L.pl.log 2>&1 || exit 1
$GPY m_gr5_gfix.py --in $G5/$V/pl/$K/scene.json --key $K --out $G5/$V/gfix/$K > $L.gfix.log 2>&1 || exit 1
$GPY $G5/m_gr5_carry.py --in $G5/$V/gfix/$K/scene.json --ref $B --out $G5/$V/carry/$K > $L.carry.log 2>&1 || exit 1
(cd $M && $GPY m_ground_reland.py --in $G5/$V/carry/$K/scene.json --out $G5/$V/rl/$K --key $K --ref $B > $L.reland.log 2>&1) || exit 1
$GPY m_gr5_cluster.py --in $G5/$V/rl/$K/scene.json --base $B --out $G5/$V/cl/$K > $L.cl.log 2>&1 || exit 1
$OPY m_gr5_evalland.py --in $G5/$V/cl/$K/scene.json --base $B --key $K --out $G5/$V/$K > $L.el.log 2>&1 || exit 1
(cd $R/GM/C7 && $GPY $G5/quick_chk.py $K $G5/$V/$K/scene.json > $G5/$V/$K/quick.json 2> $L.quick.err) &
$GPY $R/GM/FM/gate_one.py $K $G5/$V/$K/scene.json $G5/$V/gate/$K > $L.gate.log 2>&1
wait
echo done $K
