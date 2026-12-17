#!/bin/bash
# [physai pilot copy (dataset dispatch for the new dataset): physai_* keys take the Waymo GR5v3 route; polygon = GR2 no-map fallback in ground_inputs/gr2]
# GR5v3Hcamgf4gv.sh (GROUNDVEH) = GR5v3Hcamgf4.sh with the carry step wrapped by m_carry_trk_post_gv.py (track contact rule); all else identical
# USERFIX gf4: = GR5v3Hcam.sh with M=$H/ds/gr5v3camgf4/mods (GROUNDFIX-2 v4 rev d port)
# GROUND-2: H-cam = H (GS_NOOLD, ROI150) + camcache ground samples where staging LiDAR is sparse (cam_ground.py, GS_CAM=1)
# GR5v3.sh (GROUND-SYNC): GR5.sh with the gold GR5v3 v3g code (ds/gr5v3/mods via mk_gr5v3_ds.py) + v3g env; chain order unchanged
# GR5.sh KEY IN_SCENE OUTDIR  (G14-gr5) : DS lane = gold Waymo GR5 chain (harness_gold_v3 code/GR5 run_full.sh + run_mark2.sh order)
#   m_gr5_rebuild -> m_gr5_plinth -> m_gr5_gfix -> m_gr5_carry -> m_ground_reland -> m_gr5_cluster -> m_gr5_evalland (=variant gr5)
#   -> m_gr5_mark (=variant gr5_mk2, preferred, gold adopted w*/o12 + mk2 everywhere)
#   gold $B (CANDIDATE new) = IN_SCENE (the DS scene) for every --base/--ref.  DS ports in ds/gr5/mods (mk_gr5_ds.py), all under the DS
#   generator boundary.  Self-check: quick_chk_ds (absolute D42/D74/D45/D46/EDGE_POKE/D77) + bm_chk_ds (buried paint) -> lane.json.
#   Non-Waymo keys or keys without a DS GR2 polygon: no variant (empty variants.txt), exit 0.
K=$1; IN=$(realpath "$2"); O=$3
H=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3; D=$(dirname $H)
M=$H/ds/gr5v3camgf4/mods
export GS_CAM=${GS_CAM:-1} GS_NOOLD=${GS_NOOLD:-1} GR_ROI_BUF=${GR_ROI_BUF:-150}
# GR5v3 v3g env = gold GM/GR5v3/v3g/ENV.txt values
export GR5V2_MAD=0.05 GR5V2_MINPTS=1 GR5V2_RES=1.0 GR5V2_RULES=LSE GR5V2_SIDE_LABS=22 GR5V2_SMOOTH=0 GR5V2_SNAP=1 GR5V2_S_CLOSE=4.0 GR5V2_S_CW=1 GR5V2_S_START=3.0 GR5V2_S_UNI=1 GR5V2_S_WMAX=8
export GR5V3_L2=1 GR5V3_LR_F2=1 GR5V3_LR_F3=1 GR5V3_LR_VEGMAX=0.3 GR5V3_L_AMIN=80 GR5V3_L_CURB=1 GR5V3_L_MINW=2 GR5V3_L_RECT=1 GR5V3_S_BLD=2.5 GR5V3_S_PW=1 GR5V3_S_STREET=1 GR5V3_S_WPCT=70
GPY=${PV_PY_GEOMCHK:-python}; OPY=${PV_PY_MAIN:-python}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
mkdir -p $O/logs; : > $O/variants.txt; ST=$O/logs/steps.tsv; : > $ST
step() { local n=$1; shift; local t0=$(date +%s.%N); "$@" > $O/logs/$n.log 2>&1; local rc=$?; echo -e "$n\t$rc\t$(awk "BEGIN{print $(date +%s.%N) - $t0}")\t$$" >> $ST; return $rc; }
fin() { $GPY - "$K" "$IN" "$O" <<'EOF'
import json, sys, os
k, inp, o = sys.argv[1:4]
st = [l.rstrip('\n').split('\t') for l in open(f'{o}/logs/steps.tsv') if l.strip()]
var = [l.strip() for l in open(f'{o}/variants.txt') if l.strip()]
ld = lambda p: json.loads(open(p).read().strip().splitlines()[-1]) if os.path.exists(p) and os.path.getsize(p) else None
V = {}
for v in ('gr5k_mk2', 'gr5_mk2', 'gr5a_mk2', 'gr5k', 'gr5', 'gr5a', 'base'):
    q = ld(f'{o}/chk/{v}.quick.json'); b = ld(f'{o}/chk/{v}.bm.json'); ad = ld(f'{o}/chk/{v}.ad.json')
    if q or b:
        V[v] = dict(quick={x: q.get(x) for x in ('D42_74', 'D42_74_n', 'D45', 'D46', 'poke', 'poke_area', 'D77', 'D77_status', 'abs_total')} if q else None,
                    bm={x: b.get(x) for x in ('n_paint', 'n_buried', 'buried_under_road', 'buried_under_nonroad', 'n_high', 'buried20', 'float20', 'worst_below')} if b else None, ad=ad)
json.dump(dict(lane='GR5v3gf4', key=k, in_scene=inp, variants=var, steps=[dict(step=a, rc=int(b), secs=round(float(c), 1)) for a, b, c, *_ in st],
               selfcheck=V, note='chain = gold run_full.sh + run_mark2.sh order; DS ports ds/gr5/mods; acceptance by driver (accept.py --ground)'),
          open(f'{o}/lane.json', 'w'), indent=1)
EOF
}
case $K in waymo_*|physai_*) ;; *) echo "not waymo" > $O/logs/skip.txt; fin; exit 0;; esac
[ -f $D/g4/g12/mods/ground_inputs/gr2/$K.json ] || { echo "no DS GR2 polygon" > $O/logs/skip.txt; fin; exit 0; }
W=$O/work
# idempotent re-run: earlier outputs (except the cached raw rebuild) are moved to _trash (never deleted)
TS=$(date +%m%d%H%M%S)
for d in work/pl work/gfix work/carry work/rl work/cl work_k work_a gr5 gr5_mk2 gr5k gr5k_mk2 gr5a gr5a_mk2 chk accept; do [ -e $O/$d ] && { mkdir -p $O/_trash/$TS/$(dirname $d); mv $O/$d $O/_trash/$TS/$d; }; done
mkdir -p $W $O/chk
chain() {  # chain WORKDIR OUTVARIANT  (env GR5_KEEPOLD optional)
  local W=$1 V=$2 ok=1 p=${2#gr5}
  [ -f $W/raw/scene.json ] || step rebuild$p $GPY $M/m_gr5_rebuild_ds.py --in $IN --key $K --out $W/raw || ok=0
  [ $ok = 1 ] && { step plinth$p  $GPY $M/m_gr5_plinth_ds.py  --in $W/raw/scene.json   --base $IN --out $W/pl    || ok=0; }
  [ $ok = 1 ] && { step gfix$p    $GPY $M/m_gr5_gfix_ds.py    --in $W/pl/scene.json    --key $K   --out $W/gfix  || ok=0; }
  [ $ok = 1 ] && { step carry$p   $GPY ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/groundveh/m_carry_trk_post_gv.py --mod $M/m_gr5_carry_ds.py --in $W/gfix/scene.json  --ref $IN  --out $W/carry || ok=0; }
  [ $ok = 1 ] && { step reland$p  $GPY $M/m_ground_reland_ds.py --in $W/carry/scene.json --out $W/rl --key $K --ref $IN || ok=0; }
  CL_IN=$W/rl/scene.json
  if [ "$GR5_TRI" = 1 ]; then   # gr5a: reland guard (entity lowered beneath the ground surface under its foot -> pre-reland pose)
    [ $ok = 1 ] && { step landguard$p $GPY $M/m_gr5_landguard_ds.py --in $W/rl/scene.json --pre $W/carry/scene.json --key $K --out $W/lg || ok=0; }
    CL_IN=$W/lg/scene.json
  fi
  [ $ok = 1 ] && { step cluster$p $GPY $M/m_gr5_cluster_ds.py --in $CL_IN    --base $IN --out $W/cl    || ok=0; }
  if [ "$GR5_TRI" = 1 ]; then   # gr5a: + gold v2 m_ground_tri on the final ground (re-triangulates invalid / fan slabs, boundary z kept)
    [ $ok = 1 ] && { step evalland$p $OPY $M/m_gr5_evalland_ds.py --in $W/cl/scene.json  --base $IN --key $K --out $W/el || ok=0; }
    [ $ok = 1 ] && { step tri$p $GPY $M/m_ground_tri_ds.py --in $W/el/scene.json --out $W/tri --key $K || ok=0; }
    [ $ok = 1 ] && { step pokeclip$p $GPY $M/m_gr5_pokeclip_ds.py --in $W/tri/scene.json --out $O/$V || ok=0; }
  else
    [ $ok = 1 ] && { step evalland$p $OPY $M/m_gr5_evalland_ds.py --in $W/cl/scene.json  --base $IN --key $K --out $O/$V || ok=0; }
  fi
  [ $ok = 1 ] && [ -f $O/$V/scene.json ] && { step mark$p $GPY $M/m_gr5_mark_ds.py --in $O/$V/scene.json --out $O/${V}_mk2 || { [ -e $O/${V}_mk2 ] && mkdir -p $O/_trash/$TS && mv $O/${V}_mk2 $O/_trash/$TS/${V}_mk2_failed; }; }
}
chk() {  # chk VARIANT
  (cd $H/gate/C7 && $GPY $M/quick_chk_ds.py $K $O/$1/scene.json $IN > $O/chk/$1.quick.json 2> $O/logs/$1.quick.err) &
  $GPY $M/bm_chk_ds.py $K $O/$1/scene.json > $O/chk/$1.bm.json 2> $O/logs/$1.bm.err &
}
chain $W gr5
# gold w11/w12/w14 second pass (generic): rebuilt gr1_* pieces the D46 rule still flags -> their footprints keep the OLD ground (GR5_KEEPOLD),
# full chain again.  Only when pass 1 left such pieces.
if [ -f $O/gr5/scene.json ]; then
  step d46keep $GPY $M/d46_keep_ds.py $O/gr5/scene.json $K $O/logs/d46_keep.json
  nk=$(tail -1 $O/logs/d46keep.log 2>/dev/null)
  if [ "${nk:-0}" -gt 0 ] 2>/dev/null; then
    mkdir -p $O/work_k; GR5_KEEPOLD=$O/logs/d46_keep.json chain $O/work_k gr5k
  fi
fi
# gr5a (DS adaptation, only when the best gold-faithful variant still has absolute ground hits): gfix closure on ALL ground slabs (old DS
# ground outside the rebuilt region carries D45/D46 the gold base did not have) + m_ground_tri residual pass; same raw (and keep-old list).
BEST=gr5_mk2; RW=$W/raw; KO=""
[ -f $O/gr5k_mk2/scene.json ] && { BEST=gr5k_mk2; RW=$O/work_k/raw; KO=$O/logs/d46_keep.json; }
if [ -f $O/$BEST/scene.json ]; then
  (cd $H/gate/C7 && $GPY $M/quick_chk_ds.py $K $O/$BEST/scene.json $IN > $O/logs/best_pre.quick.json 2> $O/logs/best_pre.quick.err)
  ab=$($GPY -c "import json;print(json.load(open('$O/logs/best_pre.quick.json'))['abs_total'])" 2>/dev/null)
  if true; then   # v4: gr5a always built (fallback for gate failures of gold-faithful variants too, e.g. reland D62), abs gate decides
    mkdir -p $O/work_a/raw; cp -a $RW/scene.json $O/work_a/raw/scene.json
    GR5_KEEPOLD=$KO GR5_GFIX_ALL=1 GR5_TRI=1 chain $O/work_a gr5a
  fi
fi
# variant preference: keep-old pass first only if it was needed (gold adopted w11/w12/w14 = keep-old passes where pass 1 left D46 on rebuilt pieces)
for v in gr5k_mk2 gr5_mk2 gr5a_mk2 gr5k gr5 gr5a; do [ -f $O/$v/scene.json ] && echo $v >> $O/variants.txt; done
# self-check (absolute ground counts + buried paint), CPU, in parallel
(cd $H/gate/C7 && $GPY $M/quick_chk_ds.py $K $IN $IN > $O/chk/base.quick.json 2> $O/logs/base.quick.err) &
$GPY $M/bm_chk_ds.py $K $IN > $O/chk/base.bm.json 2> $O/logs/base.bm.err &
for v in $(cat $O/variants.txt); do chk $v; done
wait
# AD record only (scorer AD flags of IN and each variant -> chk/*.ad.json; variants.txt unchanged)
bash $H/ds/lanes/GR5_ad_filter.sh $K $IN $O > $O/logs/ad_filter.log 2>&1
fin
exit 0
