#!/bin/bash
# READINESS preflight_2h.sh KEY [BASEMAP] : every per-key input the frozen 2h chain (FREEZE4) + GT2n gate read must exist BEFORE the key enters asm.
#   Missing anything -> LOUD row ($F/LOUD.tsv, stage PREFLIGHT) + exit 3; the key does not enter the chain.  OK -> exit 0, prints "PREFLIGHT_OK KEY".
#   exit 4 = WAIT (geoloc not finished, Waymo only; retried by the worker).
#   WARN items (input legitimately absent for the dataset, chain behaviour known) are listed in $F/state/KEY.preflight but do not block.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; F=$D/g4/full; K=$1; BM=${2:-$F/final_map_full.txt}
ST=${V2B_PROJ}/blockout/gold_seqrun_v20/v2far/_staging/$K; AD=${V2B_PROJ}/blockout/gold_seqrun_v20/v2far/_adref/$K
GI=$D/g4/g12/mods/ground_inputs; C=$D/g4/camcache/$K; ds=${K%%_*}; cl=${K#*_}
miss=(); warn=()
chk() { [ -e "$2" ] || miss+=("$1:$2"); }
chks() { [ -s "$2" ] || miss+=("$1:$2"); }
B=$(grep "^$K " $BM 2>&1 | awk '{print $2}'); [ -n "$B" ] && [ -f "$B" ] || miss+=("BASE2G:$BM has no scene for $K")
case "$B" in *gold_seqrun_v20/gold*|*FINAL121*|*GOLD*) miss+=("BASE2G_IS_GOLD:$B");; esac
chks STAGING_FRAMES $ST/materials/frames_all/00000.jpg; chks CAMERAS $ST/materials/cameras.json; chks REFEREE $ST/referee/frames.json
chks POINTS $ST/materials/points.npz; chks POINTS_SEM $ST/materials/points_static_sem.npz; chk SENSOR_DEPTH $ST/materials/sensor_depth
chks LIDAR_RAYS $AD/lidar_rays.npz; chks ADREF_GROUND $AD/ground.npz
chks CAMCACHE_META $C/meta.json; chks CAMCACHE_TREE $C/treeinst.jsonl
nseg=$(ls $C/seg 2>&1 | grep -c _cls.png); ndep=$(ls $C/depth 2>&1 | grep -c npz); nvis=$(python3 -c "import json;print(json.load(open('$C/meta.json'))['n_visible'])" 2>&1)
[ "$nseg" = "$nvis" ] && [ "$ndep" = "$nvis" ] || miss+=("CAMCACHE_FRAMES:seg=$nseg depth=$ndep visible=$nvis")
chks MAP $GI/map/$K.json
if [ $ds = waymo ]; then chks GR2 $GI/gr2/$K.json
  # geoloc gate (optional): with PREFLIGHT_GEOLOC_UNTIL=YYYYmmddHHMM set, wait until GEOLOC pass1 finished ($F/geoloc/FINISHED, written
  # after s06+prep and the additive wgeo install) or that deadline -> exit 4 = WAIT (not LOUD; the worker retries later). Unset = no wait.
  # After that the key goes in with or without wgeo.
  if [ -n "${PREFLIGHT_GEOLOC_UNTIL:-}" ] && [ ! -e $F/geoloc/FINISHED ] && [ $(date +%Y%m%d%H%M) -lt "$PREFLIGHT_GEOLOC_UNTIL" ]; then echo "PREFLIGHT_WAIT_GEOLOC $K"; exit 4; fi
  [ -s $D/g4/bldb/wgeo/$K.json ] || warn+=("WGEO_OVERTURE:no public Overture footprints for this Waymo key -> BLD_RB2 fp step + GT2 fpzone use LiDAR facades only")
else python3 -c "import json,sys;d=json.load(open('$GI/map/$K.json'));sys.exit(0 if (d.get('regions') or {}).get('drivable_area') else 1)" > $F/state/$K.mapchk 2>&1 || miss+=("MAP_DRIVABLE:nus map has no drivable_area"); fi
chks MV_GT360 $F/mvcache/$ds/$cl/objects_gt_360.json
chks INPUTS_STUB $F/inputs/$K/inputs.json
chks MAT $F/mat/$K/mat/data/zone.npz
mkdir -p $F/state; { echo "# preflight $(date +%m-%d_%H:%M) base=$B"; for m in "${miss[@]}"; do echo "MISS $m"; done; for w in "${warn[@]}"; do echo "WARN $w"; done; } > $F/state/$K.preflight
if [ ${#miss[@]} -gt 0 ]; then echo -e "$K\tPREFLIGHT\t$(date +%m-%d_%H:%M)\t${#miss[@]} missing: $(printf '%s ' "${miss[@]}" | cut -c1-400)" >> $F/LOUD.tsv; echo "PREFLIGHT_FAIL $K ${#miss[@]}"; exit 3; fi
echo "PREFLIGHT_OK $K warn=${#warn[@]}"
