#!/bin/bash
set -o pipefail
K=$1; L=$2; FR=$3
P=$V2B_PROJ; S=$P/code/blockout_gold/indoor_v30/add60/structure; D=$P/data/indoor_v30/nymeria_work/struct/$K; O=$P/data/indoor_v30/gold
PY=${PV_PY_RGBD:-python}; PYO=${PV_PY_MAIN:-python}
export OMP_NUM_THREADS=4
cd $S
if [ ! -s "$P/data/indoor_v30/nymeria_work/struct/$L/merged.npz" ]; then
  nice -n 10 "$PY" st_reg.py "$L" | tail -1 || exit 1
fi
nice -n 10 $PY st_fit.py $K | tail -1 || exit 1
test -s "$D/structure_fix.json" || exit 1
nice -n 10 $PY st_vis.py $K $D/structure_fix.json $D/structure_fix.json | tail -1
$PY st_passfix.py $K $D/structure_fix.json || exit 1
$PY - $D/structure_fix.json <<'PYEOF' || exit 1
import json, sys, subprocess
f = sys.argv[1]; sf = json.load(open(f)); sc = dict(objects=sf["objects"]); json.dump(sc, open(f + ".tmp", "w"))
r = subprocess.run([sys.executable, "det_wallfrag.py", f + ".tmp", "--fix", f + ".fix"], capture_output=True, text=True).stdout
sf["objects"] = json.load(open(f + ".fix"))["objects"]; json.dump(sf, open(f, "w"), indent=1); print("wallfrag self-fix", r[:200])
PYEOF
$PY st_merge.py $K $D/structure_fix.json $D/scene_sfx.json || exit 1
cd $P/code/blockout_gold/indoor_v30/harness
for v in init sfx; do sc=$O/starts/$K/init_scene.json; [ $v = sfx ] && sc=$D/scene_sfx.json
  nice -n 10 $PYO chk_in.py --scene $sc --start $O/starts/$K/init_scene.json --pkg $O/_pkgs/$K --out $D/chk_$v --only W200,W206 --no_cov --no_metric 2>&1 | grep after | sed "s/^/$v /"
  $PY $S/det_wallfrag.py $sc > $D/frag_$v.json; echo "$v wallfrag $(head -c 300 $D/frag_$v.json)"
done
cd $S
$PY st_view.py $K > /dev/null; $PY st_view.py $K $O/starts/$K/init_scene.json > /dev/null
$PY st_render.py $K $D/render.jpg $FR $D/structure_fix.json $O/starts/$K/init_scene.json
echo ST_RUN_DONE $K
