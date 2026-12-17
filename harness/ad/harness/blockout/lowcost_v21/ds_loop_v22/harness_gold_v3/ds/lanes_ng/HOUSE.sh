#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh HOUSE "$1" "$2" "$3"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
M=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/house/m_house_ds.py
declare -A FPR=([h]=0.12 [h25]=0.25 [hp]=0.12); declare -A ORP=([hp]=1)
VS=${HOUSE_VARIANTS:-"h hp h25"}
cd ${PV_RUN_CWD:-/tmp}
for V in $VS; do HOUSE_FPR=${FPR[$V]} HOUSE_ORPHAN=${ORP[$V]:-0} run_variant $V $GPY $M --in $IN --out $OUT/$V --key $KEY --steps house & done; wait
$GPY - "$IN" "$OUT" "$KEY" $VS <<"PY"
import json, sys, os, hashlib
inp, out, key = sys.argv[1:4]; vs = sys.argv[4:]
h0 = hashlib.sha256(open(inp, "rb").read()).hexdigest(); seen = set(); keep = []; L = {}
for v in vs:
    sc = f"{out}/{v}/scene.json"; lg = f"{out}/{v}/bld2_log.json"
    if not (os.path.exists(sc) and os.path.exists(lg)): L[v] = dict(error="missing"); continue
    l = json.load(open(lg)); L[v] = {k: l.get(k) for k in ("n_drop", "n_new", "n_split", "house_split")}
    h = hashlib.sha256(open(sc, "rb").read()).hexdigest()
    if h == h0 or h in seen or not l.get("changed"): continue
    seen.add(h); keep.append(v)
open(f"{out}/variants.txt", "w").write("".join(v + "\n" for v in keep))
json.dump(dict(lane="HOUSE", key=key, inp=inp, variants=keep, log=L), open(f"{out}/lane.json", "w"), indent=1, default=str)
print("HOUSE", key, keep)
PY
exit 0
