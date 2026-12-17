#!/bin/bash
set -eo pipefail
L=$1; T=$V2B_PROJ/code/blockout_gold/indoor_v30/add60/structure; cd $T; mkdir -p logs
python3 - "$L" > "logs/recordings_$L.txt" <<'PYLOC'
import json, sys
loc = sys.argv[1]
with open("locs.json") as f:
    cfg = json.load(f)
seqs = cfg.get("locs", {}).get(loc)
main = cfg.get("main", {}).get(loc)
if not isinstance(seqs, list) or not seqs or not all(isinstance(x, str) and x.strip() for x in seqs):
    sys.exit(f"locs.json requires a non-empty recording list at locs.{loc}")
if not main or main not in seqs:
    sys.exit(f"locs.json requires main.{loc} to name a recording in locs.{loc}")
print("\n".join(seqs))
PYLOC
OMP_NUM_THREADS=1 xargs -P 4 -I{} nice -n 10 ${PV_PY_RGBD:-python} st_prep.py {} < "logs/recordings_$L.txt" > logs/prep_$L.log 2>&1
touch logs/prep_done_$L; echo "PREP_DONE $L"
