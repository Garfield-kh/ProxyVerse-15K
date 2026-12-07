#!/bin/bash
L=$1; T=$V2B_PROJ/code/blockout_gold/indoor_v30/add60/structure; cd $T; mkdir -p logs
python3 -c "import json;print('\n'.join(json.load(open('locs.json'))['locs']['$L']))" | OMP_NUM_THREADS=1 xargs -P 4 -I{} nice -n 10 ${PV_PY_RGBD:-python} st_prep.py {} > logs/prep_$L.log 2>&1
touch logs/prep_done_$L; echo "PREP_DONE $L"
