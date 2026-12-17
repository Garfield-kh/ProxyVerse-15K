#!/bin/bash
# usage: align_post.sh KEY ARM SCENE [--force] [--set fixv2|b50]   (CPU only; ~ a few min per scene)
# NG wrapper (VAL64)
exec nice -n 10 ${PV_PY_MAIN:-python} -u ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/code/align/align_post_ng.py "$@"
