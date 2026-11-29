#!/bin/bash
# GPU part of the driving test evaluation of one checkpoint on an items table (images + calibration only; the BEV test records give the poses and
# references of head D).  One process chain per card; segments are split over the cards by frame count (LPT).  Frame count of a segment = image
# files in its frames_dir from `start` on, capped by the items column `n` (n = 100000 is the "whole segment" placeholder of the evaluation sets);
# for the driving 185 set this equals n_frames of the label meta and gives the same four shards as the paper run.
# usage: bash scripts/test_ad_gpu.sh <CKPT_DIR> <STEP (6 digits)> <ITEMS.tsv> <BEV_ROOT (holds test/<key>.pkl)> <TIMES.npz> <OUT> <cards e.g. 0,1>
#   PY = python.  Output: <OUT>/g<i>/{pred_raw,tc,traj,gpred,evald}, flag <OUT>/GPU_DONE (or GPU_FAIL).
set -u
H=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python}
export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R=$1; s=$2; IT=$3; BEV=$4; TIMES=$5; S=$6; CARDS=$7
IFS=, read -ra CL <<< "$CARDS"; NC=${#CL[@]}; mkdir -p $S; ST=$S/status; now() { date '+%F %T'; }
for f in head traj ghead joint; do [ -f $R/${f}_step$s.pt ] || { echo "missing $R/${f}_step$s.pt"; exit 2; }; done
$PY -B - $IT $S $NC >> $ST 2>&1 <<'PYEOF' || exit 1
import csv, os, sys
it, S, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
hdr = open(it).readline(); rows = list(csv.DictReader(open(it), delimiter="\t"))
def nfr(r):
    try: m = len([f for f in os.listdir(r["frames_dir"]) if not f.startswith(".")]) - int(r["start"])
    except OSError: return int(r["n"])
    return max(0, min(int(r["n"]), m))
W = {r["key"]: nfr(r) for r in rows}
B = [[] for _ in range(n)]; L = [0] * n
for r in sorted(rows, key=lambda r: -W[r["key"]]):
    i = L.index(min(L)); B[i].append(r); L[i] += W[r["key"]]
for i, b in enumerate(B):
    os.makedirs(f"{S}/g{i}", exist_ok=True)
    with open(f"{S}/g{i}/items.tsv", "w") as f:
        f.write(hdr); f.writelines("\t".join(r[c] for c in hdr.rstrip("\n").split("\t")) + "\n" for r in b)
print("shards", n, "segments", [len(b) for b in B], "frames", L)
PYEOF
shard() {
  local i=$1 c=$2 G=$S/g$1 bad=""; local GI=$G/items.tsv
  export CUDA_VISIBLE_DEVICES=$c
  $PY -B $H/infer_dense.py infer --items $GI --allow_test --ckpt $R/head_step$s.pt --out $G/pred_raw > $G/infer_A.log 2>&1 || bad="$bad A"
  if $PY -B $H/infer_traj_cache.py --items $GI --allow_test 1 --ckpt $R/head_step$s.pt --out $G/tc --stride 12 --percep r26 > $G/traj_cache.log 2>&1; then
    $PY -B $H/infer_traj.py infer --times $TIMES --cache $G/tc --ckpt $R/traj_step$s.pt --out $G/traj --allow_test 1 > $G/traj_infer.log 2>&1 || bad="$bad B"
  else bad="$bad B_cache"; fi
  $PY -B $H/ground.py infer --items $GI --allow_test --ckpt $R/ghead_step$s.pt --out $G/gpred > $G/infer_C.log 2>&1; grep -q INFER_DONE $G/infer_C.log || bad="$bad C"
  $PY -B $H/infer_bev.py --ckpt $R/joint_step$s.pt --items $GI --bev_root $BEV --out $G/evald --peek 2 --dump 1 > $G/evald.log 2>&1; grep -q EVALD_DONE $G/evald.log || bad="$bad D"
  echo "$bad" > $G/bad; echo "$(now) shard g$i card $c bad [$bad]" >> $ST
}
for i in $(seq 0 $((NC - 1))); do shard $i ${CL[$i]} & done
wait
echo "$NC" > $S/n_shards; allbad=""; for i in $(seq 0 $((NC - 1))); do b=$(cat $S/g$i/bad); [ -n "${b// }" ] && allbad="$allbad g$i:[$b]"; done
if [ -z "$allbad" ]; then echo ok > $S/GPU_DONE; else echo "$allbad" > $S/GPU_FAIL; fi; echo "$(now) GPU finished [$allbad]" >> $ST
