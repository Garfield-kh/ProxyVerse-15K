. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/env.sh
V=$X/v13; RV=$R3/v13; L=$RV/lanes.log; H=${V2B_HV}/help9; W=${V2B_HV}/e18w; RD=e18g
export X R3 PY V RV L H W PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0
mkdir -p "$RV"
ts(){ date +%H:%M; }
# qpop FILE: first line out, mkdir lock works across nodes
qpop(){ local Q=$1 n=0; while ! mkdir $Q.lk 2>>$RV/lock.err; do perl -e "select(undef,undef,undef,.3)"; n=$((n+1)); [ $n -gt 400 ] && { echo "LOCK_STUCK $Q" >> $L; return 1; }; done; head -n 1 $Q; sed -i 1d $Q; rmdir $Q.lk; }
qadd(){ local Q=$1 n=0; shift; while ! mkdir $Q.lk 2>>$RV/lock.err; do perl -e "select(undef,undef,undef,.3)"; n=$((n+1)); [ $n -gt 400 ] && { echo "LOCK_STUCK $Q" >> $L; return 1; }; done; printf '%s\n' "$@" >> $Q; rmdir $Q.lk; }

export EYE_QWEN=${EYE_QWEN-${V2B_QWEN_BASES:-${V2B_QWEN_BASE}/v1}}   # harness: comma list of qwen /v1 bases from env.sh   # several Qwen backends: round robin in dsfwd.py
export DD_QWEN=${DD_QWEN-${V2B_QWEN_BASE}/v1}   # R8: the old 30B default endpoint was dead (no call used it)   #: vision (tag eye) -> self-hosted qwen3.8, A/B 60 q: qwen right 10 vs DS 1 of 15 disagreements, 12x faster, free. EYE_QWEN= (empty) to go back to DeepSeek.
