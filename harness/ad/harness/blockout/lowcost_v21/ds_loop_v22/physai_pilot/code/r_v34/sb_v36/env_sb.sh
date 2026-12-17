# sb_v36 common environment (source). DeepSeek endpoint: SB_EP_MODE=api (default, official API forwarding, key read at runtime, never written to disk or echoed) / self (self-deployed V2B_DS_API).
P=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; SB=$P/r_v34/sb_v36; SC=$P/code/r_v34/sb_v36
H=$(realpath $P/../harness_gold_v3/ds/runs); T=$P/code/r_v34/ds_trial
export NUMPY_MADVISE_HUGEPAGE=0 OPENCV_FOR_THREADS_NUM=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
if [ "${SB_EP_MODE:-api}" != self ]; then SB_API="${V2B_DS_BASE}/$(cat ${V2B_DSFWD_TOKEN_FILE})/v1/chat/completions"; SB_EPN=DSFWD
else SB_API=${SB_SELF_EP:-${V2B_DS_API}/v1/chat/completions}; SB_EPN=SELF; fi
export SB_API SB_EPN SB_ASK_EP=$SB_API RO_EP=$SB_API
now() { date +%m-%d_%H:%M; }
:   # p17: ensure source returns 0
