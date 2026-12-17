#!/bin/bash
# tail13_p21.sh = tail13.sh with only: V169_LMAX 85 -> 999 (effectively disables the old chain's lw load1 gate), plus one cg_wait at the start (per-host core limit, overridable by conf/ddcg.<host>)
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/common/cg_ok.sh; _HS=${PV_HOST_TAG:-local}; _L=${DDCG_LIMIT:-$(pv_cap 100)}; _L=$(cat ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41/conf/ddcg.$_HS 2>&- || echo $_L); cg_wait $_L "tail13_p21 $1"
# [scr13 copy of code/r_v34/sb_v36/tail_sb.sh] SB changed to S13SB; run names PHYSAI_S13_*; road step uses scr13/d77c; m_road_obj VLM via gateway c_roadobj, lane67 VLM via y_lanevis.
# tail_sb.sh KEY GPU (SB_v36, copy of tail75.sh): A9 chain tail through to the entry. Only changes: paths / run names changed to sb_v36, road step L uses chain_r_a9_77 of d77c (gate_r77, also cut off from gold),
# code/r_v34/tail/finish_tail.sh appended at the end (tape + sealed windows). Layers and order same as tail75, no per-segment special cases, never reads gold scenes.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/sb_v36/env_sb.sh
SB=${S13SB:?}; export RO_EP=${S13_GW:?}/${1}/c_roadobj/v1/chat/completions
cd $P; G=${PV_PY_GEOMCHK:-python}
export V169_LMAX=${V169_LMAX_P21:-999} R28_VROAD_CAND=1 GPU_ALLOW=${GPU_ALLOW:-0,1,2,3,4,5}
export RE_ADREF=${V2B_PROJ}/blockout/gold_seqrun_v20/v2far/_adref
LB=${PV_PAI_LABELS:-${V2B_PROJ}/data/physicalai_av/_meta/labels_all.csv}   # optional per-clip labels (README); absent = day, no snow label
K=$1; GPU=$2; SR=${3:-PHYSAI_S13_A9}; OR=${4:-PHYSAI_S13_E}; k=${K#physai_}; W=$SB/w/$OR/$K; D=$H/$OR/$K; mkdir -p $W $D/final $SB/bev $SB/ask_tail; T0=$(date +%s); tl=$T0
st() { n=$(date +%s); echo -e "$K\t$1\t$((n-tl))s\t$2" >> $W/steps.tsv; tl=$n; }
m() { a=$1; s=$2; shift 2; $G -W ignore code/r_v34/$a --key $K --in $C --out $W/$s "$@" > $W/$s.log 2>&1 0<&-; if [ -s $W/$s/scene.json ]; then C=$W/$s/scene.json; st $s ok; else st $s none; fi; }
[ -s $H/$SR/$K/cur.txt ] || { echo TAIL_FAIL $K no_seed; exit 1; }
I=$(realpath $(cat $H/$SR/$K/cur.txt)); C=$I; [ -s "$I" ] || { echo TAIL_FAIL $K no_scene; exit 1; }
LR=PHYSAI_S13_L; LD=$H/$LR/$K; mkdir -p $LD; realpath $(cat $H/$SR/$K/cur.txt) > $LD/cur.txt; cp $H/$SR/$K/cur_raw.txt $LD/cur_raw.txt; echo -e "$K\tBLD_ENT\tPASS\tseed_$SR" > $LD/chain.tsv
R_STAGES=" " R_TAIL="D75L" R9=$LR bash $P/code/r_v37/scr13/d77c/chain_r_a9_77.sh $K $GPU > $W/L.out 2>&1 0<&-
dec=$(tail -1 $LD/chain.tsv | cut -f3); L=$LD/D75L/lane/scene.json; if [ "$dec" = PASS -o "$dec" = REVIEW ] && [ -s $L ]; then C=$L; st L "use $dec"; else st L "no $dec"; fi
m r35m/m_far_init3.py f; B=$C
lab=$(grep -s -m1 "^${k#n}" $LB | cut -d, -f6); case "$lab" in *night*|*dark*) N=1;; *) N=0;; esac; echo "$K label=[$lab] night=$N" >> $W/steps.tsv
export RE_BLEND=12
m r38m/m_road_z3.py z
[ $N = 0 ] && m r38m/m_mark_keep.py h --pre $B
ST="road_end4:e tall_box2:t"; [ $N = 1 ] && ST="$ST lane_join:l"; ST="$ST ter_lp2:p bld_sem:b bld_ev:v bridge_fit:g bld_thin:n car_road:c"
for x in $ST; do m r38m/m_${x%:*}.py ${x#*:}; done
BV=$SB/bev/$k.npz; [ -s $BV ] || CUDA_VISIBLE_DEVICES=$GPU $G -W ignore code/r_v34/d55m/bev.py --key $K --scene $C --out $BV > $W/bev.log 2>&1 0<&-; st bev "$(ls $BV 2>/dev/null | wc -l)"
RE_LEN=150 m r38m/m_road_end4.py e2
m d55m/m_road_flat3.py f2
m d55m/m_mark_off.py o
if [ -s $BV ]; then m d55m/m_road_skin2.py s --bev $BV; m d55m/m_mark_bev.py mb --bev $BV; fi
m r38m/m_car_road.py c2
m d56m/m_road_obj.py r --cache $SB/ask_tail/$K.jsonl
LO=$SB/lane/$k/c; mkdir -p $LO; RO_EP=$S13_GW/$K/y_lanevis/v1/chat/completions bash code/r_v34/d67/lane67.sh $K $C $LO > $W/lane.log 2>&1 0<&-; if [ -s $LO/scene.json ]; then C=$LO/scene.json; st lane ok; else st lane none; fi
m d69/m_road_edge69.py ed
[ "$C" = "$I" ] && { echo TAIL_FAIL $K nothing_ran; exit 1; }
bash code/r_v34/tail/finish_tail.sh $K $C $W/ft > $W/ft.log 2>&1 0<&-; if [ -s $W/ft/scene.json ]; then C=$W/ft/scene.json; st finish_tail ok; else st finish_tail FAIL; echo TAIL_FAIL $K finish_tail; exit 1; fi
cp $C $D/final/scene.json; realpath $D/final/scene.json > $D/cur.txt; echo -e "$K\tTAIL_DONE\t$(( $(date +%s)-T0 ))s" >> $W/steps.tsv; echo TAIL_DONE $K $(( $(date +%s)-T0 ))s
