#!/bin/bash
# tail_rd13_p21.sh = tail_rd13.sh with only: V169_LMAX 85 -> 999 (effectively disables the old chain's lw load1 gate), plus one cg_wait at the start (per-host core limit, overridable by conf/ddcg.<host>)
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/common/cg_ok.sh; _HS=${PV_HOST_TAG:-local}; _L=${DDCG_LIMIT:-$(pv_cap 100)}; _L=$(cat ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41/conf/ddcg.$_HS 2>&- || echo $_L); cg_wait $_L "tail_rd13_p21 $1"
# [scr13 copy of code/r_v37/road/tail_rd.sh] SB changed to S13SB (caches use this segment's tail ask_tail, lane vis, bev).
# tail_rd.sh KEY GPU START_SCENE OUT (R_v37 road, copy of tail_sb.sh without step L): rerun the remaining chain-tail steps from a given scene (e.g. the output of road step L blocked by the gate).
# differences from tail_sb.sh: all output goes to OUT; step r only uses cached copies with the endpoint set unreachable (no API calls); lane line vis uses copies of the small batch's existing vis.jsonl (no DeepSeek calls); BEV only reads the small batch's existing files.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/sb_v36/env_sb.sh
SB=${S13SB:?}; export RO_EP=http://127.0.0.1:9/v1/chat/completions SB_ASK_EP=http://127.0.0.1:9/ SB_API=http://127.0.0.1:9/
cd $P; G=${PV_PY_GEOMCHK:-python}
export V169_LMAX=${V169_LMAX_P21:-999} R28_VROAD_CAND=1 RE_ADREF=${V2B_PROJ}/blockout/gold_seqrun_v20/v2far/_adref
LB=${PV_PAI_LABELS:-${V2B_PROJ}/data/physicalai_av/_meta/labels_all.csv}   # optional per-clip labels (README); absent = day, no snow label
K=$1; GPU=$2; C=$(realpath $3); W=$4; k=${K#physai_}; mkdir -p $W; tl=$(date +%s)
st() { n=$(date +%s); echo -e "$K\t$1\t$((n-tl))s\t$2" >> $W/steps.tsv; tl=$n; }
m() { a=$1; s=$2; shift 2; $G -W ignore code/r_v34/$a --key $K --in $C --out $W/$s "$@" > $W/$s.log 2>&1 0<&-; if [ -s $W/$s/scene.json ]; then C=$W/$s/scene.json; st $s ok; else st $s none; fi; }
m r35m/m_far_init3.py f; B=$C
lab=$(grep -s -m1 "^${k#n}" $LB | cut -d, -f6); case "$lab" in *night*|*dark*) N=1;; *) N=0;; esac
export RE_BLEND=12
m r38m/m_road_z3.py z
[ $N = 0 ] && m r38m/m_mark_keep.py h --pre $B
ST="road_end4:e tall_box2:t"; [ $N = 1 ] && ST="$ST lane_join:l"; ST="$ST ter_lp2:p bld_sem:b bld_ev:v bridge_fit:g bld_thin:n car_road:c"
for x in $ST; do m r38m/m_${x%:*}.py ${x#*:}; done
BV=$SB/bev/$k.npz
RE_LEN=150 m r38m/m_road_end4.py e2
m d55m/m_road_flat3.py f2
m d55m/m_mark_off.py o
if [ -s $BV ]; then m d55m/m_road_skin2.py s --bev $BV; $G -W ignore code/r_v37/road/m_mark_bev_w.py --key $K --in $C --bev $BV --out $W/mb > $W/mb.log 2>&1; [ -s $W/mb/scene.json ] && C=$W/mb/scene.json; st mb_w; fi
m r38m/m_car_road.py c2
cp $SB/ask_tail/$K.jsonl $W/ask_cache.jsonl 2>/dev/null; m d56m/m_road_obj.py r --cache $W/ask_cache.jsonl
LO=$W/lane; mkdir -p $LO; cp $SB/lane/$k/c/vis.jsonl $LO/vis.jsonl 2>/dev/null; bash code/r_v34/d67/lane67.sh $K $C $LO > $W/lane.log 2>&1 0<&-; if [ -s $LO/scene.json ]; then C=$LO/scene.json; st lane ok; else st lane none; fi
m d69/m_road_edge69.py ed
bash code/r_v34/tail/finish_tail.sh $K $C $W/ft > $W/ft.log 2>&1 0<&-; [ -s $W/ft/scene.json ] && { C=$W/ft/scene.json; st finish_tail ok; }
cp $C $W/final.json; echo TAILRD_DONE $K
