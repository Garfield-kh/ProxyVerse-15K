#!/bin/bash
# READINESS-2 wpipe_v5.sh (v5: k2g_one_v4.sh; stop file STOP_PIPE5 / STOP_PIPE5_<host> so wpipe_v4 can drain separately)
# was: wpipe_v4.sh (v4: k2g_one_v3; nus keys get the whole GPU list (k2g picks by free mem); k2g exit 5 = WAIT -> claim released)
# was: wpipe_v3.sh (v3: preflight exit 4 = WAIT_GEOLOC -> claim released for retry, not a failure; extra multiview roots via MV_ROOTS)
# was: wpipe_v2.sh (v2: VT readiness = key listed ok in logs/vt/done.txt (not just vlm_head present); 2h env + MV_ROOTS val64+full)
# was: wpipe.sh NP2G GPUS NP2H [ENVFILE ASM] : per-host streaming worker for the FULL pipeline (run one per host, setsid nohup).
#   2g: a key is claimable when its DS sample is done and VT/MV caches exist; nuScenes keys need a GPU (post_full ot_post 30B ~45 GB) -> only
#       claimed on hosts with GPUS (comma list, "-" = none; round-robin); Waymo keys anywhere.  -> k2g_one.sh
#   2h: when ENVFILE+ASM given (FREEZE4: launchFREEZE4.env + asm2h_v13.sh): keys in final_map_full.txt -> preflight_2h.sh -> asm (RUN=FULL2h, NG env)
#       -> runs/FULL2h/K/chain.tsv ; done line in $F/done_2h.txt.  2h only starts after confirmation (file $F/GO_2H exists); if $F/GO_2H_KEYS exists, only the keys listed there (one per line) enter 2h.
#   load guard: no new claim while the 1-min load > LOADMAX (default 85).  Stop: touch $F/STOP_PIPE (or $F/STOP_PIPE_<host>).
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; F=$D/g4/full; HN=$(hostname -s)
NP2G=${1:-2}; GPUS=${2:--}; NP2H=${3:-0}; EF=${4:-}; ASM=${5:-}; LOADMAX=${LOADMAX:-85}
mkdir -p $F/claim2g $F/claim2h $F/logs/w; WL=$F/logs/w/$HN.log; gi=0; IFS=, read -ra GL <<< "$GPUS"
load1() { cut -d' ' -f1 /proc/loadavg | cut -d. -f1; }
n2g() { ls $F/claim2g | while read k; do [ -e $F/claim2g/$k/host_$HN ] && [ ! -e $F/claim2g/$k/end ] && echo $k; done | wc -l; }
n2h() { ls $F/claim2h | while read k; do [ -e $F/claim2h/$k/host_$HN ] && [ ! -e $F/claim2h/$k/end ] && echo $k; done | wc -l; }
one2g() { K=$1; G=$2; bash $F/k2g_one_v4.sh $K $G > $F/logs/k2g/$K.out 2>&1 0<&-; rc=$?; if [ $rc = 5 ]; then mkdir -p $F/_trash/claim2g_wait; mv $F/claim2g/$K $F/_trash/claim2g_wait/${K}_$(date +%H%M%S); echo "$(date +%H:%M) 2g $K WAIT_GPU" >> $WL; return; fi; echo "$rc" > $F/claim2g/$K/end; echo "$(date +%H:%M) 2g $K rc=$rc gpu=$G" >> $WL; }
one2h() { K=$1; ( source $EF; export DS_KEYROOT=$F/inputs DS_MATROOT=$F/mat VT_W=$F/vtcache MV_ROOT=$F/mvcache MV_ROOTS=$D/g4/val64/mvcache:$F/mvcache; unset START GSEL
    bash $F/preflight_2h.sh $K > $F/logs/w/pf_$K.log 2>&1 0<&-; pr=$?
    if [ $pr = 4 ]; then mkdir -p $F/_trash/claim2h_wait; mv $F/claim2h/$K $F/_trash/claim2h_wait/${K}_$(date +%H%M%S); exit 0; fi
    [ $pr = 0 ] || { echo 3 > $F/claim2h/$K/end; echo "$K PREFLIGHT_FAIL $(date +%H:%M)" >> $F/done_2h.txt; exit 0; }
    bash $ASM $K FULL2h $F/final_map_full.txt > $F/logs/w/2h_$K.log 2>&1 0<&-; rc=$?; echo $rc > $F/claim2h/$K/end
    echo "$K rc=$rc $(tail -n1 $F/logs/w/2h_$K.log | cut -c1-120) $(date +%H:%M)" >> $F/done_2h.txt ); }
echo "$(date +%H:%M) start NP2G=$NP2G GPUS=$GPUS NP2H=$NP2H EF=$EF ASM=$ASM" >> $WL
while [ ! -e $F/STOP_PIPE5 ] && [ ! -e $F/STOP_PIPE5_$HN ]; do
  c2g=$(n2g); c2h=$(n2h); i=0
  for K in $(cat $F/order_FULL1.txt); do
    i=$((i+1)); [ $((i % 50)) = 0 ] && [ $(load1) -gt $LOADMAX ] && break
    if [ -n "$ASM" ] && [ -e $F/GO_2H ] && { [ ! -e $F/GO_2H_KEYS ] || grep -qx "$K" $F/GO_2H_KEYS; } && [ $c2h -lt $NP2H ] && [ ! -d $F/claim2h/$K ] && grep -q "^$K " $F/final_map_full.txt 2>&1; then
      mkdir $F/claim2h/$K 2>>$WL && { touch $F/claim2h/$K/host_$HN; c2h=$((c2h+1)); one2h $K & sleep 5; continue; }; fi
    [ $c2g -ge $NP2G ] && continue; [ -d $F/claim2g/$K ] && continue
    [ -e $D/FULL1/$K/final/ROUNDS_UPLOAD_DONE ] || continue
    grep -q "^$K ok" $F/logs/vt/done.txt 2>>$WL || continue
    ds=${K%%_*}; cl=${K#*_}; [ -f $F/mvcache/$ds/$cl/objects_gt_360.json ] || continue
    G=""; if [[ $K == nuscenes* ]] && [ ! -s $D/aligned_g3/FULL_IN/$K/scene.json ]; then [ "$GPUS" = "-" ] && continue; G=$GPUS; fi
    mkdir $F/claim2g/$K 2>>$WL && { touch $F/claim2g/$K/host_$HN; c2g=$((c2g+1)); one2g $K ${G:-0} & sleep 5; }
    [ $(load1) -gt $LOADMAX ] && break
  done; sleep 60; done; wait; echo "$(date +%H:%M) end" >> $WL
