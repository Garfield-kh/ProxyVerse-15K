#!/bin/bash
# ego_hand.sh N KEY: EgoBody window wearer arms. SAM masks + pp_hand (same as Nymeria) then merge into scene_pp via ego_hand.py; GT joints only as fallback.
N=$1; K=$2; X=${V2B_HV}/pp_v35/code; Y=${V2B_CONDA}/envs/main/bin/python; JO=${V2B_CONDA}/envs/v2b_josh/bin/python
cd $N; export DN_SAM=$N/sam
[ -e SAM_OK ] || { $JO $X/old/dn_sam.py $N $K $N/sam > sam.log 2>&1 && touch SAM_OK; }
[ -e PHONE_OK ] || { $JO $X/pp_samphone.py $N $K $N/sam_phone > phone.log 2>&1 && touch PHONE_OK; }
[ -s hand.json ] || $Y $X/pp_hand.py $K $N/now.json $N/hand.json > hand.log 2>&1
$Y ${V2B_HV}/help9/ego_hand.py $N
