#!/bin/bash
# chain.sh KEY [TAG]: whole chain, y7 -> scene_${T}4.json (d16 chain4 + tail5 merged, twin added). Data only. End: "KEY END T" in d17/chain.log.
. ${V2B_HV}/help9/d13/env.sh; k=$1; T=${2:-p}; C=d22/chain17.log; R="$PY -W ignore d17"
L(){ tail -1 | cut -c1-260 >> $C; }
$R/idfix.py scene_y7.json scene_${T}0.json $k 2>&1 | L
$R/place.py scene_${T}0.json scene_${T}1.json $k 2>&1 | L
$R/merge.py scene_${T}1.json scene_${T}2.json $k 2>&1 | L
$R/hold.py scene_${T}2.json scene_${T}5.json $k 2>&1 | L
$R/miss.py scene_${T}5.json $k 2>&1 | tail -1 >> d22/miss.log
$R/still.py scene_${T}5.json scene_${T}6.json $k 2>&1 | L
KEEPH=1 $R/place.py scene_${T}6.json scene_${T}3.json $k 2>&1 | L
$R/cross.py scene_${T}3.json scene_${T}7.json $k 2>&1 | L
$R/twin.py scene_${T}7.json scene_${T}7t.json $k 2>&1 | L
$R/armbody.py scene_${T}7t.json scene_${T}7a.json $k 2>&1 | L
$R/mirrorfix.py scene_${T}7a.json scene_${T}7m.json $k 2>&1 | L
$R/offview.py scene_${T}7m.json scene_${T}7b.json $k 2>&1 | L
$R/seamhand.py scene_${T}7b.json scene_${T}8.json $k 2>&1 | L
$R/handout.py scene_${T}8.json scene_${T}8h.json $k 2>&1 | L
case $k in ego_*) $R/egofix.py scene_${T}8h.json scene_${T}9.json $k 2>&1 | L; ci=9;; *) ci=8h;; esac
$R/seamfix.py scene_${T}${ci}.json scene_${T}4.json $k 2>&1 | L
$PY -W ignore d12/phys.py scene_${T}4.json $k | tail -1 | cut -c1-300 >> d22/phys.log
$PY -W ignore d8/cdet.py d17/cd_scene_${T}4.json_$k.json scene_${T}4.json $k | tail -1 | cut -c1-220 >> d22/cd.log
$R/pe.py scene_${T}4.json $k 2>&1 | tail -1 >> d22/pe.log
echo "$k END $T $(date +%H:%M)" >> $C
