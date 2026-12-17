#!/bin/bash
# physai pilot (option (a)): ADD-ONLY symlinks for physai_* keys into shared input dirs. Never overwrites; every created path -> SHARED_ADDED.txt
# usage: add_shared.sh SEQ [SEQ...]     undo: for p in $(cut -f2 SHARED_ADDED.txt); do mv $p $PP/_trash/shared_undo/; done
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22
V2=${V2B_PROJ}/blockout/gold_seqrun_v20/v2far; GI=$D/g4/g12/mods/ground_inputs; F=$D/g4/full
add() { local src=$1 dst=$2; case "$(basename $dst)" in physai*) ;; *) echo "REFUSE non-physai $dst"; return 1;; esac
  [ -e "$src" ] || { echo "MISSING src $src"; return 1; }
  if [ -e "$dst" ] || [ -L "$dst" ]; then [ "$(readlink $dst)" = "$src" ] && return 0; echo "EXISTS (not touched) $dst"; return 1; fi
  mkdir -p "$(dirname "$dst")" && ln -s "$src" "$dst" && echo -e "$(date +%m-%d_%H:%M)\t$dst\t-> $src" >> $PP/SHARED_ADDED.txt && echo "added $dst"; }
for s in "$@"; do K=physai_$s
  add $PP/_staging/$K $V2/_staging/$K
  add $PP/_adref/$K $V2/_adref/$K
  add $PP/ground_inputs/map/$K.json $GI/map/$K.json
  add $PP/ground_inputs/gr2/$K.json $GI/gr2/$K.json
  add $PP/inputs/$K $F/inputs/$K
  [ -s $PP/camcache/$K/meta.json ] && [ -s $PP/camcache/$K/treeinst.jsonl ] && add $PP/camcache/$K $D/g4/camcache/$K
done
add $PP/mvcache/physai $F/mvcache/physai
