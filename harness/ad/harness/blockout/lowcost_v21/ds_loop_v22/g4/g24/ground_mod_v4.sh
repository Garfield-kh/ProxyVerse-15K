#!/bin/bash
# INTEGRATOR-2 ground_mod_v4.sh (v4: GUARD_ROOT env = gguard json root, default g4/gate_rl/guard; GSEL = select tsv, missing -> guard order) [from v3] (v3: gate = $GATE_PY, default GT1b accept_gt_gt1b.py)  [from v2] KEY B2G OUT : ground module for DS 2h (rebuilt layer, no patching).
#  v2: the mk_select pick (g4/gate_rl/GROUND_SELECT_GT1.tsv, GSEL env) is candidate 1, then guard order; cap GM_MAXC (4).
#  candidates = GSYNC1 ground variants evaluated by gguard (g4/gate_rl/guard/KEY/*.json), ordered by the mk_select rule
#  (guard pass first, H before G, then lowest above04), max GM_MAXC (3).  Each: GCLIP (GCLIP_REF=B2G) -> RELAND v7 (RELAND_REF=B2G)
#  -> GT1 (accept_gt.py --ground) vs B2G on rla, rl, then the raw ground.  Pick = first candidate (in order) with a passing output.
#  Writes OUT/PICK (scene path) + OUT/PICK.tsv, or OUT/FAIL and exit 3.  Missing inputs -> LOUD error, exit 2.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; W=$D/g4/gate_rl; GPY=${PV_PY_GEOMCHK:-python}
K=$1; B=$2; O=$3; mkdir -p $O; mv_old() { [ -e "$1" ] && mkdir -p $O/_trash && mv "$1" $O/_trash/$(basename $1)_$(date +%H%M%S); }
loud() { echo "LOUD_FAIL ground_mod $K: $*" | tee -a $O/LOUD.txt >&2; echo -e "$K\tground_mod\t$*" >> $D/g4/g24/LOUD.tsv; exit 2; }
[ -f "$B" ] || loud "B2G missing: $B"
for f in $H/ds/lanes/GCLIP.sh $H/ds/lanes/RELAND.sh ${GATE_PY:-$W/accept_gt_gt1b.py}; do [ -f $f ] || loud "missing $f"; done
ls ${GUARD_ROOT:-$W/guard}/$K/*.json >/dev/null 2>&1 || loud "no gguard rows for $K (run gguard.py over GSYNC1 variants first)"
$GPY - $K ${GUARD_ROOT:-$W/guard}/$K ${GM_MAXC:-4} ${GSEL:-$W/GROUND_SELECT_GT1.tsv} > $O/cands.txt <<'PY'
import json,glob,sys,os
k,d,m=sys.argv[1],sys.argv[2],int(sys.argv[3]); R=[]
sel=[l.split('\t')[1] for l in open(sys.argv[4]) if l.split('\t')[0]==k] if os.path.exists(sys.argv[4]) else []
for f in sorted(glob.glob(d+'/*.json')):
    r=json.load(open(f)); n=os.path.basename(f)[:-5]; R.append((n not in sel[:1], not r['pass'], 'H' not in n.split('_')[0], r['above04'], n, (r['scene'].replace(os.environ['PV_PATH_ALIAS'], os.environ.get('PV_PATH_ALIAS_TO', '')) if os.environ.get('PV_PATH_ALIAS') else r['scene'])))
for x in sorted(R)[:m]: print(x[4], x[5])
PY
[ -s $O/cands.txt ] || loud "candidate list empty"
while read -r n S; do [ -f "$S" ] || loud "candidate scene missing: $S"; done < $O/cands.txt
gate() { ( cd $W && $GPY ${GATE_PY:-$W/accept_gt_gt1b.py} $K $1 $B $2 --ground > $2.log 2>&1 0<&- ); $GPY -c "import json,sys;d=json.load(open(sys.argv[1]));print('PASS' if d['passed'] is True else 'FAIL '+';'.join(map(str,d.get('reasons',[])))[:160])" $2/verdict_gt.json 2>/dev/null || echo "FAIL no verdict"; }
while read -r n S; do ( C=$O/$n; mv_old $C; mkdir -p $C; IN=$S
  GCLIP_REF=$B bash $H/ds/lanes/GCLIP.sh $K $S $C/gclip > $C/gclip.log 2>&1 0<&-
  [ -s $C/gclip/variants.txt ] && IN=$C/gclip/gc/scene.json
  RELAND_REF=$B GCLIP_REF=$B bash $H/ds/lanes/RELAND.sh $K $IN $C/reland > $C/reland.log 2>&1 0<&-
  : > $C/res.tsv
  for v in $(cat $C/reland/variants.txt 2>/dev/null); do echo -e "$v\t$C/reland/$v/scene.json\t$(gate $C/reland/$v/scene.json $C/gt_$v)" >> $C/res.tsv & done
  echo -e "raw\t$IN\t$(gate $IN $C/gt_raw)" >> $C/res.tsv & wait ) & done < $O/cands.txt; wait
: > $O/PICK.tsv
while read -r n S; do for v in rla rl raw; do l=$(awk -F'\t' -v v=$v '$1==v' $O/$n/res.tsv | head -1); [ -n "$l" ] && echo -e "$n\t$l" >> $O/PICK.tsv; done; done < $O/cands.txt
P=$(awk -F'\t' '$4=="PASS"{print $1"\t"$2"\t"$3; exit}' $O/PICK.tsv)
if [ -n "$P" ]; then echo "$P" | cut -f3 > $O/PICK; echo "$P" > $O/PICK.line; echo "GROUND_PICK $K $P"; exit 0; fi
echo "no candidate passed GT1" > $O/FAIL; echo -e "$K\tground_mod\tno candidate passed GT1 -> base B2G (explicit)" >> $D/g4/g24/LOUD.tsv; exit 3
