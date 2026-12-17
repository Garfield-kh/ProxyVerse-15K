#!/bin/bash
# sizeS/apply_roll776.sh [OUT] [SCENE_DIRS]: one-shot size-jump fix on the roll776 scenes.  Never writes roll776.
# SCENE_DIRS: comma list of directories holding WIN/final.json, first hit wins, else full_v40/run.  Default roll776/chain.
#   config C:  bash apply_roll776.sh $SD/applyC $RD/roll776/cfgC/chain,$RD/roll776/chain
# Output: OUT/WIN/final.json only for windows the fix changed (+ OUT/WIN/log.json for every flagged window); OUT/changed_wins.txt; OUT/judge.jsonl + judge line.
# Merge = the render side takes OUT/WIN/final.json in place of the window's current scene for the windows in OUT/changed_wins.txt (a subset of sizeS/affected_wins.txt).
# env KEYS=<recording list> (default roll776/keys.txt); FROZEN=<window list the fix may touch> (default sizeS/affected_wins.txt; FROZEN=none = no limit)
# CPU time about 3 minutes (24 processes).  Env: PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1.
set -e
SD=${V2B_HV}/help9/R8/fix_v38/refine_v41/sizeS; OUT=${1:-$SD/apply}; DIRS=${2:-$SD/../roll776/chain}; V=dirs:$DIRS; KEYS=${KEYS:-$SD/../roll776/keys.txt}; FROZEN=${FROZEN:-$SD/affected_wins.txt}; PY=${V2B_CONDA}/envs/main/bin/python
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1
cd $SD; mkdir -p $OUT; echo "scene dirs: $DIRS keys: $KEYS frozen: $FROZEN" > $OUT/source.txt
[ -s $OUT/scan.jsonl ] || $PY sizescan.py $V $KEYS $OUT/scan.jsonl 16 2> $OUT/scan.err
$PY -c "
import json,sys
H=[]
for l in open(sys.argv[1]):
  r=json.loads(l)
  for w,d in r['wins'].items():
    if any(e['umax']>0.1 for p in d['persons'] or [] if p['nvis']>=5 for e in p['events']): H.append(w)
A=set(H) if sys.argv[3]=='none' else set(l.strip() for l in open(sys.argv[3])); out=sorted(set(H)&A)
open(sys.argv[2],'w').write(''.join(w+'\n' for w in out)); print('flagged windows',len(H),'inside frozen list (fixed only these)',len(out),'flagged outside list, left as is',len(set(H)-A))
" $OUT/scan.jsonl $OUT/hit.txt $FROZEN
rm -f "$OUT"/summary.jsonl; $PY runfix.py $V $OUT/scan.jsonl $OUT/hit.txt $OUT 24 2> $OUT/fix.err
$PY -c "
import json,sys
ch=sorted(json.loads(l)['w'] for l in open(sys.argv[1]+'/summary.jsonl') if json.loads(l).get('changed'))
err=[json.loads(l) for l in open(sys.argv[1]+'/summary.jsonl') if 'err' in json.loads(l)]
open(sys.argv[1]+'/changed_wins.txt','w').write(''.join(w+'\n' for w in ch))
A=set(ch) if sys.argv[2]=='none' else set(l.strip() for l in open(sys.argv[2]))
print('changed windows',len(ch),'errors',len(err),'outside frozen affected list',len(set(ch)-A))
" $OUT $FROZEN
$PY judgeS.py $V $OUT $OUT/changed_wins.txt $OUT/judge.jsonl
