"""block_det.py: detection of large walls blocking the road (severe item, copy of r_v34 slab_fix, not wired into the main chain).
Rules (set from the census, fixed): lift < 2.5, H >= 3, d <= 60, rf >= .5, ff >= .3, excluding bridge/guardrail/shed classes. All features come from census.py; this only filters.
Usage:
  block_det.py scene WHO KEY SCENE     run census now, then filter; prints one json line (n + hit list)
  block_det.py files A.jsonl B.jsonl.. read existing census results, one json line per segment (HOLD segments are reported as usual, not used for rule tuning)
Exit code: scene mode returns 3 if hits > 0 (severe item), otherwise 0."""
import json,os,subprocess,sys
EXCL=('bridge','fence','guardrail','railing','barrier','canopy')
TH=dict(LIFT=2.5,H=3.,D=60.,RF=.5,FF=.3)
def hit(d): return 'id' in d and d['cat'] not in EXCL and d['lift']<TH['LIFT'] and d['H']>=TH['H'] and d['d']<=TH['D'] and d['rf']>=TH['RF'] and d['ff']>=TH['FF']
SLIM=('id','cat','part','L','T','H','lift','d','rf','ff','dpath','cross')
def report(who,key,recs):
    H=[{a:d[a] for a in SLIM} for d in recs if hit(d)]
    return dict(who=who,key=key,n=len(H),hits=H,parts=sum('id' in d for d in recs),census_done=any(d.get('done')==key for d in recs))
if __name__=='__main__':
    if sys.argv[1]=='scene':
        who,k,sp=sys.argv[2:5]; me=os.path.join(os.path.dirname(os.path.abspath(__file__)),'census.py')
        p=subprocess.run([sys.executable,'-W','ignore',me,who,k,sp],capture_output=True,text=True)
        if p.returncode: sys.stderr.write(p.stderr[-2000:]); sys.exit(2)
        r=report(who,k,[json.loads(l) for l in p.stdout.splitlines() if l.strip()]); print(json.dumps(r),flush=True); sys.exit(3 if r['n'] else 0)
    for f in sys.argv[2:]:
        R=[json.loads(l) for l in open(f) if l.strip()]; b=os.path.basename(f)[len('census_'):-len('.jsonl')]; who,k=b.split('_',1)
        print(json.dumps(report(who,k,R)),flush=True)
