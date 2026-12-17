#!/usr/bin/env python
"""still.py IN OUT KEY...: a person who is sitting still does not vanish (Loc31 73-88 s, between pq11 and pq1; Loc32 sofa, head only). Input: missed-person runs of miss.py on IN (SAM person mask, >= 1 s, no body on it).
For a run, look for a body of any id, nearest in time (<= TMAX s), that was still (< .2 m in 1 s) and whose head, held at its own world place, falls in the mask box on >= 60% of the run. Its pose is held still over the run, and over the hole between the run and that body when the hole is <= HOLE s.
No such body: nothing is drawn, the run stays in the log as unfilled (TV pictures, reflections and legs end up here: they have no still body under them). GT bodies are copied from, never changed. A later run of another id within .5 m and 3 s of the held end takes the same id, so one person keeps one colour. Log d17/still/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); os.chdir((V2B_HV + "/help9")); import plink as L
IN,OUT=A[1:3]; KEYS=A[3:]; FPS=15; TMAX=60; HOLE=6; os.makedirs("d17/still",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
for k in KEYS:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; proto={}; gt=set()
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses"):
                i=str(o["id"]); proto.setdefault(i,o); OB[(w.a,i)]=o
                if isgt(o): gt.add(i)
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[i][w.a*FPS+int(f)]=np.array(J,float)
    def put(i,g,J):
        w,f=wf[g]; o=OB.get((w.a,i))
        if o is None:
            o=dict({x:y for x,y in proto[i].items() if x not in("poses","boxes","low_conf")},poses={},boxes=[]); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
        o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
        o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]+[dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)])]; o["boxes"].sort(key=lambda b:int(b["frame"]))
    def rm(i,g):
        w,f=wf[g]; o=OB.get((w.a,i))
        if o: o["poses"].pop(str(f),None); o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]
    def still(i,g):
        t=TR[i]; q=[t[x][0,:2] for x in range(g-15,g+16,5) if x in t]
        return len(q)>=3 and np.ptp(np.array(q),axis=0).max()<.2
    log=dict(fill=[],none=[],relabel=[]); runs=json.load(open(f"d17/miss/{IN}_{k}.json"))
    for r in runs:
        a,b=int(r["t0"]*FPS),int(r["t1"]*FPS); bx=r["box"]; gs=[g for g in range(a,b+1,5) if g in wf]; best=None
        for i,t in TR.items():
            near=sorted((g for g in t if abs(g-a)<=TMAX*FPS or abs(g-b)<=TMAX*FPS),key=lambda g:min(abs(g-a),abs(g-b)))[:400:8]
            for g in near:
                if a<=g<=b or not still(i,g): continue
                J=t[g][:24]; n=h=0
                for q in gs:
                    w,f=wf[q]; u,v,ok=L.pix(w,J[[15]],f)
                    if not ok[0]: continue
                    n+=1; h+=bx[0]-15<=u[0]<=bx[2]+15 and bx[1]-15<=v[0]<=bx[3]+15
                if n>=2 and h/n>=.6:
                    d=min(abs(g-a),abs(g-b))
                    if best is None or d<best[0]: best=(d,i,g)
                    break
        if best is None: log["none"].append(r); continue
        d,i,g=best; t=TR[i]; J=t[g]
        lo,hi=a,b
        if g<a and a-g<=HOLE*FPS: lo=g+1
        if g>b and g-b<=HOLE*FPS: hi=g-1
        n=0
        for q in range(lo,hi+1):
            if q in wf and q not in t: t[q]=J; put(i,q,J); n+=1
        log["fill"].append(dict(id=i,t0=round(lo/FPS,2),t1=round(hi/FPS,2),n=n,src=round(g/FPS,2)))
        # the same person later under another id
        e=hi; p=J[0,:2]
        for j,tt in list(TR.items()):
            if j==i or j in gt or i in gt: continue
            fr=[x for x in tt if e<x<=e+3*FPS]
            if not fr or any(e-30<x<=e for x in tt): continue
            s=min(fr)
            if np.linalg.norm(tt[s][0,:2]-p)>.5: continue
            R=[s]
            for x in sorted(tt):
                if x>s and x-R[-1]<=2: R.append(x)
            if any(x in t for x in R): continue
            for x in R: J2=tt.pop(x); rm(j,x); t[x]=J2; put(i,x,J2)
            log["relabel"].append(dict(a=i,b=j,t=round(s/FPS,2),n=len(R))); break
    for w in Ws:
        s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/still/{k}.json","w")); print(k,"fill",len(log["fill"]),sum(x["n"] for x in log["fill"]),"none",len(log["none"]),"relabel",len(log["relabel"]),flush=True)
