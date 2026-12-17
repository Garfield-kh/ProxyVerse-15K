#!/usr/bin/env python
"""merge.py IN OUT KEY...: on placed people. One person = one id = one colour, no holes while the photo still shows them. GT bodies are not touched. Log d17/merge/KEY.json.
relabel: run B starts where run A of another id ended (<= .35 m + .12 m per frame of gap, gap <= GAP frames, overlap <= 3): B takes A's id, if that id has no frames there.
fill   : two runs of one id, gap <= GAP, reachable: the hole is filled by interpolation if the body is out of the picture or on person masks on >= 70% of the hole, or the hole is <= 5 frames. Else left empty.
Next step is place.py again, it smooths the joins."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); import plink as L
sys.argv=A
os.chdir((V2B_HV + "/help9")); IN,OUT=A[1:3]; KEYS=A[3:]; FPS=15; GAP=45; os.makedirs("d17/merge",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def runs(t):
    R=[]
    for g in sorted(t):
        if R and g-R[-1][-1]<=2: R[-1].append(g)
        else: R.append([g])
    return R
for k in KEYS:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; log=dict(relabel=[],fill=[],left=[])
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                i=str(o["id"]); OB[(w.a,i)]=o
                for f in o["poses"]: TR[i][w.a*FPS+int(f)]=np.array(o["poses"][f],float)
    def put(i,g,J):
        w,f=wf[g]; o=OB.get((w.a,i))
        if o is None:
            src=next(v for (a,q),v in OB.items() if q==i); o=dict({x:y for x,y in src.items() if x not in("poses","boxes","low_conf")},poses={},boxes=[]); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
        o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
        o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]+[dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)])]; o["boxes"].sort(key=lambda b:int(b["frame"]))
    def rm(i,g):
        w,f=wf[g]; o=OB.get((w.a,i))
        if o: o["poses"].pop(str(f),None); o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]
    # the wearer's own body fired as a person: a short run hugging the camera (Loc32 185-186 s, drawn 500-1100 px tall)
    log["self"]=[]
    for i,t in list(TR.items()):
        for r in runs(t):
            ds=[np.linalg.norm(t[g][0,:2]-wf[g][0].T[wf[g][1]][:2,3]) for g in r]
            if len(r)<150 and np.median(ds)<.55:
                for g in r: rm(i,g); t.pop(g)
                log["self"].append(dict(id=i,t=round(r[0]/FPS,2),n=len(r)))
    # two bodies on one spot: nobody shares a spot, the one with fewer frames in all loses those frames (Loc29 71.8 s)
    log["dup"]=[]; ids=sorted(TR,key=lambda i:-len(TR[i]))
    for x,a in enumerate(ids):
        for b in ids[x+1:]:
            ov=sorted(set(TR[a])&set(TR[b]))
            if len(ov)<5: continue
            near=[g for g in ov if np.linalg.norm(TR[a][g][0,:2]-TR[b][g][0,:2])<.35]
            for q in (np.split(np.array(near),np.nonzero(np.diff(near)>3)[0]+1) if near else []):
                if len(q)<5: continue
                for g in q: rm(b,g); TR[b].pop(g,None)
                log["dup"].append(dict(keep=a,drop=b,t=round(q[0]/FPS,2),n=len(q)))
    TR={i:t for i,t in TR.items() if t}; TR=collections.defaultdict(dict,TR)
    # relabel, earliest run first
    allr=sorted(((r[0],r[-1],i) for i,t in TR.items() for r in runs(t)))
    for b0,b1,bi in allr:
        best=None
        for i,t in TR.items():
            if i==bi: continue
            fr=[g for g in t if g<b0+10 and g>=b0-GAP]
            if not fr: continue
            e=max(fr); gap=max(b0-e,0); pb=TR[bi].get(e if e>=b0 else b0)
            if pb is None: continue
            d=float(np.linalg.norm(t[e][0,:2]-pb[0,:2]))
            if d>.35+.04*gap: continue
            if sum(1 for g in range(b0,b1+1) if g in t)>9: continue
            if best is None or d<best[0]: best=(d,i,gap)
        if best is None: continue
        d,ai,gap=best; n=0
        for g in range(b0,b1+1):
            if g in TR[bi]:
                J=TR[bi].pop(g); rm(bi,g)
                if g not in TR[ai]: TR[ai][g]=J; put(ai,g,J); n+=1
        log["relabel"].append(dict(a=ai,b=bi,t=round(b0/FPS,2),gap=gap,d=round(d,2),n=n))
    # fill
    for i,t in TR.items():
        R=runs(t)
        for p,q in zip(R,R[1:]):
            e,b=p[-1],q[0]; gap=b-e-1
            if gap<1 or gap>GAP or e not in wf or b not in wf: continue
            d=float(np.linalg.norm(t[e][0,:2]-t[b][0,:2]))
            if d>.35+.2*gap: log["left"].append(dict(id=i,t=round(e/FPS,2),gap=gap,why="far",d=round(d,2))); continue
            add=[]; on=0; seen=0
            for g in range(e+1,b):
                if g not in wf: continue
                a=(g-e)/(b-e); J=(1-a)*t[e]+a*t[b]; add.append((g,J)); w,f=wf[g]; m=L.onmask(w,k,J[:24],f)
                if m is None: on+=1
                elif m<0: on+=1
                elif m>=.25: on+=1
                seen+=1
            if gap<=5 or (seen and on/seen>=.7):
                for g,J in add: put(i,g,J); t[g]=J
                log["fill"].append(dict(id=i,t=round(e/FPS,2),gap=gap))
            else: log["left"].append(dict(id=i,t=round(e/FPS,2),gap=gap,why="nomask",on=round(on/max(seen,1),2)))
    for w in Ws:
        s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/merge/{k}.json","w")); print(k,"self",sum(x["n"] for x in log["self"]),"dup",sum(x["n"] for x in log["dup"]),"relabel",len(log["relabel"]),"frames",sum(x["n"] for x in log["relabel"]),"fill",len(log["fill"]),sum(x["gap"] for x in log["fill"]),"left",len(log["left"]),flush=True)
