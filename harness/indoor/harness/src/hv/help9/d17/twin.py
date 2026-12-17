#!/usr/bin/env python
"""twin.py IN OUT KEY...: after cross. Two more ways one person is drawn as two ids.
short : a run of <= SHORT frames of id b lies within NEAR m of id a on all its frames: pelvises of two people cannot share 15 cm, whatever the detector says (Loc29 pq3 82.7-83.3 s: two boxes on one woman; the short body pops off). The run goes.
hand  : id a ends in the picture on a detection, id b passes within HN m of it on that frame and goes on, and b had no detection for the last frames (Loc29 7.67 s: pq9, seated, loses its box at 5 s, drifts onto the standing woman, then carries on as her while her own id pq2c7 stops: blue turns pink on the screen).
        repair: the tail of b goes to a (first BL frames blended); b stays where its last detection was until the meeting frame.
seam  : see below. GT bodies are not touched. Log d17/twin/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11")); os.chdir((V2B_HV + "/help9")); import plink as L, pmatch as M
IN,OUT=A[1:3]; FPS=15; SHORT=20; NEAR=.15; HN=.35; LOOK=30; BL=10; HOLD=120; os.makedirs("d17/twin",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def blend(A_,B_,u):
    O=(A_*(1-u)+B_*u).copy()
    for j in range(1,24):
        p=L.PAR[j]; d=(A_[j]-A_[p])*(1-u)+(B_[j]-B_[p])*u; n=np.linalg.norm(d); l=np.linalg.norm(A_[j]-A_[p])
        O[j]=O[p]+(d/n*l if n>1e-6 else A_[j]-A_[p])
    return O
def runs(gs):
    R=[]
    for g in sorted(gs):
        if R and g-R[-1][-1]<=2: R[-1].append(g)
        else: R.append([g])
    return R
for k in A[3:]:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; proto={}; log=dict(short=[],hand=[])
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                i=str(o["id"]); OB[(w.a,i)]=o; proto.setdefault(i,o)
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[i][w.a*FPS+int(f)]=np.array(J,float)
    last=max(wf); ids=sorted(TR,key=lambda i:-len(TR[i]))
    for b in ids:
        for r in runs(TR[b]):
            if not 3<=len(r)<=SHORT: continue
            for a in ids:
                if a==b or len(TR[a])<=len(r): continue
                if all(g in TR[a] and np.linalg.norm(TR[a][g][0,:2]-TR[b][g][0,:2])<(.3 if len(TR[b])==len(r) else NEAR) for g in r):
                    for g in r: TR[b].pop(g)
                    log["short"].append(dict(keep=a,drop=b,t=round(r[0]/FPS,2),n=len(r))); break
    DET={w.a:M.dets(w.N)[0] for w in Ws}
    def m(a,b,g):
        w,f=wf[g]; r=M.assign(w.K,w.T[f],{a:TR[a][g][:24],b:TR[b][g][:24]},DET[w.a].get(f,[])); return a in r,b in r
    for a in ids:
        for r in runs(TR[a]):
            g=r[-1]
            if g>=last-3 or len(r)<LOOK: continue
            w,f=wf[g]; u,v,ok=L.pix(w,L.body(TR[a][g][:24]),f)
            if ok.sum()<8: continue
            for b in ids:
                if b==a or g not in TR[b] or np.linalg.norm(TR[a][g][0,:2]-TR[b][g][0,:2])>=HN: continue
                tail=[x for x in next(q for q in runs(TR[b]) if g in q) if x>g]
                if len(tail)<5: continue
                gs=[x for x in range(g-LOOK,g+1) if x in TR[a] and x in TR[b] and x in wf]
                if len(gs)<LOOK//2: continue
                mm=[m(a,b,x) for x in gs]; sa=np.mean([x[0] for x in mm]); sb=np.mean([x[1] for x in mm])
                if not(sa>=.5 and sb<=.3): log["hand"].append(dict(a=a,b=b,t=round(g/FPS,2),sa=round(float(sa),2),sb=round(float(sb),2),skip=1)); continue
                ms=[x for x,y in zip(gs,mm) if y[1]]; gb=ms[-1] if ms else gs[0]
                A0=TR[a][g].copy(); nt=len(tail)
                for n,x in enumerate(tail):
                    J=TR[b].pop(x); u_=(n+1)/(BL+1)
                    TR[a][x]=blend(A0,J,u_*u_*(3-2*u_)) if n<BL else J
                for x in range(gb+1,g+1):
                    if x in TR[b]: TR[b][x]=TR[b][gb].copy()
                # b stays where it is while the picture keeps showing someone there; it does not blink off at the meeting frame
                ext=0; J0=TR[b][gb] if gb in TR[b] else TR[b][max(TR[b])]
                for x in range(g+1,g+HOLD):
                    if x in TR[b] or x not in wf: break
                    if any(c!=b and x in TR[c] and np.linalg.norm(TR[c][x][0,:2]-J0[0,:2])<.7 for c in TR): break   # the mask there is the neighbour (Loc29 72 s: third body on the sofa, float +119)
                    w2,f2=wf[x]
                    if not L.sam(w2,k): break
                    u2,v2,ok2=L.pix(w2,L.body(J0[:24]),f2)
                    if ok2.sum()<8 or float(L.mask(w2,f2)[v2[ok2].astype(int),u2[ok2].astype(int)].mean())<.35: break
                    TR[b][x]=J0.copy(); ext+=1
                log["hand"].append(dict(a=a,b=b,t=round(g/FPS,2),sa=round(float(sa),2),sb=round(float(sb),2),held=round(gb/FPS,2),tail=nt,ext=ext)); break
    # seam: one body, two ids at a window join (Loc25 128 s: colour flips with no move). The run joins the id of the other side.
    log["seam"]=[]
    for a in list(TR):
        for r in runs(TR[a]):
            g=r[-1]
            for b in list(TR):
                if b==a or g in TR[b]: continue
                q=[x for x in runs(TR[b]) if g<x[0]<=g+3]
                if not q: continue
                q=q[0]
                if np.linalg.norm(TR[a][g][0,:2]-TR[b][q[0]][0,:2])>=.3: continue
                if not set(q)&set(TR[a]):
                    for x in q: TR[a][x]=TR[b].pop(x)
                    log["seam"].append(dict(keep=a,move=b,t=round(q[0]/FPS,2),n=len(q))); break
                if not set(r)&set(TR[b]):
                    for x in r: TR[b][x]=TR[a].pop(x)
                    log["seam"].append(dict(keep=b,move=a,t=round(g/FPS,2),n=len(r))); break
    # stillend: a sitting body stops in the picture while the photo still shows someone on it, and the same man comes back as another id nearby a moment later (Loc31 86 s: pq11 at the table ends, camera pans, photo mask .72-.89, pq1 from 88.2 s 1 m off). It stays until the other run leaves the picture, the other run then joins it, blended off camera.
    log["still"]=[]
    def seen(J,x):
        w2,f2=wf[x]
        if not L.sam(w2,k): return None
        u2,v2,ok2=L.pix(w2,L.body(J[:24]),f2)
        return None if ok2.sum()<8 else float(L.mask(w2,f2)[v2[ok2].astype(int),u2[ok2].astype(int)].mean())
    for a in list(TR):
        rr=runs(TR[a])
        if not rr or len(rr[-1])<LOOK: continue
        g=rr[-1][-1]; J0=TR[a][g]
        if g>=last-3 or np.ptp(np.array([TR[a][x][0,:2] for x in rr[-1][-LOOK:]]),axis=0).max()>.1: continue
        sn=[seen(J0,x) for x in range(g+1,g+10) if x in wf]; sn=[x for x in sn if x is not None]
        if len(sn)<3 or np.mean(sn)<.35: continue
        for b in list(TR):
            if b==a: continue
            q=[r for r in runs(TR[b]) if g<r[0]<=g+45 and np.linalg.norm(TR[b][r[0]][0,:2]-J0[0,:2])<1.5]
            if not q: continue
            q=q[0]; e=next((x for x in q if seen(TR[b][x],x) is None and x>q[0]),None)
            if e is None or e-q[0]>30: continue
            if any(c not in(a,b) and x in TR[c] and np.linalg.norm(TR[c][x][0,:2]-J0[0,:2])<.7 for c in TR for x in range(g+1,e,5)): continue
            tail=[x for x in q if x>=e]
            for x in q:
                if x<e: TR[b].pop(x)
            for x in range(g+1,e):
                if x in wf: TR[a][x]=J0.copy()
            for n,x in enumerate(tail):
                J=TR[b].pop(x); u_=(n+1)/16
                TR[a][x]=blend(J0,J,u_*u_*(3-2*u_)) if n<15 else J
            log["still"].append(dict(keep=a,join=b,t=round(g/FPS,2),until=round(e/FPS,2),tail=len(tail))); break
    for (wa,i),o in OB.items(): o["poses"]={}; o["boxes"]=[]
    for i,t in TR.items():
        for g,J in sorted(t.items()):
            w,f=wf[g]; o=OB.get((w.a,i))
            if o is None:
                o=dict({x:y for x,y in proto[i].items() if x not in("poses","boxes","low_conf")},poses={},boxes=[]); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
            o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
            o["boxes"].append(dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)]))
    for w in Ws:
        s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/twin/{k}.json","w")); print(k,"still",log["still"],"seam",log["seam"][:4],"short",len(log["short"]),sum(x["n"] for x in log["short"]),"hand",[x for x in log["hand"] if "skip" not in x],"skip",len(log["hand"]),flush=True)
