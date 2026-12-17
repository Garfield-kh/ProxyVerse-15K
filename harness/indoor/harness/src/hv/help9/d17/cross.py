#!/usr/bin/env python
"""cross.py IN OUT KEY...: after place. Two ids that meet and go on swapped (Loc47 251.6 s: the body on the orange man slides to the white man while the one on the white man slides to the orange man; on the picture both change colour).
meet : ids A, B come within MEET m. keep = path A + path B between -W and +W frames, swap = same with the tails exchanged. keep - swap > GAIN: the tails are exchanged at the meeting frame, and the two V-shaped dips are straightened (whole body shifted, pose kept, height kept).
dup  : after that, two ids within DUP m for >= DN frames are one person drawn twice: the id with fewer frames in all loses those frames, or all of its short run when that run has nothing else.
GT bodies are not touched. Log d17/cross/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11")); os.chdir((V2B_HV + "/help9")); import plink as L, pmatch as M
IN,OUT=A[1:3]; KEYS=A[3:]; FPS=15; MEET=.4; W=22; GAIN=.8; DUP=.3; DN=12; WIDE=.7; os.makedirs("d17/cross",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
CHN=[(7,4),(4,1),(1,0),(0,3),(3,6),(6,9),(9,12),(12,15)]
def chn(J): return sum(float(np.linalg.norm(J[x]-J[y])) for x,y in CHN)
def at(t,g):
    c=[x for x in range(g-6,g+7) if x in t]
    return t[min(c,key=lambda x:abs(x-g))][0,:2] if c else None
for k in KEYS:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; proto={}; log=dict(swap=[],dup=[],two=[])
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                i=str(o["id"]); OB[(w.a,i)]=o; proto.setdefault(i,o)
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[i][w.a*FPS+int(f)]=np.array(J,float)
    done=set(); ids=sorted(TR)
    for x,a in enumerate(ids):
        for b in ids[x+1:]:
            ov=sorted(set(TR[a])&set(TR[b]))
            if len(ov)<5: continue
            d=np.array([np.linalg.norm(TR[a][g][0,:2]-TR[b][g][0,:2]) for g in ov]); last=-99
            for g in [ov[i] for i in np.argsort(d) if d[i]<MEET]:
                if abs(g-last)<2*W: continue
                last=g; A0,A1,B0,B1=at(TR[a],g-W),at(TR[a],g+W),at(TR[b],g-W),at(TR[b],g+W)
                if A0 is None or B0 is None or (A1 is None and B1 is None): continue
                if A1 is None: A1=at(TR[a],g) ; 
                if B1 is None: B1=at(TR[b],g)
                keep=np.linalg.norm(A0-A1)+np.linalg.norm(B0-B1); sw=np.linalg.norm(A0-B1)+np.linalg.norm(B0-A1)
                if keep-sw<=GAIN: continue
                ta=sorted(q for q in TR[a] if q>g); tb=sorted(q for q in TR[b] if q>g)
                ra={q:TR[a].pop(q) for q in ta}; rb={q:TR[b].pop(q) for q in tb}
                ca=np.median([chn(J) for J in TR[a].values()]) if TR[a] else None; cb=np.median([chn(J) for J in TR[b].values()]) if TR[b] else None
                # the tail takes the size of the id it joins: the height check sees one person per id (Loc25 79.6 s)
                rb={q:(J[0]+(J-J[0])*(ca/max(chn(J),.3)) if ca else J) for q,J in rb.items()}; ra={q:(J[0]+(J-J[0])*(cb/max(chn(J),.3)) if cb else J) for q,J in ra.items()}
                TR[a].update(rb); TR[b].update(ra)
                for t,P0,P1 in ((TR[a],A0,B1),(TR[b],B0,A1)):
                    for q in range(g-W,g+W+1):
                        if q in t:
                            tgt=P0+(P1-P0)*(q-g+W)/(2*W); dl=np.r_[tgt-t[q][0,:2],0]; J=t[q].copy(); J[:,:3]=J[:,:3]+dl; t[q]=J
                log["swap"].append(dict(a=a,b=b,t=round(g/FPS,2),keep=round(float(keep),2),swap=round(float(sw),2)))
    DET={w.a:M.dets(w.N)[0] for w in Ws}
    def two(a,b,g):
        w,f=wf[g]
        if g not in TR[a] or g not in TR[b]: return False
        r=M.assign(w.K,w.T[f],{a:TR[a][g][:24],b:TR[b][g][:24]},DET[w.a].get(f,[]))
        return a in r and b in r and (r[a][0]["t"],r[a][0]["i"])!=(r[b][0]["t"],r[b][0]["i"])
    ids=sorted(TR,key=lambda i:-len(TR[i]))
    for x,a in enumerate(ids):
        for b in ids[x+1:]:
            ov=sorted(set(TR[a])&set(TR[b]))
            if len(ov)<DN: continue
            near=[g for g in ov if np.linalg.norm(TR[a][g][0,:2]-TR[b][g][0,:2])<DUP]
            for q in (np.split(np.array(near),np.nonzero(np.diff(near)>3)[0]+1) if near else []):
                if len(q)<DN: continue
                # two bodies on two different detections are two people, however close (Loc47 67 s: man behind the woman; Loc31 94 s: two people crossing). Measured on the frames of the run.
                sh=[two(a,b,int(g)) for g in q[::2]]
                if np.mean(sh)>=.25: log["two"].append(dict(a=a,b=b,t=round(q[0]/FPS,2),n=len(q),share=round(float(np.mean(sh)),2))); continue
                drop=[int(g) for g in q]
                for stp in (-1,1):
                    g=int(q[0] if stp<0 else q[-1])+stp
                    while g in TR[b] and g in TR[a] and np.linalg.norm(TR[a][g][0,:2]-TR[b][g][0,:2])<WIDE and not two(a,b,g):
                        drop.append(g); g+=stp
                for g in drop: TR[b].pop(g,None)
                # what is left of b next to the hole is the same person: it joins a when a has no frames there, so no pop and no colour change
                moved=0; R=[]
                for g in sorted(TR[b]):
                    if R and g-R[-1][-1]<=2: R[-1].append(g)
                    else: R.append([g])
                for r in R:
                    if min(abs(r[0]-max(drop)),abs(r[-1]-min(drop)))<=3 and not any(g in TR[a] for g in r):
                        for g in r: TR[a][g]=TR[b].pop(g)
                        moved+=len(r)
                log["dup"].append(dict(keep=a,drop=b,t=round(q[0]/FPS,2),n=len(q),moved=moved))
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
    json.dump(log,open(f"d17/cross/{k}.json","w")); print(k,"swap",len(log["swap"]),"dup",len(log["dup"]),sum(x["n"] for x in log["dup"]),flush=True)
