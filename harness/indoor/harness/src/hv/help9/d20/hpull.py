#!/usr/bin/env python
"""hpull.py IN OUT KEY...: the wearer hand stays far from the photo hand for a while (Loc29 163.9-168.2 s: bread hand drawn 150 px low left, hand ran out of the bottom).
check : drawn palm (box centre - .04 X, template hand_v4) against the matched SAM3 hand box (d18/hbox.py matching, box side >= 45 px), run = over 60 px, gaps <= 6 frames, >= 8 frames, median >= 75 px.
repair: whole recording on one time axis, so seams stay joined. Camera-frame shift per frame = pixel error at the drawn depth, median 9 + gaussian 4 in time, zero outside runs, at most .2 m. Hand, forearm and upper arm move together (bone lengths stay). Depth does not change. Log d18/hp/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob,itertools
import numpy as np
from scipy.ndimage import gaussian_filter1d as G, median_filter as MF
os.chdir((V2B_HV + "/help9")); os.makedirs("d20/hp",exist_ok=True); IN,OUT=sys.argv[1:3]; KEYS=sys.argv[3:]; GATE=260; SMIN=.5; FPS=15
TH=float(os.environ.get("HP_TH",60)); MED=float(os.environ.get("HP_MED",75)); MINL=8; GAP=6; MAXS=.2
EDGE=int(os.environ.get("HP_EDGE",1)); ARMT=int(os.environ.get("HP_ARM",1))
# d20: the edge-box rule dropped runs seen good (Loc29 166, 241, 252), so it only logs now. Runs seen wrong go back to pf4 by name.
_hpd = os.environ.get("V2B_HP_DROP", "d20/hp_drop.txt")   # harness: hand-made drop list is optional (dev_only/people/hp_drop.txt)
DROP=[l.split()[:2]+[float(l.split()[2])] for l in open(_hpd) if l.strip()] if os.path.exists(_hpd) else []
def cam(M,p): return (np.asarray(p,float)-M[:3,3])@M[:3,:3]
for k in KEYS:
    W=[]
    for d in sorted((x for x in glob.glob(f"pp10/{k}_*_*") if re.search(rf"{k}_\d+_\d+$",x) and os.path.exists(f"{x}/{IN}")),key=lambda x:int(re.search(r"_(\d+)_\d+$",x)[1])):
        a=int(re.search(r"_(\d+)_\d+$",d)[1]); s=json.load(open(f"{d}/{IN}")); c=json.load(open(d+"/cameras.json"))["frames"]; p=f"{d}/sam/{k}.json"
        W.append(dict(d=d,a=a,s=s,T=[np.array(x["c2w"],float) for x in c],K=np.array(c[0]["K"],float),D=json.load(open(p)) if os.path.exists(p) else {"dets":[]}))
    AB={}; EB={}; PX={s_:{} for s_ in "RL"}; FA={s_:{} for s_ in "RL"}
    n=max(w["a"]*FPS+len(w["T"]) for w in W)+1; E={s:np.full((n,2),np.nan) for s in "RL"}; ER={s:np.full(n,np.nan) for s in "RL"}
    for w in W:
        B={}
        for r in w["D"]["dets"]:
            b=r["box"]
            if r["prompt"] in ("hand","gloved hand") and r["score"]>=SMIN and max(b[2]-b[0],b[3]-b[1])>=45 and not (EDGE and (b[0]<3 or b[2]>637 or b[3]>477)): B.setdefault(r["frame"],[]).append(r)
            if r["prompt"] in ("human arm","hand","gloved hand") and r["score"]>=.3: AB.setdefault(w["a"]*FPS+r["frame"],[]).append(b)
            if r["prompt"] in ("hand","gloved hand") and r["score"]>=SMIN and (b[0]<3 or b[2]>637 or b[3]>477): EB.setdefault(w["a"]*FPS+r["frame"],[]).append(b)
        O={str(o["id"])[-1]:{int(b["frame"]):b for b in o["boxes"]} for o in w["s"]["objects"] if str(o.get("id","")).startswith("wearer_grip_") and o.get("boxes")}
        K=w["K"]; PH={}; K0=K
        for o in w["s"]["objects"]:
            m_=re.match(r"wearer_forearm_([RL])$",str(o.get("id","")))
            if not m_: continue
            for b in o.get("boxes") or []:
                f_=int(b["frame"])
                if f_>=len(w["T"]): continue
                c0=np.array(b["center"],float); ax=np.array(b["R"],float).reshape(3,3)[:,0]*float(b["size"][0])
                FA[m_[1]][w["a"]*FPS+f_]=[cam(w["T"][f_],c0+t*ax) for t in (-.3,-.1,.1,.3)]
        for o in w["s"]["objects"]:
            if str(o.get("id",""))=="wearer_phone": PH={int(x["frame"]):x for x in o.get("boxes") or []}
        for f,M in enumerate(w["T"]):
            P={}
            for sd,Gd in O.items():
                b=Gd.get(f)
                if b is None: continue
                q=cam(M,np.array(b["center"],float)-.04*np.array(b["R"],float).reshape(3,3)[:,0])
                if q[2]>.05: P[sd]=(np.array([K[0,0]*q[0]/q[2]+K[0,2],K[1,1]*q[1]/q[2]+K[1,2]]),q[2])
                if q[2]>.05: PX[sd][w["a"]*FPS+f]=P[sd][0]
            bs=B.get(f,[])
            if not P or not bs: continue
            ctr=[np.array([(r["box"][0]+r["box"][2])/2,(r["box"][1]+r["box"][3])/2]) for r in bs]; sds=list(P); best=None
            for perm in itertools.permutations(range(len(bs)),min(len(sds),len(bs))):
                cost=sum(np.linalg.norm(P[sds[i]][0]-ctr[j]) for i,j in enumerate(perm))
                if best is None or cost<best[0]: best=(cost,perm)
            g=w["a"]*FPS+f
            # d18 v2: Loc26 91-95 s both hands went to one box and closed up on the phone corner. Two sides on overlapping boxes say nothing about either.
            pr=list(best[1])
            if len(pr)==2:
                A_,B_=bs[pr[0]]["box"],bs[pr[1]]["box"]; iw=max(0,min(A_[2],B_[2])-max(A_[0],B_[0])); ih=max(0,min(A_[3],B_[3])-max(A_[1],B_[1])); sm=min((A_[2]-A_[0])*(A_[3]-A_[1]),(B_[2]-B_[0])*(B_[3]-B_[1]))
                if iw*ih>.3*max(sm,1): continue
            for i,j in enumerate(best[1]):
                if f in PH:
                    b0=O[sds[i]].get(f)
                    if b0 is not None and np.linalg.norm(np.array(b0["center"],float)-np.array(PH[f]["center"],float))<.2: continue  # the hand holds the phone: grip decides, the phone stays with it
                dv=ctr[j]-P[sds[i]][0]; e=float(np.linalg.norm(dv))
                if e<GATE: ER[sds[i]][g]=e; E[sds[i]][g]=(dv[0]*P[sds[i]][1]/K[0,0],dv[1]*P[sds[i]][1]/K[1,1])
    SH={}; log=[]
    for sd in "RL":
        e=ER[sd]; ok=np.where(e>TH)[0]; runs=[]
        if len(ok):
            st=pv=ok[0]
            for g in ok[1:]:
                if g-pv>GAP: runs.append((st,pv)); st=g
                pv=g
            runs.append((st,pv))
        runs=[(a,b) for a,b in runs if b-a+1>=MINL and np.nanmedian(e[a:b+1])>=MED]
        def cov(a,b,Sx):
            """share of the forearm that lies on photo arm/hand boxes, frames in run, points inside the picture"""
            hit=tot=0
            for g in range(a,b+1):
                bx=AB.get(g); Pp=FA[sd].get(g)
                if not bx or not Pp: continue
                for q in Pp:
                    if q[2]<.05: continue
                    sx=Sx[g-a]; u=K0[0,0]*(q[0]+sx[0])/q[2]+K0[0,2]; v=K0[1,1]*(q[1]+sx[1])/q[2]+K0[1,2]
                    if not(0<=u<640 and 0<=v<480): continue
                    tot+=1; hit+=any(x[0]-8<=u<=x[2]+8 and x[1]-8<=v<=x[3]+8 for x in bx)
            return hit,tot
        S=np.zeros((n,2))
        for a,b in runs:
            idx=np.arange(a,b+1); v=E[sd][a:b+1]; good=~np.isnan(v[:,0])
            for c_ in (0,1):
                x=np.interp(idx,idx[good],v[good,c_]); S[a:b+1,c_]=MF(x,size=9,mode="nearest")
            nm=np.linalg.norm(S[a:b+1],axis=1,keepdims=True); S[a:b+1]*=np.minimum(1,MAXS/np.maximum(nm,1e-6))
            # d20: Loc26 24-30 s the hand already sits on the photo hand at the picture bottom; that box touches the edge, is not used for matching, so the hand was pulled onto the phone hand.
            on=[g for g in range(a,b+1) if g in PX[sd]]; onb=sum(any(x[0]-30<=PX[sd][g][0]<=x[2]+30 and x[1]-30<=PX[sd][g][1]<=x[3]+30 for x in EB.get(g,[])) for g in on)/max(len(on),1)
            h0,t0_=cov(a,b,np.zeros((b-a+1,2))); h1,t1_=cov(a,b,S[a:b+1]); c0_=h0/max(t0_,1); c1_=h1/max(t1_,1); keep=((not ARMT) or (c1_>=c0_-.05 and c1_>=.3)) and not any(k==x[0] and sd==x[1] and abs(a/FPS-x[2])<.2 for x in DROP)
            log.append(dict(side=sd,t0=round(a/FPS,2),t1=round(b/FPS,2),med=int(np.nanmedian(e[a:b+1])),shift=round(float(np.median(np.linalg.norm(S[a:b+1],axis=1))),3),c0=round(c0_,2),n0=t0_,c1=round(c1_,2),n1=t1_,onedge=round(float(onb),2),keep=bool(keep)))
            if not keep: S[a:b+1]=0
        SH[sd]=G(S,4,axis=0,mode="nearest")
    for w in W:
        for o in w["s"]["objects"]:
            i=str(o.get("id",""))
            if not re.match(r"wearer_(grip|forearm|uarm)_[RL]$",i): continue
            for b in o.get("boxes") or []:
                f=int(b["frame"]); 
                if f>=len(w["T"]): continue
                sh=SH[i[-1]][w["a"]*FPS+f]
                if abs(sh).max()<1e-4: continue
                b["center"]=np.round(np.array(b["center"],float)+w["T"][f][:3,:3]@np.array([sh[0],sh[1],0.]),4).tolist()
        p=f"{w['d']}/.{OUT}.tmp"; json.dump(w["s"],open(p,"w")); os.replace(p,f"{w['d']}/{OUT}")
    json.dump(log,open(f"d20/hp/{k}.json","w")); print(k,"hpull runs",len(log),log[:40],flush=True)
