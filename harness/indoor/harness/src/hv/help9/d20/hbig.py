#!/usr/bin/env python
"""hbig.py IN OUT KEY...: a wearer hand drawn big in front of the camera where the photo has no hand (Loc47 152.2-153.4 s).
check : palm in the picture, hand length on screen (.18 m * f / depth) >= BIG px, no photo hand/gloved hand/arm box (score >= .3) within 40 px of the palm, gaps <= 3 frames, >= 5 frames.
repair: photo has no hand there, so the hand goes down out of the picture: camera-frame shift of hand, forearm, upper arm, whole recording on one time axis, gaussian 3 in time so it slides out and back, no pop. Log d20/hb/KEY.json. DRY=1 only counts."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob
import numpy as np
from scipy.ndimage import gaussian_filter1d as G
os.chdir((V2B_HV + "/help9")); os.makedirs("d20/hb",exist_ok=True); IN,OUT=sys.argv[1:3]; KEYS=sys.argv[3:]; FPS=15
BIG=float(os.environ.get("HB_BIG",260)); DRY=int(os.environ.get("DRY",0))
def cam(M,p): return (np.asarray(p,float)-M[:3,3])@M[:3,:3]
for k in KEYS:
    W=[]
    for d in sorted((x for x in glob.glob(f"pp10/{k}_*_*") if re.search(rf"{k}_\d+_\d+$",x) and os.path.exists(f"{x}/{IN}")),key=lambda x:int(re.search(r"_(\d+)_\d+$",x)[1])):
        a=int(re.search(r"_(\d+)_\d+$",d)[1]); s=json.load(open(f"{d}/{IN}")); c=json.load(open(d+"/cameras.json"))["frames"]; p=f"{d}/sam/{k}.json"
        W.append(dict(d=d,a=a,s=s,T=[np.array(x["c2w"],float) for x in c],K=np.array(c[0]["K"],float),D=json.load(open(p)) if os.path.exists(p) else None))
    n=max(w["a"]*FPS+len(w["T"]) for w in W)+1; bad={s:np.zeros(n,bool) for s in "RL"}; need={s:np.zeros(n) for s in "RL"}; sz={s:np.zeros(n) for s in "RL"}; nosam=0
    for w in W:
        if w["D"] is None: nosam+=1; continue
        AB={}
        for r in w["D"]["dets"]:
            if r["prompt"] in ("human arm","hand","gloved hand") and r["score"]>=.3: AB.setdefault(r["frame"],[]).append(r["box"])
        K=w["K"]
        for o in w["s"]["objects"]:
            m=re.match(r"wearer_grip_([RL])$",str(o.get("id","")))
            if not m: continue
            sd=m[1]
            for b in o.get("boxes") or []:
                f=int(b["frame"])
                if f>=len(w["T"]): continue
                q=cam(w["T"][f],np.array(b["center"],float)-.04*np.array(b["R"],float).reshape(3,3)[:,0])
                if q[2]<.03: continue
                u=K[0,0]*q[0]/q[2]+K[0,2]; v=K[1,1]*q[1]/q[2]+K[1,2]; L=.18*K[0,0]/q[2]; g=w["a"]*FPS+f
                if L<BIG or not(-L/2<=u<640+L/2 and -L/2<=v<480+L/2): continue
                sz[sd][g]=L
                if any(max(x[2]-x[0],x[3]-x[1])>=.35*L and x[0]-40<=u<=x[2]+40 and x[1]-40<=v<=x[3]+40 for x in AB.get(f,[])): continue
                bad[sd][g]=True; need[sd][g]=(480+L*.6-v)*q[2]/K[1,1]
    SH={}; log=[]
    for sd in "RL":
        ok=np.where(bad[sd])[0]; runs=[]
        if len(ok):
            st=pv=ok[0]
            for g in ok[1:]:
                if g-pv>3: runs.append((st,pv)); st=g
                pv=g
            runs.append((st,pv))
        runs=[(a,b) for a,b in runs if b-a+1>=5]; S=np.zeros(n)
        for a,b in runs:
            S[max(a-3,0):b+4]=need[sd][a:b+1].max(); log.append(dict(side=sd,t0=round(a/FPS,2),t1=round(b/FPS,2),n=int(bad[sd][a:b+1].sum()),px=int(sz[sd][a:b+1].max()),down=round(float(S[a]),3)))
        SH[sd]=G(S,3,mode="nearest")
    json.dump(log,open(f"d20/hb/{k}.json","w")); print(k,"big no-photo runs",len(log),"frames",sum(x["n"] for x in log),"nosam",nosam,log[:10],flush=True)
    if DRY: continue
    for w in W:
        for o in w["s"]["objects"]:
            i=str(o.get("id",""))
            if not re.match(r"wearer_(grip|forearm|uarm)_[RL]$",i): continue
            for b in o.get("boxes") or []:
                f=int(b["frame"])
                if f>=len(w["T"]): continue
                sh=SH[i[-1]][w["a"]*FPS+f]
                if abs(sh)<1e-4: continue
                b["center"]=np.round(np.array(b["center"],float)+w["T"][f][:3,:3]@np.array([0,sh,0.]),4).tolist()
        p=f"{w['d']}/.{OUT}.tmp"; json.dump(w["s"],open(p,"w")); os.replace(p,f"{w['d']}/{OUT}")
