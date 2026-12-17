#!/usr/bin/env python
"""handfix.py IN OUT KEY...: wearer arm outside Xsens coverage, checked against the photo arm mask.
side  : arm mask enters the picture at the bottom on one side, the drawn arm comes in from the other, >= RUN frames -> elbow and shoulder mirrored about the wrist in the camera frame; palm and phone stay.
ghost : a hand drawn for <= GHOST frames with no arm or hand mask under it -> removed with its arm.
Frames inside coverage are GT and are not touched. Writes pp10/WIN/OUT, log d11/handfix/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); import plink as L
os.chdir((V2B_HV + "/help9")); IN,OUT=A[1:3]; KEYS=A[3:]; RUN=8; GHOST=15; GAP=.2
os.makedirs("d11/handfix",exist_ok=True)
def ax(R): return np.array(R,float).reshape(3,3)[:,0]
def frame(x,yh):
    x=x/max(np.linalg.norm(x),1e-6); y=yh-x*(yh@x); y=y/max(np.linalg.norm(y),1e-6); return np.c_[x,y,np.cross(x,y)]
for k in KEYS:
    gt=f"d10/gt/{k}.npz"; t=np.load(gt)["t"] if os.path.exists(gt) and os.path.exists(f"d10/gt/{k}.fit.json") else None; log=dict(side=[],ghost=[])
    for w in L.load(k):
        s=json.load(open(f"{w.N}/{IN}")); L.sam(w,k); cf=json.load(open(w.N+"/cameras.json"))["frames"]
        cov=set() if t is None else {f for f,c in enumerate(cf) if np.abs(t-c["t"]).min()<.05}
        P={str(o["id"]):o for o in s["objects"] if re.match(r"wearer_(grip|forearm|uarm)_[LR]$",str(o.get("id","")))}
        d=json.load(open(f"{w.N}/sam/{k}.json")) if os.path.exists(f"{w.N}/sam/{k}.json") else dict(dets=[]); HM=collections.defaultdict(list)
        for r in d["dets"]:
            if r["prompt"] in("hand","arm","forearm"): HM[int(r["frame"])].append(r["row"])
        def armm(f):
            m=np.zeros((w.H,w.W),bool)
            for r in list(w.AM.get(f,[]))+HM.get(f,[]): m|=L.rowm(w,r)
            return m
        for S in "LR":
            g=P.get(f"wearer_grip_{S}")
            if not g: continue
            B={int(b["frame"]):b for b in g.get("boxes") or [] if int(b["frame"]) not in cov}; rr=[]
            for f in sorted(B):
                if rr and f-rr[-1][-1]<=2: rr[-1].append(f)
                else: rr.append([f])
            kill=set()
            for r in rr:
                if len(r)<=GHOST:
                    sup=0
                    for f in r:
                        c=np.array(B[f]["center"],float)[None]; u,v,ok=L.pix(w,c,f)
                        if ok[0]:
                            m=armm(f); x0,x1,y0,y1=max(0,int(u[0])-20),int(u[0])+20,max(0,int(v[0])-20),int(v[0])+20; sup+=m[y0:y1,x0:x1].any()
                    if sup<.3*len(r): kill|=set(r); log["ghost"].append(dict(side=S,t0=round(w.a+r[0]/15,2),n=len(r),sup=int(sup)))
            if kill:
                for i in ("grip","forearm","uarm"):
                    o=P.get(f"wearer_{i}_{S}")
                    if o: o["boxes"]=[b for b in o["boxes"] if int(b["frame"]) not in kill]
                continue
            # side: only when one arm is drawn in that frame
            fa=P.get(f"wearer_forearm_{S}"); ua=P.get(f"wearer_uarm_{S}"); oth=P.get("wearer_grip_"+("L" if S=="R" else "R"))
            if not fa or not ua: continue
            FB={int(b["frame"]):b for b in fa["boxes"]}; UB={int(b["frame"]):b for b in ua["boxes"]}; OF={int(b["frame"]) for b in (oth or {}).get("boxes",[])}; bad=[]
            for f in sorted(B):
                if f not in FB or f not in UB or f in OF: continue
                m=armm(f); xs=np.nonzero(m[int(.8*w.H):].any(0))[0]
                if len(xs)<10: continue
                ent=float(np.median(xs)); gu,gv,gok=L.pix(w,np.array(B[f]["center"],float)[None],f); uu,uv,uok=L.pix(w,np.array(UB[f]["center"],float)[None],f)
                T=w.T[f]; q=(np.array(UB[f]["center"],float)-T[:3,3])@T[:3,:3]; qg=(np.array(B[f]["center"],float)-T[:3,3])@T[:3,:3]
                drawn=np.sign(q[0]-qg[0]); photo=np.sign(ent-(gu[0] if gok[0] else w.W/2))
                if abs(ent-gu[0])>GAP*w.W and drawn!=photo: bad.append(f)
            br=[]
            for f in bad:
                if br and f-br[-1][-1]<=3: br[-1].append(f)
                else: br.append([f])
            for r in (br if os.environ.get("HF_SIDE") else []):   # off: mirror tore the arm off the palm at Loc04 56 s, seen frame by frame
                if len(r)<RUN: continue
                for f in range(r[0],r[-1]+1):
                    if f not in FB or f not in UB or f not in B: continue
                    T=w.T[f]; Rc=T[:3,:3]; C=T[:3,3]; gq=(np.array(B[f]["center"],float)-C)@Rc
                    for bb in (FB[f],UB[f]):
                        q=(np.array(bb["center"],float)-C)@Rc; q[0]=2*gq[0]-q[0]; bb["center"]=[round(float(x),4) for x in q@Rc.T+C]
                        a=(ax(bb["R"])@Rc)*np.array([-1,1,1]); bb["R"]=np.round(frame(a@Rc.T,np.array([0,0,1.])),5).tolist()
                log["side"].append(dict(side=S,t0=round(w.a+r[0]/15,2),t1=round(w.a+r[-1]/15,2),n=len(r)))
        t_=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(t_,"w")); os.replace(t_,f"{w.N}/{OUT}")
    json.dump(log,open(f"d11/handfix/{k}.json","w")); print(k,"side",len(log["side"]),"ghost",len(log["ghost"]),log["side"][:4],log["ghost"][:4],flush=True)
