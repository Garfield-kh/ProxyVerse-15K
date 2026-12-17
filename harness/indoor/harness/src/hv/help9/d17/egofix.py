#!/usr/bin/env python
"""egofix.py IN OUT KEY...: EgoBody. The wearer hand drawn on the arm of the other person (seen on 15 runs: the SAM arm mask is the arm of the person in front, the hand is put where that mask meets the picture edge or at that wrist).
check : per window and hand, runs of frames. A frame is fake when the hand lands within PX px of a wrist of another body, or on the line past that wrist (the hand of that arm, .7 forearm long), or the SAM hand/arm mask under the hand (12 px) lies on the projected forearm of another body (>= 30% of the line on that mask component). Run is fake when >= FK of the frames that can be judged are.
repair: hand, forearm, upper arm of that side are removed on that run (frames with no hand next to it too). Real hands stay: no other body arm under them (foodlab 56.7-60.5 s book in both hands).
Log d17/ego/fix_KEY.json. Non-ego keys pass through untouched."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob
import numpy as np,cv2
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); os.chdir((V2B_HV + "/help9")); import plink as L
IN,OUT=A[1:3]; PX=45; FK=.5; os.makedirs("d17/ego",exist_ok=True)
for k in A[3:]:
    log=[]
    for w in L.load(k):
        if not os.path.exists(f"{w.N}/{IN}"): continue
        s=json.load(open(f"{w.N}/{IN}")); L.sam(w,k); H=[o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")]
        def P(c,T):
            q=(np.array(c,float)-T[:3,3])@T[:3,:3]
            return None if q[2]<.08 else np.array([w.K[0,0]*q[0]/q[2]+w.K[0,2],w.K[1,1]*q[1]/q[2]+w.K[1,2]])
        O={str(o["id"]):o for o in s["objects"] if str(o.get("id","")).startswith("wearer_") and o.get("boxes")}
        for side in "RL":
            g=O.get("wearer_grip_"+side)
            if not g: continue
            B={int(b["frame"]):b for b in g["boxes"] if int(b["frame"])<w.n}; R=[]
            for f in sorted(B):
                if R and f-R[-1][-1]<=3: R[-1].append(f)
                else: R.append([f])
            for r in R:
                v=[];mk=[]
                for f in r:
                    T=w.T[f]; u=P(B[f]["center"],T)
                    if u is None: continue
                    near=False; arms=[]
                    for h in H:
                        J=h["poses"].get(str(f))
                        if J is None: continue
                        J=np.array(J,float)
                        for e_,w_ in ((18,20),(19,21)):
                            a,b=P(J[e_],T),P(J[w_],T)
                            if b is not None and np.linalg.norm(b-u)<PX: near=True
                            if a is not None and b is not None:
                                t_=np.linspace(0,.7,8)[:,None]; ext=b+(b-a)*t_   # the hand of that arm goes on past the wrist
                                if np.linalg.norm(ext-u,axis=1).min()<PX: near=True
                            if a is not None and b is not None: arms.append((a,b))
                    on=False
                    if w.sam and arms:
                        m=np.zeros((w.H,w.W),np.uint8)
                        for row in w.AM.get(f,[]): m|=np.unpackbits(w.SM[row])[:w.W*w.H].reshape(w.H,w.W)
                        if m.any():
                            _,lab=cv2.connectedComponents(m); x=int(np.clip(u[0],0,w.W-1)); y=int(np.clip(u[1],0,w.H-1)); win=lab[max(0,y-12):y+13,max(0,x-12):x+13]
                            for c in set(win[win>0].tolist()):
                                for a,b in arms:
                                    t=np.linspace(0,1,15)[:,None]; pts=(a*(1-t)+b*t); ok=(pts[:,0]>=0)&(pts[:,0]<w.W)&(pts[:,1]>=0)&(pts[:,1]<w.H)
                                    if ok.sum()>=3 and (lab[pts[ok,1].astype(int),pts[ok,0].astype(int)]==c).mean()>=.3: on=True
                    v.append(near or on); mk.append(on)
                fake=bool(v) and float(np.mean(v))>=FK
                log.append(dict(win=w.a,side=side,t0=round(w.a+r[0]/15,2),t1=round(w.a+r[-1]/15,2),n=len(r),fake=fake,share=round(float(np.mean(v)),2) if v else None,mask=round(float(np.mean(mk)),2) if mk else None))
                if fake:
                    for pn in ("wearer_grip_","wearer_forearm_","wearer_uarm_"):
                        o=O.get(pn+side)
                        if o: o["boxes"]=[b for b in o["boxes"] if not r[0]-1<=int(b["frame"])<=r[-1]+1]
        s["objects"]=[o for o in s["objects"] if not(str(o.get("id","")).startswith("wearer_") and "boxes" in o and not o["boxes"])]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/ego/fix_{k}.json","w")); print(k,"runs",len(log),"fake",sum(x["fake"] for x in log),"frames",sum(x["n"] for x in log if x["fake"]),"of",sum(x["n"] for x in log),flush=True)
