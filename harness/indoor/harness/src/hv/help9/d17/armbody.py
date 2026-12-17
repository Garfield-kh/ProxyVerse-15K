#!/usr/bin/env python
"""armbody.py IN OUT KEY...: a body drawn on the arm of the wearer (Loc47 pq3, pq19 16-20 s: the dark sleeve holding the phone got a person box; SAM person mask agrees, so mask checks pass).
check : per id, per run (gaps <= 3 frames) of >= MIN frames: the share of body points in the picture lying on the SAM hand/arm mask of the wearer, frame by frame. Share >= SH on >= FR of the frames with an arm mask, arm mask on >= .5 of the frames, and median >= NR of the points within .08 picture width of the drawn wearer arm (the arm mask alone also takes real people: Loc29 pq2 34 s, near 0).
repair: the run goes. OUT missing means dry run when OUT is "-". GT bodies are not touched. Log d17/arm/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np,cv2
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); os.chdir((V2B_HV + "/help9")); import plink as L
IN,OUT=A[1:3]; FPS=15; MIN=6; SH=.3; FR=.5; NR=.4; os.makedirs("d17/arm",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
for k in A[3:]:
    log=[]; Ws=L.load(k); TR=collections.defaultdict(dict); wf={}; S={}
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}")); L.sam(w,k)
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[str(o["id"])][w.a*FPS+int(f)]=np.array(J,float)
    cache={}; WR={w.a:{str(o["id"]):{int(b["frame"]):b for b in o["boxes"]} for o in S[w.a]["objects"] if str(o.get("id","")).startswith("wearer_") and o.get("boxes")} for w in Ws}
    def seg(w,f):
        """drawn wearer arms as 2D segments: camera-near end of the upper arm, forearm, grip"""
        T=w.T[f]; out=[]
        def P(c):
            q=(np.array(c,float)-T[:3,3])@T[:3,:3]
            return None if q[2]<.05 else np.array([w.K[0,0]*q[0]/q[2]+w.K[0,2],w.K[1,1]*q[1]/q[2]+w.K[1,2]])
        for sd in "RL":
            pts=[P(WR[w.a][n+sd][f]["center"]) for n in ("wearer_uarm_","wearer_forearm_","wearer_grip_") if n+sd in WR[w.a] and f in WR[w.a][n+sd]]
            pts=[p for p in pts if p is not None]
            out+= list(zip(pts,pts[1:]))
        return out
    def arm(w,f):
        q=(w.a,f)
        if q not in cache:
            m=None
            if w.sam and w.AM.get(f):
                m=np.zeros((w.H,w.W),np.uint8)
                for r in w.AM[f]: m|=np.unpackbits(w.SM[r])[:w.W*w.H].reshape(w.H,w.W)
            cache[q]=m
        return cache[q]
    ecache={}
    def edge(w,f,m):
        """arm mask parts that come in from the picture edge: the arm of the wearer does, the arm of someone at the table does not (Loc24 pq21 3-7 s, a real man, was hit before this)"""
        q=(w.a,f)
        if q not in ecache:
            n,lab=cv2.connectedComponents(m); e=set(lab[-3:].ravel())|set(lab[:,:3].ravel())|set(lab[:,-3:].ravel()); e.discard(0)
            ecache[q]=np.isin(lab,list(e)).astype(np.uint8)
        return ecache[q]
    for i,t in TR.items():
        R=[]
        for g in sorted(t):
            if R and g-R[-1][-1]<=3: R[-1].append(g)
            else: R.append([g])
        for r in R:
            if len(r)<MIN: continue
            sh=[]
            for g in r:
                w,f=wf[g]; m=arm(w,f)
                if m is None: continue
                u,v,ok=L.pix(w,L.body(t[g][:24]),f)
                if ok.sum()<8: continue
                sh.append(float(edge(w,f,m)[v[ok].astype(int),u[ok].astype(int)].mean()))
            if len(sh)<.5*len(r): continue
            near=[]
            for g in r:
                w,f=wf[g]; P=seg(w,f)
                if not P: continue
                u,v,ok=L.pix(w,L.body(t[g][:24]),f)
                if ok.sum()<8: continue
                q=np.c_[u[ok],v[ok]].astype(float); dm=np.full(len(q),1e9)
                for a,b in P:
                    d=b-a; l=max(float(d@d),1e-6); tt=np.clip((q-a)@d/l,0,1); dm=np.minimum(dm,np.linalg.norm(q-(a+tt[:,None]*d),axis=1))
                near.append(float((dm<.08*w.W).mean()))
            fr=float(np.mean(np.array(sh)>=SH))
            if len(near)>=.7*len(r) and np.median(near)>=NR and fr>=FR: log.append(dict(id=i,t0=round(r[0]/FPS,2),t1=round(r[-1]/FPS,2),n=len(r),fr=round(fr,2),med=round(float(np.median(sh)),2),near=round(float(np.median(near)),2) if near else None,nn=len(near),G=r))
    if OUT!="-":
        for x in log:
            for g in x["G"]:
                w,f=wf[g]
                for o in S[w.a]["objects"]:
                    if o.get("kind")=="human" and str(o["id"])==x["id"] and str(f) in (o.get("poses") or {}):
                        o["poses"].pop(str(f)); o["boxes"]=[b for b in o.get("boxes",[]) if int(b["frame"])!=f]
        for w in Ws:
            s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses") and "poses" in o)]
            p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    for x in log: x.pop("G")
    json.dump(log,open(f"d17/arm/{k}.json","w")); print(k,"arm",len(log),sum(x["n"] for x in log),log[:12],flush=True)
