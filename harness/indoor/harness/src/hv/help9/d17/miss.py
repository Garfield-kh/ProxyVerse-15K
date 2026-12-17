#!/usr/bin/env python
"""miss.py SCENE KEY...: SAM person masks with no drawn body on them, followed over time by box overlap. A person-sized mask, not on the bottom edge/arm, >= 1 s with < 8% of it under any body = a missed person. Read only. d17/miss/SCENE_KEY.json"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np,cv2
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11"))
os.chdir((V2B_HV + "/help9")); os.makedirs("d17/miss",exist_ok=True)
import plink as L
SC=A[1]; ST=3; FPS=15; tot=collections.Counter()
for k in A[2:]:
    runs=[]; alive=[]
    for w in L.load(k):
        if not L.sam(w,k): continue
        s=json.load(open(f"{w.N}/{SC}")); H=[o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")]
        for f in range(0,w.n,ST):
            cov=np.zeros((w.H,w.W),np.uint8)
            for o in H:
                if str(f) not in o["poses"]: continue
                J=np.array(o["poses"][str(f)],float)[:24]; u,v,ok=L.pix(w,L.body(J),f)
                if ok.sum()<4: continue
                z=np.median(((J-w.T[f][:3,3])@w.T[f][:3,:3])[:,2]); r=int(np.clip(.12*w.K[0,0]/max(z,.3),6,50))
                for x,y in zip(u[ok].astype(int),v[ok].astype(int)): cv2.circle(cov,(x,y),r,1,-1)
            arm=np.zeros((w.H,w.W),bool)
            for r_ in w.AM.get(f,[]): arm|=np.unpackbits(w.SM[r_])[:w.W*w.H].reshape(w.H,w.W).astype(bool)
            cur=[]
            for r_ in w.PM.get(f,[]):
                m=np.unpackbits(w.SM[r_])[:w.W*w.H].reshape(w.H,w.W).astype(bool); a=int(m.sum())
                if a<1200: continue
                c=float(cov[m].mean()); ar=float(arm[m].mean()); ys,xs=np.nonzero(m); b=(xs.min(),ys.min(),xs.max(),ys.max())
                bot=b[3]>=w.H-3 and b[1]>w.H*.55
                if c<.08 and ar<.3 and not bot: cur.append((b,a,float(xs.mean()),float(ys.mean())))
            g=w.a*FPS+f; new=[]
            for c in cur:
                best=None
                for r in alive:
                    if g-r["last"]>2*ST+1: continue
                    q=r["b"]; ix=max(0,min(q[2],c[0][2])-max(q[0],c[0][0])); iy=max(0,min(q[3],c[0][3])-max(q[1],c[0][1])); i=ix*iy; u_=(q[2]-q[0])*(q[3]-q[1])+(c[0][2]-c[0][0])*(c[0][3]-c[0][1])-i
                    if u_>0 and i/u_>.3 and (best is None or i/u_>best[0]): best=(i/u_,r)
                if best: r=best[1]; r["b"]=c[0]; r["last"]=g; r["n"]+=1; r["a"].append(c[1])
                else: r=dict(b=c[0],first=g,last=g,n=1,a=[c[1]],win=w.a,cx=c[2],cy=c[3]); new.append(r)
            alive=[r for r in alive if g-r["last"]<=2*ST+1]+new
            runs+=new
        w.mk={}; w.SM=None; w.sam=None
    R=[dict(t0=round(r["first"]/FPS,2),t1=round(r["last"]/FPS,2),box=[int(x) for x in r["b"]],area=int(np.median(r["a"]))) for r in runs if r["last"]-r["first"]>=FPS]
    json.dump(R,open(f"d17/miss/{SC}_{k}.json","w")); tot["runs"]+=len(R); tot["sec"]+=sum(r["t1"]-r["t0"] for r in R); print(k,len(R),"sec",round(sum(r["t1"]-r["t0"] for r in R),1),flush=True)
print(dict(tot))
