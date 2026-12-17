#!/usr/bin/env python
"""seamhand.py IN OUT KEY...: a window ends with the hand somewhere else than the next window starts (Loc29 71.0-72.0 s: right hand slides down to the left hand, snaps back at the 72 s join; the phone goes with it, so hand-phone distance does not see it).
check : per arm, grip at the last frame of a window against the first frame of the next, camera coordinates, > GAP m.
back  : walk back in the earlier window to the last frame within NEAR m of the next window start (option A); or forward in the later window to the first frame within NEAR m of the earlier window end (option B). Limit MAXN frames. Neither found: left to seamfix.
which : hand masks decide. For each option the old and the new hand path are projected on SAM hand/arm masks; distance to the nearest mask pixel. The option with the bigger gain is taken. No mask: the shorter one.
repair: over the stretch the arm is rebuilt from points in camera coordinates: hand centre, wrist, elbow, shoulder go by smoothstep from the anchor frame to the other window; forearm and upper arm boxes follow those points (long axis from the points, rest by smallest rotation, so a box sign flip between windows does nothing). Hand box: slerp. Phone: same path, missing boxes filled.
Log d17/grip/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob,copy
import numpy as np,cv2
from scipy.spatial.transform import Rotation as Ro, Slerp
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); os.chdir((V2B_HV + "/help9")); import plink as L
IN,OUT=A[1:3]; KEYS=A[3:]; FPS=15; GAP=.15; NEAR=.12; MAXN=60; os.makedirs("d17/grip",exist_ok=True)
def rel(T,b): return T[:3,:3].T@(np.array(b["center"],float)-T[:3,3]), T[:3,:3].T@np.array(b.get("R",np.eye(3)),float).reshape(3,3)
def ab(T,c,R,src,f):
    n=dict(src); n["frame"]=f; n["center"]=np.round(T[:3,:3]@c+T[:3,3],4).tolist(); n["R"]=np.round(T[:3,:3]@R,5).tolist(); return n
def minrot(a,b):
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); v=np.cross(a,b); c=float(a@b); s=np.linalg.norm(v)
    if s<1e-8: return np.eye(3)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K*((1-c)/s**2)
class Arm:
    """boxes of one arm in one window, by frame"""
    def __init__(s,w,side):
        s.w=w; s.g=w["O"].get("wearer_grip_"+side); s.fa=w["O"].get("wearer_forearm_"+side); s.ua=w["O"].get("wearer_uarm_"+side)
        s.G={int(b["frame"]):b for b in s.g["boxes"]} if s.g else {}
        s.F={int(b["frame"]):b for b in s.fa["boxes"]} if s.fa else {}
        s.U={int(b["frame"]):b for b in s.ua["boxes"]} if s.ua else {}
    def pts(s,f):
        """hand, wrist, elbow, shoulder in camera coordinates, or what exists"""
        T=s.w["T"][f]; o={}
        if f in s.G: o["G"],o["RG"]=rel(T,s.G[f])
        if f in s.F:
            c,R=rel(T,s.F[f]); h=R[:,0]*float(s.F[f]["size"][0])/2; ref=o.get("G",c+R[:,0])
            W,E=(c+h,c-h) if np.linalg.norm(c+h-ref)<np.linalg.norm(c-h-ref) else (c-h,c+h); o["W"],o["E"],o["RF"]=W,E,R
        if f in s.U:
            c,R=rel(T,s.U[f]); h=R[:,0]*float(s.U[f]["size"][0])/2; ref=o.get("E",c+R[:,0])
            E2,S=(c+h,c-h) if np.linalg.norm(c+h-ref)<np.linalg.norm(c-h-ref) else (c-h,c+h); o["E2"],o["S"],o["RU"]=E2,S,R
        return o
def seg(R0,p,q):
    """box between points p, q, keeping the sign and roll of R0 as far as possible"""
    a=R0[:,0]; d=q-p; d=d if d@a>=0 else -d; return (p+q)/2, minrot(a,d)@R0
def pathcost(w,k,f,c):
    if not w["W"].sam: return None
    u=np.zeros((w["W"].H,w["W"].W),np.uint8)
    for r in w["W"].AM.get(f,[]): u|=np.unpackbits(w["W"].SM[r])[:w["W"].W*w["W"].H].reshape(w["W"].H,w["W"].W)
    if not u.any() or c[2]<.05: return None
    K=w["W"].K; x=K[0,0]*c[0]/c[2]+K[0,2]; y=K[1,1]*c[1]/c[2]+K[1,2]
    D=cv2.distanceTransform(1-u,cv2.DIST_L2,3); xi=int(np.clip(x,0,w["W"].W-1)); yi=int(np.clip(y,0,w["W"].H-1))
    return float(D[yi,xi])+abs(x-xi)+abs(y-yi)
def sm(u): return u*u*(3-2*u)
for k in KEYS:
    Ws=L.load(k); W=[]; log=[]
    for w_ in Ws:
        if not os.path.exists(f"{w_.N}/{IN}"): continue
        s=json.load(open(f"{w_.N}/{IN}")); L.sam(w_,k); w=dict(W=w_,s=s,T=w_.T,n=w_.n,a=w_.a)
        w["O"]={str(o["id"]):o for o in s["objects"] if str(o.get("id","")).startswith("wearer_") and o.get("boxes")}; W.append(w)
    for p,q in zip(W,W[1:]):
        if abs(p["a"]+p["n"]/FPS-q["a"])>.2: continue
        for side in "RL":
            ap,aq=Arm(p,side),Arm(q,side)
            if not ap.G or not aq.G: continue
            lp,fq=max(ap.G),min(aq.G)
            if lp<p["n"]-3 or fq>2: continue
            e=ap.pts(lp); b=aq.pts(fq); d=float(np.linalg.norm(e["G"]-b["G"]))
            if d<=GAP: continue
            opt=[]
            for f in range(lp,max(lp-MAXN,-1),-1):
                if f in ap.G and np.linalg.norm(ap.pts(f)["G"]-b["G"])<NEAR: opt.append(("A",f)); break
            for f in range(fq,min(fq+MAXN,q["n"])):
                if f in aq.G and np.linalg.norm(aq.pts(f)["G"]-e["G"])<NEAR: opt.append(("B",f)); break
            if not opt: log.append(dict(side=side,t=q["a"],d=round(d,2),opt="none")); continue
            sc=[]
            for o,f0 in opt:
                if o=="A":
                    w,arm,fr=p,ap,list(range(f0+1,p["n"])); c0=ap.pts(f0)["G"]; c1=b["G"]; N=p["n"]-f0
                    u=[(f-f0)/N for f in fr]
                else:
                    w,arm,fr=q,aq,list(range(0,f0)); c0=e["G"]; c1=aq.pts(f0)["G"]; N=f0+1
                    u=[(f+1)/N for f in fr]
                g=[];n=[]
                for f,x in zip(fr,u):
                    if f not in arm.G: continue
                    a_=pathcost(w,k,f,arm.pts(f)["G"]); b_=pathcost(w,k,f,c0+(c1-c0)*sm(x))
                    if a_ is not None and b_ is not None: g.append(a_); n.append(b_)
                sc.append((float(np.mean(g)-np.mean(n)) if g else None,o,f0,len(fr),len(g)))
            has=[x for x in sc if x[0] is not None]
            pick=max(has,key=lambda x:x[0]) if has else min(sc,key=lambda x:x[3])
            if has and pick[0]<0: log.append(dict(side=side,t=q["a"],d=round(d,2),opt="mask says keep",sc=sc)); continue
            _,o,f0,nf,_=pick
            if o=="A": w,arm,fr=p,ap,list(range(f0+1,p["n"])); P0=ap.pts(f0); P1=b; den=p["n"]-f0; off=0; fphone=(f0,None)
            else: w,arm,fr=q,aq,list(range(0,f0)); P0=e; P1=aq.pts(f0); den=f0+1; off=1
            sl=None
            if "RG" in P0 and "RG" in P1: sl=Slerp([0,1],Ro.from_matrix(np.stack([P0["RG"],P1["RG"]])))
            phw=w["O"].get("wearer_phone"); PA=None
            pp=p["O"].get("wearer_phone"); pq=q["O"].get("wearer_phone")
            if pp and pq:
                Mp={int(x["frame"]):x for x in pp["boxes"]}; Mq={int(x["frame"]):x for x in pq["boxes"]}
                if o=="A":
                    c=[x for x in sorted(Mp) if x<=f0]; d_=[x for x in sorted(Mq)][:1]
                    if c and d_: PA=(rel(p["T"][c[-1]],Mp[c[-1]]),rel(q["T"][d_[0]],Mq[d_[0]]),Mp[c[-1]])
                else:
                    c=[x for x in sorted(Mp)][-1:]; d_=[x for x in sorted(Mq) if x>=f0]
                    if c and d_: PA=(rel(p["T"][c[0]],Mp[c[0]]),rel(q["T"][d_[0]],Mq[d_[0]]),Mq[d_[0]])
            if PA is not None and np.linalg.norm(PA[0][0]-P0["G"])>.3: PA=None
            for f in fr:
                u=sm((f-f0)/den if o=="A" else (f+1)/den); T=w["T"][f]; X={n_:P0[n_]+(P1[n_]-P0[n_])*u for n_ in ("G","W","E","S") if n_ in P0 and n_ in P1}
                if "G" in X and arm.g is not None and (f in arm.G or arm.G):
                    src=arm.G.get(f) or arm.G[min(arm.G,key=lambda x:abs(x-f))]; nb=ab(T,X["G"],sl(u).as_matrix() if sl else P0["RG"],src,f)
                    if f in arm.G: arm.G[f].update(nb)
                    else: arm.g["boxes"].append(nb)
                if "W" in X and "E" in X and arm.fa is not None and arm.F:
                    src=arm.F.get(f) or arm.F[min(arm.F,key=lambda x:abs(x-f))]; c,R=seg(P0["RF"],X["E"],X["W"]); nb=ab(T,c,R,src,f)
                    if f in arm.F: arm.F[f].update(nb)
                    else: arm.fa["boxes"].append(nb)
                if "E" in X and "S" in X and arm.ua is not None and arm.U:
                    src=arm.U.get(f) or arm.U[min(arm.U,key=lambda x:abs(x-f))]; c,R=seg(P0["RU"],X["S"],X["E"]); nb=ab(T,c,R,src,f)
                    if f in arm.U: arm.U[f].update(nb)
                    else: arm.ua["boxes"].append(nb)
            if PA is not None and phw is not None:
                # the phone has its own span: from its last box before the stretch (Loc29: boxes stop at f348, the arm stretch starts at f350) to the far end
                (c0,R0),(c1,R1),src=PA; M={int(x["frame"]):x for x in phw["boxes"]}; sp=Slerp([0,1],Ro.from_matrix(np.stack([R0,R1])))
                if o=="A":
                    fa_=int(src["frame"]); pf=list(range(fa_+1,p["n"])); pu=[(f-fa_)/(p["n"]-fa_) for f in pf]
                else:
                    fb_=int(src["frame"]); pf=list(range(0,fb_)); pu=[(f+1)/(fb_+1) for f in pf]
                for f,x_ in zip(pf,pu):
                    x_=sm(x_); nb=ab(w["T"][f],c0+(c1-c0)*x_,sp(x_).as_matrix(),src,f)
                    if f in M: M[f].update(nb)
                    else: phw["boxes"].append(nb)
            for x in (arm.g,arm.fa,arm.ua,phw):
                if x: x["boxes"].sort(key=lambda b:int(b["frame"]))
            log.append(dict(side=side,t=q["a"],d=round(d,2),opt=o,f0=f0,n=nf,gain=pick[0],phone=PA is not None,sc=[(x[0],x[1],x[3]) for x in sc]))
    for w in W:
        N_=w["W"].N; pth=f"{N_}/.{OUT}.tmp"; json.dump(w["s"],open(pth,"w")); os.replace(pth,f"{N_}/{OUT}")
    json.dump(log,open(f"d17/grip/{k}.json","w")); print(k,"joins",len(log),[(x["t"],x["side"],x["d"],x["opt"]) for x in log][:12],flush=True)
