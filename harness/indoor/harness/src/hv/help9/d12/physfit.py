#!/usr/bin/env python
"""physfit.py IN OUT KEY...: repair the people phys.py flags, per body over its whole run, corrections smoothed in time so nothing new jumps. GT bodies are not touched.
height: one bone-chain length per body, calibrated by the floor (depth at which the feet stand on it), each frame scaled about the camera to it: the picture stays, the depth moves.
still : a body that stays in place gets one scale for the run, so it does not ride with the camera.
feet  : moved along the camera ray so the lowest foot meets the floor (only when standing or walking), limit +-8%.  seat: pelvis to seat top the same way. A vertical shift under a downward camera moved a sofa sitter into the sofa (Loc04 77.5 s), so at most 6 cm of it.
pen   : joints inside a solid part pushed out horizontally the short way.   jump: a one-frame root step spread over 12 frames.
low   : scale or shift outside limits is capped and listed in low_conf, nothing invented. Log d12/physfit/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob,collections
import numpy as np
from scipy.ndimage import gaussian_filter1d as G, median_filter as MF
sys.path.insert(0,(V2B_HV + "/help9/d12"))
A=sys.argv; sys.argv=[A[0],"x"]+[]
os.chdir((V2B_HV + "/help9"))
src=open("d12/phys.py").read().split("for k in KEYS:")[0]; exec(src.replace('SC=sys.argv[1]; KEYS=sys.argv[2:];',''))
IN,OUT=A[1:3]; KEYS=A[3:]; SLO,SHI=.75,1.33; ZCAP=.35; PCAP=.30; STILL=.4; TOL=(-.03,.05); CLO,CHI=1.19,1.75; RS=.08; RCAP=.06
os.makedirs("d12/physfit",exist_ok=True)
def stand(J):
    """one leg straight and torso upright: only then do the feet carry the body (seen: a woman on a sofa calibrated as standing shrank to fragments, Loc04 77.5 s)"""
    t=J[12]-J[0]; up=t[2]>.7*np.linalg.norm(t)
    return up and any(np.linalg.norm(J[h]-J[a])>=.9*(np.linalg.norm(J[h]-J[k_])+np.linalg.norm(J[k_]-J[a])) for h,k_,a in ((1,4,7),(2,5,8)))
def setbody(o,f,Jn,box):
    o["poses"][str(f)]=np.round(Jn,4).tolist(); box["center"]=[round(float(Jn[0,0]),4),round(float(Jn[0,1]),4),round(float((Jn[:,2].min()+Jn[:,2].max())/2),4)]; box["size"]=[.5,.5,round(float(np.ptp(Jn[:,2])),4)]
def ctx(J,P,F,dflt):
    """floor z, seat top or None"""
    fl=floorz(F,J[0,0],J[0,1],J[0,2],dflt); seat=None; level=abs(J[[1,2],2].mean()-J[[4,5],2].mean())<.2
    if level:
        for c,ctr,h,Rp in P:
            if any(x in c for x in SEATS):
                q=(J[0]-ctr)@Rp; top=ctr[2]+h[2]
                if abs(q[0])<h[0]+.05 and abs(q[1])<h[1]+.05 and -.5<J[0,2]-top<.6 and (seat is None or abs(J[0,2]-top)<abs(J[0,2]-seat)): seat=top
    return fl,seat
def push(J,P):
    d=np.zeros(3)
    for c,ctr,h,Rp in P:
        if any(x in c for x in SEATS): continue
        q=(J[JT]-ctr)@Rp; ins=(abs(q)<h-SHR).all(1)
        if not ins.any(): continue
        best=None
        for j in np.nonzero(ins)[0]:
            for ax in (0,1):
                need=(h[ax]-abs(q[j,ax]))*np.sign(q[j,ax] or 1)
                if best is None or abs(need)<abs(best[0]): best=(need,ax)
        v=np.zeros(3); v[best[1]]=best[0]; w=Rp@v
        if np.linalg.norm(w)>np.linalg.norm(d): d=w
    d[2]=0; return d
for k in KEYS:
    D=sorted((d for d in glob.glob(f"pp10/{k}_*_*") if re.search(rf"{k}_\d+_\d+$",d) and os.path.exists(f"{d}/{IN}")),key=lambda d:int(re.search(r"_(\d+)_\d+$",d).group(1)))
    W=[]; TR=collections.defaultdict(list)
    for d in D:
        a=int(re.search(r"_(\d+)_\d+$",d).group(1)); s=json.load(open(f"{d}/{IN}")); cf=json.load(open(d+"/cameras.json"))["frames"]; cam=np.array([c["c2w"] for c in cf],float)[:,:3,3]
        cz=cam[:,2]; w=dict(d=d,a=a,s=s,cam=cam,P=parts(s),F=floors(s),dflt=float(np.percentile(cz,90))-1.55); W.append(w)
        for o in s["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                bx={int(b["frame"]):b for b in o["boxes"]}
                for f in map(int,o["poses"]):
                    if f in bx and f<len(cam): TR[str(o["id"])].append((a*15+f,w,o,f,bx[f]))
    log=dict(bodies=[],low=[])
    for i,L_ in TR.items():
        L_.sort(key=lambda x:x[0]); R=[]
        for x in L_:
            if R and x[0]-R[-1][-1][0]<=3: R[-1].append(x)
            else: R.append([x])
        chs=[];sgs=[]; pre=[]
        for r in R:
            Js=np.array([x[2]["poses"][str(x[3])] for x in r],float)[:,:24]; C=np.array([x[1]["cam"][x[3]] for x in r]); cx=[ctx(J,x[1]["P"],x[1]["F"],x[1]["dflt"]) for J,x in zip(Js,r)]
            ch=np.array([chain(J) for J in Js]); fz=Js[:,[7,8,10,11],2].min(1); fl=np.array([c[0] for c in cx]); st=np.array([c[1] is None and stand(J) for c,J in zip(cx,Js)])
            sg=(fl-C[:,2])/np.minimum(fz-C[:,2],-.2); ok=st&(fz-C[:,2]<-.3)&(sg>SLO)&(sg<SHI); chs+=ch.tolist(); sgs+=(ch*sg)[ok].tolist(); pre.append((r,Js,C,cx,ch,fl))
        c0=float(np.median(chs)); Hh=float(np.median(sgs)) if len(sgs)>=30 else c0; Hh=float(np.clip(Hh,max(CLO,.92*c0),min(CHI,1.08*c0))) if CLO<c0<CHI else c0; e=dict(id=i,n=len(L_),chain0=round(float(np.median(chs)),3),chain=round(Hh,3),contact=len(sgs)); low=0
        for r,Js,C,cx,ch,fl in pre:
            n=len(r); s_=Hh/ch; lo=(s_<SLO)|(s_>SHI); s_=np.clip(s_,SLO,SHI)
            ls=np.log(s_); ls=G(MF(ls,size=min(9,n|1),mode="nearest"),7,mode="nearest") if n>=5 else np.full(n,np.median(ls))
            J1=C[:,None]+np.exp(ls)[:,None,None]*(Js-C[:,None])
            if np.ptp(J1[:,0,:2],axis=0).max()<STILL and n>=15: J1=C[:,None]+float(np.exp(np.median(ls)))*(Js-C[:,None])
            # photo first: feet and seat are met by moving along the camera ray (the picture stays), limited to +-RS; a small vertical rest only. What is left stays and is low confidence.
            s2=np.ones(n); rest=np.zeros(n)
            for j in range(n):
                seat=ctx(J1[j],r[j][1]["P"],r[j][1]["F"],r[j][1]["dflt"])[1]; cz_=C[j,2]; want=None
                if seat is not None:
                    g=J1[j,0,2]-seat-.1
                    if not SEAT[0]<g<SEAT[1]: want=(seat+.1+(SEAT[0]+.02 if g<=SEAT[0] else SEAT[1]-.02),J1[j,0,2])
                else:
                    fz_=J1[j,[7,8,10,11],2].min(); g=fz_-fl[j]
                    if stand(J1[j]):
                        if not TOL[0]<g<TOL[1]: want=(fl[j],fz_)
                    elif g<-SK: want=(fl[j],fz_)
                if want is not None and want[1]-cz_<-.2:
                    q=(want[0]-cz_)/(want[1]-cz_); s2[j]=np.clip(q,1-RS,1+RS); rest[j]=want[0]-(cz_+s2[j]*(want[1]-cz_))
            lo|=abs(rest)>RCAP; rest=np.clip(rest,-RCAP,RCAP)
            if n>=5: s2=np.exp(G(MF(np.log(s2),size=min(9,n|1),mode="nearest"),5,mode="nearest")); rest=G(MF(rest,size=min(5,n|1),mode="nearest"),3,mode="nearest")
            if np.ptp(J1[:,0,:2],axis=0).max()<STILL and n>=15: s2[:]=np.median(s2); rest[:]=np.median(rest)
            J2=C[:,None]+s2[:,None,None]*(J1-C[:,None]); J2[:,:,2]+=rest[:,None]
            pu=np.array([push(J2[j],r[j][1]["P"]) for j in range(n)]); m=np.linalg.norm(pu,axis=1); lo|=m>PCAP; pu=pu*np.minimum(1,PCAP/np.maximum(m,1e-6))[:,None]
            if n>=5 and m.max()>0: pu=G(pu*1.15,3,axis=0,mode="nearest")
            J2=J2+pu[:,None]
            st=np.linalg.norm(np.diff(J2[:,0],axis=0),axis=1); vm=float(np.median(st)) if n>2 else 0
            for b in np.nonzero(st>JM)[0]:
                dv=J2[b+1,0]-J2[b,0]; dv=dv*(1-vm/np.linalg.norm(dv)); H=6
                for q in range(H):
                    al=.5*(1-q/H)
                    if b-q>=0: J2[b-q]+=dv*al
                    if b+1+q<n: J2[b+1+q]-=dv*al
            for j,x in enumerate(r): setbody(x[2],x[3],J2[j],x[4])
            low+=int(lo.sum())
            for a_,b_ in [(q[0],q[-1]) for q in np.split(np.nonzero(lo)[0],np.nonzero(np.diff(np.nonzero(lo)[0])>2)[0]+1) if len(q)>=15]:
                log["low"].append(dict(id=i,t0=round(r[a_][0]/15,2),t1=round(r[b_][0]/15,2),n=int(b_-a_+1)))
        e["low"]=low; log["bodies"].append(e)
    for w in W:
        t=f"{w['d']}/.{OUT}.tmp"; json.dump(w["s"],open(t,"w")); os.replace(t,f"{w['d']}/{OUT}")
    json.dump(log,open(f"d12/physfit/{k}.json","w")); print(k,"bodies",len(log["bodies"]),"low runs",len(log["low"]),[(b["id"],b["chain0"],b["chain"],b["contact"]) for b in log["bodies"]][:6],flush=True)
