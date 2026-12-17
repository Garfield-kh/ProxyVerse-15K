#!/usr/bin/env python3
"""m_lane_fit3.py --key K --in scene.json --mosaic mosaic.npz --out DIR (D67, based on d64/m_lane_fit2.py, does not read gold, ignores segment names; solid/dashed, dash positions and colors now come from the single-frame tile image rid1/rgb1).
Second version of measuring lines on the flattened top view, fixing the seven failure classes of m_lane_fit:
  reflection / smearing, oblique glare, off-road shadows -> same position in near and far bands + color + road surface evidence
  weak solid line            -> long window + hysteresis (strong windows seed, weak windows attach along the predicted position)
  lane change -> first estimate offset(s) to straighten the image, then measure lines
  rut bright ridge -> line must be brighter than the road transverse median
Whether a line exists is judged separately from solid/dashed. Replace old lines only in intervals covered by strong lines; outside them old lines stay unchanged; missing observations do not mean no line."""
import argparse,json,os,numpy as np
from scipy.ndimage import gaussian_filter1d as GF,uniform_filter1d as UF
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
E_=lambda k,d:float(os.environ.get(k,d))
WIN,STP=E_("L2_WIN",18),E_("L2_STEP",6)
HS,HW=E_("L2_HS",3.5),E_("L2_HW",1.5)          # ridge contrast for seed window / weak window
TOL,GAP,MINS,DMAX=E_("L2_TOL",.3),E_("L2_GAP",24),E_("L2_MINS",30),E_("L2_D",12.)
JIT,FW,RR,STEP=E_("L2_JIT",.2),E_("L2_FW",.45),E_("L2_R",3.),E_("L2_STEP",12.); STEPD=E_("L2_STEPD",8.)   # step: road brightness difference on both sides of the line. Paint lines have the same road on both sides; ruts, snow edges, and vehicle lower edges are dark on one side and bright on the other
NF,LUM=E_("L2_NF",.5),E_("L2_LUM",6.)           # lower bound on fraction of windows consistent near/far; how much brighter the line is than the road median
a=argparse.ArgumentParser(); a.add_argument("--key"); a.add_argument("--in",dest="i"); a.add_argument("--mosaic"); a.add_argument("--out"); a.add_argument("--vis"); x=a.parse_args()
Z=np.load(x.mosaic); rgb=Z["rgb"].astype(np.float32); cnt=Z["cnt"]; s=Z["s"]; d=Z["d"]; XY=Z["xy"]; N=Z["N"]
RN=Z["ridN"].astype(np.float32); RF=Z["ridF"].astype(np.float32); cN=Z["cN"]; cF=Z["cF"]
S=json.load(open(x.i)); ds=float(s[1]-s[0]); dd=float(d[1]-d[0]); ns,nd=cnt.shape
R=Z["rid"].astype(np.float32); R[cnt==0]=0; R=GF(R,1.,axis=1); RN=GF(np.where(cN>0,RN,0),1.,axis=1); RF=GF(np.where(cF>0,RF,0),1.,axis=1)
rc=np.clip(R,-20,40)
R1=Z["rid1"].astype(np.float32); C1=Z["rgb1"].astype(np.float32); S1=Z["seen1"]; RD1=Z["road1"]; camS=Z["camS"]
VZ=[v for v in map(json.loads,open(x.vis)) if v.get("k")==x.key and "err" not in v] if (x.vis and os.path.exists(x.vis)) else []
WET=sum(v.get("road")=="wet" for v in VZ)>=2; NIGHT=sum(v.get("light")=="night" for v in VZ)>=2
core_=np.abs(d)<=5; RG=C1[...,2]-C1[...,1]; REDN=np.where(S1[:,core_],RG[:,core_],np.nan)
with np.errstate(all="ignore"):
    import warnings; warnings.filterwarnings("ignore"); RED=(RG-np.nan_to_num(np.nanmedian(REDN,axis=1,keepdims=True)))>E_("L3_RED",28.)   # vehicle lights and dashboard reflections are reddish; white and yellow lines have R ~= G
S1=S1&~RED
SEGRD=float(RD1[:,core_][S1[:,core_]].mean()) if S1[:,core_].any() else 0.; RFON=SEGRD>=.8    # use "line is on road" only when segmentation is reliable for this segment (road surface classified as road only 24%)
NB=E_("L3_NB",10.5); tid=np.searchsorted(camS+NB,s); NZ=max(1.4826*float(np.median(np.abs(R1[S1]-np.median(R1[S1])))),.5) if S1.any() else 1.
def pattern(ar,dr):
    """Measure brightness along the line on the single-frame tile image. Each tile is individually adjusted laterally (+/-.3 m); seam misalignment is not counted as dark; occluded or unobserved parts are missing, not dark (teacher)"""
    ci=np.clip(np.round((dr-d[0])/dd).astype(int),16,nd-17); n=len(ar); off=np.zeros(n,int); t=tid[ar]; e=np.r_[0,np.flatnonzero(np.diff(t))+1,n]; ed=[e[0]]
    for v in e[1:]:
        if (v-ed[-1])*ds>=1.5 or v==n: ed.append(v)
    O=np.arange(-6,7); bo=[]
    for a_,b_ in zip(ed[:-1],ed[1:]):
        rr=np.arange(a_,b_); sc=[]
        for o in O:
            m=S1[ar[rr],ci[rr]+o]; sc.append(R1[ar[rr],ci[rr]+o][m].mean() if m.sum()>=max(3,.3*len(rr)) else -99.)
        sc=np.array(sc); bo.append(int(O[np.argmax(sc-.15*np.abs(O))]) if sc.max()>-90 else 0)
    bo=np.array(bo)
    for j,(a_,b_) in enumerate(zip(ed[:-1],ed[1:])): off[a_:b_]=bo[j]
    cc=ci+off; c=np.full(n,np.nan,np.float32); line=np.zeros(n,int); fl=np.zeros(n,np.float32); ry=np.arange(n)
    on=np.stack([np.where(S1[ar,cc+e_],R1[ar,cc+e_],-99.) for e_ in (-2,-1,0,1,2)]); k=on.argmax(0); v=on.max(0); line=cc+k-2
    Lf=np.stack([np.where(S1[ar,cc-e_],R1[ar,cc-e_],np.nan) for e_ in range(8,15)]); Rf=np.stack([np.where(S1[ar,cc+e_],R1[ar,cc+e_],np.nan) for e_ in range(8,15)]); l_=np.nanmean(Lf,0); r_=np.nanmean(Rf,0); fl=np.nanmean(np.stack([l_,r_]),0)
    ok=(v>-90)&np.isfinite(fl); c[ok]=(v-fl)[ok]; return c,line,l_,r_,ok
def runs(m):
    e=np.flatnonzero(np.diff(np.r_[0,m.astype(int),0])); return list(zip(e[::2],e[1::2]))
def classify(c,ok):
    """Return b (bright=1), st (per row 0 solid 1 dashed 2 irregular), and statistics. Need at least 3 periods to count as dashed; with two periods draw only the measured segments"""
    n=len(c); cs=c[ok]; ev=dict(p90=0.,fr=0.,per=None,sup=0.)
    if ok.sum()<int(8/ds): return np.zeros(n,bool),np.full(n,2),ev
    p90=float(np.percentile(cs,90)); thr=max(.4*p90,E_("L3_NZ",3.)*NZ); ev["p90"]=round(p90,1); ev["nz"]=round(NZ,1)
    b=np.nan_to_num(c,nan=-1e3)>thr; bb=b.copy(); um=~ok
    if p90<E_("L3_NZ",3.)*NZ: return np.zeros(n,bool),np.full(n,2),ev
    for u,v in runs(~b):       # dark runs: merge short ones; if either end touches missing data, length is unknown, treat as missing
        if (v-u)*ds<E_("L3_MINGAP",.4): bb[u:v]=True
    for u,v in runs(bb):
        if (v-u)*ds<E_("L3_MINRUN",.5): bb[u:v]=False
    ev["fr"]=round(float(bb[ok].mean()),2); ev["sup"]=round(float(bb[ok].mean()),2)
    Wn=int(E_("L3_DW",52)/ds); st=np.full(n,2); st_c=[]
    for i in range(0,n,max(int(3/ds),1)):
        a_,b_=max(i-Wn//2,0),min(i+Wn//2,n); o=ok[a_:b_]; sn=o.sum()
        if sn<.25*(b_-a_) or sn*ds<8: st_c.append((i,-1)); continue
        dk=float((~bb[a_:b_][o]).mean()); dr_=[(u,v) for u,v in runs(~bb[a_:b_]&o) if (v-u)*ds>=.8 and u>0 and v<b_-a_]; br=[(u,v) for u,v in runs(bb[a_:b_]&o) if (v-u)*ds>=.5]
        if dk<E_("L3_SOLID",.22): st_c.append((i,0)); continue
        stt=[u for u,_ in br]
        if len(dr_)>=3 and len(stt)>=4:
            pp=np.diff(stt)*ds; ln=np.array([v-u for u,v in br])*ds
            if np.std(pp)<=.45*np.mean(pp) and np.mean(ln)<=1.2*np.mean(pp): st_c.append((i,1)); ev.setdefault("pers",[]).append(float(np.median(pp))); continue
        st_c.append((i,2))
    idx=[i for i,_ in st_c]; lab=np.array([v for _,v in st_c])
    known=lab>=0
    if not known.any(): return bb,np.full(n,2),ev
    lab=np.array([lab[known][np.argmin(np.abs(np.array(idx)[known]-i))] for i in idx])
    # vote smoothing; states shorter than 18 m are merged into neighbors
    k=int(18/3); 
    for _ in range(2):
        q=[]; p=0
        while p<len(lab):
            e_=p
            while e_+1<len(lab) and lab[e_+1]==lab[p]: e_+=1
            q.append([p,e_+1,lab[p]]); p=e_+1
        for j,(a_,b_,v_) in enumerate(q):
            if b_-a_<k and len(q)>1:
                nb=q[j-1][2] if j>0 else q[j+1][2]; lab[a_:b_]=nb
    st=np.interp(np.arange(n),idx,lab); st=np.array(lab)[np.clip(np.searchsorted(idx,np.arange(n),side="right")-1,0,len(lab)-1)]
    if ev.get("pers"): ev["per"]=round(float(np.median(ev.pop("pers"))),1)
    return bb,st,ev

if E_("L3_TDET",0)>0:
    rc=np.where(S1,np.maximum(rc,E_("L3_TDET",0)*GF(np.clip(np.where(S1,R1,0),-20,40),1.,axis=1)),rc); seenT=(cnt>0)|S1
# ---- 1. Do not globally straighten (teacher: follows reflections and distorts branches). For each window and candidate search local slope; chain line states with (d,d')
Rr,RNr,RFr,seen=rc,np.clip(RN,-20,40),np.clip(RF,-20,40),((cnt>0)|S1 if E_("L3_TDET",0)>0 else cnt>0); sNr,sFr=cN>0,cF>0; C=rgb; dl=np.zeros(ns)
L=C.mean(2); core=np.abs(d)<=5; Lm=np.where(seen[:,core],L[:,core],np.nan); rm_=np.nanmedian(Lm,axis=1,keepdims=True); rel=L-np.nan_to_num(rm_)   # road brightness of the same cross-section before background subtraction
G=np.arange(-.1,.1001,.02)
def shear(A,M,t,g):
    k=np.round(g*t/dd).astype(int); c=np.clip(np.arange(nd)[None,:]+k[:,None],0,nd-1); r=np.arange(len(t))[:,None]; a_=A[r,c]; m_=M[r,c]; n=m_.sum(0); v=n>=.25*len(t); return np.where(v,(a_*m_).sum(0)/np.maximum(n,1),0.),v
# ---- 2. Window-level line measurement
def ridge(p,k,e=8):
    """How much higher the center is than both sides (.4 m away). A step is high on only one side and is not counted"""
    l=p[max(k-e-3,0):max(k-e,1)].mean(); r=p[min(k+e,nd-1):min(k+e+3,nd)].mean(); c=p[max(k-2,0):k+3].max(); return float(c-max(l,r))
def mean_seen(A,M):
    n=M.sum(0); return np.where(n>=.25*len(M),(A*M).sum(0)/np.maximum(n,1),0.),n>=.25*len(M)
w=int(WIN/ds); st=int(STP/ds); W=[]
for i in range(0,max(ns-w,1),st):
    r=np.arange(i,i+w,2); tt=s[r]-s[r].mean(); c=float(s[r].mean()); PG=[shear(Rr[r],seen[r],tt,g)[0] for g in G]; z=len(G)//2; PG[z]=PG[z]*1.15; PG=np.array(PG); p=PG.max(0); gi=PG.argmax(0); pk,_=find_peaks(p,height=HW,prominence=HW,width=(1,10))
    for k in pk:
        if abs(d[k])>DMAX: continue
        g=float(G[gi[k]]); pn,vn=shear(RNr[r],sNr[r],tt,g); pf,vf=shear(RFr[r],sFr[r],tt,g)
        kk=np.clip(k+np.round(g*tt/dd).astype(int),1,nd-2); col=C[r,kk].mean(0); lum=float(rel[r,kk].mean()); inner=-1 if d[k]>0 else 1; q=C[r[:,None],np.clip(kk[:,None]+inner*np.arange(6,24)[None,:],0,nd-1)].mean((0,1))
        # near/far bands: find peaks within +/-.5 m, normalize by own noise; compare positions only if both reliable; no penalty for missing
        lo,hi=max(k-10,0),min(k+11,nd); nf=None
        if vn[lo:hi].all() and vf[lo:hi].all():
            sn_=max(np.std(pn),.5); sf_=max(np.std(pf),.5); kn=lo+int(pn[lo:hi].argmax()); kf=lo+int(pf[lo:hi].argmax()); hn=pn[kn]/sn_; hf=pf[kf]/sf_
            if hn>=1.5 and hf>=1.5: nf=1 if abs(kn-kf)*dd<=.25 else -1
        hh=.5*p[k]; a0=k
        while a0>0 and p[a0]>hh: a0-=1
        b0=k
        while b0<nd-1 and p[b0]>hh: b0+=1
        side=lambda sg:float(C[r[:,None],np.clip(kk[:,None]+sg*np.arange(8,20)[None,:],0,nd-1)].mean())
        far=lambda sg:float(C[r[:,None],np.clip(kk[:,None]+sg*np.arange(20,40)[None,:],0,nd-1)].mean())
        slope=(far(1)-far(-1))/3.       # halo is a smooth lateral trend: estimate slope 1-2 m away, subtract it, then measure the step
        W.append(dict(c=c,d=float(d[k]),g=g,h=float(p[k]),r=ridge(p,k),nf=nf,lum=lum,fw=(b0-a0)*dd,step=abs(side(1)-side(-1)),stepd=abs(side(1)-side(-1)-1.4*slope),pink=float(min(col[2],col[0])-col[1]),green=float(q[1]-max(q[0],q[2]))))
ZB=[]
for c_ in sorted({u["c"] for u in W}):
    v_=sorted(u["d"] for u in W if u["c"]==c_); run=1
    for a_,b_ in zip(v_[:-1],v_[1:]):
        run=run+1 if .5<=b_-a_<=1.6 else 1
        if run>=4: ZB.append(c_); break
core2=np.abs(d)<=2.5; Rc0=rgb[:,core2]; sc0=cnt[:,core2]>0; pink0=float(((np.minimum(Rc0[...,2],Rc0[...,0])-Rc0[...,1]>8)&(Rc0[...,2]-Rc0[...,1]>14))[sc0].mean()) if sc0.any() else 0.
STRICT=WET and (NIGHT or pink0>E_("L3_PINK",.004))     # wet road + night or large-area smear: many reflections
W.sort(key=lambda t:(t["c"],-t["h"])); tr=[]
for t in W:
    b=None; be=9
    for u in tr:
        v=u[-1]; g=t["c"]-v["c"]
        if 0<g<=GAP:
            e=abs(v["d"]+.5*(v["g"]+t["g"])*g-t["d"])
            if e<=TOL+.008*g and e<be: b=u; be=e
    (tr.append([t]) if b is None else b.append(t))
A=lambda t,k:np.array([u[k] for u in t],float)
def feat(t):
    nf=[u["nf"] for u in t if u["nf"] is not None]
    return dict(s0=t[0]["c"]-WIN/2,s1=t[-1]["c"]+WIN/2,d=float(np.median(A(t,"d"))),h=float(np.median(A(t,"h"))),hmax=float(A(t,"h").max()),r=float(np.median(A(t,"r"))),nfn=len(nf),nf=float(np.mean(nf)) if nf else 0.,lum=float(np.median(A(t,"lum"))),pink=float(np.median(A(t,"pink"))),green=float(np.median(A(t,"green"))),n=len(t),fw=float(np.median(A(t,"fw"))),step=float(np.median(A(t,"step"))),stepd=float(np.median(A(t,"stepd"))),jit=float(np.std(A(t,"d")-GF(A(t,"d"),2,mode="nearest"))) if len(t)>=4 else 9.,cover=float(len(t)*STP/max(t[-1]["c"]-t[0]["c"]+STP,1)))
def score(f):
    """Evidence score: agreement adds points, reliable conflict subtracts, missing data does not. Color and brightness only reduce weight (teacher)"""
    e=min(f["h"]/HS,2.)+1.5*f["nf"]*min(f["nfn"]/4,1.)
    if f["pink"]>10: e-=1.5
    if f["lum"]<LUM: e-=1.
    if f["green"]>6: e-=1.
    return e
T=[]; rej={}; ALL=[]
for t in tr:
    f=feat(t); f["e"]=score(f); why=None; ALL.append(dict(f,dv=[[u["c"],u["d"]] for u in t]))
    if f["s1"]-f["s0"]<MINS or f["n"]<3: why="short"
    elif f["hmax"]<HS: why="noseed"
    elif f["e"]<E_("L2_E",1.): why="weak"
    if why: rej[why]=rej.get(why,0)+1
    else: T.append((f,t))

os.makedirs(x.out,exist_ok=True); json.dump(ALL,open(x.out+"/tracks.json","w"))
# ---- 3. Merge only truly overlapping tracks (<.2 m apart and same segment); never delete just because weaker (teacher: double lines can be one strong, one weak)
T.sort(key=lambda u:-u[0]["e"]*(u[0]["s1"]-u[0]["s0"])); K=[]
for f,t in T:
    if any(min(f["s1"],g["s1"])-max(f["s0"],g["s0"])>.5*(f["s1"]-f["s0"]) and abs(f["d"]-g["d"])<.2 for g,_ in K): rej["dup"]=rej.get("dup",0)+1
    else: K.append((f,t))

# ---- 4. Solid/dashed + generation
RV=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3]); TV=cKDTree(RV[:,:2])
def zf(p):
    q,i=TV.query(p,k=4); w_=1/np.maximum(q,.3)**2; return (RV[i,2]*w_).sum(1)/w_.sum(1)
new=[]; info=[]
def strip(idn,i0,i1,dv,wid,col):
    idx=np.arange(i0,i1+1,max(1,int(3/ds)))
    if idx[-1]!=i1: idx=np.r_[idx,i1]
    if len(idx)<2: return
    for a_,b_ in zip(idx[:-1],idx[1:]):
        P=XY[a_]+N[a_]*dv[a_-i0]; Q=XY[b_]+N[b_]*dv[b_-i0]; na=N[a_]*wid/2; nb=N[b_]*wid/2; q=np.array([P-na,Q-nb,Q+nb,P+na]); z=zf(q)+.014
        new.append(dict(id=f"{idn}_{len(new)}",category="marking",kind="stuff",poly=np.c_[q,z].tolist(),thickness=.008,color=col,provenance=dict(module="m_lane_fit3")))
def period(b,sn):
    """Dashed: autocorrelation peak at 6-16 m, at least 3 periods, stable bright-segment length. Return period (m)"""
    v=(b.astype(float)-b[sn].mean())*sn; n=len(v)
    if n<int(30/ds) or b[sn].mean()>.85: return None
    ac=np.correlate(v,v,"full")[n-1:]; ac=ac/max(ac[0],1e-6); l0,l1=int(2.5/ds),min(int(16/ds),n-1)
    k=l0+int(ac[l0:l1].argmax()); e=np.flatnonzero(np.diff(np.r_[0,b.astype(int),0])); ln=(e[1::2]-e[::2])*ds; ln=ln[ln>=.8]
    return k*ds if ac[k]>=.3 and len(ln)>=3 and n*ds>=3*k*ds and np.std(ln)<=.6*np.mean(ln) else None
for n,(f,t) in enumerate(K):
    i0=int(np.searchsorted(s,f["s0"])); i1=min(int(np.searchsorted(s,f["s1"])),ns-1); sv=s[i0:i1+1]; ar=np.arange(i0,i1+1)
    dr=GF(np.interp(sv,A(t,"c"),A(t,"d")),6/ds,mode="nearest"); ci=np.clip(np.round((dr-d[0])/dd).astype(int),3,nd-4); on=np.max([Rr[ar,ci+e] for e in(-2,-1,0,1,2)],axis=0); sn=seen[ar,ci]
    ci0=np.clip(np.round((dr-d[0])/dd).astype(int),3,nd-4); c_,ln_,l_,r_,ok_=pattern(ar,dr); b,stv,ev=classify(c_,ok_); fr=ev["fr"]; P=ev["per"]
    stn=np.bincount(stv,minlength=3)/len(stv); solid_w=float(stn[0])
    flat=f["step"]<=STEP or (f["lum"]>=3 and f["step"]<=2*f["h"]) or (f["r"]>=7 and f["fw"]<=.35+1e-6 and f["lum"]>=3);   # a roadside solid line has shoulder on one side and a step, but the line is brighter than road and stronger than the step
    tier="A" if ((f["jit"]>=9 or f["jit"]<=JIT) and f["fw"]<=FW+1e-6 and f["r"]>=RR and flat) else "B"   # missing features are recorded as unknown, not as failing
    if tier=="A":
        mrow=np.max([Rr[ar,np.clip(ci0+e_,0,nd-1)] for e_ in (-2,-1,0,1,2)],axis=0); ir=stv==2; add=ir&(UF((mrow>max(HW,.35*f["h"])).astype(float),int(3/ds))>.6)&(c_==c_)&(UF(b.astype(float),int(25/ds))>=.4)   # connect only when nearby tiles already have a line; do not connect mis-chained segments into a line
        b=b|add
        for u,v in runs(~b):
            if (v-u)*ds<2. and ir[u:v].all(): b[u:v]=True
    kind=("solid" if stn[0]>=.7 else ("dash" if stn[1]>=.5 else "mix")) if tier=="A" else "irr"
    zb=sum(1 for c_ in ZB if f["s0"]-6<=c_<=f["s1"]+6)*STP/max(f["s1"]-f["s0"],1)     # do not generate pending lines inside confirmed crosswalk areas
    rf0=float(RD1[ar,np.clip(ln_,0,nd-1)][ok_].mean()) if ok_.any() else 0.
    ybq=None
    if (b&ok_).sum()>=int(3/ds):
        mq=b&ok_; Lq_=np.clip(ln_[mq],16,nd-17); rq=C1[...,2]-C1[...,0]; ybq=float(np.nanmedian(rq[ar[mq],Lq_]-np.nanmedian(np.stack([rq[ar[mq],Lq_+e_] for e_ in (-12,-10,10,12)]),0)))
    junk=(RFON and rf0<E_("L3_RF",.3)) or (stn[1]<.3 and stn[0]<.3 and fr<E_("L3_FRA",.45) and ev["p90"]<E_("L3_PJ",35.)) or (tier=="B" and (f["fw"]>E_("L3_FWB",1.) or ev["p90"]<E_("L3_PB",25.) or (stn[1]<.5 and fr<.5))) or ok_.mean()<.25
    if STRICT:   # wet road at night: reflections drift with viewpoint, near/far bands do not match; real lines are consistent near/far and whitish
        warm=ybq is not None and ybq>=E_("L3_Y",8.); sure=f["nf"]>=.9 and f["nfn"]>=4
        junk=False if (sure and ev["p90"]>=E_("L3_PB",25.)) else (fr<E_("L3_SFR",.45) or warm or f["nf"]<.5 or junk)
    if tier=="B" and fr>=.7 and ev["p90"]>=30 and rf0>=.8 and flat: tier="A"      # continuous and clear on tile image: wide on median image is just a curve or misalignment blur
    if junk: rej["tile_drop"]=rej.get("tile_drop",0)+1; info.append(dict(s0=0,s1=0,d=0,kind="drop",h=0,e=0,tier="X")); continue
    if tier=="B" and (f["e"]<E_("L2_EB",2.) or not flat or zb>=.3): rej["pend_drop"]=rej.get("pend_drop",0)+1; info.append(dict(s0=0,s1=0,d=0,kind="drop",h=0,e=0,tier="X")); continue
    # color: line R-B minus road R-B on each side, estimated separately; under color cast do not call yellow lines white (teacher); insufficient evidence -> unknown
    rb=C1[...,2]-C1[...,0]; rr_=np.arange(len(ar)); mb=b&ok_; ybv=None; yel=False; ycol="unk"
    if mb.sum()>=int(3/ds):
        Lc=np.clip(ln_[mb],16,nd-17); lr=rb[ar[mb],Lc]
        sl=np.nanmedian(np.stack([np.where(S1[ar[mb],Lc-e_],rb[ar[mb],Lc-e_],np.nan) for e_ in range(8,15)]),0); sr_=np.nanmedian(np.stack([np.where(S1[ar[mb],Lc+e_],rb[ar[mb],Lc+e_],np.nan) for e_ in range(8,15)]),0)
        ybv=float(np.nanmedian(lr-np.nanmax(np.stack([sl,sr_]),0))); ybm=float(np.nanmedian(lr-np.nanmin(np.stack([sl,sr_]),0))); yel=ybv>E_("L3_Y",8.); ycol="yellow" if yel else "white"
    colr="yellow" if yel else "white"
    rf=float(RD1[ar,np.clip(ln_,0,nd-1)][ok_].mean()) if ok_.any() else 0.; dL=float(np.nanmedian((np.nan_to_num(c_)+0)[mb])) if mb.any() else 0.
    dv=dr+dl[i0:i1+1]; info.append(dict(s0=round(float(sv[0])),s1=round(float(sv[-1])),d=round(float(np.median(dv)),2),kind=kind,per=P,fr=fr,st=[round(float(v),2) for v in stn],p90=ev["p90"],yb=None if ybv is None else round(ybv,1),col=ycol,rf=round(rf,2),cb=round(dL,1),yel=yel,h=round(f["h"],1),r=round(f["r"],1),nf=round(f["nf"],2),e=round(f["e"],2),lum=round(f["lum"],1),tier=tier,step=round(f["step"],1),stepd=round(f["stepd"],1),fw=round(f["fw"],2),jit=round(f["jit"],2)))
    idn=f"lf{n}"
    # draw by state: solid lines continuous; dashed and irregular only measured bright segments
    if tier=="A":
        sol=stv==0
        for u,v in runs(~b&ok_&sol):       # in solid segments, long visible dark runs (long-dash gaps, breaks) are not filled
            if (v-u)*ds>=E_("L3_CUT",2.): sol[u:v]=False
        for u,v in runs(stv==0):
            for u2,v2 in runs(sol[u:v]):
                if (v2-u2)*ds>=1.: strip(idn,i0+u+u2,i0+u+v2-1,dv[u+u2:u+v2],.12,colr)
    for u,v in runs(b&((stv!=0) if tier=="A" else np.ones(len(b),bool))):
        if (v-u)*ds>=.5: strip(idn,i0+u,i0+v-1,dv[u:v],.12,colr)
good=[u for u in info if u["kind"]!="drop"]
# ---- 5. Replacement: replace old lines only in intervals covered by strong lines; outside unchanged
# new-line (s,d) table: set of new-line d values per s cell. An old line is replaced only if it matches a new line (<.6 m), or lies in a valid gap between new lines with no paint-line evidence at its own position
LS=[[] for _ in range(ns)]
for u,(f,t) in zip(info,K):
    if u["kind"]=="drop": continue
    i0=int(np.searchsorted(s,u["s0"])); i1=min(int(np.searchsorted(s,u["s1"])),ns-1); dd_=np.interp(s[i0:i1+1],A(t,"c"),A(t,"d"))
    for i_,v_ in zip(range(i0,i1+1),dd_): LS[i_].append(float(v_))
cov=np.array([len(v)>0 for v in LS]); ratio=float(cov.mean())
def nonpaint(i,ci,Lq):
    """Old line position is clearly visible, and no narrow ridge within +/-.35 m (snow edge, curb are wide or a step) -> clearly not a paint line"""
    h_=max(int(Lq/2/ds),12); r_=slice(max(i-h_,0),min(i+h_+1,ns)); lo,hi=max(ci-7,0),min(ci+8,nd)
    if (cnt[r_,lo:hi]>=2).mean()<.8: return False
    p=R[r_].mean(0); k=lo+int(p[lo:hi].argmax()); hh=.5*p[k]; a0=k; b0=k
    while a0>0 and p[a0]>hh: a0-=1
    while b0<nd-1 and p[b0]>hh: b0+=1
    return p[k]<HS or (b0-a0)*dd>FW
def oldtile(q,vt0,c,Wc=5):
    """Measure tile image along the old line center axis: return (visible fraction, fraction with a narrow bright ridge)"""
    L_=(q-c)@vt0; p_=c+np.outer(np.arange(L_.min(),L_.max()+.01,.24),vt0); _,ii=T2.query(p_); dq=((p_-XY[ii])*N[ii]).sum(1); cj=np.clip(np.round((dq-d[0])/dd).astype(int),16,nd-17)
    on=np.stack([np.where(S1[ii,cj+e_],R1[ii,cj+e_],-99.) for e_ in range(-Wc,Wc+1)]); v=on.max(0); fl=np.stack([np.where(S1[ii,cj+sg*e_],R1[ii,cj+sg*e_],np.nan) for sg in(-1,1) for e_ in range(9,15)])
    with np.errstate(all="ignore"): fm=np.nanmean(fl,0)
    ok=(v>-90)&np.isfinite(fm)
    if ok.sum()<2: return 0.,0.,1.
    kk=on.argmax(0); cl=np.clip(cj+kk-Wc,0,nd-1)
    return float(ok.mean()),float(((v-fm)[ok]>max(E_("L3_NZ",3.)*NZ,E_("L3_OLD",10.))).mean()),float(RD1[ii,cl][ok].mean())
T2=cKDTree(XY); keep=[]; sani=0
SD=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="marking" and o.get("poly") and len(o["poly"])>=3:
        q=np.asarray(o["poly"],float)[:,:2]; c=q.mean(0); r,i=T2.query(c); SD.append((id(o),float(s[i]),float((c-XY[i])@N[i]),float(np.ptp(q,axis=0).max())))
SA=np.array([u[1:] for u in SD]) if SD else np.zeros((0,3)); SI={u[0]:n_ for n_,u in enumerate(SD)}
def stack(o):
    n_=SI.get(id(o))
    if n_ is None: return False
    a_=SA[n_]; m=(np.abs(SA[:,0]-a_[0])<=1.8)&(SA[:,2]<=7); v=np.sort(SA[m,1]); g=np.diff(v); run=1;best=1
    for x_ in g:
        run=run+1 if .4<=x_<=1.9 else 1; best=max(best,run)
    return best>=4
keep=[]; DEL=set(); DEL2=set(); rm=0; rmx=0; nold=0; hold=0; dm=np.gradient(XY,axis=0)
for o in S["objects"]:
    if str(o.get("category")).lower()=="marking" and o.get("poly") and len(o["poly"])>=3:
        q=np.asarray(o["poly"],float)[:,:2]; c=q.mean(0); _,_,vt=np.linalg.svd(q-c,full_matrices=False); Lq=float(np.ptp((q-c)@vt[0])); Wq=float(np.ptp((q-c)@vt[1])); r,i=T2.query(c); Dv=dm[i]/(np.linalg.norm(dm[i])+1e-9)
        dq=float((c-XY[i])@N[i]); ci_=int(np.clip((dq-d[0])/dd,0,nd-1)); vis=float((cnt[max(i-12,0):i+13,max(ci_-4,0):ci_+5]>=2).mean())
        if WET and r<=DMAX+2 and Lq>=2. and Lq>=2.5*Wq and abs(vt[0]@Dv)<=.85: sani+=1; DEL.add(id(o)); continue
        if r<=DMAX+2 and Lq>=2. and Lq>=2.5*Wq and .3<=abs(vt[0]@Dv)<=.85:
            tv,tb,trf=oldtile(q,vt[0],c)
            if tv>=.5 and tb<.5: sani+=1; DEL.add(id(o)); continue
        if r<=DMAX+2 and Lq>=.8 and Lq>=2.5*Wq and abs(vt[0]@Dv)>.85:
            ie=T2.query(q)[1]; dq_=((q-XY[ie])*N[ie]).sum(1)
            tv,tb,trf=oldtile(q,vt[0],c); sc=float(s[i])
            if RFON and tv>=.5 and trf<E_("L3_OF",.3): sani+=1; DEL.add(id(o)); continue    # clearly visible and not on road surface: not a lane line, delete in any segment
            dm_=[min(abs(v-e_) for v in LS[j]) if cov[j] else 99. for j,e_ in zip(ie,dq_)]; mt=np.mean([v<E_("L3_MT",.7) for v in dm_]); mt0=np.mean([v<.35 for v in dm_])
            if mt0>=.6 or (mt>=.6 and oldtile(q,vt[0],c,2)[1]<.5): rm+=1; continue      # same line (teacher: .35-.7 m away may be the other line of a double line; keep if it has its own ridge)
            if Lq<=6 and stack(o): sani+=1; DEL.add(id(o)); continue      # >=4 short vertical bars stacked at the same position are a crosswalk
            if Lq<=E_("L3_ADJL",6.) and min(dm_)<E_("L3_ADJ",1.3): rmx+=1; continue    # a short old line tight to a new line looks like an extra line
            if WET: rmx+=1; DEL.add(id(o)); continue      # wet-road reflections are also narrow bright ridges; tile validation is unreliable
            if tv>=.5 and tb<.4: rmx+=1; DEL2.add(id(o)); continue
            if oldtile(q,vt[0],c,2)[1]<E_("L3_TN",.6): rmx+=1; continue    # spot check: most remaining old lines are false lines, and inaccurate positions are not kept; clear in single frame and no narrow bright ridge: not a paint line
            if tv<.5: nold+=1
            else: hold+=1
    keep.append(o)
# segment gate: if A-tier line coverage is too low or road has large-area smear, leave segment unchanged, output input scene, mark unverified (conservative fallback, not no line)
covA=np.zeros(ns,bool)
for u in info:
    if u.get("tier")=="A": covA|=(s>=u["s0"])&(s<=u["s1"])
core=np.abs(d)<=2.5; Rc=rgb[:,core]; sc_=cnt[:,core]>0; pinkf=float(((np.minimum(Rc[...,2],Rc[...,0])-Rc[...,1]>8)&(Rc[...,2]-Rc[...,1]>14))[sc_].mean()) if sc_.any() else 0.
# observation quality (teacher: use coverage, occlusion, overexposure, underexposure, blur for visibility, not line contrast)
cr=np.abs(d)<=4; Sc=S1[:,cr]; Lc=C1[:,cr].mean(2); cvs=float(Sc.mean()); lm=Lc[Sc] if Sc.any() else np.zeros(1); over=float((lm>200).mean()); dark=float((lm<35).mean())
rm_=np.array([np.median(Lc[i][Sc[i]]) if Sc[i].sum()>20 else np.nan for i in range(ns)]); jump=[]; ti=np.flatnonzero(np.diff(tid)); 
for i_ in ti:
    if 0<i_<ns-2 and np.isfinite(rm_[i_]) and np.isfinite(rm_[i_+1]): jump.append(abs(rm_[i_+1]-rm_[i_]))
jump=float(np.median(jump)) if jump else 0.; rdf=float(RD1[:,cr][Sc].mean()) if Sc.any() else 0.; sat=C1[:,cr].max(2)-C1[:,cr].min(2); satm=float(np.median(sat[Sc])) if Sc.any() else 0.
st=dict(key=x.key,acov=round(float(covA.mean()),2),pink=round(pinkf,4),lines=len(good),A=sum(u["tier"]=="A" for u in good),rm=rm,rmx=rmx,sani=sani,new=len(new),old_kept=nold+hold,vis=dict(cov=round(cvs,2),over=round(over,3),dark=round(dark,3),jump=round(jump,1),road=round(rdf,2),nz=round(NZ,1),lum=round(float(np.median(lm)),0),sat=round(satm,0)))
lumv=float(np.median(lm)); pk=pinkf>E_("L3_PINK",.004) and not STRICT; snowy=lumv>=E_("L3_SNOWL",90.); vz=[]
if x.vis and os.path.exists(x.vis):
    vz=[v for v in map(json.loads,open(x.vis)) if v.get("k")==x.key and "err" not in v]
    if vz: snowy=sum(v.get("road")=="snow" or v.get("light")=="glare" for v in vz)>=2   # DeepSeek checks original photos: >=2 of 3 frames are snowy road or backlit
st["ds"]=[(v.get("road"),v.get("light")) for v in vz]; st["wet"]=WET; st["strict"]=STRICT
st["replaced"]=bool(len(good)>0 and not pk and (float(covA.mean())>=E_("L2_ACOV",.5) or not snowy))
st["rule"]="lane_replaced" if st["replaced"] else ("smear_or_glare" if pk else ("low_coverage_bright_road" if len(good)>0 else "no_reliable_line"))
os.makedirs(x.out,exist_ok=True); json.dump(st,open(x.out+"/status.json","w"))
if not st["replaced"]:
    # do not draw new lines; from old lines remove only clearly visible off-road lines and crosswalk vertical bars (teacher: delete only definite false lines, keep undecidable as unverified)
    S0=json.load(open(x.i)); ob=S["objects"]; DD_=DEL|(DEL2 if not snowy else set()); S0["objects"]=[o2 for o2,o in zip(S0["objects"],ob) if id(o) not in DD_]; json.dump(S0,open(x.out+"/scene.json","w")); json.dump(info,open(x.out+"/lanes.json","w")); print("LANE_FIT2",x.key[7:13],"hold",st); raise SystemExit
S["objects"]=keep+new; os.makedirs(x.out,exist_ok=True); json.dump(S,open(x.out+"/scene.json","w")); json.dump(info,open(x.out+"/lanes.json","w"))
print("LANE_FIT2",x.key[7:13],dict(lines=len(good),A=sum(u["tier"]=="A" for u in good),rm=rm,rmx=rmx,unseen=nold,hold=hold,new=len(new),cov=round(ratio,2)),rej,[(u["d"],u["s0"],u["s1"],u["kind"][0],u["tier"],u["h"]) for u in good][:12])
