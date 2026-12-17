#!/usr/bin/env python3
"""m_road_end4.py --key --in --out (candidate, replaces m_road_end3: road tail height uses LiDAR ground).
Derived from m_road_end2 (r39).
r38 problem: at the end there was already a narrow road tail; extending in a new direction created a fake branch; the direction behind the car was not extended.
Change: do both ends. First trace the road-tail centerline along the existing road (widen the road tail by the end road width too), then extrapolate along the road-tail orientation; only use trajectory heading + decaying curvature when there is no road tail.
Does not read gold and ignores segment name. Stop at buildings. Terrain fitting same as r38."""
import argparse,json,math,os
import numpy as np
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely.prepared import prep
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
LEN=float(os.environ.get("RE_LEN",100)); BL=float(os.environ.get("RE_BLEND",10)); SIDE=float(os.environ.get("RE_SIDE",8)); V2R=os.environ.get("RE_ADREF",""); STEP=4.; WMAX=14. ; SLMAX=float(os.environ.get("RE_SLMAX",.1)); TZ=float(os.environ.get("RE_TZ",.6))
S=json.load(open(x.i)); K=x.key; C0=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]]); os.makedirs(x.out,exist_ok=True)
RP=[]; RV=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
        q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); RP.append(g if g.is_valid else g.buffer(0))
        if q.shape[1]>2: RV.append(q[:,:3])
log=dict(ends=[])
def fin():
    json.dump(log,open(x.out+"/road_end_log.json","w")); print("ROAD_END2",K[7:13],log); 
if not RP: log["why"]="noroad"; fin(); raise SystemExit
U=unary_union(RP).buffer(.15); UP=prep(U); RV=np.vstack(RV); RT=cKDTree(RV[:,:2])
B=[]
for o in S["objects"]:
    if "building" in str(o.get("category")).lower() and o.get("poly") and len(o["poly"])>=3:
        g=Polygon(np.asarray(o["poly"],float)[:,:2]); B.append(g if g.is_valid else g.buffer(0))
for o in S["objects"]:   # r41: fences, barriers, and walls also block the road; extension does not pass through
    c=str(o.get("category")).lower(); i=str(o.get("id")).lower()
    if "building" in c or o.get("kind")=="dynamic": continue
    if not (c in("fence","wall","barrier","guardrail") or "barrier" in i or "fence" in i): continue
    pts=[q[:2] for q in (o.get("poly") or [])]
    for p_ in (o.get("parts") or []):   # r43: use part corners; a single center point is not enough for long fences
        if p_.get("center") is None: continue
        c_=np.asarray(p_["center"],float); R_=np.asarray(p_.get("R",np.eye(3)),float); z_=np.asarray(p_.get("size") or [0,0,0],float)/2
        pts+=[list((c_+R_@np.array([sx*z_[0],sy*z_[1],0]))[:2]) for sx in (1,-1) for sy in (1,-1)]
    if pts:
        from shapely.geometry import MultiPoint
        B.append(MultiPoint([tuple(map(float,q)) for q in pts]).convex_hull.buffer(.5))
BU=prep(unary_union(B).buffer(1.)) if B else None
inU=lambda p: UP.contains(Point(float(p[0]),float(p[1])))
inB=lambda p: BU is not None and BU.contains(Point(float(p[0]),float(p[1])))
def section(q,n):
    """Road interval along the normal at q (containing q or closest to q); returns (lo,hi) or None"""
    o0=None
    for o in sorted(np.arange(-4,4.01,.5),key=abs):
        if inU(q+n*o): o0=float(o); break
    if o0 is None: return None
    lo=hi=o0
    while hi-o0<WMAX and inU(q+n*(hi+.25)): hi+=.25
    while o0-lo<WMAX and inU(q+n*(lo-.25)): lo-=.25
    return lo,hi
AD=[0]; MV=[0]; CT=[]
_g=os.path.join(V2R,x.key,"ground.npz"); LT=None
if os.path.exists(_g):
    _G=np.asarray(np.load(_g)["G"],float)[:,:3]; LT=cKDTree(_G[:,:2]); GZ=_G[:,2]
def end(C,tag):
    r=dict(tag=tag); log["ends"].append(r)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=1))]
    if arc[-1]<40: r["why"]="short"; return
    at=lambda s: np.array([np.interp(s,arc,C[:,0]),np.interp(s,arc,C[:,1])])
    L0=arc[-1]; ss=np.arange(L0-40,L0-1,4.); h=[]
    for s in ss:
        d=at(s+2)-at(s-2); h.append(math.atan2(d[1],d[0]))
    h=np.unwrap(h); kap,th0=np.polyfit(ss-L0,h,1); kap=float(np.clip(kap,-1/120,1/120)); th0=float(th0)
    ws=[]
    for s in np.arange(L0-20,L0,2.):
        c=at(s); d=at(s+1)-at(s-1); d/=max(np.linalg.norm(d),1e-6); n=np.array([-d[1],d[0]]); w=[]
        for sg in (1,-1):
            v=0.
            for q in np.arange(0,WMAX+.01,.25):
                if not inU(c+sg*n*q): break
                v=q
            w.append(v)
        ws.append(w)
    wl,wr=np.minimum(np.median(np.array(ws),0),SIDE)
    if wl+wr<3: r["why"]="narrow%.1f"%(wl+wr); return
    r["w"]=[float(wl),float(wr)]
    d0=np.linalg.norm(RV[:,:2]-C[-1,:2],axis=1); z0=float(np.median(RV[d0<10,2])) if (d0<10).sum()>=3 else float(C[-1,2]-1.6)
    i30=np.searchsorted(arc,L0-60); sl=float(np.clip((C[-1,2]-C[i30,2])/max(L0-arc[i30],1),-SLMAX,SLMAX))   # r44: slope from the last 60 m, cap raised to 10%
    # 1) trace the road tail
    p=C[-1,:2].copy(); th=th0; ctr=[p.copy()]; s=0.
    while s<150:
        dv=np.array([math.cos(th),math.sin(th)]); n=np.array([-dv[1],dv[0]]); q=p+STEP*dv; sc=section(q,n)
        if sc is None or sc[1]-sc[0]<1.5: break
        if sc[1]-sc[0]>2.5*max(wl+wr,6.): r["tail_stop"]="junction"; break   # r41: intersection/cross street, do not trace along the cross street
        m_=q+n*(sc[0]+sc[1])/2
        if inB(m_) or inB(m_+n*wl) or inB(m_-n*wr): r["tail_stop"]="bld"; break   # r43: widened edges must not touch blocking objects
        m=q+n*(sc[0]+sc[1])/2; d=m-p; t2=math.atan2(d[1],d[0]); dt=(t2-th+math.pi)%(2*math.pi)-math.pi
        th+=.5*float(np.clip(dt,-.3,.3)); p=p+STEP*np.array([math.cos(th),math.sin(th)]); s+=STEP; ctr.append(p.copy())
    tail=s; r["tail"]=tail
    if tail>=12:
        v=ctr[-1]-ctr[-4]; th=math.atan2(v[1],v[0]); kap=0.
    else: th=th0
    nt=len(ctr)
    # 2) extrapolate
    lim=max(LEN,tail+40); e=0.
    while s<lim:
        k=kap*math.exp(-e/60.); th+=k*STEP; p=p+STEP*np.array([math.cos(th),math.sin(th)]); s+=STEP; e+=STEP
        nn=np.array([-math.sin(th),math.cos(th)])
        if inB(p) or inB(p+nn*wl) or inB(p-nn*wr): r["stop"]="bld"; break
        ctr.append(p.copy())
    ctr=np.array(ctr)
    if len(ctr)<3: r["why"]="blocked"; return
    zz=np.full(len(ctr),np.nan); zt=z0
    for i in range(nt):
        ix=RT.query_ball_point(ctr[i],8.)
        if len(ix)>=3: zt=float(np.median(RV[ix,2]))
        zz[i]=zt
    zz[:nt]=gaussian_filter1d(zz[:nt],2,mode="nearest")
    for i in range(nt,len(ctr)): zz[i]=zz[nt-1]+sl*(i-nt+1)*STEP
    # r47: road-tail and extrapolated height prefer LiDAR ground. The road really goes uphill (40 m +2.8); using only ego slope lowered it by 2.4 m. Where there is no LiDAR, extrapolate by the last LiDAR slope
    if LT is not None:
        zl=np.full(len(ctr),np.nan)
        for i in range(len(ctr)):
            ix=LT.query_ball_point(ctr[i],3.)
            if len(ix)>=5: zl[i]=float(np.median(GZ[ix]))
        ok=np.isfinite(zl); r["lidar_st"]=int(ok.sum()); r["st"]=len(ctr)
        if ok.sum()>=3:
            w=np.where(ok)[0]; zi=np.interp(np.arange(len(ctr)),w,zl[w]); l=w[-1]
            b=w[max(0,len(w)-8)]; s2=float(np.clip((zl[l]-zl[b])/max((l-b)*STEP,1.),-SLMAX,SLMAX)) if l>b else sl
            zi[l+1:]=zl[l]+s2*np.arange(1,len(ctr)-l)*STEP
            zi[:w[0]]=z0+(zi[w[0]]-z0)*np.arange(w[0])/max(w[0],1)
            zz=gaussian_filter1d(zi,1.5,mode="nearest")
        else:
            ref=z0+sl*np.arange(nt)*STEP; zz[:nt]=ref+np.clip(zz[:nt]-ref,-TZ,TZ); zz[nt:]=zz[nt-1]+sl*np.arange(1,len(ctr)-nt+1)*STEP
    T=np.gradient(ctr,axis=0); T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-6); N=np.c_[-T[:,1],T[:,0]]; Lf=ctr+N*wl; Rt=ctr-N*wr
    pv=dict(module="m_road_end4",src="r47")
    for i in range(0,len(ctr)-1,3):
        j=min(i+4,len(ctr)-1); idx=list(range(i,j+1)); ring=[[*Lf[t],float(zz[t])] for t in idx]+[[*Rt[t],float(zz[t])] for t in idx[::-1]]
        S["objects"].append(dict(id=f"re_road_{AD[0]:03d}",category="road",kind="stuff",poly=[[round(float(v),3) for v in q] for q in ring],thickness=.3,provenance=pv)); AD[0]+=1
    r.update(len=float((len(ctr)-1)*STEP),kap=kap,slope=sl); CT.append((ctr,zz,(wl+wr)/2+1.))
end(C0,"fwd"); end(C0[::-1],"back")
for ctr,zz,W in CT:
    ck=cKDTree(ctr)
    for o in S["objects"]:
        cat=str(o.get("category")).lower()
        if cat not in("terrain","road","sidewalk","curb","marking") or not o.get("poly") or str(o.get("id","")).startswith("re_road"): continue
        for q in o["poly"]:
            if len(q)<3: continue
            d,i=ck.query(q[:2])
            if i==0 or d>W+BL: continue
            if cat!="terrain":   # r44: the original road tail must change too, otherwise old road covers new road
                if d<=W and abs(q[2]-zz[i])<3.5:
                    nz=float(zz[i])+dict(road=0.,marking=.02).get(cat,.15)
                    if abs(nz-q[2])>.02: q[2]=nz; MV[0]+=1
                continue
            t=float(zz[i])-.05; al=1. if d<=W else 1-(d-W)/BL; nz=q[2]+(t-q[2])*al
            if abs(nz-q[2])>.02: q[2]=float(nz); MV[0]+=1
log.update(add=AD[0],terrain_moved=MV[0]); json.dump(S,open(x.out+"/scene.json","w")); fin()
