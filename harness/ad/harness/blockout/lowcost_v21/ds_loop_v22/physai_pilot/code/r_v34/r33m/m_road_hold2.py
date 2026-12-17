

import argparse,json,os
import numpy as np
from shapely.geometry import Polygon,Point,MultiPolygon
from shapely.ops import unary_union
from shapely.prepared import prep
from scipy.ndimage import median_filter,uniform_filter1d as UF
from scipy.spatial import cKDTree
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot"); WMIN=6.; RATIO=.6; RUN=20.; EXT=60.; WMAX=14.; STEP=2.
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",default=""); a.add_argument("--scan",action="store_true"); x=a.parse_args()
S=json.load(open(x.i)); K=x.key; C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])
RP=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
        g=Polygon([(q[0],q[1]) for q in o["poly"]]); RP.append(g if g.is_valid else g.buffer(0))
if not RP: print("ROAD_HOLD",K[7:13],"noroad"); raise SystemExit
U=unary_union(RP).buffer(.15); UP=prep(U)
arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=1))]
ST=np.arange(1.,arc[-1],STEP)
if len(ST)<15: print("ROAD_HOLD",K[7:13],"short"); raise SystemExit
PX=np.c_[np.interp(ST,arc,C[:,0]),np.interp(ST,arc,C[:,1])]; ZC=np.interp(ST,arc,C[:,2])
TG=np.gradient(UF(PX,5,axis=0,mode="nearest"),axis=0); TG/=np.maximum(np.linalg.norm(TG,axis=1,keepdims=True),1e-6); NM=np.c_[-TG[:,1],TG[:,0]]
def side(c,n):
    w=0.
    for q in np.arange(0.,WMAX+.01,.25):
        if not UP.contains(Point(*(c+n*q))): break
        w=q
    return w
L=np.array([side(c,n) for c,n in zip(PX,NM)]); R=np.array([side(c,-n) for c,n in zip(PX,NM)]); W=L+R; ref=float(np.percentile(W,75))
nar=W<min(RATIO*ref,5.); runs=[]; i=0
while i<len(W):
    if nar[i]:
        j=i
        while j+1<len(W) and nar[j+1]: j+=1
        if (j-i+1)*STEP>=RUN: runs.append((i,j))
        i=j+1
    else: i+=1
e=C[-1,:2]; tv=C[-1,:2]-C[max(len(C)-40,0),:2]; tv/=max(np.linalg.norm(tv),1e-6); ahead=0.
for q in np.arange(0.,EXT+.01,1.):
    if not UP.contains(Point(*(e+tv*q))): break
    ahead=q
go=ref>=WMIN and (len(runs)>0 or ahead<10.)
print("ROAD_HOLD",K[7:13],"P75 %.1f runs %s m ahead %.0f go %s"%(ref,[(round(ST[i]),round(ST[j])) for i,j in runs],ahead,go))
if x.scan: raise SystemExit
os.makedirs(x.out,exist_ok=True); log=dict(ref=ref,runs=[(float(ST[i]),float(ST[j])) for i,j in runs],ahead=float(ahead),go=bool(go),add=0)
if not go: json.dump(log,open(x.out+"/road_hold_log.json","w")); raise SystemExit
d=np.load(f"{PP}/a6/pts/{K}.npz"); XA=d["X"].astype(float); LA=d["L"]
RX=XA[(LA==0)&(XA[:,2]<C[:,2].max()+6)&(XA[:,2]>C[:,2].min()-8)]; rxk=cKDTree(RX[:,:2]) if len(RX) else None
VB=[]
for o in S["objects"]:
    if o.get("kind")!="dynamic" or str(o.get("category")).lower() not in("car","vehicle","truck","bus") or not o.get("boxes"): continue
    b=np.array([q["center"] for q in o["boxes"]],float)
    if np.linalg.norm(b[-1,:2]-b[0,:2])<3.: continue
    hw=float(np.median([min(q["size"][:2]) for q in o["boxes"]]))/2; VB+= [[*q,hw] for q in b]
VB=np.array(VB,float) if VB else np.zeros((0,4)); RSUP=4.
def ev(c,tg,lo,hi,a0,a1,zr=None):

    nn=np.array([-tg[1],tg[0]]); m=(a0+a1)/2; q=c+tg*m; r=float(np.hypot((a1-a0)/2,max(abs(lo),abs(hi))))+.5
    ii=rxk.query_ball_point(q,r) if rxk is not None else []
    P_=RX[ii]; D=P_[:,:2]-c; s_=D@tg; l_=D@nn; k=(s_>=a0)&(s_<a1)&(l_>=lo)&(l_<=hi)
    if zr is not None: k&=np.abs(P_[:,2]-zr)<2.
    if len(VB):
        D2=VB[:,:2]-c; s2=D2@tg; l2=D2@nn; k2=(s2>=a0)&(s2<a1)&(l2>=lo)&(l2<=hi)
        if zr is not None: k2&=np.abs(VB[:,2]-1.-zr)<2.5
        vl=l2[k2]; vh=VB[k2,3]
    else: vl=vh=np.zeros(0)
    return l_[k],P_[k,2],vl,vh
ok=~nar
for i,j in runs: ok[i:j+1]=False
def hold(v):
    r=v.copy(); idx=np.where(ok)[0]
    if not len(idx): return r
    for i,j in runs:
        for k in range(i,j+1): r[k]=max(v[k],v[idx[np.argmin(np.abs(idx-k))]])
    return r
Lh=hold(L); Rh=hold(R); adj=Lh+Rh; sup=dict(st=0,laser=0,veh=0,none=0)
def ext(pl,vl,vh,npt):

    a=b=None
    if len(pl)>=npt: a,b=float(np.percentile(pl,95)),float(np.percentile(pl,5))
    if len(vl):
        va,vb=float((vl+vh).max())+.5,float((vl-vh).min())-.5; a=va if a is None else max(a,va); b=vb if b is None else min(b,vb)
    return a,b
for i,j in runs:
    for k in range(i,j+1):
        pl,_,vl,vh=ev(PX[k],TG[k],-WMAX,WMAX,-3.,3.,ZC[k]-1.6); a,b=ext(pl,vl,vh,8); sup["st"]+=1; sup["laser"]+=int(len(pl)>=8); sup["veh"]+=int(len(vl)>0)
        if a is None: sup["none"]+=1; Lh[k]=L[k]; Rh[k]=R[k]; continue
        eL=max(a,L[k]); eR=max(-b,R[k]); Wm=max(adj[k],ref,L[k]+R[k])
        if eL+eR>Wm:
            o=(eL-eR)/2; eL=max(o+Wm/2,L[k]); eR=max(Wm-eL,R[k]); eL=Wm-eR if eL+eR>Wm else eL
        Lh[k]=eL; Rh[k]=eR
log["hold_support"]=sup
Lh=np.maximum(UF(median_filter(Lh,11,mode="nearest"),9,mode="nearest"),L); Rh=np.maximum(UF(median_filter(Rh,11,mode="nearest"),9,mode="nearest"),R)
BP=[]
for o in S["objects"]:
    c=str(o.get("category")).lower()
    if not any(t in c for t in("building","wall","bridge")) or o.get("kind")=="dynamic": continue
    for p in o.get("parts") or []:
        if p.get("size") is None or p.get("center") is None: continue
        cc=np.asarray(p["center"],float); h=np.asarray(p["size"],float)/2; Rm=np.asarray(p.get("R") or np.eye(3),float)
        if cc[2]-h[2]>C[:,2].max()+1: continue
        BP.append(Polygon([cc[:2]+Rm[:2,0]*u*h[0]+Rm[:2,1]*v*h[1] for u,v in ((1,1),(1,-1),(-1,-1),(-1,1))]).buffer(.4))
    if o.get("poly") and "building" in c:
        q=Polygon([(p[0],p[1]) for p in o["poly"]]); BP.append((q if q.is_valid else q.buffer(0)).buffer(.4))
BU=prep(unary_union(BP)) if BP else None
def cap(c,n,w,w0):
    if BU is None: return w
    for q in np.arange(w0,w+.01,.5):
        if BU.contains(Point(*(c+n*q))): return max(q-.5,w0)
    return w
X=XA[(XA[:,2]<C[:,2].max()+6)&(XA[:,2]>C[:,2].min()-8)]; zk=cKDTree(X[::3,:2]); XZ=X[::3,2]
TV=[np.asarray(o["poly"],float) for o in S["objects"] if str(o.get("category")).lower()=="terrain" and o.get("poly")]
TV=np.vstack([q[:,:3] for q in TV if q.ndim==2 and q.shape[1]>=3]) if TV else None; tk=cKDTree(TV[:,:2]) if TV is not None else None
RV=np.array([q[:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") for q in o["poly"] if len(q)>2],float); rk=cKDTree(RV[:,:2])
def gz(p,zr):
    z=zr; ii=zk.query_ball_point(p,1.2)
    if len(ii)>=4:
        v=np.sort(XZ[ii]); v=v[v>zr-1.2]
        if len(v)>=2: z=float(np.median(v[:max(len(v)//2,2)]))
    if tk is not None:
        ii=tk.query_ball_point(p,2.5)
        if ii:
            t=TV[ii,2]; t=t[np.abs(t-z)<1.]
            if len(t): z=max(z,float(t.max()))
    return z
def zroad(p,z0):
    d_,i_=rk.query(np.asarray(p[:2],float)); return float(RV[i_,2])+.01 if d_<3. else z0
add=[]; new=[]
def quad(ps,zz,tag):
    g=Polygon([(p[0],p[1]) for p in ps])
    if not g.is_valid or g.area<.3: return
    add.append(dict(id=f"r32_rhold_{len(add)}",category="road",kind="stuff",poly=[[float(p[0]),float(p[1]),float(z)+.03] for p,z in zip(ps,zz)],thickness=.15,provenance=dict(module="m_road_hold",note=tag))); new.append(g)
ZG=ZC-1.6
for i in range(len(ST)-1):
    j=i+1
    for sg,w0,w1 in ((1,L,Lh),(-1,R,Rh)):
        a0=cap(PX[i],sg*NM[i],w1[i],w0[i]); b0=cap(PX[j],sg*NM[j],w1[j],w0[j])
        if a0<=w0[i]+.3 and b0<=w0[j]+.3: continue
        ps=[PX[i]+sg*NM[i]*w0[i],PX[j]+sg*NM[j]*w0[j],PX[j]+sg*NM[j]*b0,PX[i]+sg*NM[i]*a0]
        zz=[zroad(ps[0],ZG[i])-.03,zroad(ps[1],ZG[j])-.03,gz(ps[2],ZG[j]),gz(ps[3],ZG[i])]; quad(ps,zz,"width hold from nearest normal station; no gold")
if ahead<10.:

    BIN=4.; LOOK=16.; WFLOOR=6.; lw=max(float(np.median(Lh[-8:])),1.5); rw=max(float(np.median(Rh[-8:])),1.5); aw=min(max(lw+rw,ref),2*WMAX); hl,hr=lw,rw
    h=tv.copy(); c=e+tv*ahead; zc=float(C[-1,2]-1.6); s=ahead; miss=0; secs=[(c.copy(),h.copy(),lw,rw,zc)]; cells=[]
    while s<EXT*2:
        n_=np.array([-h[1],h[0]]); ms=[]; ws=[]; bs=[]
        for b0 in np.arange(0.,LOOK,BIN):
            pl,pz,vl,vh=ev(c,h,-aw/2-6.,aw/2+6.,b0,b0+BIN,zc); a,b=ext(pl,vl,vh,15)
            if b0==0.: npt,nv,pz0,a0,b0_=len(pl),len(vl),pz,a,b
            if a is not None: ms.append((a+b)/2); bs.append(b0+BIN/2); ws.append(min(len(pl),200)+200*len(vl))
        s+=BIN
        if a0 is None:
            miss+=1; cells.append(dict(s=round(s-ahead,1),src="none",n=int(npt),v=int(nv)))
            if miss>=2: break
            c=c+h*BIN; continue
        miss=0; src="laser" if npt>=15 and nv==0 else ("laser+veh" if npt>=15 else "veh")
        if len(ms)>=2: sl,it=np.polyfit(bs,ms,1,w=np.sqrt(ws))
        else: sl,it=0.,ms[0]
        ang=float(np.clip(np.arctan(sl),-.1,.1)); dl=float(np.clip((it+sl*BIN)*.5,-1.,1.)); ca,sa=np.cos(ang),np.sin(ang)
        c=c+h*BIN+n_*dl; h=np.array([ca*h[0]-sa*h[1],sa*h[0]+ca*h[1]])
        if npt>=4: zc=float(np.median(pz0))
        wt=float(np.clip(a0-b0_,WFLOOR,aw)) if aw>WFLOOR else aw; hl=hl+float(np.clip(wt/2-hl,-1.5,1.5)); hr=hr+float(np.clip(wt/2-hr,-1.5,1.5))
        if BU is not None and BU.contains(Point(*c)): cells.append(dict(s=round(s-ahead,1),src="bld_stop")); break
        secs.append((c.copy(),h.copy(),hl,hr,zc)); cells.append(dict(s=round(s-ahead,1),src=src,n=int(npt),v=int(nv),dl=round(dl,2),ang=round(ang,3),w=round(hl+hr,1)))
    if len(secs)>=5:
        A_=np.array([[*q[0],q[2],q[3],q[4]] for q in secs]); B_=UF(A_,5,axis=0,mode="nearest"); B_[0]=A_[0]; T_=np.gradient(B_[:,:2],axis=0); T_/=np.maximum(np.linalg.norm(T_,axis=1,keepdims=True),1e-6)
        secs=[(B_[i,:2].copy(),T_[i].copy(),B_[i,2],B_[i,3],B_[i,4]) for i in range(len(B_))]
    if len(secs)==1:
        c2=c0=secs[0][0]+tv*8.; secs.append((c0,tv.copy(),lw,rw,secs[0][4])); cells.append(dict(s=8.,src="short_no_evidence"))
    for (c0,h0,l0,r0,z0),(c1,h1,l1,r1,z1) in zip(secs[:-1],secs[1:]):
        n0=np.array([-h0[1],h0[0]]); n1=np.array([-h1[1],h1[0]]); ps=[c0+n0*l0,c0-n0*r0,c1-n1*r1,c1+n1*l1]
        if all(UP.contains(Point(*p)) for p in ps): continue
        zz=[gz(ps[0],z0),gz(ps[1],z0),gz(ps[2],z1),gz(ps[3],z1)]; quad(ps,zz,"road end tracked by lidar road points/vehicle flow; no gold")
    log.update(end_cells=cells,end_len=float(np.linalg.norm(secs[-1][0]-secs[0][0])))
log["add"]=len(add)
if not add: json.dump(log,open(x.out+"/road_hold_log.json","w")); raise SystemExit
NU=unary_union(new); NP=prep(NU); keep=[]; nc=ns=0
for o in S["objects"]:
    c=str(o.get("category")).lower()
    if c in("curb","sidewalk") and o.get("poly") and len(o["poly"])>=3:
        q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); g=g if g.is_valid else g.buffer(0)
        if NP.intersects(g):
            if c=="curb" or NP.contains(g): nc+=1; continue
            r=g.difference(NU)
            if r.is_empty: ns+=1; continue
            if isinstance(r,MultiPolygon): r=max(r.geoms,key=lambda t:t.area)
            if r.area<.5: ns+=1; continue
            zk2=cKDTree(q[:,:2]); o["poly"]=[[float(u),float(v),float(q[zk2.query((u,v))[1],2])] for u,v in list(r.exterior.coords)[:-1]]; ns+=1
    keep.append(o)
S["objects"]=keep+add; log.update(curb=nc,side=ns); json.dump(log,open(x.out+"/road_hold_log.json","w")); json.dump(S,open(x.out+"/scene.json","w"))
print("ROAD_HOLD add",len(add),"curb",nc,"side",ns)
