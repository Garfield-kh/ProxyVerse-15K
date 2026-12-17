

import argparse,json,os
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import label as nlabel,distance_transform_edt as edt,gaussian_filter
from scipy.interpolate import LinearNDInterpolator as LI
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy,STRtree,points as _pts
STG=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_staging")
F=lambda k,d:float(os.environ.get(k,d))
FLOOR=F("FD_FLOOR",1);NSUB=int(F("FD_NSUB",3));SM=F("FD_SM",.75);HARD=F("FD_HARD",150);HT=F("FD_HT",60);DCAP=F("FD_DCAP",12);CS=F("FD_CS",16);NMIN=int(F("FD_NMIN",6));Q=F("FD_Q",15);MARGIN=F("FD_MARGIN",3.5);DA=F("FD_DA",30);MINC=int(F("FD_MINC",2));LD=F("FD_LD",600);SL=F("FD_SLOPE",.25);UP=F("FD_UP",.2)
ROADC=("road","sidewalk","curb","marking","parking")
LINEC=("fence","guardrail","wall","hedge")
a=argparse.ArgumentParser();a.add_argument("--key",required=True);a.add_argument("--in",dest="i",required=True);a.add_argument("--out",default="");a.add_argument("--scan",action="store_true");x=a.parse_args()
S=json.load(open(x.i));K=x.key;O=S["objects"];cat=lambda o:str(o.get("category")).lower();LOG=dict(key=K)
def fin(**k):
    LOG.update(k);print("FAR_DROP",json.dumps(LOG))
    if x.out and not x.scan:
        os.makedirs(x.out,exist_ok=True);json.dump(S,open(x.out+"/scene.json","w"));json.dump(LOG,open(x.out+"/far_drop.json","w"),indent=1)
    raise SystemExit
if sum(1 for o in O if cat(o)=="ceiling")>50: fin(skip="tunnel")
T=[o for o in O if cat(o) in("terrain","ground") and o.get("poly") and len(o["poly"])>=3 and not o.get("height")]
if not T: fin(skip="noterrain")
V=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in T])
C=np.array([np.array(f["c2w"])[:3,3] for f in json.load(open(f"{STG}/{K}/materials/cameras.json"))["frames"]]);ck=cKDTree(C[:,:2])
Pt=np.load(f"{STG}/{K}/materials/points.npz")["P"].astype(float);Pt=Pt[np.isfinite(Pt).all(1)]
_I=cKDTree(V[:,:2]).query_ball_point(C[:,:2],8.);_h=np.array([(V[i,2].max()-c[2]) if len(i) else -9. for c,i in zip(C,_I)]);LOG.update(over_cam=round(float((_h>3).mean()),3))
if (_h>3).mean()>=.02: fin(skip="layered")
def tilesurf(polys):

    Q_=[np.asarray(p,float)[:,:3] for p in polys];Gm=[(lambda g:g if g.is_valid else g.buffer(0))(Polygon(q[:,:2])) for q in Q_];tr=STRtree(Gm)
    def f(xy):
        lo_=np.full(len(xy),np.inf);hi_=np.full(len(xy),-np.inf);n_=np.zeros(len(xy),int)
        pi,ti=tr.query(_pts(xy),predicate="intersects");o_=np.argsort(ti,kind="stable");pi=pi[o_];ti=ti[o_];u_,st=np.unique(ti,return_index=True)
        for t,a_ in zip(u_,np.split(pi,st[1:])):
            q=Q_[t]
            try: z=LI(q[:,:2],q[:,2])(xy[a_])
            except Exception: z=np.full(len(a_),q[:,2].mean())
            z=np.where(np.isfinite(z),z,q[:,2].mean());lo_[a_]=np.minimum(lo_[a_],z);hi_[a_]=np.maximum(hi_[a_],z);n_[a_]+=1
        return lo_,hi_,n_
    return f
TO=tilesurf([o["poly"] for o in T])
lo=V[:,:2].min(0)-2*CS;hi=V[:,:2].max(0)+2*CS;W=((hi-lo)/CS).astype(int)+2
def cell(q): return ((q[:,:2]-lo)/CS).astype(int)
gx,gy=np.meshgrid(np.arange(W[0]),np.arange(W[1]),indexing="ij");G=np.c_[gx.ravel(),gy.ravel()]*CS+lo+CS/2;dt=ck.query(G)[0].reshape(W)
ci=cell(Pt);m=(ci>=0).all(1)&(ci[:,0]<W[0])&(ci[:,1]<W[1]);m[m]&=dt[ci[m,0],ci[m,1]]>=DA;Pf=Pt[m];ci=ci[m];tl,th,tn=TO(Pf[:,:2]);multi=(tn>0)&(th-tl>1.);hh=th-Pf[:,2];ok=(tn>0)&~multi;LOG.update(multi_ret=int(multi.sum()))
linA=ci[:,0]*W[1]+ci[:,1];mc=np.bincount(linA[multi],minlength=W[0]*W[1]);ac=np.bincount(linA[tn>0],minlength=W[0]*W[1]);badc=(mc>.1*np.maximum(ac,1)).reshape(W)
sub=((Pf[:,:2]-lo)/2).astype(np.int64);sk=sub[:,0]*100003+sub[:,1];low=ok&(hh>=MARGIN);uq=np.unique(np.c_[linA[low],sk[low]],axis=0);NS=np.bincount(uq[:,0],minlength=W[0]*W[1]).reshape(W) if len(uq) else np.zeros(W,int)
hh=hh[ok];lin=ci[ok,0]*W[1]+ci[ok,1]
o=np.lexsort((-hh,lin));lin=lin[o];hh=hh[o];u,f,c=np.unique(lin,return_index=True,return_counts=True)
HM=np.full(W[0]*W[1],np.inf);k2=c>=2;HM[u[k2]]=hh[f[k2]+1];HM=HM.reshape(W)
ex=np.full(W[0]*W[1],np.nan);k=c>=NMIN;kk=np.maximum(3,(c[k]*Q/100).astype(int))-1;ex[u[k]]=hh[f[k]+kk];ex=ex.reshape(W);NT=np.bincount((cell(V)[:,0]*W[1]+cell(V)[:,1]),minlength=W[0]*W[1]).reshape(W)
pr=np.isfinite(ex)&(ex>=MARGIN)&(dt>=DA)&(NS>=NSUB)&~badc
lab,nl=nlabel(pr,structure=np.ones((3,3)))
if nl:
    sz=np.bincount(lab.ravel());keep=sz>=MINC;keep[0]=False;pr=keep[lab]

Rg=[]
for o in O:
    if cat(o) in ROADC and o.get("poly") and len(o["poly"])>=3:
        g=Polygon(np.asarray(o["poly"],float)[:,:2]);g=g if g.is_valid else g.buffer(0)
        if not g.is_empty: Rg.append(g)
U=unary_union(Rg) if Rg else None
road=contains_xy(U.buffer(CS*.75),G[:,0],G[:,1]).reshape(W) if U is not None else np.zeros(W,bool)
pr&=~road
Bg=[]
for o in O:
    if cat(o)=="building":
        if o.get("poly") and len(o["poly"])>=3:
            g=Polygon(np.asarray(o["poly"],float)[:,:2]);Bg.append(g if g.is_valid else g.buffer(0))
        for p in (o.get("parts") or []):
            if p.get("center") is not None and p.get("size"):
                c_=np.asarray(p["center"],float);h_=np.asarray(p["size"],float)/2;R_=np.asarray(p.get("R") or np.eye(3),float);q=(np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*h_)@R_.T+c_;g=Polygon(q[:,:2]).buffer(0)
                if not g.is_empty: Bg.append(g)
BU=unary_union(Bg) if Bg else None
bpin=contains_xy(BU.buffer(CS*1.5),G[:,0],G[:,1]).reshape(W) if BU is not None else np.zeros(W,bool)
pr&=~bpin
fix0=(np.isfinite(ex)&~pr&(ex<MARGIN))|road|bpin|(dt<DA)
if not pr.any(): fin(moved=0,proof=0,note="no proof cells")

idx=-np.ones(W,int);free=~(pr|fix0);idx[free]=np.arange(free.sum());n=int(free.sum());tgt=np.where(pr,ex-UP,0.);rr=[];cc=[];vv=[];b=np.zeros(n);deg=np.zeros(n)
for dx,dy in((1,0),(-1,0),(0,1),(0,-1)):
    A=np.zeros(W,bool);sa=(slice(max(0,-dx),W[0]-max(0,dx)),slice(max(0,-dy),W[1]-max(0,dy)));sb=(slice(max(0,dx),W[0]-max(0,-dx)),slice(max(0,dy),W[1]-max(0,-dy)))
    ia=idx[sa];ib=idx[sb];m=ia>=0;np.add.at(deg,ia[m],1);mm=m&(ib>=0);rr+=list(ia[mm]);cc+=list(ib[mm]);vv+=[-1.]*int(mm.sum());md=m&(ib<0);np.add.at(b,ia[md],tgt[sb][md])
scr=(CS/LD)**2;Am=coo_matrix((vv+list(deg+scr),(rr+list(range(n)),cc+list(range(n)))),shape=(n,n)).tocsc();D=tgt.copy();D[free]=spsolve(Am,b);D=np.minimum(D,DCAP)*np.clip((HARD-edt(~pr)*CS)/HT,0,1);D=gaussian_filter(D,SM,mode="nearest");D[road|bpin|(dt<DA)]=0
if FLOOR: _f=np.isfinite(HM);LOG.update(floor_cut=int((_f&(D>np.maximum(HM,0)+.05)).sum()));D=np.where(_f,np.minimum(D,np.maximum(HM,0)),D)

for _ in range(int(max(W))):
    Dn=D.copy()
    for dx,dy in((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
        s=np.roll(np.roll(D,dx,0),dy,1)+SL*CS*(2**.5 if dx and dy else 1)
        if dx==1: s[0,:]=1e9
        if dx==-1: s[-1,:]=1e9
        if dy==1: s[:,0]=1e9
        if dy==-1: s[:,-1]=1e9
        Dn=np.minimum(Dn,s)
    if np.abs(Dn-D).max()<1e-3: D=Dn;break
    D=Dn
D=np.clip(D,0,None)
def samp(F_,p):
    i=np.clip((p[:,:2]-lo)/CS-.5,0,np.array(F_.shape)-1.);i0=np.minimum(i.astype(int),np.array(F_.shape)-2);t=i-i0
    return F_[i0[:,0],i0[:,1]]*(1-t[:,0])*(1-t[:,1])+F_[i0[:,0]+1,i0[:,1]]*t[:,0]*(1-t[:,1])+F_[i0[:,0],i0[:,1]+1]*(1-t[:,0])*t[:,1]+F_[i0[:,0]+1,i0[:,1]+1]*t[:,0]*t[:,1]
from shapely import distance as sdist,points as spts
RB=unary_union([g for g in (U,BU) if g is not None]) if (U is not None or BU is not None) else None
def dro(q):

    d=samp(D,q);m=d>.01
    if RB is not None and m.any():
        d=d.copy();d[m]=np.minimum(d[m],SL*np.maximum(sdist(RB,spts(q[m,:2]))-2,0))
    return d
dv=dro(V);_ra=dro(np.c_[G.reshape(W[0],W[1],2)[pr],np.zeros(int(pr.sum()))])/np.maximum(tgt[pr],.01)
LOG.update(reach_p10=round(float(np.percentile(_ra,10)),2),reach_med=round(float(np.median(_ra)),2),reach_lt50=round(float((_ra<.5).mean()),3),proof=int(pr.sum()),pinned=int(fix0.sum()),free=n,Dmax=round(float(D.max()),2),moved=int((dv>.05).sum()),verts=len(V),moved1=int((dv>1).sum()))
if x.scan: fin()
if x.out:
    os.makedirs(x.out,exist_ok=True);np.savez_compressed(x.out+"/D.npz",D=D,lo=lo,CS=CS,ex=ex,pr=pr,fix=fix0)
for o in T:
    q=np.asarray(o["poly"],float);d=dro(q[:,:3])
    for r,v in zip(o["poly"],d): r[2]=float(r[2]-v)
TN=tilesurf([o["poly"] for o in T])
def pbox(p):
    c=np.asarray(p["center"],float);h=np.asarray(p.get("size") or [1,1,1],float)/2;R=np.asarray(p.get("R") or np.eye(3),float)
    cor=np.array([[u,v,w] for u in(-1,1) for v in(-1,1) for w in(-1,1)])*h;return cor@R.T+c
def contact(P_,Bs):

    A=np.vstack(Bs);base=float(A[:,2].min());i=int(np.argmin([b_[:,2].min() for b_ in Bs]));q=Bs[i][Bs[i][:,2]<base+.3]
    if str(P_[i].get("shape"))=="ell": q=np.asarray(P_[i]["center"],float)[None]
    a_,b_,n_=TO(q[:,:2]);c_,d_,m_=TN(q[:,:2]);k=(n_>0)&(m_>0)&(b_-a_<1.)
    if not k.any(): return base,None,None,q
    return base,float(np.median(b_[k])),float(np.median(d_[k])),q[k]
def drop(base,zo,zn):

    return zo-zn if base>=zo else max(0.,base-zn)
nob=[0,0,0,0,0];ROADU=U.buffer(.5) if U is not None else None;rec=[]
for o in O:
    c=cat(o)
    if o.get("kind")=="dynamic" or c in("terrain","ground","road","sidewalk","curb","marking","parking","ceiling","canopy","building"): continue
    ps=[p for p in (o.get("parts") or []) if p.get("center") is not None]
    if not ps: continue
    B=[pbox(p) for p in ps]
    if c in LINEC or any(k_ in c for k_ in LINEC):
        n_=0
        for p,b_ in zip(ps,B):
            base,zo,zn,q=contact([p],[b_])
            if zo is None or zo-zn<.2 or base>zo+1. or (ROADU is not None and contains_xy(ROADU,q[:,0],q[:,1]).mean()>.5): continue
            de=drop(base,zo,zn)
            if de>.05: p["center"][2]-=de;n_+=1
        if n_: nob[2]+=1;rec.append((o["id"],"line_parts",n_))
        continue
    base,zo,zn,q=contact(ps,B)
    if zo is None or zo-zn<.2: continue
    if ROADU is not None and contains_xy(ROADU,q[:,0],q[:,1]).mean()>.5: nob[3]+=1;continue
    if base>zo+1.: nob[4]+=1;continue
    de=drop(base,zo,zn)
    if de>.05:
        for p in ps: p["center"][2]-=de
        for bx in o.get("boxes") or []:
            if isinstance(bx,dict) and bx.get("center") is not None: bx["center"][2]-=de
        if o.get("center") is not None: o["center"][2]-=de
        nob[0]+=1;rec.append((o["id"],"drop",round(de,2)))
LOG.update(obj_drop=nob[0],line=nob[2],on_road=nob[3],overhead=nob[4],rec=rec[:80]);fin()
