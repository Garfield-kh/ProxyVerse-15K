

import json,sys,os
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator
K,A,B=sys.argv[1:4];SA=json.load(open(A));SB=json.load(open(B))
cat=lambda o:str(o.get("category")).lower()
def road(S): return [o for o in S["objects"] if cat(o)=="road" and len(o.get("poly") or [])>=3]
def un(L):
    g=[]
    for o in L:
        p=Polygon(np.array(o["poly"],float)[:,:2]);g.append(p if p.is_valid else p.buffer(0))
    return unary_union([q.buffer(.02) for q in g]).buffer(-.02)
ra,rb=road(SA),road(SB);UA,UB=un(ra),un(rb);VA=np.unique(np.vstack([np.array(o["poly"],float)[:,:3] for o in ra]).round(3),axis=0);I=LinearNDInterpolator(VA[:,:2],VA[:,2])
fa=[o for o in rb if str(o["id"]).startswith("e69_fill")];oth=[o for o in rb if not str(o["id"]).startswith("e69_fill")]
Vb=np.vstack([np.array(o["poly"],float)[:,:3] for o in oth]);m=contains_xy(UA.buffer(-.1),Vb[:,0],Vb[:,1]);Vm=Vb[m]
from shapely import STRtree,points as P0
ga=[Polygon(np.array(o["poly"],float)[:,:2]).buffer(0) for o in ra];ta=STRtree(ga);pi,ti=ta.query(P0(Vm[:,:2]),predicate="intersects");best=np.full(len(Vm),np.inf)
QA=[np.array(o["poly"],float)[:,:3] for o in ra]
for t in np.unique(ti):
    q=QA[t];ii=pi[ti==t]
    try: zi=LinearNDInterpolator(q[:,:2],q[:,2])(Vm[ii,:2])
    except Exception: zi=np.full(len(ii),q[:,2].mean())
    zi=np.where(np.isfinite(zi),zi,q[:,2].mean());best[ii]=np.minimum(best[ii],np.abs(Vm[ii,2]-zi))
dz=best[np.isfinite(best)]
r=dict(key=K[7:13],dz99=round(float(np.percentile(dz,99)),3) if len(dz) else 0,dzmax=round(float(dz.max()),3) if len(dz) else 0,tiles=[len(ra),len(rb)],nfill=len(fa))
D=UA.difference(UB);b=D.bounds if not D.is_empty else None
if b:
    gx,gy=np.meshgrid(np.arange(b[0],b[2],1.),np.arange(b[1],b[3],1.));q=np.c_[gx.ravel(),gy.ravel()];q=q[contains_xy(D,q[:,0],q[:,1])]
    tp=[o for o in SB["objects"] if cat(o) in("terrain","sidewalk","curb","ground") and len(o.get("poly") or [])>=3]
    tv=np.vstack([np.array(o["poly"],float)[:,:3] for o in tp]) if tp else np.zeros((0,3));cov=np.zeros(len(q),bool)
    from shapely import STRtree,points as P_
    gg=[Polygon(np.array(o["poly"],float)[:,:2]).buffer(0) for o in tp];t=STRtree(gg);pi,_=t.query(P_(q),predicate="intersects");cov[np.unique(pi)]=True
    d,i=cKDTree(tv[:,:2]).query(q);zo=I(q);dzt=(zo-tv[i,2]);dzt=dzt[np.isfinite(dzt)]
    r.update(shrink=round(D.area),exp_hole=round(1-cov.mean(),3),exp_drop_p95=round(float(np.percentile(dzt,95)),2) if len(dzt) else None)
G=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref/")+K+"/ground.npz"
if fa and os.path.exists(G):
    L=np.load(G)["G"];L=L[::max(1,len(L)//400000)];Vf=np.vstack([np.array(o["poly"],float)[:,:3] for o in fa]);d,i=cKDTree(L[:,:2]).query(Vf[:,:2]);k=d<1;r.update(fill_lidar_p90=round(float(np.percentile(np.abs(Vf[k,2]-L[i[k],2]),90)),2) if k.any() else None)
def mk(S,U):
    M=[Polygon(np.array(o["poly"],float)[:,:2]).buffer(0).representative_point() for o in S["objects"] if cat(o)=="marking" and len(o.get("poly") or [])>=3]
    if not M: return None
    q=np.array([[p.x,p.y] for p in M]);return round(float(contains_xy(U,q[:,0],q[:,1]).mean()),3)
r.update(mark_in=[mk(SA,UA),mk(SB,UB)])
def car(S,U):
    q=[]
    for o in S["objects"]:
        if o.get("kind")=="dynamic" and cat(o) in("car","truck","bus","vehicle","van") and o.get("boxes"): q+= [b["center"][:2] for b in o["boxes"][::5]]
    if not q: return None
    q=np.array(q,float);return round(float(contains_xy(U,q[:,0],q[:,1]).mean()),3)
r.update(car_on=[car(SA,UA),car(SB,UB)]);print(json.dumps(r))
