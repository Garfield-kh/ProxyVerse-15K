

import argparse,json,os
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely.prepared import prep
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
GAP=float(os.environ.get("LJ_GAP",40)); S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True)
C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])[:,:2]
Pth=np.c_[gaussian_filter1d(C[:,0],25,mode="nearest"),gaussian_filter1d(C[:,1],25,mode="nearest")]
arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Pth,axis=0),axis=1))]
D=np.gradient(Pth,axis=0); D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9; T=cKDTree(Pth)
RP=[];RV=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
        q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); RP.append(g if g.is_valid else g.buffer(0)); RV.append(q[:,:3])
if not RP: print("LANE_JOIN",x.key[7:13],"noroad"); raise SystemExit
UP=prep(unary_union(RP)); RV=np.vstack(RV); RT=cKDTree(RV[:,:2])
def rz(p):
    d,i=RT.query(p,k=6); i=i[d<6.]
    return float(np.median(RV[i,2])) if len(i)>=2 else None

_d=np.array([(np.linalg.norm(Pth-Pth[i],axis=1)<15)&(np.abs(arc-arc[i])>60) for i in range(0,len(Pth),5)])
if _d.any(): print("LANE_JOIN",x.key[7:13],"selfnear skip"); raise SystemExit
M=[]; lift=0
for o in S["objects"]:
    if o.get("category")!="marking" or not o.get("poly"): continue
    q=[v for v in o["poly"]]; c=np.mean([v[:2] for v in q],0)
    for v in q:
        z=rz(v[:2])
        if len(v)>2 and z is not None and v[2]<z+.03: v[2]=z+.03; lift+=1
    qa=np.asarray([v[:2] for v in q]); ext=np.ptp(qa,axis=0); L=float(np.hypot(*ext))
    i=int(T.query(c)[1]); n=np.array([-D[i,1],D[i,0]]); M.append((float(arc[i]+(c-Pth[i])@D[i]),float((c-Pth[i])@n),L))
M.sort(); tr=[]
for s,u,L in M:
    if L>12 or abs(u)>10: continue
    b=None;bd=1e9
    for t in tr:
        g=s-t[-1][0]
        if g>GAP+20: continue
        d=abs(u-t[-1][1])
        if d<.7+.008*g and d<bd: b=t;bd=d
    (b.append((s,u,L)) if b is not None else tr.append([(s,u,L)]))
add=0; n_tr=0; solid=0; pv=dict(module="m_lane_join",src="r39")
for ti,t in enumerate(tr):
    a_=np.array(t); span=a_[-1,0]-a_[0,0]
    if span<30 or len(t)<5: continue
    n_tr+=1; ss=a_[:,0]; uu=gaussian_filter1d(a_[:,1],1.5,mode="nearest")
    cov=min(1.,a_[:,2].sum()/span); sol=cov>=.6; solid+=sol

    gaps=[(ss[i],ss[i+1]) for i in range(len(ss)-1) if 2.5<ss[i+1]-ss[i]<=GAP]
    for g0,g1 in gaps:
        s=g0+.5
        while s<g1-.5:
            e=min(s+3.,g1-.5)
            pts=[]
            for v in (s,e):
                i=int(np.clip(np.searchsorted(arc,v),0,len(arc)-1)); n=np.array([-D[i,1],D[i,0]]); pts.append(Pth[i]+D[i]*(v-arc[i])+n*float(np.interp(v,ss,uu)))
            zs_=[rz(p) for p in pts]; ok=all(UP.contains(Point(*p)) for p in pts) and None not in zs_
            if ok and np.linalg.norm(pts[1]-pts[0])>.3:
                d=pts[1]-pts[0]; d/=np.linalg.norm(d); w=np.array([-d[1],d[0]])*.075
                z0=zs_[0]+.03; z1=zs_[1]+.03
                S["objects"].append(dict(id=f"lj_{ti}_{add:03d}",category="marking",kind="stuff",poly=[[*(pts[0]+w),z0],[*(pts[1]+w),z1],[*(pts[1]-w),z1],[*(pts[0]-w),z0]],thickness=.03,provenance=pv)); add+=1
            s=e if sol else e+6.
print("LANE_JOIN",x.key[7:13],dict(marks=len(M),tracks=n_tr,solid=int(solid),add=add,lift=lift))
json.dump(S,open(x.out+"/scene.json","w"))
