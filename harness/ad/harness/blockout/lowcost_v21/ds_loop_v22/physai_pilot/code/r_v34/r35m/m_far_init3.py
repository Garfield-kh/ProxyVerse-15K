#!/usr/bin/env python3
"""m_far_init.py --key --in --out [--scan] (r34, candidate, not in the default chain. Defect class: far dirt mounds, general).
Root cause (measured in r34): init_scene far terrain has no bowl (n1e91 80-200 m median -1.7) and gold uses the same surface. The far apron of m_gr5_rebuild_ds pins sparse "ground-class" LiDAR (beyond 80 m n1e91 has only 2 points, mostly mislabeled far buildings/trees) as known points via node_median(X), and membrane harmonic extrapolation then grows a +6~+10 m bowl.
Fix (never reads gold, does not use the segment name): where there is no LiDAR the height returns to the init_scene surface (up or down; real far hills in init are kept). Evidence = P10 of ground-class + unlabeled points on a 4 m grid, >= 6 points per cell, Gaussian-normalized weight w; target = w*LiDAR + (1-w)*init; faded in over trajectory distance DA..DB. Outside the init surface nothing changes. Static objects move with the ground."""
import argparse,json,os
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); CS=4.; DA=float(os.environ.get("FG_DA",30)); DB=float(os.environ.get("FG_DB",50)); EPS=float(os.environ.get("FG_EPS",.02)); SIG=3.; GL=(0,1,3,9,13,255)
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",default=""); a.add_argument("--scan",action="store_true"); x=a.parse_args()
S=json.load(open(x.i)); K=x.key; C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]]); ck=cKDTree(C[:,:2])
T=[o for o in S["objects"] if str(o.get("category")).lower()=="terrain" and o.get("poly")]
if not T: print("FAR_INIT",K[7:13],"noterrain"); raise SystemExit
V=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in T])
lo=np.minimum(V[:,:2].min(0),C[:,:2].min(0))-40; hi=np.maximum(V[:,:2].max(0),C[:,:2].max(0))+40; W=((hi-lo)/CS).astype(int)+2
d=np.load(f"{PP}/a6/pts/{K}.npz"); X=d["X"].astype(float); m=np.isin(d["L"],GL); X=X[m]
xi=((X[:,:2]-lo)/CS).astype(int); m=(xi>=0).all(1)&(xi[:,0]<W[0])&(xi[:,1]<W[1]); xi=xi[m]; xz=X[m,2]; o_=np.argsort(xz); lin=xi[o_,0]*W[1]+xi[o_,1]; zs=xz[o_]
s_=np.argsort(lin,kind="stable"); lin=lin[s_]; zs=zs[s_]; u,first,cnt=np.unique(lin,return_index=True,return_counts=True)
gx,gy=np.meshgrid(np.arange(W[0]),np.arange(W[1]),indexing="ij"); G=np.c_[gx.ravel(),gy.ravel()]*CS+lo+CS/2; dd,ii=ck.query(G); ref=(C[ii,2]-1.6).reshape(W); dd=dd.reshape(W)
O=np.zeros(W[0]*W[1]); Wt=np.zeros(W[0]*W[1]); k=cnt>=6; O[u[k]]=zs[first[k]+(cnt[k]*.1).astype(int)]; Wt[u[k]]=1; O=(O.reshape(W)-ref)*Wt.reshape(W); Wt=Wt.reshape(W)
num=gaussian_filter(O,SIG); den=gaussian_filter(Wt,SIG); OF=num/(den+EPS); LZ=ref+OF+.2; WL=np.clip(den/.25,0,1)
from scipy.interpolate import LinearNDInterpolator
I=json.load(open(f"{PP}/{K}/init_scene.json")); IV=[]
for o in I["objects"]:
    if str(o.get("category")).lower() in("terrain","ground","road","sidewalk") and o.get("poly") and not o.get("height") and o.get("kind")=="stuff":
        q=np.asarray(o["poly"],float)
        if q.ndim==2 and q.shape[1]>=3: IV.append(q[:,:3])
IV=np.vstack(IV); ij=np.floor(IV[:,:2]/8.).astype(np.int64); kk=ij[:,0]*1000003+ij[:,1]; oo=np.argsort(kk); kk=kk[oo]; zz=IV[oo,2]; xy=IV[oo,:2]; uu,ss=np.unique(kk,return_index=True)
med=np.array([np.median(a) for a in np.split(zz,ss[1:])]); cxy=np.array([a.mean(0) for a in np.split(xy,ss[1:])])
IZ=LinearNDInterpolator(cxy,med)(G).reshape(W); HAS=np.isfinite(IZ); IZ=gaussian_filter(np.where(HAS,IZ,0.),1.5)/(gaussian_filter(HAS.astype(float),1.5)+1e-6)
from scipy.ndimage import distance_transform_edt as _edt
_ii=_edt(~HAS,return_distances=False,return_indices=True); IZ=IZ[_ii[0],_ii[1]]   # r37: where init has no coverage take the nearest init value, do not keep the old bowl (otherwise the boundary becomes a striped wall)
TG=WL*LZ+(1-WL)*IZ
def samp(F,p):
    i=np.clip(((p[:,:2]-lo)/CS-.5),0,None); i0=np.minimum(i.astype(int),np.array(F.shape)-2); t=i-i0
    return F[i0[:,0],i0[:,1]]*(1-t[:,0])*(1-t[:,1])+F[i0[:,0]+1,i0[:,1]]*t[:,0]*(1-t[:,1])+F[i0[:,0],i0[:,1]+1]*(1-t[:,0])*t[:,1]+F[i0[:,0]+1,i0[:,1]+1]*t[:,0]*t[:,1]
def newz(p):
    z=p[:,2]; dv=ck.query(p[:,:2])[0]; al=np.clip((dv-DA)/(DB-DA),0,1); t=samp(TG,p); return np.where(np.isfinite(t),z+(t-z)*al,z),dv
zn,dv=newz(V); dz=V[:,2]-zn; far=dv>=DB; adz=np.abs(dz)
print("FAR_INIT",K[7:13],"verts",len(V),"far",int(far.sum()),"moved>.3",int((adz>.3).sum()),"moved>1",int((adz>1).sum()),"p95 %.2f max %.2f down %.2f up %.2f"%(np.percentile(adz,95),adz.max(),dz.max(),-dz.min()))
log=dict(verts=len(V),far=int(far.sum()),moved=int((adz>.3).sum()),dzmax=float(adz.max()))
if x.scan: raise SystemExit
os.makedirs(x.out,exist_ok=True)
if log["moved"]==0: json.dump(log,open(x.out+"/far_init_log.json","w")); raise SystemExit
for o in T:
    q=np.asarray(o["poly"],float); z,_=newz(q[:,:3]); 
    for r,v in zip(o["poly"],z): r[2]=float(v)
# objects follow the ground: ground drop at the bottom position
nob=0
for o in S["objects"]:
    if o.get("kind")=="dynamic" or str(o.get("category")).lower() in("terrain","road","sidewalk","curb","marking"): continue
    ps=o.get("parts") or []; cc=[p["center"] for p in ps if p.get("center") is not None]
    if o.get("poly"): cc+= [q[:3] for q in o["poly"] if len(q)>2]
    if o.get("center") is not None: cc.append(o["center"])
    if not cc: continue
    c=np.asarray(cc,float).mean(0)[None]; c2=c.copy(); c2[0,2]=1e6; zz,dv1=newz(np.r_[c2]); t=float(zz[0])
    # estimate the old ground there from the original terrain: nearest terrain vertex
    if "VK" not in globals(): VK=cKDTree(V[:,:2])
    P2=np.asarray(cc,float)[:,:2]; rad=float(np.linalg.norm(P2-c[0,:2],axis=1).max())+4.
    idx=VK.query_ball_point(c[0,:2],rad)
    de=float(dz[idx].max()) if idx else float(dz[VK.query(c[0,:2])[1]])   # r35: drop to the lowest point under the foot, no floating
    if abs(de)<.2: continue
    for p in ps:
        if p.get("center") is not None: p["center"][2]-=de
    if o.get("poly"):
        for q in o["poly"]:
            if len(q)>2: q[2]-=de
    if o.get("center") is not None: o["center"][2]-=de
    nob+=1
log["obj_moved"]=nob; json.dump(log,open(x.out+"/far_init_log.json","w")); json.dump(S,open(x.out+"/scene.json","w")); print("FAR_INIT obj",nob)
