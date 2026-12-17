

import json,sys,os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor as E
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import det_edge as D
from shapely import contains_xy
from r45_common import smooth_ref
def ev(a):
    tag,K,p=a;S=json.load(open(p));U=D.union(S);C=D.cams(K);ref=smooth_ref(C[:,:2],step=D.DS,sigma_m=15.,extend_m=20.);xy,nrm=ref["xy"],ref["nrm"]
    dd=np.arange(-D.DMAX,D.DMAX+1e-6,D.DD);P=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:];I=contains_xy(U,P[...,0],P[...,1]);L,R=D.runs(I,int(D.DMAX/D.DD))
    M=[np.array(o["poly"],float)[:,:2] for o in S["objects"] if str(o.get("category")).lower()=="marking" and len(o.get("poly") or [])>=3]
    r=dict(tag=tag,key=K,ghf=0,gout=0,glen=0)
    if not M: return r
    pts=[]
    for q in M:
        c=q.mean(0);e=np.linalg.norm(q.max(0)-q.min(0))
        if e>=1.2: pts.append(c)
    if not pts: return r
    pts=np.array(pts);t=cKDTree(xy);d0,i=t.query(pts);d=((pts-xy[i])*nrm[i]).sum(1);hf=[];out=glen=0
    for E_,sg in((L,1),(R,-1)):
        g=np.full(len(xy),np.nan)
        for j in np.unique(i):
            m=np.abs(i-j)<=5
            if not np.isfinite(E_[j]): continue
            gp=(E_[j]-d[m])*sg
            gp=gp[(gp<=3)&(gp>=-3)]
            if len(gp): g[j]=gp.min()
        ok=np.isfinite(g)
        if ok.sum()<20: continue
        gi=np.interp(np.arange(len(g)),np.where(ok)[0],g[ok]);h=np.abs(gi-median_filter(gi,size=63,mode="nearest"))[ok];hf.append(h);out+=int((g[ok]<0).sum());glen+=int(ok.sum())
    if hf: r.update(ghf=round(float(np.percentile(np.hstack(hf),90)),2),gout=round(out*D.DS),glen=round(glen*D.DS))
    return r
if __name__=="__main__":
    a=sys.argv[1:];J=[tuple(x.split(":",2)) for x in a[1:]]
    with E(12) as ex: R=list(ex.map(ev,J))
    open(a[0],"w").write("".join(json.dumps(r)+"\n" for r in R))
