

import json,sys,numpy as np
from scipy.ndimage import gaussian_filter1d as GF
from scipy.interpolate import LinearNDInterpolator as LI
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely import STRtree,points as PT
K,A,B=sys.argv[1:4]
def load(p):
    S=json.load(open(p));Z=[np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and len(o.get("poly") or [])>=3];return S,Z,[(lambda g:g if g.is_valid else g.buffer(0))(Polygon(q[:,:2])) for q in Z]
SA,ZA,TA=load(A);SB,ZB,TB=load(B);C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in SA["frames"]])
P0=np.c_[GF(C[:,0],10,mode="nearest"),GF(C[:,1],10,mode="nearest")];cen=np.array([z[:,:2].mean(0) for z in ZA]);TC=cKDTree(cen)
def march(p,d):
    o=[]
    for _ in range(40):
        ix=TC.query_ball_point(p+d*8,7.)
        if not ix: break
        m=cen[ix].mean(0);v=m-p;n=np.linalg.norm(v)
        if n<2 or v@d/n<.7: break
        d=.75*d+.25*v/n;d/=np.linalg.norm(d);p=m;o.append(p.copy())
    return o
h=lambda a,b:(a-b)/max(np.linalg.norm(a-b),1e-6);fw=march(P0[-1],h(P0[-1],P0[-30]));path=np.vstack([P0,np.array(fw).reshape(-1,2)]);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))];ss=np.arange(0,arc[-1],2.);XY=np.c_[np.interp(ss,arc,path[:,0]),np.interp(ss,arc,path[:,1])];nego=int(np.searchsorted(ss,arc[len(P0)-1]))
def zs(Z,T):
    t=STRtree(T);pi,ti=t.query(PT(XY),predicate="intersects");z=np.full(len(XY),-1e9)
    for a,b in zip(pi,ti):
        q=Z[b]
        try: v=float(LI(q[:,:2],q[:,2])(XY[a])[0])
        except Exception: v=np.nan
        if not np.isfinite(v): v=float(q[:,2].mean())
        z[a]=max(z[a],v)
    z[z<-1e8]=np.nan;return z
za,zb=zs(ZA,TA),zs(ZB,TB);both=np.isfinite(za)&np.isfinite(zb);d=np.abs(za-zb)[both]
def bump(z):
    ok=np.isfinite(z)
    if ok.sum()<20: return None
    zi=np.interp(ss,ss[ok],z[ok]);return round(max(float(np.abs(zi[i:i+15]-np.polyval(np.polyfit(ss[i:i+15],zi[i:i+15],1),ss[i:i+15])).max()) for i in range(0,len(zi)-15)),2)
w=int(np.argmax(np.where(both,np.abs(za-zb),-1)))
print(json.dumps(dict(k=K[7:13],n=len(ss),dzp99=round(float(np.percentile(d,99)),3),dzmax=round(float(d.max()),3),at=round(float(ss[w])),ego_m=round(float(ss[min(nego,len(ss)-1)])),bumpA=bump(za),bumpB=bump(zb),lost=int((np.isfinite(za)&~np.isfinite(zb)).sum()),lost_ego=int((np.isfinite(za)&~np.isfinite(zb))[:nego].sum()),gained=int((~np.isfinite(za)&np.isfinite(zb)).sum()))))
