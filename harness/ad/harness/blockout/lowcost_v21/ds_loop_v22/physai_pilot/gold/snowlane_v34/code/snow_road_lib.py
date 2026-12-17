

import os,sys
import numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d,binary_closing
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely import contains_xy
CODE=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45")
sys.path.insert(0,CODE)
from r45_common import smooth_ref
DS,DD,DMAX=0.5,0.25,40.0
MED,SIG,GAP=float(os.environ.get("SR_MED","61")),float(os.environ.get("SR_SIG","12")),3.0
BR_R,BR_A,BR_L,BR_D,BR_ANG=2.0,60.0,15.0,float(os.environ.get("SR_BR_D","10")),float(os.environ.get("SR_BR_ANG","35"))

def road_union(objs):
    return unary_union([Polygon(np.array(o["poly"])[:,:2]).buffer(0) for o in objs if o.get("kind")=="stuff" and o.get("category")=="road" and len(o.get("poly") or [])>=3]).buffer(.05).buffer(-.05)

def runs(I,dd,d0):
    n=I.shape[0];L=np.full(n,np.nan);R=np.full(n,np.nan);g=int(GAP/DD)
    for i in range(n):
        row=I[i]
        if not row.any(): continue
        c=d0
        if not row[c]:
            nz=np.where(row)[0];k=nz[np.argmin(np.abs(nz-c))]
            if abs(k-c)*DD>3.0: continue
            c=k
        a=c
        while True:
            k=next((k for k in range(1,g+2) if a-k>=0 and row[a-k]),None)
            if k is None: break
            a-=k
        b=c
        while True:
            k=next((k for k in range(1,g+2) if b+k<len(row) and row[b+k]),None)
            if k is None: break
            b+=k
        R[i]=dd[a];L[i]=dd[b]
    return L,R

def smooth_edge(e,step):
    ok=np.isfinite(e)
    if ok.sum()<3: return e,ok
    ei=np.interp(np.arange(len(e)),np.where(ok)[0],e[ok])
    m=median_filter(ei,size=int(MED/step)|1,mode="nearest")
    return gaussian_filter1d(m,SIG/step,mode="nearest"),ok

def strip_poly(xy,nrm,Ls,Rs,ok):

    idx=np.where(ok)[0];qs=[]
    for a,b in zip(idx[:-1],idx[1:]):
        if b-a>6: continue
        pa,pb=xy[a],xy[b];na,nb=nrm[a],nrm[b]
        q=Polygon([pa+Ls[a]*na,pb+Ls[b]*nb,pb+Rs[b]*nb,pa+Rs[a]*na]).buffer(0)
        if not q.is_empty: qs.append(q)
    return unary_union(qs).buffer(.1).buffer(-.1) if qs else Polygon()

def analyze(U,cams):
    ref=smooth_ref(cams[:,:2],step=DS,sigma_m=15.0,extend_m=80.0)
    xy,nrm=ref["xy"],ref["nrm"];dd=np.arange(-DMAX,DMAX+1e-6,DD)
    step=float(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1))) if len(xy)>1 else DS
    Pg=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:]
    I=contains_xy(U,Pg[...,0],Pg[...,1]);L,R=runs(I,dd,int(DMAX/DD))
    Ls,okL=smooth_edge(L,step);Rs,okR=smooth_edge(R,step);ok=okL&okR

    dc=np.min(np.linalg.norm(xy[:,None,:]-cams[::5,None,:2].transpose(1,0,2),axis=2),axis=1);inr=dc<3.0
    S=strip_poly(xy,nrm,Ls,Rs,ok)
    return dict(xy=xy,nrm=nrm,step=step,L=L,R=R,Ls=Ls,Rs=Rs,ok=ok,inr=inr,strip=S,dd=dd,I=I,ref=ref)

def split_rest(U,S,xy,nrm):

    rest=U.difference(S.buffer(.3))
    core=rest.buffer(-BR_R,join_style="mitre").buffer(BR_R,join_style="mitre")
    br=[]
    for g in getattr(core,"geoms",[core]):
        if g.geom_type!="Polygon" or g.is_empty or g.area<BR_A: continue
        if g.distance(S)>1.5: continue
        mr=g.minimum_rotated_rectangle
        c=np.array(mr.exterior.coords);a=np.linalg.norm(c[1]-c[0]);b=np.linalg.norm(c[2]-c[1])
        if max(a,b)<BR_L: continue
        ex=np.array(g.exterior.coords)
        if max(S.distance(Point(p)) for p in ex[::max(1,len(ex)//60)])<BR_D: continue
        ax=(c[1]-c[0]) if a>=b else (c[2]-c[1]);ax=ax/np.linalg.norm(ax)
        ctr=np.array(g.centroid.coords[0]);i=int(np.argmin(np.linalg.norm(xy-ctr,axis=1)));tan=np.array([-nrm[i,1],nrm[i,0]])
        ang=np.degrees(np.arccos(min(1,abs(float(ax@tan)))))
        if ang<BR_ANG and max(a,b)/max(min(a,b),1e-3)>=1.5: continue
        br.append(g)
    B=unary_union(br) if br else Polygon()
    spill=rest.difference(B.buffer(.3)) if br else rest
    return B,spill,br

def lidar_edges(pts,xy,nrm,step,win=20.0,hop=4.0,db=0.5,dmax=14.0,tstep=None,tabs=None):

    from scipy.spatial import cKDTree
    tstep=float(os.environ.get("SR_TSTEP","0.10")) if tstep is None else tstep
    tabs=float(os.environ.get("SR_TABS","0.30")) if tabs is None else tabs
    q=np.abs(pts[:,:2]-xy.mean(0)).max(1)<1e9
    i=cKDTree(xy).query(pts[:,:2],distance_upper_bound=dmax+2)[1];ok=i<len(xy);P=pts[ok];i=i[ok]
    d=((P[:,:2]-xy[i])*nrm[i]).sum(1);sr=i*step;z=P[:,2];n=len(xy);eL=np.full(n,np.nan);eR=np.full(n,np.nan)
    bins=np.arange(0,dmax+db,db);hopn=max(1,int(hop/step))
    for c in range(0,n,hopn):
        m=np.abs(sr-c*step)<=win/2
        if m.sum()<200: continue

        zc=np.full(n,np.nan);mm=m&(np.abs(d)<1.5)
        if mm.sum()<30: continue
        rows=i[m];rc=i[mm];co=np.polyfit(rc*step,z[mm],1) if len(set(rc))>3 else [0,np.median(z[mm])]
        dz=z[m]-np.polyval(co,rows*step);dm=d[m]
        z0=np.percentile(dz[np.abs(dm)<1.5],10)
        for sgn,E in((1,eL),(-1,eR)):
            prof=[]
            for a,b in zip(bins[:-1],bins[1:]):
                r=dz[(sgn*dm>=a)&(sgn*dm<b)];prof.append(np.percentile(r,10)-z0 if len(r)>=8 else np.nan)
            prof=np.array(prof);e=np.nan;gapn=0
            for j in range(3,len(prof)):
                if np.isnan(prof[j]):
                    gapn+=1
                    if gapn>4: e=bins[j-gapn+1];break
                    continue
                gapn=0;pv=prof[max(0,j-4):j];pv=pv[np.isfinite(pv)];ref=np.median(pv) if len(pv) else 0
                if abs(prof[j]-ref)>tstep or abs(prof[j])>tabs: e=bins[j];break
            if np.isnan(e) and np.isfinite(prof).sum()>=8: e=bins[-1]
            E[c]=sgn*e if np.isfinite(e) else np.nan
    for E in(eL,eR):
        g=np.isfinite(E)
        if g.sum()>=2:E[:]=np.interp(np.arange(n),np.where(g)[0],E[g])
    return eL,eR
