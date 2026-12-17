#!/usr/bin/env python3
"""m_road_flat.py --key --in --out (D55, candidate). Goal: flat road surfaces (bumps at the road end in nb9b 19.2 s, n90763 18.1 s).
Rebuild the road height along the whole road: main center line = ego trajectory + extension along road tiles toward both ends. Longitudinal profile with Whittaker smoothing (scale RF_L m),
on trajectory sections the vehicle height is authoritative (the vehicle is on the road), off-trajectory LiDAR is only a weak reference, linear extrapolation where there is no data. Cross slope fitted per station, then smoothed and clamped.
Road vertices move onto the new surface; markings, sidewalks and curbs follow the change; terrain blends over RF_DEC m from the road. Interchanges (difference from the profile > RF_ZT) untouched. Never reads gold scenes, does not use the segment name."""
import argparse,json,os
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d as GF
from scipy import sparse
from scipy.sparse.linalg import spsolve
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
E_=lambda k,d:float(os.environ.get(k,d)); L=E_("RF_L",30.); ZT=E_("RF_ZT",2.5); WL=E_("RF_W",12.); WB=E_("RF_WB",8.); DEC=E_("RF_DEC",15.); WLID=E_("RF_WLID",5.); XMAX=E_("RF_X",.04); ST=2.; ZT2=E_("RF_ZT2",12.)
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); AD=os.environ.get("RE_ADREF",(os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_adref'))
S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); K=x.key[7:13]
def done(**k): print("ROAD_FLAT",K,k); json.dump(S,open(x.out+"/scene.json","w")); raise SystemExit
# cut long markings into pieces: r45_paint lines are hundreds of meters long with sparse vertices; the renderer triangulates polygons, so on curves triangles span outside the road. Once the two road sides differ in height this shows (n020c4 left white band). Cut into RF_MCELL m cells, each follows the road separately
from shapely.geometry import Polygon as _Pg,box as _bx
def _split():
    out=[];ns=0;MC=E_("RF_MCELL",12.)
    RR_=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3]); TR=cKDTree(RR_[:,:2]); RZ=RR_[:,2]
    for o in S["objects"]:
        if str(o.get("category")).lower()!="marking" or not o.get("poly") or len(o["poly"])<12: out.append(o); continue
        q=np.asarray(o["poly"],float)
        if q.shape[1]<3 or np.ptp(q[:,:2],axis=0).max()<2*MC: out.append(o); continue
        g=_Pg(q[:,:2]); g=g if g.is_valid else g.buffer(0); x0,y0,x1,y1=g.bounds; T0=cKDTree(q[:,:2]); j=0
        for gx in np.arange(x0,x1,MC):
            for gy in np.arange(y0,y1,MC):
                h=g.intersection(_bx(gx,gy,gx+MC,gy+MC))
                for p in ([h] if h.geom_type=="Polygon" else [t for t in getattr(h,"geoms",[]) if t.geom_type=="Polygon"]):
                    if p.area<.01: continue
                    cc=np.asarray(p.exterior.coords)[:-1]; zo=q[T0.query(cc)[1],2]; _,ir=TR.query(cc,k=4); zr=RZ[ir]; zz=zr[np.arange(len(cc)),np.abs(zr-zo[:,None]).argmin(1)]+.03; zz=np.where(np.abs(zz-zo)<2.,zz,zo)
                    out.append(dict(o,id=f'{o.get("id")}_p{j}',poly=[[round(float(u),3),round(float(v),3),round(float(t),4)] for (u,v),t in zip(cc,zz)])); j+=1
        ns+=1
    S["objects"]=out; return ns
NSPLIT=_split()
RO=[o for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3]
if not RO: done(why="noroad")
C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]]); P0=np.c_[GF(C[:,0],10,mode="nearest"),GF(C[:,1],10,mode="nearest")]
keep=np.r_[True,np.linalg.norm(np.diff(P0,axis=0),axis=1)>.05]
if keep.sum()<20 or np.linalg.norm(P0[-1]-P0[0])<15: done(why="static")
cen=np.array([np.asarray(o["poly"],float)[:,:2].mean(0) for o in RO]); TCn=cKDTree(cen)
def march(p,d):
    out=[]
    for _ in range(120):
        q=p+d*8; ix=TCn.query_ball_point(q,7.)
        if not ix: break
        m=cen[ix].mean(0); v=m-p; n=np.linalg.norm(v)
        if n<2 or v@d/n<.7: break
        d2=.75*d+.25*v/n; d=d2/np.linalg.norm(d2); p=p+v; out.append(p.copy())
    return out
hd=lambda A,B:(A-B)/max(np.linalg.norm(A-B),1e-6)
fw=march(P0[-1],hd(P0[-1],P0[-30])); bw=march(P0[0],hd(P0[0],P0[29]))
path=np.vstack([np.array(bw[::-1]).reshape(-1,2),P0[keep],np.array(fw).reshape(-1,2)])
path=np.c_[GF(path[:,0],2,mode="nearest"),GF(path[:,1],2,mode="nearest")]; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
ss=np.arange(0,arc[-1],ST); XY=np.c_[np.interp(ss,arc,path[:,0]),np.interp(ss,arc,path[:,1])]; T=cKDTree(XY); n=len(XY)
D=np.gradient(XY,axis=0); D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9; Nn=np.c_[-D[:,1],D[:,0]]
def sl(p):
    d,i=T.query(p); return i,((p-XY[i])*Nn[i]).sum(1),d
# observations: vehicle height (-camera height; the constant offset is set by the road itself); road vertices only set the offset
RVl=[(o,np.asarray(o["poly"],float)) for o in RO]; RV=np.vstack([q[:,:3] for _,q in RVl])
y=np.zeros(n); w=np.zeros(n); i,_,d=sl(C[:,:2]); ego=np.full(n,np.nan); 
for k in np.unique(i): ego[k]=np.median(C[i==k,2])
ei,lat,dr=sl(RV[:,:2]); gi=np.isfinite(ego[ei])&(dr<5); off=float(np.median(RV[gi,2]-ego[ei[gi]])) if gi.sum()>=10 else float(np.median(C[:,2]))*0-1.6
m=np.isfinite(ego); y[m]=ego[m]+off; w[m]=E_('RF_WE',50.)
try:
    G=np.load(f"{AD}/{x.key}/ground.npz")["G"].astype(np.float64); G=G[::max(1,len(G)//300000)]; TG=cKDTree(G[:,:2]); dd,ii=TG.query(XY,k=20,distance_upper_bound=4.)
    for k in range(n):
        v=ii[k][np.isfinite(dd[k])]
        if len(v)>=8:
            lz=float(np.median(G[v,2]))
            if m[k]:
                pass   # trajectory sections trust the vehicle height only: n90763 LiDAR ground jumps 2-4 m within 15 m, n34172 pulled into a slant, camera .9-3 m above the road
            else: y[k]=lz; w[k]=WLID
except FileNotFoundError: pass
D2=sparse.diags([1,-2,1],[0,1,2],shape=(n-2,n)); lam=(L/ST)**4
def fit(w_): return spsolve((sparse.diags(w_+1e-9)+lam*(D2.T@D2)).tocsc(),w_*y)
z=fit(w)
for _ in range(3):   # down-weight LiDAR outliers (trees, slopes)
    r=np.abs(y-z); w2=np.where(m,w,w/(1+(r/2.)**2)); z=fit(w2)
g=np.gradient(z,ST)
# cross slope
c=np.zeros(n); res=RV[:,2]-z[ei]; ok=(np.abs(lat)<8)&(np.abs(res)<1.)&(dr<WL)
for k in range(0,n):
    q=ok&(np.abs(ei-k)<=6)
    if q.sum()>=8 and np.ptp(lat[q])>3: c[k]=np.polyfit(lat[q],res[q],1)[0]
c=np.clip(GF(c,L/ST/2,mode="nearest"),-XMAX,XMAX)
# opposite lanes: road surface more than 7 m from the center line is not necessarily level with the ego lane (n020c4 differs .6-1.2 m across the median). Fit a height offset b(s) per side using LiDAR ground at road vertices, same Whittaker smoothing
bS=[np.zeros(n),np.zeros(n)]; nb=0
if 'TG' in globals():
    fv=np.where((np.abs(lat)>9)&(dr<=WL+WB))[0]
    if len(fv):
        d3,i3=TG.query(RV[fv,:2],k=12,distance_upper_bound=2.); okp=np.isfinite(d3); cnt=okp.sum(1); zz=np.where(okp,G[np.minimum(i3,len(G)-1),2],np.nan)
        g8=cnt>=6; fv=fv[g8]; rr_=np.nanmedian(zz[g8],axis=1)-(z[ei[fv]]+c[ei[fv]]*lat[fv]); gd=np.abs(rr_)<2.5; fv=fv[gd]; rr_=rr_[gd]
        for sd,sg in ((0,-1),(1,1)):
            q=np.sign(lat[fv])==sg; y2=np.zeros(n); w2=np.full(n,.02)
            for k in np.unique(ei[fv[q]]):
                u=q&(np.abs(ei[fv]-k)<=3)
                if u.sum()>=6: y2[k]=np.median(rr_[u]); w2[k]=1.; nb+=1
            bS[sd]=np.clip(spsolve((sparse.diags(w2)+lam*(D2.T@D2)).tocsc(),w2*y2),-2,2)
def surf(i,l): return z[i]+c[i]*l+np.where(l<0,bS[0][i],bS[1][i])*np.clip((np.abs(l)-7)/3,0,1)
# road vertices onto the surface
XYv=[];DZ=[];nv=0;mx=0.;namb=0
for o,q in RVl:
    i,l,d=sl(q[:,:2]); zn=surf(i,l); ctr=q[:,:2].mean(0); dd2,ii2=T.query(ctr,k=min(40,n)); far=np.abs(ii2-ii2[0])*ST>30; amb=bool(far.any() and dd2[far].min()-dd2[0]<2.)
    fit_=(not amb)&(np.median(np.abs(q[:,2]-zn)-np.where(np.isfinite(ego[i]),ZT,ZT2))<0); namb+=amb; wgt=np.clip((WL+WB-np.abs(l))/WB,0,1)*fit_
    for v,zz,wv in zip(o["poly"],zn,wgt):
        if wv>0:
            dz=wv*(zz-v[2]); XYv.append(v[:2]); DZ.append(dz); v[2]=round(float(v[2]+dz),4); nv+=1; mx=max(mx,abs(dz))
        else: XYv.append(v[:2]); DZ.append(0.)
if not XYv: done(why="nov")
XYv=np.array(XYv,float); DZ=np.array(DZ); TV=cKDTree(XYv); ids=set(id(o) for o in RO); nm=nt=0
for o in S["objects"]:
    cat=str(o.get("category")).lower()
    if id(o) in ids or cat not in("marking","sidewalk","curb","terrain") or not o.get("poly"): continue
    q=np.asarray(o["poly"],float)
    if q.shape[1]<3: continue
    d,i=TV.query(q[:,:2],k=4); wi=1/np.maximum(d,.3)**2; dz=(wi*DZ[i]).sum(1)/wi.sum(1); dm=d.min(1)
    f=np.ones(len(q)) if cat!="terrain" else np.clip(1-dm/DEC,0,1)**2*(3-2*np.clip(1-dm/DEC,0,1)) if False else np.clip(1-dm/DEC,0,1)
    if cat!="terrain": f=(dm<6).astype(float)
    if cat=="marking":
        i2,l2,d2=sl(q[:,:2]); zc2=surf(i2,l2); on=(np.abs(l2)<WL+WB)&(np.abs(q[:,2]+dz-zc2)<ZT)&(dm<6)
        rel=float(np.median((q[:,2]+dz-zc2)[on])) if on.any() else -1.
        if on.all() and rel>-.02:
            for v,t in zip(o["poly"],zc2+.03): v[2]=round(float(t),4)
            nm+=1; continue
    if np.abs(f*dz).max()<.005: continue
    for v,t in zip(o["poly"],f*dz): v[2]=round(float(v[2]+t),4)
    nt+=cat=="terrain"; nm+=cat!="terrain"
i0=int(5/ST); dg=np.abs(g[i0:]-g[:-i0]) if n>i0 else np.zeros(1)
done(msplit=NSPLIT,nb=nb,bmax=round(float(max(np.abs(bS[0]).max(),np.abs(bS[1]).max())),2),amb=int(namb),L=L,n=n,len=round(float(ss[-1])),off=round(off,2),moved=nv,maxdz=round(mx,2),gmax=round(float(np.abs(g).max()),3),dg10=round(float(dg.max()),4),marks=nm,ter=nt,fw=len(fw),bw=len(bw))
