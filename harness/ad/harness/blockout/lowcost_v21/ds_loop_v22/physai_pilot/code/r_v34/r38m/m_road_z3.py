#!/usr/bin/env python3
"""m_road_z3.py --key --in --out (candidate, m_road_z fixes end smoothing. Rough road sections remain: road vertices vary about 2 m over 40 m).
Road follows the car: compute road reference height along the ego trajectory = camera height - camera height above road (segment median), Gaussian low-pass RZ_SIG (default 15 m). Snap road, sidewalk, curb, and marking vertices within RZ_W (default 12 m) of the trajectory to the reference height (keep original small height differences relative to road, cap .25 m); terrain fades from RZ_W to RZ_W+10 m. Does not read gold and ignores segment name. Roads far from the trajectory such as overpasses and ramps are unchanged."""
import argparse,json,os
import numpy as np
from scipy.ndimage import gaussian_filter1d as GF
from scipy.spatial import cKDTree
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
SIG=float(os.environ.get("RZ_SIG",15)); W=float(os.environ.get("RZ_W",12)); BL=10.
S=json.load(open(x.i)); C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]]); arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=1))]
ST=np.arange(0,arc[-1]+1,1.); Z=np.interp(ST,arc,C[:,2]); XY=np.c_[np.interp(ST,arc,C[:,0]),np.interp(ST,arc,C[:,1])]; ck=cKDTree(XY)
RV=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly"):
        q=np.asarray(o["poly"],float)
        if q.ndim==2 and q.shape[1]>=3: RV.append(q[:,:3])
os.makedirs(x.out,exist_ok=True)
if not RV: print("ROAD_Z",x.key[7:13],"noroad"); raise SystemExit
RV=np.vstack(RV); d,i=ck.query(RV[:,:2]); k=d<3
if k.sum()<20: print("ROAD_Z",x.key[7:13],"few"); raise SystemExit
hc=float(np.median(Z[i[k]]-RV[k,2])); _n=int(3*SIG); _sa=(Z[min(30,len(Z)-1)]-Z[0])/max(min(30,len(Z)-1),1); _sb=(Z[-1]-Z[max(len(Z)-31,0)])/max(min(30,len(Z)-1),1)   # r46: extrapolate both ends by slope before smoothing. With mode=nearest, downhill/uphill ends raise/lower the road and create slabs and mounds at the road tail
Zp=np.r_[Z[0]-_sa*np.arange(_n,0,-1),Z,Z[-1]+_sb*np.arange(1,_n+1)]; REF=GF(Zp,SIG,mode="nearest")[_n:_n+len(Z)]-hc
res=RV[k,2]-REF[i[k]]; rough=float(np.percentile(np.abs(res),95)); n=0; mx=0.
for o in S["objects"]:
    cat=str(o.get("category")).lower()
    if cat not in("road","sidewalk","curb","marking","terrain") or not o.get("poly"): continue
    P=np.asarray(o["poly"],float)
    if P.ndim!=2 or P.shape[1]<3: continue
    d,i=ck.query(P[:,:2]); r=REF[i]
    d=np.where((i==0)|(i==len(REF)-1),1e9,d)   # r47: outside the trajectory ends does not count as near-trajectory; otherwise 12 m past the end gets flattened to end height and becomes a slab
    lim=W+BL if cat=="terrain" else W
    if cat=="terrain": al=np.clip((lim-d)/BL,0,1); keep=np.zeros(len(P))-.05
    else:
        al=(d<=W).astype(float); keep=dict(road=0.,marking=.02).get(cat,.15)+np.zeros(len(P))
    nz=P[:,2]+(r+keep-P[:,2])*al
    # too high or too low is not road (under bridge, ramp): leave unchanged if deviation >3 m
    nz=np.where(np.abs(P[:,2]-r)>3.,P[:,2],nz); ch=np.abs(nz-P[:,2])
    if ch.max()>.01:
        for q,v in zip(o["poly"],nz): q[2]=float(v)
        n+=1; mx=max(mx,float(ch.max()))
json.dump(dict(hc=hc,rough95=rough,objs=n,max=mx),open(x.out+"/road_z_log.json","w")); json.dump(S,open(x.out+"/scene.json","w")); print("ROAD_Z",x.key[7:13],"hc %.2f rough95 %.2f objs %d max %.2f"%(hc,rough,n,mx))
