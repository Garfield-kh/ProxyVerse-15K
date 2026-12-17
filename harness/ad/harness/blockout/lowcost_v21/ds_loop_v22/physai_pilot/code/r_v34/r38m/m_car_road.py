#!/usr/bin/env python3
"""m_car_road.py --key --in --out (r44, candidate). nb9b: car flies into the sky for 19.9 s; n06e: car goes into the ground.
Dataset vehicle boxes are auto-labeled; far heights are inaccurate (at 178 m a car is 9 m above the road). Take the road surface under each car by xy, place the car bottom on it; the offset is median + smoothing along the trajectory, so it does not jitter.
Only change dynamic car height, not xy. For multi-level roads (bridges), take the layer closest to the car. Does not read gold and ignores segment name."""
import argparse,json,os
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter,gaussian_filter1d
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
VEH=("car","truck","vehicle","bus","van","trailer"); LIFT=.02
S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); T=[];W=[]
for o in S["objects"]:
    c=str(o.get("category")).lower()
    if c in("terrain","ground","road","sidewalk") and o.get("poly") and len(o["poly"])>=3:
        p=np.array([v[:3] for v in o["poly"] if len(v)>=3],float)
        for i in range(1,len(p)-1): T.append(np.stack([p[0],p[i],p[i+1]])); W.append(c=="road")
T=np.array(T); W=np.array(W); R=np.linalg.norm(T[:,:,:2]-T[:,:,:2].mean(1,keepdims=True),axis=2).max(1)
tree=cKDTree(T.mean(1)[:,:2]); RM=float(min(R.max(),60.))+.5
def zs(q):
    i=np.array(tree.query_ball_point(q,RM),int)
    if len(i)==0: return [],[]
    A,B,C=T[i,0],T[i,1],T[i,2]; d=(B[:,1]-C[:,1])*(A[:,0]-C[:,0])+(C[:,0]-B[:,0])*(A[:,1]-C[:,1]); ok=np.abs(d)>1e-9; d=np.where(ok,d,1)
    l1=((B[:,1]-C[:,1])*(q[0]-C[:,0])+(C[:,0]-B[:,0])*(q[1]-C[:,1]))/d; l2=((C[:,1]-A[:,1])*(q[0]-C[:,0])+(A[:,0]-C[:,0])*(q[1]-C[:,1]))/d; l3=1-l1-l2
    m=ok&(l1>=-1e-6)&(l2>=-1e-6)&(l3>=-1e-6); z=l1*A[:,2]+l2*B[:,2]+l3*C[:,2]
    return z[m&W[i]].tolist(),z[m&~W[i]].tolist()
def pick(z,b):
    z=sorted(z); L=[z[0]]
    for v in z[1:]:
        if v-L[-1]>2.5: L.append(v)
        else: L[-1]=v
    return min(L,key=lambda v:abs(v-b))
nt=nb=0; mx=0.; off=0
for o in S["objects"]:
    if o.get("kind")!="dynamic" or str(o.get("category")).lower() not in VEH: continue
    B=o.get("boxes") or []
    if not B: continue
    dz=np.full(len(B),np.nan)
    for j,b in enumerate(B):
        bot=b["center"][2]-b["size"][2]/2; r,g=zs(b["center"][:2]); z=r or g
        if z: dz[j]=pick(z,bot)+LIFT-bot
    k=np.isfinite(dz)
    if k.sum()==0: off+=1; continue
    dz=np.interp(np.arange(len(B)),np.where(k)[0],dz[k])
    if len(B)>=5: dz=gaussian_filter1d(median_filter(dz,5,mode="nearest"),1.5,mode="nearest")
    for b,v in zip(B,dz): b["center"][2]=float(b["center"][2]+v)
    nt+=1; nb+=len(B); mx=max(mx,float(np.abs(dz).max())); o["car_road"]=dict(max_dz=round(float(np.abs(dz).max()),2))
print("CAR_ROAD",x.key[7:13],dict(tracks=nt,boxes=nb,maxdz=round(mx,2),nosurf=off))
json.dump(S,open(x.out+"/scene.json","w"))
