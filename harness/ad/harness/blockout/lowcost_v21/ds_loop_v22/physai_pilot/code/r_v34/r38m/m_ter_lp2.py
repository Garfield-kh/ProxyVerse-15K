

import argparse,json,os
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates,distance_transform_edt
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
R0=float(os.environ.get("TL_R0",20)); R1=float(os.environ.get("TL_R1",35)); SIG=float(os.environ.get("TL_SIG",8)); G=2.; RB=float(os.environ.get("TL_RB",5))
S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])[:,:2]
TO=[o for o in S["objects"] if str(o.get("category")).lower()=="terrain" and o.get("poly")]
V=np.array([v[:3] for o in TO for v in o["poly"] if len(v)>=3],float)
if len(V)<16: print("TER_LP",x.key[7:13],"noterrain"); raise SystemExit
x0,y0=V[:,:2].min(0)-G; nx,ny=(np.ptp(V[:,:2],axis=0)/G).astype(int)+4
ix=((V[:,0]-x0)/G).astype(int); iy=((V[:,1]-y0)/G).astype(int)
o_=np.lexsort((V[:,2],iy*nx+ix)); key=(iy*nx+ix)[o_]; st=np.r_[0,np.where(np.diff(key))[0]+1]; en=np.r_[st[1:],len(key)]
med=V[o_,2][(st+en)//2]; Z=np.zeros(ny*nx); W=np.zeros(ny*nx); Z[key[st]]=med; W[key[st]]=1; Z=Z.reshape(ny,nx); W=W.reshape(ny,nx)
s=SIG/G; Zs=gaussian_filter(Z*W,s,mode="nearest")/np.maximum(gaussian_filter(W,s,mode="nearest"),1e-3)
B=[]
for o in S["objects"]:
    if "building" in str(o.get("category")).lower() and o.get("poly") and len(o["poly"])>=3:
        g=Polygon(np.asarray(o["poly"],float)[:,:2]); B.append(g if g.is_valid else g.buffer(0))
BU=unary_union(B).buffer(3.) if B else None
RPg=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
        g=Polygon(np.asarray(o["poly"],float)[:,:2]); RPg.append(g if g.is_valid else g.buffer(0))
RU=unary_union(RPg).buffer(RB) if RPg else None
T=cKDTree(C); moved=0; mx=0.; n=0
for o in TO:
    q=np.asarray([v[:2] for v in o["poly"]],float); d=T.query(q)[0]; al=np.clip((d-R0)/(R1-R0),0,1)
    if al.max()<=0: continue
    if BU is not None: al=np.where(contains_xy(BU,q[:,0],q[:,1]),0,al)
    if RU is not None: al=np.where(contains_xy(RU,q[:,0],q[:,1]),0,al)
    zs=map_coordinates(Zs,[(q[:,1]-y0)/G-.5,(q[:,0]-x0)/G-.5],order=1,mode="nearest")
    for v,a_,z in zip(o["poly"],al,zs):
        if len(v)<3 or a_<=0: continue
        dz=(z-v[2])*a_; n+=1
        if abs(dz)>.03: v[2]=float(v[2]+dz); moved+=1; mx=max(mx,abs(float(dz)))
V2=np.array([v[:3] for o in TO for v in o["poly"] if len(v)>=3],float); TV=cKDTree(V[:,:2]); sh=0
for o in S["objects"]:
    c=str(o.get("category")).lower()
    if c in("terrain","ground","road","sidewalk","curb","marking") or "building" in c or o.get("kind")=="dynamic": continue
    ps=o.get("parts") or []; cc=[p["center"][:2] for p in ps if p.get("center") is not None]
    if o.get("poly"): cc+=[q[:2] for q in o["poly"]]
    if o.get("center") is not None: cc.append(o["center"][:2])
    if not cc: continue
    dd,ii=TV.query(np.mean(np.asarray(cc,float),0),k=4); ii=ii[dd<15.]
    if len(ii)==0: continue
    de=float(np.median(V2[ii,2]-V[ii,2]))
    if abs(de)<.05: continue
    sh+=1
    for p in ps:
        if p.get("center") is not None: p["center"][2]+=de
    if o.get("poly"):
        for q in o["poly"]:
            if len(q)>2: q[2]+=de
    if o.get("center") is not None: o["center"][2]+=de
print("TER_LP",x.key[7:13],dict(verts=n,moved=moved,maxdz=round(mx,2),obj_shift=sh))
json.dump(S,open(x.out+"/scene.json","w"))
