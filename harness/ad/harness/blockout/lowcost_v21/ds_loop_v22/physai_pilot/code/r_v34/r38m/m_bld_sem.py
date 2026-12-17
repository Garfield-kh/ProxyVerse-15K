

import argparse,json,os
import numpy as np
from shapely.geometry import Polygon
from shapely import contains_xy
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
F=float(os.environ.get("BS_F",.2)); N=int(os.environ.get("BS_N",10)); PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
pz=f"{PP}/_staging/{x.key}/materials/points_static_sem.npz"
if not os.path.exists(pz): print("BLD_SEM",x.key[7:13],"nosem"); raise SystemExit
S=json.load(open(x.i)); d=np.load(pz,allow_pickle=True); xyz=d["xyz"]; sem=d["sem"]; cl=[str(c).lower() for c in d["seg_classes"]]
isb=np.isin(sem,[i for i,c in enumerate(cl) if any(w in c for w in("build","wall","house","fence"))])
keep=[]; rm=[]
for o in S["objects"]:
    if "building" in str(o.get("category")).lower() and o.get("poly") and len(o["poly"])>=3:
        g=Polygon(np.asarray(o["poly"],float)[:,:2]); g=g if g.is_valid else g.buffer(0)
        if g.area>0:
            b=g.bounds; ii=np.where((xyz[:,0]>=b[0])&(xyz[:,0]<=b[2])&(xyz[:,1]>=b[1])&(xyz[:,1]<=b[3]))[0]
            ii=ii[contains_xy(g.buffer(.5),xyz[ii,0],xyz[ii,1])] if len(ii) else ii
            if len(ii)>=N and isb[ii].mean()<F: rm.append((o["id"],round(g.area),len(ii),round(float(isb[ii].mean()),2))); continue
    keep.append(o)
print("BLD_SEM",x.key[7:13],len(rm),rm[:4])
if rm:
    S["objects"]=keep; os.makedirs(x.out,exist_ok=True); json.dump(S,open(x.out+"/scene.json","w"))
