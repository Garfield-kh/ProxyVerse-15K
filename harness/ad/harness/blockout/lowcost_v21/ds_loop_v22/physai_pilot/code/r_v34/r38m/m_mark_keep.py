#!/usr/bin/env python3
"""m_mark_keep.py --key --in --pre --out (candidate, replaces m_mark_hide). m_road_z snaps all markings to the road surface, exposing buried wrong lines (487cd); m_mark_hide deleted too many, turning solid lines into dashed (n264).
Only change dynamic car height, not xy. For multi-level roads (bridges), take the layer closest to the car. Does not read gold and ignores segment name."""
import argparse,json,os
import numpy as np
from scipy.spatial import cKDTree
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--pre",required=True); a.add_argument("--out",required=True); x=a.parse_args()
S=json.load(open(x.i)); Q=json.load(open(x.pre)); os.makedirs(x.out,exist_ok=True)
road=lambda D:{o["id"]:o for o in D["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and o.get("id")}
A,B=road(Q),road(S); XY=[];DZ=[]
for i,o in A.items():
    n=B.get(i)
    if n is None or len(n["poly"])!=len(o["poly"]): continue
    for u,v in zip(o["poly"],n["poly"]):
        if len(u)>2 and len(v)>2: XY.append(u[:2]); DZ.append(v[2]-u[2])
if len(XY)<10: print("MARK_KEEP",x.key[7:13],"noroad"); json.dump(S,open(x.out+"/scene.json","w")); raise SystemExit
T=cKDTree(np.array(XY)); DZ=np.array(DZ); M={o.get("id"):o for o in Q["objects"] if o.get("category")=="marking"}; n=0
for o in S["objects"]:
    p=M.get(o.get("id")) if o.get("category")=="marking" else None
    if p is None or not o.get("poly") or len(p["poly"])!=len(o["poly"]): continue
    for u,v in zip(p["poly"],o["poly"]):
        if len(u)>2 and len(v)>2:
            d,i=T.query(u[:2],k=4); w=1/np.maximum(d,.2); v[2]=float(u[2]+(w*DZ[i]).sum()/w.sum())
    n+=1
print("MARK_KEEP",x.key[7:13],dict(marks=n)); json.dump(S,open(x.out+"/scene.json","w"))
