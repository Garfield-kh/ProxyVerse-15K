#!/usr/bin/env python3
"""m_mark_off.py --key --in --out (D55, candidate). Defects: n90763 white lines / arrows off the road, 487cd strings of white lines in fields.
XY only: markings clipped to the road union dilated by MO_BUF; pieces too small after clipping are deleted. None kept on sidewalks. "Covered by ground" is not used (the wrong path of m_mark_keep2); no line on the road is deleted. Never reads gold scenes, does not use the segment name."""
import argparse,json,os
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
B=float(os.environ.get("MO_BUF",1.)); S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); K=x.key[7:13]
G=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
        g=Polygon(np.asarray(o["poly"],float)[:,:2]); G.append(g if g.is_valid else g.buffer(0))
if not G: print("MARK_OFF",K,"noroad"); json.dump(S,open(x.out+"/scene.json","w")); raise SystemExit
U=unary_union(G).buffer(B); keep=[];nd=nc=0;A0=A1=0.
for o in S["objects"]:
    if o.get("category")!="marking" or not o.get("poly") or len(o["poly"])<3: keep.append(o); continue
    q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); g=g if g.is_valid else g.buffer(0)
    if g.is_empty or g.area<1e-4: keep.append(o); continue
    h=g.intersection(U); A0+=g.area
    if h.area>=.98*g.area: keep.append(o); A1+=g.area; continue
    if h.area<.05*g.area or h.area<.03: nd+=1; continue
    T=cKDTree(q[:,:2]); ps=[h] if h.geom_type=="Polygon" else [p for p in getattr(h,"geoms",[]) if p.geom_type=="Polygon" and p.area>.03]
    for j,p in enumerate(ps):
        c=np.asarray(p.exterior.coords)[:-1]; d,i=T.query(c,k=min(3,len(q))); d=np.atleast_2d(d.T).T if d.ndim==1 else d; i=np.atleast_2d(i.T).T if i.ndim==1 else i; w=1/np.maximum(d,.05); z=(w*q[i,2]).sum(1)/w.sum(1)
        keep.append(dict(o,id=f'{o.get("id")}_o{j}' if j else o.get("id"),poly=[[round(float(u),3),round(float(v),3),round(float(t),4)] for (u,v),t in zip(c,z)])); A1+=p.area
    nc+=1
S["objects"]=keep; print("MARK_OFF",K,dict(dele=nd,cut=nc,A0=round(A0,1),A1=round(A1,1))); json.dump(S,open(x.out+"/scene.json","w"))
