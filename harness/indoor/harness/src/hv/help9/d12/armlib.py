"""armlib: photo side of the wearer arm. A person-prompt mask that touches the bottom edge and reaches the drawn palm is the wearer arm; where it enters the bottom edge tells the side."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,collections
import numpy as np,cv2
_a=sys.argv; sys.argv=_a[:1]   # plink runs run(k) on argv at import: never let it see ours
sys.path.insert(0,(V2B_HV + "/help9/d8")); import plink as L
sys.argv=_a
NEAR=30; GAP=.12
def wearer_ids(s): return {str(o["id"]):o for o in s["objects"] if re.match(r"wearer_(grip|forearm|uarm)_[LR]$",str(o.get("id","")))}
def entry(w,f,u,v,bodies=None):
    """-> (entry x, area) of the arm instance reaching pixel (u,v) from the bottom edge, or None"""
    best=None; rows=list(w.PM.get(f,[]))+list(w.AM.get(f,[]))
    x0,x1,y0,y1=max(0,int(u)-NEAR),min(w.W,int(u)+NEAR),max(0,int(v)-NEAR),min(w.H,int(v)+NEAR)
    m=np.zeros((w.H,w.W),bool)
    for r in rows: m|=L.rowm(w,r)
    if bodies is not None: m&=~bodies
    n,lab=cv2.connectedComponents(m.astype(np.uint8))
    ids=np.unique(lab[y0:y1,x0:x1]); ids=ids[ids>0]
    for i in ids:
        c=lab==i; b=np.nonzero(c[w.H-8:].any(0))[0]
        if len(b)<8: continue
        a=int(c.sum())
        if best is None or a>best[1]: best=(float(np.median(b)),a)
    return best
