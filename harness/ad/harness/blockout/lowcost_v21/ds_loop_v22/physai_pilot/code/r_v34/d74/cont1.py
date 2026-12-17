

import json,sys
import numpy as np
S=json.load(open(sys.argv[1])); C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]]); nF=len(C)
r=dict(gap=0,jump=0,size=0,close_end=0,tracks=0); ex=[]
for o in S["objects"]:
    if o.get("kind")!="dynamic": continue
    B=sorted([b for b in (o.get("boxes") or []) if b.get("frame",-1)>=0],key=lambda b:b["frame"])
    if len(B)<3: continue
    r["tracks"]+=1; f=np.array([b["frame"] for b in B]); c=np.array([b["center"] for b in B],float); s=np.array([b["size"] for b in B],float)
    df=np.diff(f); v=np.linalg.norm(np.diff(c[:,:2],axis=0),axis=1)/np.maximum(df,1)
    g=(df>=5)
    if g.any(): r["gap"]+=1; ex.append(("gap",o["id"][:16],int(f[:-1][g][0]),int(df[g].max())))
    lim=4.5 if str(o.get("category")).lower() not in("person",) else 1.2
    if (v>lim).any(): r["jump"]+=1; ex.append(("jump",o["id"][:16],int(f[:-1][v>lim][0]),round(float(v.max()),1)))
    if (np.abs(np.diff(s,axis=0)).max(1)>.5).any(): r["size"]+=1
    for e,fr in ((c[-1],f[-1]),(c[0],f[0])):
        if 3<fr<nF-4 and np.hypot(*(e[:2]-C[int(fr),:2]))<25:
            M=np.asarray(S["frames"][int(fr)]["c2w"],float); p=np.linalg.inv(M)@np.r_[e,1]
            if abs(p[0])<abs(p[2]) and p[2]>2: r["close_end"]+=1; ex.append(("pop",o["id"][:16],int(fr),round(float(p[2]),1))); break
r["ex"]=ex[:6]; print(json.dumps(r))
