#!/usr/bin/env python
"""handout.py IN OUT KEY...: a hand cannot be inside the counter (Loc29 294.0-294.9 s: right hand under the worktop, the forearm ends at the surface, the hand "fades in" when it comes up).
check : hand centre of wearer_grip inside a solid scene part (not soft, not wall), or under its top within the part outline.
repair: the hand goes along the camera ray towards the camera until it is 3 cm above that top: the picture position stays. Scale per frame, median + gaussian in time, so no pop. The wrist end of the forearm goes with the hand, elbow stays, the box follows the points. Log d17/hout/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob
import numpy as np
from scipy.ndimage import gaussian_filter1d as G, median_filter as MF
sys.path.insert(0,(V2B_HV + "/help9/d16"))
A=sys.argv; sys.argv=A[:1]
os.chdir((V2B_HV + "/help9")); IN,OUT=A[1:3]; os.makedirs("d17/hout",exist_ok=True)
SOFT=("rug","door","curtain","picture","window","wall","ceiling","floor","mirror","lamp","plant","light","arch","railing","tv","art","poster","person","human","stairs")
def minrot(a,b):
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); v=np.cross(a,b); c=float(a@b); s=np.linalg.norm(v)
    if s<1e-8: return np.eye(3)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K*((1-c)/s**2)
for k in A[3:]:
    log=[]
    for d in sorted(x for x in glob.glob(f"pp10/{k}_*_*") if re.search(rf"{k}_\d+_\d+$",x) and os.path.exists(f"{x}/{IN}")):
        a=int(re.search(r"_(\d+)_\d+$",d)[1]); s=json.load(open(f"{d}/{IN}")); c=json.load(open(d+"/cameras.json"))["frames"]; T=[np.array(x["c2w"],float) for x in c]
        P=[]
        for o in s["objects"]:
            if o.get("kind")!="static": continue
            cat=str(o.get("category","")).split("__")[0]
            if any(x in cat for x in SOFT) or not any(x in cat for x in ("counter","table","desk","island")): continue
            for p in o.get("parts") or []:
                if p.get("shape","box")=="box" and "size" in p and min(p["size"][:2])>.15: P.append((np.array(p["center"],float),np.array(p["size"],float)/2,np.array(p.get("R",np.eye(3)),float).reshape(3,3)))
        O={str(o["id"]):o for o in s["objects"] if str(o.get("id","")).startswith("wearer_") and o.get("boxes")}
        for side in "RL":
            g=O.get("wearer_grip_"+side)
            if not g: continue
            B={int(b["frame"]):b for b in g["boxes"] if int(b["frame"])<len(T)}; fs=sorted(B)
            if len(fs)<5: continue
            sc=np.ones(len(fs))
            for n,f in enumerate(fs):
                C=np.array(B[f]["center"],float); cam=T[f][:3,3]; dr=C-cam
                if np.linalg.norm(dr)<.38: continue
                for ctr,h,R in P:
                    q=(C-ctr)@R
                    if abs(q[0])<h[0] and abs(q[1])<h[1] and -h[2]-.12<q[2]<h[2]+.03:
                        top=ctr[2]+h[2]+.03
                        if dr[2]<-.05: sc[n]=min(sc[n],max((top-cam[2])/dr[2],.75))
            if (sc<.98).sum()<3: continue
            sm=np.minimum(sc,G(MF(sc,size=5,mode="nearest"),2,mode="nearest")); sm=G(sm,2,mode="nearest")
            F={int(b["frame"]):b for b in O.get("wearer_forearm_"+side,{}).get("boxes",[])}
            for n,f in enumerate(fs):
                if sm[n]>.995: continue
                b=B[f]; C=np.array(b["center"],float); cam=T[f][:3,3]; N=cam+(C-cam)*sm[n]; dl=N-C; b["center"]=np.round(N,4).tolist()
                if f in F:
                    fb=F[f]; c0=np.array(fb["center"],float); R=np.array(fb["R"],float).reshape(3,3); hh=R[:,0]*float(fb["size"][0])/2
                    W,E=(c0+hh,c0-hh) if np.linalg.norm(c0+hh-C)<np.linalg.norm(c0-hh-C) else (c0-hh,c0+hh); W2=W+dl; ax=W2-E; ax=ax if ax@R[:,0]>=0 else -ax
                    fb["center"]=np.round((W2+E)/2,4).tolist(); fb["R"]=np.round(minrot(R[:,0],ax)@R,5).tolist()
            log.append(dict(side=side,win=a,n=int((sm<.995).sum()),min=round(float(sm.min()),2),t0=round(a+fs[int(np.argmin(sm))]/15,2)))
        p=f"{d}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{d}/{OUT}")
    json.dump(log,open(f"d17/hout/{k}.json","w")); print(k,"handout",len(log),"frames",sum(x["n"] for x in log),log[:8],flush=True)
