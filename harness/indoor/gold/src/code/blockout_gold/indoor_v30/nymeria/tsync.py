

import sys,json,numpy as np
sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/indoor_v30/nymeria'))
from nymlib import WK
key=sys.argv[1]; who=sys.argv[2] if len(sys.argv)>2 else "pt2"; S=f"{WK}/segs/{key}"
cm=json.load(open(f"{S}/cameras.json")); seg=json.load(open(f"{S}/seg.json")); W,H=cm["width"],cm["height"]
stj=json.load(open(f"{S}/obj_work/sam_tracks.json")); stz=np.load(f"{S}/obj_work/sam_tracks.npz")["m"]
ppi=[i for i,p in enumerate(stj["prompts"]) if p["text"]=="person"]
pm={}
for j,(pi,oid,f,pb) in enumerate(stj["items"]):
    if pi in ppi:
        m=np.unpackbits(stz[j])[:H*W].reshape(H,W).astype(bool)
        if m.sum()>=30: pm[f]=pm[f]|m if f in pm else m
if who=="pt2":
    z=np.load(f"{WK}/raw/{seg['seq']}/pt2_body.npz"); T=z["t"]; X=z["J"][:,[0,3,6,9,12,15]].astype(float)
else:
    z=np.load(f"{WK}/raw/{seg['seq']}/observer_head.npz"); T=z["t"]; X=z["p"][:,None,:]
Ks=[np.array(f["K"]) for f in cm["frames"]]; Cs=[np.array(f["c2w"]) for f in cm["frames"]]; ts=np.array([f["t_device_s"] for f in cm["frames"]])
def score(dt):
    n=0; m_=0
    for f in range(len(ts)):
        t=ts[f]+dt
        if not (T[0]<t<T[-1]): continue
        i=np.searchsorted(T,t); Xf=X[i]; Xc=(Xf-Cs[f][:3,3])@Cs[f][:3,:3]
        ok=Xc[:,2]>0.3
        if ok.sum()<len(ok): continue
        u=(Ks[f][0,0]*Xc[:,0]/Xc[:,2]+Ks[f][0,2]).astype(int); v=(Ks[f][1,1]*Xc[:,1]/Xc[:,2]+Ks[f][1,2]).astype(int)
        inn=(u>=0)&(u<W)&(v>=0)&(v<H)
        if inn.mean()<0.6 or f not in pm: continue
        m_+=1; hit=pm[f][v[inn],u[inn]].mean(); n+=hit>=0.5
    return n,m_
res=[(round(dt,2),)+score(dt) for dt in np.arange(-2.0,2.001,0.1)]
best=max(res,key=lambda r:r[1]); print(who,"best",best,"at0",[r for r in res if abs(r[0])<1e-6])
print(" ".join(f"{r[0]}:{r[1]}/{r[2]}" for r in res))
