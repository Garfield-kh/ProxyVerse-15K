#!/usr/bin/env python
"""pmatch.py: body <-> photo detection matching by 2D keypoints. Library; run as pmatch.py SCENE KEY:WIN... to print per body stats.
Detection = PromptHMR track frame (box, ViTPose kp2d conf, Jc camera joints). Frames src=interp are not evidence."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,pickle,collections
import numpy as np
from scipy.optimize import linear_sum_assignment as LSA

MAP=[(16,5),(17,2),(18,6),(19,3),(20,7),(21,4),(1,12),(2,9),(4,13),(5,10),(7,14),(8,11),(0,8),(12,1)]  # SMPL -> OpenPose BODY_25 (measured)
SJ=[a for a,b in MAP]; CK=[b for a,b in MAP]; EMAX=.6; CONF=.4; KPOK=6
def dets(N):
    p=N+"/phmr.pkl"; D=collections.defaultdict(list)
    if not os.path.exists(p): return D,[]
    T=pickle.load(open(p,"rb"))["tracks"]
    for ti,t in enumerate(T):
        if len(t["frames"])<5 or np.median((np.array(t["kp2d"])[:,CK,2]>CONF).sum(1))<KPOK: continue   # arm or object fired as a person: few body keypoints
        for i,f in enumerate(t["frames"]):
            if str(t["src"][i])!="key": continue
            D[int(f)].append(dict(t=ti,i=i,box=np.array(t["boxes"][i],float),kp=np.array(t["kp2d"][i],float)))
    return D,T
def proj(K,T,J):
    q=(J-T[:3,3])@T[:3,:3]; z=np.maximum(q[:,2],.05)
    return np.c_[K[0,0]*q[:,0]/z+K[0,2],K[1,1]*q[:,1]/z+K[1,2]],q[:,2]
def err(K,T,J,d):
    """mean keypoint error / detection height, on confident keypoints; inf if too few"""
    uv,z=proj(K,T,J[SJ]); kp=d["kp"][CK]; ok=(kp[:,2]>CONF)&(z>.1)
    if ok.sum()<4: return np.inf
    return float(np.median(np.linalg.norm(uv[ok]-kp[ok,:2],axis=1)))/max(30.,d["box"][3]-d["box"][1])
def assign(K,T,bodies,ds):
    """bodies {id:J}; returns {id:(det,err)} one body per detection"""
    ids=list(bodies)
    if not ids or not ds: return {}
    C=np.array([[err(K,T,bodies[i],d) for d in ds] for i in ids]); C2=np.where(np.isfinite(C),C,9.); r,c=LSA(C2); out={}
    for a,b in zip(r,c):
        if C[a,b]<EMAX: out[ids[a]]=(ds[b],float(C[a,b]))
    return out
if __name__=="__main__":
    os.chdir((V2B_HV + "/help9")); SC=sys.argv[1]
    for sp in sys.argv[2:]:
        N="pp10/"+sp; cj=json.load(open(N+"/cameras.json")); cf=cj["frames"]; K=np.array(cf[0]["K"],float); D,Tk=dets(N)
        if Tk:
            t=max(Tk,key=lambda x:len(x["frames"])); e=[]
            for i in range(0,len(t["frames"]),5):
                q=t["Jc"][i]; uv=np.c_[K[0,0]*q[:,0]/q[:,2]+K[0,2],K[1,1]*q[:,1]/q[:,2]+K[1,2]]; kp=t["kp2d"][i]; e.append([np.linalg.norm(uv[a]-kp[b,:2]) if kp[b,2]>CONF else np.nan for a,b in MAP])
            print(sp,"Jc vs kp2d per pair px",np.round(np.nanmedian(e,axis=0),0).tolist())
        s=json.load(open(f"{N}/{SC}")); H=[o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")]; st=collections.defaultdict(lambda:[0,0,[],collections.Counter()])
        for f in range(len(cf)):
            B={str(o["id"]):np.array(o["poses"][str(f)],float)[:24] for o in H if str(f) in o["poses"]}
            T=np.array(cf[f]["c2w"],float); a=assign(K,T,B,D.get(f,[]))
            for i in B:
                st[i][0]+=1
                if i in a: st[i][1]+=1; st[i][2].append(a[i][1]); st[i][3][a[i][0]["t"]]+=1
        print(" dets frames",len(D),"tracks",[len(t["frames"]) for t in Tk])
        for i,v in st.items(): print("  ",i,"frames",v[0],"matched",v[1],"medE",round(float(np.median(v[2])),3) if v[2] else None,dict(v[3]))
