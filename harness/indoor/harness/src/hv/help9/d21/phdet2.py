#!/usr/bin/env python
"""phdet.py SCENE KEY...: wearer_phone runs vs the photo. Per window run split at camera-space jumps > JUMP: frames, sup = share of SAM-checked frames with a cell phone box within R px of the drawn phone, jump = max per-frame move in camera space (m). Log d21/ph2/SCENE_KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,glob,re,os
import numpy as np
os.chdir((V2B_HV + "/help9")); SC=sys.argv[1]; R=70; SCORE=.5; JUMP=.2; os.makedirs("d21/ph",exist_ok=True)
for k in sys.argv[2:]:
    out=[]
    for d in sorted(glob.glob(f"pp10/{k}_*_*"),key=lambda x:int(re.search(r"_(\d+)_\d+$",x)[1])):
        m=re.search(rf"{k}_(\d+)_(\d+)$",d)
        if not m or not os.path.exists(f"{d}/{SC}"): continue
        s=json.load(open(f"{d}/{SC}")); o=[x for x in s["objects"] if x.get("id")=="wearer_phone"]
        if not o: continue
        B={int(b["frame"]):b for b in o[0].get("boxes") or [] if int(b["frame"])>=0}
        if not B: continue
        cf=json.load(open(d+"/cameras.json"))["frames"]; pj=f"{d}/sam_phone/{k}.json"; D={}; has=os.path.exists(pj)
        if has:
            J=json.load(open(pj)); chk=set()
            for x in J["dets"]:
                chk.add(x["frame"])
                if x["score"]>=SCORE: D.setdefault(x["frame"],[]).append(x["box"])
            chk|=set(range(0,J["n"],1)) if False else set()
        fs=sorted(B); runs=[]; cur=[fs[0]]
        for f in fs[1:]:
            if f-cur[-1]<=2: cur.append(f)
            else: runs.append(cur); cur=[f]
        runs.append(cur)
        R2=[]
        for r in runs:
            c=[r[0]]; lp=None
            for f in r:
                T=np.array(cf[min(f,len(cf)-1)]["c2w"],float); q=(np.array(B[f]["center"],float)-T[:3,3])@T[:3,:3]
                if lp is not None and np.linalg.norm(q-lp)>JUMP: R2.append(c); c=[]
                if f!=r[0] or lp is not None: c.append(f)
                lp=q
            if c: R2.append(c)
        for r in R2:
            P=[];U=[];sup=seen=near=0
            for f in r:
                if f>=len(cf): continue
                T=np.array(cf[f]["c2w"],float); K=np.array(cf[f]["K"],float); q=(np.array(B[f]["center"],float)-T[:3,3])@T[:3,:3]; P.append(q)
                u=K[0,0]*q[0]/max(q[2],.05)+K[0,2]; v=K[1,1]*q[1]/max(q[2],.05)+K[1,2]; U.append((u,v))
                if f in D or (has and f in chk):
                    seen+=1
                    if any(abs((b[0]+b[2])/2-u)<R and abs((b[1]+b[3])/2-v)<R for b in D.get(f,[])): sup+=1
            P=np.array(P); j=float(np.linalg.norm(np.diff(P,axis=0),axis=1).max()) if len(P)>1 else 0.
            a=int(m[1]); U=np.array(U)
            out.append(dict(win=os.path.basename(d),t0=round(a+r[0]/15,2),t1=round(a+r[-1]/15,2),n=len(r),seen=seen,sup=sup,jump=round(j,3),z=round(float(np.median(P[:,2])),2),uv=[int(x) for x in np.median(U,0)]))
    json.dump(out,open(f"d21/ph2/{SC}_{k}.json","w"))
    print(k[4:],"runs",len(out),"frames",sum(r["n"] for r in out),"low",[(r["t0"],r["t1"],r["n"],r["sup"],r["seen"],r["jump"]) for r in out if r["seen"]==0 or r["sup"]/max(r["seen"],1)<.3],flush=True)
