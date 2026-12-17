#!/usr/bin/env python
"""fk.py IN KEY...: floating fake person: a run of >=8 frames where (a) feet are FEET m above the floor, (b) body height out of range, (c) the body is on no person mask. All three needed. Writes d10/fk/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,glob,os,re,collections
import numpy as np
sys.path.insert(0,(V2B_HV + "/help9/d8")); A=sys.argv; sys.argv=A[:1]
import plink as L
sys.path.insert(0,(V2B_HV + "/help9/d11")); sys.path.insert(0,(V2B_HV + "/help9/d10")); import pmatch as M, pq5 as PQ
os.chdir((V2B_HV + "/help9")); IN=A[1]; KEYS=A[2:]; FEET=.5; HLO,HHI=1.0,2.1; ON=.4
os.makedirs("d10/fk",exist_ok=True)
for k in KEYS:
    runs=[]; gaps=[]; rows=[]; WL=L.load(k)
    Ws=[]
    for d in glob.glob(f"pp10/{k}_*_*/{IN}"):
        m=re.search(r"_(\d+)_(\d+)/",d)
        if m: Ws.append((int(m.group(1)),int(m.group(2))))
    for a,b in sorted(Ws):
        N=f"pp10/{k}_{a}_{b}"; s=json.load(open(f"{N}/{IN}")); cf=json.load(open(N+"/cameras.json"))["frames"]
        for o in s["objects"]:
            if o.get("kind")!="human": continue
            for f,J in (o.get("poses") or {}).items():
                J=np.array(J,float)[:24]; rows.append((a,b,str(o["id"]),int(f),cf[int(f)]["t"] if int(f)<len(cf) else -1,J[:,2].min(),np.ptp(J[:,2]),float(np.ptp(J[:,:2],axis=0).max()),float(o.get("person_h_m") or 0)))
    if not rows: continue
    # local floor per window: wearer stands on it; 90th percentile of eye height minus eye-to-floor
    FL={}
    for a,b in sorted(Ws):
        cz=[f["c2w"][2][3] for f in json.load(open(f"pp10/{k}_{a}_{b}/cameras.json"))["frames"]]; FL[(a,b)]=float(np.percentile(cz,90))-1.55
    bad=collections.defaultdict(list); floor=float(np.median(list(FL.values())))
    for a,b,i,f,t,zm,hz,hxy,ph in rows:
        h=max(hz,hxy); ratio=h/ph if ph else 1
        if zm-FL[(a,b)]>FEET and (not HLO<=h<=HHI or ratio<.8): bad[(a,b,i)].append((f,t,round(zm-FL[(a,b)],2),round(h,2)))
    out=[]
    for (a,b,i),v in bad.items():
        v.sort(); fs=[x[0] for x in v]
        run=[v[0]]
        for x,y in zip(v,v[1:]):
            if y[0]-x[0]<=3: run.append(y)
            else:
                if len(run)>=8: out.append((a,b,i,run))
                run=[y]
        if len(run)>=8: out.append((a,b,i,run))
    res=[]
    for a,b,i,run in out:
        N=f"pp10/{k}_{a}_{b}"; on=[]
        p=f"{N}/sam/{k}.json"; s_=json.load(open(f"{N}/{IN}")); o=next(x for x in s_["objects"] if str(x.get("id"))==i); cj=json.load(open(N+"/cameras.json")); W_,H_=cj["width"],cj["height"]
        if os.path.exists(p):
            d=json.load(open(p)); SM=np.load(f"{N}/sam/{k}.npz")["m"]; PM=collections.defaultdict(list); seen=set()
            for r in d["dets"]:
                seen.add(int(r["frame"]))
                if r["prompt"]=="person": PM[int(r["frame"])].append(r["row"])
            for f,_,_,_ in run:
                if f not in seen: continue
                m=np.zeros((H_,W_),bool)
                for r in PM.get(f,[]): m|=np.unpackbits(SM[r])[:W_*H_].reshape(H_,W_).astype(bool)
                C=np.array(cj["frames"][f]["c2w"],float); K=np.array(cj["frames"][f]["K"],float); J=np.array(o["poses"][str(f)],float)[:24]; q=(J-C[:3,3])@C[:3,:3]; ok=q[:,2]>.1
                if ok.sum()<8: continue
                u=(K[0,0]*q[ok,0]/q[ok,2]+K[0,2]).astype(int); v=(K[1,1]*q[ok,1]/q[ok,2]+K[1,2]).astype(int); ins=(u>=0)&(u<W_)&(v>=0)&(v<H_)
                if ins.sum()>=8: on.append(float(m[v[ins],u[ins]].mean()))
        if len(on)<3 or float(np.median(on))>=ON: continue   # no positive evidence of an empty photo: keep
        # a real person the body is merely off: a photo detection near it that is not a picture on the wall (Loc32 pq1, sofa) keeps it for pfit
        PMx=PM if os.path.exists(p) else {}
        D,_=M.dets(N); w_=next(x for x in WL if (x.a,x.b)==(a,b)); real=0; seen_=0
        for f,_a,_b,_c in (run[::4] if len(run)>=24 else run):
            ds=D.get(f,[]); seen_+=1; ip=None; hit_=False
            for d_ in ds:
                if M.err(w_.K,w_.T[f],np.array(o["poses"][str(f)],float)[:24],d_)<M.EMAX:
                    ip=PQ.imgpoly(w_,f) if ip is None else ip; x0,y0,x1,y1=d_["box"]; cx=int(min(W_-1,max(0,(x0+x1)/2))); cy=int(min(H_-1,max(0,y0+.25*(y1-y0))))
                    real+=not ip[cy,cx]; hit_=True
            if not hit_ and f in PMx:   # person mask next to the body, outside any picture
                u_,v_,ok_=L.pix(w_,L.body(np.array(o["poses"][str(f)],float)[:24]),f)
                if ok_.sum()>=6:
                    bw=u_[ok_].max()-u_[ok_].min(); bh=v_[ok_].max()-v_[ok_].min(); ip=PQ.imgpoly(w_,f) if ip is None else ip
                    for r_ in PMx[f]:
                        mm=np.unpackbits(SM[r_])[:W_*H_].reshape(H_,W_).astype(bool); ys_,xs_=np.nonzero(mm)
                        if len(ys_)<300 or (mm&ip).sum()>.5*mm.sum() or ys_.max()>=H_-6: continue
                        if u_[ok_].min()-.5*bw<=xs_.mean()<=u_[ok_].max()+.5*bw and v_[ok_].min()-.3*bh<=ys_.mean()<=v_[ok_].max()+.3*bh: real+=1; break
        print("  guard",i,round(run[0][1],1),"real det",real,"of",seen_,flush=True)
        if real>=.5*seen_: continue
        res.append(dict(mask=round(float(np.median(on)),2),frames=[x[0] for x in run],win=[a,b],id=i,t0=run[0][1],t1=run[-1][1],n=len(run),feet=float(np.median([x[2] for x in run])),h=float(np.median([x[3] for x in run]))))
    json.dump(dict(floor=floor,runs=res),open(f"d10/fk/{k}.json","w"))
    print(k[:18],"floor",round(floor,2),"runs",len(res),[(r["id"],round(r["t0"],1),round(r["t1"],1),r["feet"],r["h"],r["mask"]) for r in res][:8],flush=True)

    if os.environ.get("FK_OUT"):
        by=collections.defaultdict(lambda:collections.defaultdict(set))
        for r in res: by[tuple(r["win"])][r["id"]]|=set(r["frames"])
        for a,b in sorted(Ws):
            N=f"pp10/{k}_{a}_{b}"; s_=json.load(open(f"{N}/{IN}")); o2=[]
            for o in s_["objects"]:
                kill=by[(a,b)].get(str(o.get("id")),set()) if o.get("kind")=="human" else set()
                if kill:
                    o=dict(o,boxes=[x for x in o["boxes"] if int(x["frame"]) not in kill],poses={f:v for f,v in o["poses"].items() if int(f) not in kill})
                    if not o["boxes"]: continue
                o2.append(o)
            t=f"{N}/.fk.tmp"; json.dump(dict(s_,objects=o2),open(t,"w")); os.replace(t,f"{N}/{os.environ['FK_OUT']}")
