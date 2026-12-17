

import json,sys,os,argparse,numpy as np
from scipy.spatial import cKDTree
TB=float(os.environ.get("LC_TB",.2));ap=argparse.ArgumentParser();ap.add_argument("--key");ap.add_argument("--in",dest="inp");ap.add_argument("--mosaic");ap.add_argument("--out");a=ap.parse_args()
Z=np.load(a.mosaic);s=Z["s"];d=Z["d"];XY=Z["xy"];N=Z["N"];R1=Z["rid1"].astype(np.float32);S1=Z["seen1"];dd=d[1]-d[0];NZ=max(1.4826*float(np.median(np.abs(R1[S1]-np.median(R1[S1])))),.5) if S1.any() else 1.;nd=len(d);T=cKDTree(XY)
S=json.load(open(a.inp));keep=[];log=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="marking" and len(o.get("poly") or [])>=3:
        pv=o.get("provenance");m=str(pv.get("module") if isinstance(pv,dict) else pv)
        q=np.asarray(o["poly"],float)[:,:2];c=q.mean(0);_,_,vt=np.linalg.svd(q-c,full_matrices=False);u=(q-c)@vt[0];w=(q-c)@vt[1];L=float(np.ptp(u));W=float(np.ptp(w))
        if not m.startswith("m_lane_fit") and L>=2 and L>=2.5*W and T.query(c)[0]<=12:
            t=np.arange(u.min(),u.max()+.01,.24);p=c+np.outer(t,vt[0]);_,ii=T.query(p);cj=np.clip(np.round((((p-XY[ii])*N[ii]).sum(1)-d[0])/dd).astype(int),16,nd-17);ks=range(-5,6)
            on=np.stack([np.where(S1[ii,cj+e],R1[ii,cj+e],-99.) for e in ks]);v=on.max(0);fl=np.stack([np.where(S1[ii,cj+g*e],R1[ii,cj+g*e],np.nan) for g in(-1,1) for e in range(9,15)])
            with np.errstate(all="ignore"): fm=np.nanmean(fl,0)
            ok=(v>-90)&np.isfinite(fm);tv=float(ok.mean());tb=float(((v-fm)[ok]>max(3*NZ,10.)).mean()) if ok.sum()>=2 else 0.
            bent=.35<=W<.8 and L*L/(8*max(W-.15,.01))<25
            act="del" if bent or (tv>=.5 and tb<TB) else "keep";log.append(dict(id=o["id"],m=m[:14],L=round(L,1),W=round(W,2),tv=round(tv,2),tb=round(tb,2),act=act))
            if act=="del": continue
    keep.append(o)
n=len(S["objects"]);S["objects"]=keep;os.makedirs(a.out,exist_ok=True);json.dump(S,open(a.out+"/scene.json","w"));json.dump(log,open(a.out+"/lc.json","w"))
print(a.key[7:13],"old",len(log),"del",n-len(keep),"delL",round(sum(x["L"] for x in log if x["act"]=="del")),"keepL",round(sum(x["L"] for x in log if x["act"]=="keep")),flush=True)
