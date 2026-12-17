#!/usr/bin/env python
"""gap.py SCENE KEY...: for each real appear/vanish (av cls photo) follow the SAM person instance into the missing side, frame by frame. Log: how long it lasts, is it covered by another drawn body, does it touch the picture edge, how far it moves. -> d20/gap/SCENE_KEY.json"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); import plink as L
os.chdir((V2B_HV + "/help9")); os.makedirs("d20/gap",exist_ok=True); SC=A[1]; FPS=15; MAXG=int(os.environ.get("GMAX",30))*FPS
def bb(m):
    ys,xs=np.nonzero(m); return (xs.min(),ys.min(),xs.max(),ys.max()) if len(xs) else None
for k in A[2:]:
    p=f"d20/av/{SC}_{k}.json"
    if not os.path.exists(p): continue
    ev=[e for e in json.load(open(p)) if e.get("cls")=="photo" and e["type"] in("appear","vanish")]
    if not ev: continue
    Ws=L.load(k); wf={}; TR=collections.defaultdict(dict)
    for w in Ws:
        s=json.load(open(f"{w.N}/{SC}"))
        for f in range(w.n): wf.setdefault(w.a*FPS+f,(w,f))
        for o in s["objects"]:
            if o.get("kind")=="human" and o.get("poses"):
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[str(o["id"])][w.a*FPS+int(f)]=np.array(J,float)[:24]
    out=[]
    for e in ev:
        g0=int(round(e["t"]*FPS)); i=str(e["a"]); t=TR[i]; sg=1 if e["type"]=="vanish" else -1
        c=[x for x in (g0,g0-sg,g0+sg) if x in t]
        if not c: continue
        J=t[c[0]]; g=c[0]+sg; w,f=wf[g]; L.sam(w,k); u,v,ok=L.pix(w,L.body(J),f); best=None
        for r in w.PM.get(f,[]):
            m=L.rowm(w,r); h=m[v[ok].astype(int),u[ok].astype(int)].mean() if ok.sum() else 0
            if best is None or h>best[0]: best=(h,m)
        if best is None or best[0]<.2: out.append(dict(e,gap=0,why="noinst")); continue
        m=best[1]; n=0; miss=0; cov=[]; edge=0; b0=bb(m); path=[]; q=g
        while n<MAXG:
            q+=sg
            if q not in wf: break
            w,f=wf[q]
            if not L.sam(w,k): break
            bi=None
            for r in w.PM.get(f,[]):
                x=L.rowm(w,r); io=(x&m).sum()/max(1,(x|m).sum())
                if bi is None or io>bi[0]: bi=(io,x)
            if bi is None or bi[0]<.15:
                miss+=1
                if miss>6: break
                n+=1; continue
            miss=0; m=bi[1]; n+=1; B=bb(m); path.append((q,int((B[0]+B[2])/2),int((B[1]+B[3])/2),int(B[2]-B[0]),int(B[3]-B[1])))
            edge+=B[0]<=2 or B[2]>=w.W-3 or B[3]>=w.H-3
            if n%5==0:
                o=0
                for j,tt in TR.items():
                    if q in tt:
                        uu,vv,oo=L.pix(w,L.body(tt[q]),f)
                        if oo.sum()>=8: o=max(o,float(m[vv[oo].astype(int),uu[oo].astype(int)].mean()))
                cov.append(o)
        out.append(dict(e,gap=round((n-miss)/FPS,2),cov=round(float(np.mean(np.array(cov)>.5)),2) if cov else None,edge=round(edge/max(1,n),2),b0=[int(x) for x in b0],path=path[::15]))
        print(k[4:9],e["type"],e["t"],i,"gap",out[-1]["gap"],"covered",out[-1]["cov"],"edge",out[-1]["edge"],"box0",out[-1]["b0"],"p",[x[1:3] for x in path[::45]][:6],flush=True)
    json.dump(out,open(f"d20/gap/{SC}_{k}.json","w"))
