

import argparse,json,os,sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import b48_evlib as E
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
PF=float(os.environ.get("BE_PF",.3)); EV=float(os.environ.get("BE_EV",.3)); D2=float(os.environ.get("BE_D2",30)); EV2=float(os.environ.get("BE_EV2",.2)); R2=os.environ.get("BE_R2","0")=="1"
FAR=("farc_","bld_block","bldrb_far","bldrb_rf")
S=json.load(open(x.i)); ev=E.Ev(x.key); rm={}; log=[]
for o in S["objects"]:
    if o.get("kind")=="dynamic" or str(o.get("category")) not in ("building","wall"): continue
    oid=str(o["id"]); U=E.units(o)
    for fld,i,c,e,R in U:
        up=int(np.argmax(np.abs(R[2]))); hh=[q for q in range(3) if q!=up]; sz=2*e; A=float(sz[hh[0]]*sz[hh[1]]); H=float(sz[up]); L=float(max(sz[hh]))
        if max(A,L*.4)<8 or H<2.5: continue
        d=ev.dtraj(c[:2]); sg=ev.seg(E.samples(c,e,R)); ps,hit=ev.rays(c,e,R); pf=ps/max(ps+hit,1); why=None
        if ps+hit>=50 and pf>=PF and sg["ev"]<EV: why="R1"
        elif ps+hit>=50 and pf>=.8 and sg["sky"]>=.2: why="R1b"
        elif R2 and hit<5 and sg["ev"]<EV2 and (d>=120 or (d>=D2 and oid.startswith(FAR))): why="R2"
        if why: rm.setdefault(oid,[]).append((fld,i)); log.append(dict(id=oid,fld=fld,i=i,why=why,A=round(A,1),H=round(H,1),d=round(d,1),ps=ps,hit=hit,pf=round(pf,3),ev=sg["ev"],veg=sg["veg"],c=[round(float(v),1) for v in c]))
keep=[]
for o in S["objects"]:
    r=rm.get(str(o["id"]))
    if not r: keep.append(o); continue
    fld=r[0][0]
    if fld=="poly": continue
    idx={i for _,i in r}; L=[p for j,p in enumerate(o[fld]) if j not in idx]
    if not L: continue
    o[fld]=L; keep.append(E.fixbox(o) if fld=="parts" else o)
print("BLD_EV",x.key[7:13],len(log),"R1",sum(l["why"].startswith("R1") for l in log),"R2",sum(l["why"]=="R2" for l in log),"A",round(sum(l["A"] for l in log)))
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+"/bld_ev.json","w"))
if log:
    S["objects"]=keep; json.dump(S,open(x.out+"/scene.json","w"))
