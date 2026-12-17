#!/usr/bin/env python
"""offview.py IN OUT KEY...: nobody sees a body while it is out of the picture, so nothing may drive it there; it used to wander on bad estimates (Loc04 pq7 245-247 s: swings 1 m and back, off camera).
check : frames of an id with < 8 of the body points in the picture, >= MINRUN in a row, with a body in the picture next to it on both sides.
repair: root and pose go by smoothstep from the last in-view body to the next one (joints blended relative to the root). Only when the two ends are within what a walker covers (1.5 m/s + .5 m). GT bodies are not touched. Log d17/off/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); os.chdir((V2B_HV + "/help9")); import plink as L
IN,OUT=A[1:3]; FPS=15; MINRUN=6; HOLE=8; WANDER=.6; BR=15; os.makedirs("d17/off",exist_ok=True)
SEATS=("seat","sofa","couch","chair","bed","bench","stool"); SOFT=("rug","door","curtain","picture","window","wall","ceiling","floor","mirror","lamp","plant","light","arch","railing","tv","art","poster"); JT=[0,3,6,9,12,1,2,4,5]
def parts(s):
    P=[]
    for o in s["objects"]:
        if o.get("kind")!="static": continue
        c=str(o.get("category","")).split("__")[0]
        if any(x in c for x in SOFT) or any(x in c for x in SEATS): continue
        for p in o.get("parts") or []:
            if p.get("shape","box")=="box" and "size" in p: P.append((np.array(p["center"],float),np.array(p["size"],float)/2,np.array(p.get("R",np.eye(3)),float).reshape(3,3)))
    return P
def pen(P,J): return any((abs((J[JT]-c)@R)<h-.06).all(1).any() for c,h,R in P)
def blend(A_,B_,u):
    """root by lerp, every bone by direction blend at its own length (a plain joint blend shortens the body: height check 0 -> 206)"""
    O=A_*(1-u)+B_*u; O=O.copy()
    for j in range(1,24):
        p=L.PAR[j]; d=(A_[j]-A_[p])*(1-u)+(B_[j]-B_[p])*u; n=np.linalg.norm(d); l=np.linalg.norm(A_[j]-A_[p])
        O[j]=O[p]+(d/n*l if n>1e-6 else A_[j]-A_[p])
    return O
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
for k in A[3:]:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; log=[]
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                i=str(o["id"]); OB[(w.a,i)]=o
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[i][w.a*FPS+int(f)]=np.array(J,float)
    PP={w.a:parts(S[w.a]) for w in Ws}
    # holes of a few frames in an id: a person does not blink out for .3 s (Loc47 pq0 22.73, 58.4, 78.6 s). Filled by the same blend, also over window joins.
    proto={}
    for (wa,i),o in OB.items(): proto.setdefault(i,o)
    nh=0
    for i,t in TR.items():
        gs=sorted(t)
        for a,b in zip(gs,gs[1:]):
            if 1<b-a<=HOLE+1 and np.linalg.norm(t[a][0,:2]-t[b][0,:2])<.6:
                for g in range(a+1,b):
                    if g not in wf: continue
                    u=(g-a)/(b-a); J=blend(t[a],t[b],u); t[g]=J
                    w,f=wf[g]; o=OB.get((w.a,i))
                    if o is None:
                        o=dict({x:y for x,y in proto[i].items() if x not in("poses","boxes","low_conf")},poses={},boxes=[]); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
                    o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
                    o.setdefault("boxes",[]).append(dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)])); nh+=1
        for o in [v for (wa,j),v in OB.items() if j==i]: o["boxes"].sort(key=lambda b:int(b["frame"]))
    log.append(dict(holes=nh))
    # still bridge: same id, same place on both sides of a longer hole, and the photo keeps showing someone there (Loc32 sofa s, head only, no detection): he never left. Held, poses blended.
    nb=0
    for i,t in TR.items():
        gs=sorted(t)
        for a,b in zip(gs,gs[1:]):
            if b-a<=HOLE+1 or b-a>BR*FPS or np.linalg.norm(t[a][0,:2]-t[b][0,:2])>.3: continue
            hit=see=0
            for g in range(a+3,b,6):
                if g not in wf: continue
                w,f=wf[g]
                if not L.sam(w,k): continue
                u_,v_,ok=L.pix(w,t[a][[15,12]],f)   # head and neck: a person on a sofa shows nothing else
                if ok.any(): see+=1; hit+=bool(L.mask(w,f)[v_[ok].astype(int),u_[ok].astype(int)].any())
            if see<3 or hit<.5*see: continue
            for g in range(a+1,b):
                if g not in wf: continue
                u=(g-a)/(b-a); J=blend(t[a],t[b],u*u*(3-2*u)); t[g]=J; w,f=wf[g]; o=OB.get((w.a,i))
                if o is None:
                    o=dict({x:y for x,y in proto[i].items() if x not in("poses","boxes","low_conf")},poses={},boxes=[]); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
                o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]; o.setdefault("boxes",[]).append(dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)])); nb+=1
            log.append(dict(id=i,bridge=1,t0=round(a/FPS,2),t1=round(b/FPS,2),hit=hit,see=see))
        for o in [v for (wa,j),v in OB.items() if j==i]: o["boxes"].sort(key=lambda x:int(x["frame"]))
    for i,t in TR.items():
        gs=sorted(t); V={}
        for g in gs:
            w,f=wf[g]; u,v,ok=L.pix(w,L.body(t[g][:24]),f); V[g]=int(ok.sum())>=8
        R=[]
        for g in gs:
            if V[g]: continue
            if R and g-R[-1][-1]==1: R[-1].append(g)
            else: R.append([g])
        for r in R:
            a,b=r[0]-1,r[-1]+1
            if len(r)<MINRUN or a not in t or b not in t: continue
            d=float(np.linalg.norm(t[a][0,:2]-t[b][0,:2]))
            if d>.5+1.5*(b-a)/FPS: log.append(dict(id=i,t0=round(a/FPS,2),t1=round(b/FPS,2),d=round(d,2),skip=1)); continue
            mv=max(float(np.linalg.norm(t[g][0,:2]-t[a][0,:2])) for g in r)
            A0,B0=t[a].copy(),t[b].copy()
            path=sum(float(np.linalg.norm(t[x][0,:2]-t[y][0,:2])) for x,y in zip([a]+r,r+[b]))
            if path-d<WANDER: continue   # no real wander: left alone (measured: blending everything raised furniture hits 408 -> 333 only by luck, Loc04 45 -> 162)
            NJ={}
            for g in r:
                u=(g-a)/(b-a); NJ[g]=blend(A0,B0,u*u*(3-2*u))
            po=sum(pen(PP[wf[g][0].a],t[g][:24]) for g in r); pn=sum(pen(PP[wf[g][0].a],NJ[g][:24]) for g in r)
            jumpy=any(np.linalg.norm(t[x][0,:2]-t[y][0,:2])>.3 for x,y in zip([a]+r,r+[b]) if y-x==1)   # a one-frame jump off camera is worse than a furniture touch off camera
            if pn>po and not jumpy: log.append(dict(id=i,t0=round(a/FPS,2),t1=round(b/FPS,2),d=round(d,2),skip=2)); continue
            for g in r:
                J=NJ[g]; t[g]=J
                w,f=wf[g]; o=OB[(w.a,i)]; o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
                bb=[x for x in o.get("boxes",[]) if int(x["frame"])==f]
                if bb: bb[0]["center"]=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)]
            log.append(dict(id=i,t0=round(a/FPS,2),t1=round(b/FPS,2),n=len(r),d=round(d,2),mv=round(mv,2)))
    for w in Ws:
        p=f"{w.N}/.{OUT}.tmp"; json.dump(S[w.a],open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/off/{k}.json","w")); print(k,"holes",nh,"bridge",nb,"offview",len(log)-1,"frames",sum(x.get("n",0) for x in log),"maxswing",max([x.get("mv",0) for x in log] or [0]),flush=True)
