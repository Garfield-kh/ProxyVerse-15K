#!/usr/bin/env python
"""seamfix.py IN OUT KEY...: window joins of the wearer hand, arm and phone (Loc29 72 s: phone gone 0.8 s before the join, hand somewhere else after it). They ride on the camera, so everything is done in camera coordinates.
hold : object present on both sides of a join, missing <= HOLD frames next to it: filled with the nearest box held fixed to the camera.
blend: place of the object differs across the join by > TOL: the difference is spread over FADE frames each side.
Also drops dynamic objects with no boxes (they crash the renderer). People are not touched. Log d17/seam/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob,collections
import numpy as np
os.chdir((V2B_HV + "/help9")); IN,OUT=sys.argv[1:3]; KEYS=sys.argv[3:]; FPS=15; HOLD=20; FADE=15; TOL=.03; os.makedirs("d17/seam",exist_ok=True)
for k in KEYS:
    D=sorted((d for d in glob.glob(f"pp10/{k}_*_*") if re.search(rf"{k}_\d+_\d+$",d) and os.path.exists(f"{d}/{IN}")),key=lambda d:int(re.search(r"_(\d+)_\d+$",d).group(1)))
    W=[]; log=dict(hold=[],blend=[],color=[])
    for d in D:
        m=re.search(r"_(\d+)_(\d+)$",d); s=json.load(open(f"{d}/{IN}")); c=json.load(open(d+"/cameras.json"))["frames"]; W.append(dict(d=d,a=int(m[1]),b=int(m[2]),s=s,T=np.array([x["c2w"] for x in c],float),n=len(c)))
    # one arm, one colour for the whole recording: the colour of the window where that part is drawn longest (Loc29: brown before 72 s, black after)
    best={}
    for w in W:
        for o in w["s"]["objects"]:
            i=str(o.get("id",""))
            if i.startswith("wearer_") and o.get("lparts") and o.get("boxes") and len(o["boxes"])>best.get(i,(0,))[0]: best[i]=(len(o["boxes"]),[p_.get("rgb") for p_ in o["lparts"]])
    for w in W:
        for o in w["s"]["objects"]:
            i=str(o.get("id",""))
            if i in best and o.get("lparts") and len(o["lparts"])==len(best[i][1]):
                for p_,c_ in zip(o["lparts"],best[i][1]):
                    if c_ is not None and p_.get("rgb")!=c_: p_["rgb"]=c_; log["color"].append(dict(id=i,t=w["a"],f="lparts"))
    def obj(w): return {str(o["id"]):o for o in w["s"]["objects"] if str(o.get("id","")).startswith("wearer_") and o.get("boxes")}
    def rel(w,b):
        T=w["T"][int(b["frame"])]; return T[:3,:3].T@(np.array(b["center"],float)-T[:3,3]), T[:3,:3].T@np.array(b["R"],float).reshape(3,3) if "R" in b else None
    def absb(w,f,c,R,src):
        T=w["T"][f]; n=dict(src); n["frame"]=f; n["center"]=(T[:3,:3]@c+T[:3,3]).round(4).tolist()
        if R is not None: n["R"]=(T[:3,:3]@R).round(5).tolist()
        return n
    for p,q in zip(W,W[1:]):
        if abs(p["a"]+p["n"]/FPS-q["a"])>.2: continue
        P,Q=obj(p),obj(q)
        for i in set(P)&set(Q):
            a,b=P[i],Q[i]; a["boxes"].sort(key=lambda x:int(x["frame"])); b["boxes"].sort(key=lambda x:int(x["frame"]))
            la=a["boxes"][-1]; fb=b["boxes"][0]; ga=p["n"]-1-int(la["frame"]); gb=int(fb["frame"])
            if ga>HOLD or gb>HOLD: continue
            if ga>0:
                c,R=rel(p,la)
                for f in range(int(la["frame"])+1,p["n"]): a["boxes"].append(absb(p,f,c,R,la))
                log["hold"].append(dict(id=i,t=q["a"],n=ga,side="before"))
            if gb>0:
                c,R=rel(q,fb); b["boxes"]=[absb(q,f,c,R,fb) for f in range(gb)]+b["boxes"]
                log["hold"].append(dict(id=i,t=q["a"],n=gb,side="after"))
            for f_ in ("color","tint_rgb"):
                if a.get(f_)!=b.get(f_) and f_ in a and f_ in b: log["color"].append(dict(id=i,t=q["a"],f=f_)); b[f_]=a[f_]
        # one shift per arm: hand, forearm and upper arm move together or the wrist comes apart (seen Loc29 72.0 s)
        E={}
        for i in set(P)&set(Q):
            if P[i]["boxes"] and Q[i]["boxes"] and int(P[i]["boxes"][-1]["frame"])==p["n"]-1 and int(Q[i]["boxes"][0]["frame"])==0: E[i]=rel(q,Q[i]["boxes"][0])[0]-rel(p,P[i]["boxes"][-1])[0]
        for i,e in E.items():
            e=E.get(re.sub(r"forearm|uarm","grip",i),e)
            if np.linalg.norm(e)<=TOL: continue
            for w,sg,seq in ((p,1,P[i]["boxes"][-FADE:]),(q,-1,Q[i]["boxes"][:FADE])):
                L=len(seq)
                for x,y in enumerate(seq):
                    al=.5*((x+1)/L if sg==1 else 1-x/L); c,_=rel(w,y); T=w["T"][int(y["frame"])]; y["center"]=(T[:3,:3]@(c+sg*al*e)+T[:3,3]).round(4).tolist()
            log["blend"].append(dict(id=i,t=q["a"],d=round(float(np.linalg.norm(e)),3)))
    for w in W:
        s=w["s"]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="dynamic" and not o.get("boxes"))]
        t=f"{w['d']}/.{OUT}.tmp"; json.dump(s,open(t,"w")); os.replace(t,f"{w['d']}/{OUT}")
    json.dump(log,open(f"d17/seam/{k}.json","w")); print(k,"hold",len(log["hold"]),sum(x["n"] for x in log["hold"]),"blend",len(log["blend"]),"max",max([x["d"] for x in log["blend"]] or [0]),"color",len(log["color"]),flush=True)
