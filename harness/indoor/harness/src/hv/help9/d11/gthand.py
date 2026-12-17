#!/usr/bin/env python
"""gthand.py IN OUT KEY...: in frames covered by Xsens the wearer arm is GT: side, presence and pose from the suit, one constant camera-frame shift per side from gt_fit (image fit).
Before coverage the old hand stays; a 0.5 s blend joins them. Parts keep their templates. Phone follows the nearer GT palm."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,glob,os,re,copy
import numpy as np
os.chdir((V2B_HV + "/help9"))
IN,OUT=sys.argv[1:3]; KEYS=sys.argv[3:]; PALM=.09; BL=8
MED={"r":[.065,-.04,0.],"l":[-.04,-.055,0.]}
def wins(k):
    r=[]
    for d in glob.glob(f"pp10/{k}_*_*/row.mp4"):
        m=re.search(r"_(\d+)_(\d+)/row.mp4$",d)
        if m and d.split("/")[1]==f"{k}_{m.group(1)}_{m.group(2)}": r.append((int(m.group(1)),int(m.group(2))))
    return sorted(r)
def frame(x,yhint):
    x=x/max(np.linalg.norm(x),1e-6); y=yhint-x*(yhint@x); n=np.linalg.norm(y)
    if n<1e-4: y=np.cross(x,[0,0,1.]); n=np.linalg.norm(y)
    y=y/n; return np.c_[x,y,np.cross(x,y)]
def ortho(R):
    u,_,v=np.linalg.svd(R); return u@v
def blend(a,b,al):
    """a old box, b GT box, al 0..1 towards GT: no jump at the edge of Xsens coverage"""
    o=dict(b); o["center"]=[round(float(x),4) for x in (1-al)*np.array(a["center"],float)+al*np.array(b["center"],float)]
    o["size"]=[round(float(x),3) for x in (1-al)*np.array(a["size"],float)+al*np.array(b["size"],float)]
    if a.get("R") is not None and b.get("R") is not None: o["R"]=np.round(ortho((1-al)*np.array(a["R"],float).reshape(3,3)+al*np.array(b["R"],float).reshape(3,3)),5).tolist()
    return o
for k in KEYS:
    if not (os.path.exists(f"d10/gt/{k}.npz") and os.path.exists(f"d10/gt/{k}.fit.json")):   # no Xsens here (Loc26, EgoBody): pass through
        for a,b in wins(k):
            N=f"pp10/{k}_{a}_{b}"; s_=json.load(open(f"{N}/{IN}")); json.dump(s_,open(N+"/."+OUT+".tmp","w")); os.replace(N+"/."+OUT+".tmp",N+"/"+OUT)
        print(k,"no GT, passed through",flush=True); continue
    g=dict(np.load(f"d10/gt/{k}.npz")); t=g["t"]; F=json.load(open(f"d10/gt/{k}.fit.json"))["fit"]; n=0; tmpl={}
    D={s:(np.array(F[s]["d"],float) if F[s].get("n",0)>=20 and "after" in F[s] else np.array(MED[s])) for s in "rl"}
    W=wins(k)
    for a,b in W:     # templates from anywhere in the recording
        f=f"pp10/{k}_{a}_{b}/{IN}"
        for o in json.load(open(f))["objects"]:
            i=str(o.get("id",""))
            if re.match(r"wearer_(grip|forearm|uarm)_[LR]$",i) and i not in tmpl: tmpl[i]={x:y for x,y in o.items() if x!="boxes"}
        if len(tmpl)==6: break
    for s,o in (("L","R"),("R","L")):
        for p in ("grip","forearm","uarm"):
            if f"wearer_{p}_{s}" not in tmpl and f"wearer_{p}_{o}" in tmpl: tmpl[f"wearer_{p}_{s}"]=dict(tmpl[f"wearer_{p}_{o}"],id=f"wearer_{p}_{s}")
    for a,b in W:
        N=f"pp10/{k}_{a}_{b}"; s_=json.load(open(f"{N}/{IN}")); cf=json.load(open(N+"/cameras.json"))["frames"]
        idx={f:int(np.argmin(abs(t-c["t"]))) for f,c in enumerate(cf)}; cov={f for f,j in idx.items() if abs(t[j]-cf[f]["t"])<.05}
        if not cov:
            json.dump(s_,open(N+"/."+OUT+".tmp","w")); os.replace(N+"/."+OUT+".tmp",N+"/"+OUT); continue
        new={}; palm={}
        for f in sorted(cov):
            j=idx[f]; C=np.array(cf[f]["c2w"],float)
            for sd,S in (("r","R"),("l","L")):
                sh=C[:3,:3]@D[sd]; e=g[f"{sd}_fa"][j][:3,3]+sh; w=g[f"{sd}_h"][j][:3,3]+sh; u=g[f"{sd}_ua"][j][:3,3]+sh*.5
                Rh=g[f"{sd}_h"][j][:3,:3]; d=w-e; x=d/max(np.linalg.norm(d),1e-6)
                # hand long axis = the hand segment axis closest to the forearm line, so a bent wrist stays bent
                ax=Rh[:,int(np.argmax(abs(Rh.T@x)))]; ax=ax*np.sign(ax@x); yh=Rh[:,int(np.argmin(abs(Rh.T@x)))]
                c=w+PALM*ax; palm[(sd,f)]=c
                new.setdefault(f"wearer_grip_{S}",[]).append(dict(frame=f,center=[round(float(v),4) for v in c],size=[.18,.1,.04],R=np.round(frame(ax,yh),5).tolist()))
                new.setdefault(f"wearer_forearm_{S}",[]).append(dict(frame=f,center=[round(float(v),4) for v in (e+w)/2],size=[round(float(np.linalg.norm(w-e)),3),.055,.055],R=np.round(frame(x,np.array([0,0,1.])),5).tolist()))
                new.setdefault(f"wearer_uarm_{S}",[]).append(dict(frame=f,center=[round(float(v),4) for v in (u+e)/2],size=[round(float(np.linalg.norm(e-u)),3),.07,.07],R=np.round(frame(e-u,np.array([0,0,1.])),5).tolist()))
        objs=[]; old={}
        for o in s_["objects"]:
            i=str(o.get("id",""))
            if re.match(r"wearer_(grip|forearm|uarm)_[LR]$",i):
                old[i]={int(b_["frame"]):b_ for b_ in o.get("boxes") or []}
                keep=[b_ for b_ in o.get("boxes") or [] if int(b_["frame"]) not in cov]
                if keep: pass
                old[i+"_keep"]=keep
            else: objs.append(o)
        for i,B in new.items():
            T=tmpl.get(i)
            if T is None: continue
            B2=[]
            for b_ in B:
                f=int(b_["frame"]); dist=min(cf[f]["t"]-t[0],t[-1]-cf[f]["t"])*15; ob=old.get(i,{}).get(f)
                B2.append(blend(ob,b_,(dist+1)/(BL+1)) if ob is not None and dist<BL else b_)
            B=B2; bx=sorted(old.get(i+"_keep",[])+B,key=lambda z:int(z["frame"]))
            T=dict(T)
            if "grip" not in i: T["lparts"]=[dict(q,rgb=[.066,.066,.106]) for q in T.get("lparts") or []]
            objs.append(dict(T,boxes=bx,gt_src="xsens hand-relative, side from suit"))
        # phone follows the nearer GT palm (move by the change of that palm)
        for o in objs:
            if o.get("id")!="wearer_phone": continue
            for b_ in o.get("boxes") or []:
                f=int(b_["frame"])
                if f not in cov: continue
                c=np.array(b_["center"],float); q=min("rl",key=lambda sd:np.linalg.norm(c-palm[(sd,f)]))
                og=old.get("wearer_grip_"+q.upper(),{}).get(f)
                if og is not None: b_["center"]=[round(float(v),4) for v in c+palm[(q,f)]-np.array(og["center"],float)]
        s2=dict(s_,objects=objs); json.dump(s2,open(N+"/."+OUT+".tmp","w")); os.replace(N+"/."+OUT+".tmp",N+"/"+OUT); n+=len(cov)
    print(k,"gt frames",n,"shift",{a:b.tolist() for a,b in D.items()},flush=True)
