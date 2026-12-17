#!/usr/bin/env python
"""armside.py IN OUT KEY...: a whole run of the wearer hand labelled on the wrong side (outside Xsens coverage). Replaces handfix side (mirror, which tore the arm off).
check : per frame the arm mask from the bottom edge reaching the palm votes left / right (palm not near the bottom edge). Measured on Loc04 GT frames: 56 of 58 decisive votes right.
wrong : run with >= MINV decisive votes and >= RATIO on the other side, and the other hand drawn in at most BOTH of its frames.
fix   : the palm stays where it is. The run moves to the other side's label; shoulder is taken from the nearest good frame of that side in the camera frame, elbow by two-link IK with that side's bone lengths, so arm and hand stay joined.
        frames where the other side already has a hand: the wrong one goes (one hand drawn twice).
GT frames are never touched. Log d12/armside/KEY.json."""
import os
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,copy
sys.path.insert(0,(V2B_HV + "/help9/d12"))
A=sys.argv; sys.argv=A[:1]
from armlib import *
import armlib
os.chdir((V2B_HV + "/help9")); IN,OUT=A[1:3]; KEYS=A[3:]; MINV=5; RATIO=.8; PALM=.09; GAPF=4; STEP=2; VMAX=.8; BOTH=.3
os.makedirs("d12/armside",exist_ok=True)
def frame(x,yh):
    x=x/max(np.linalg.norm(x),1e-6); y=yh-x*(yh@x); n=np.linalg.norm(y)
    if n<1e-4: y=np.cross(x,[0,0,1.]); n=np.linalg.norm(y)
    y=y/n; return np.c_[x,y,np.cross(x,y)]
def ends(b):
    R=np.array(b["R"],float).reshape(3,3); s=np.array(b["size"],float); i=int(np.argmax(s)); c=np.array(b["center"],float); return c-R[:,i]*s[i]/2,c+R[:,i]*s[i]/2,float(s[i])
def joints(gb,fb,ub):
    """world shoulder, elbow, wrist from the boxes of one frame"""
    P=np.array(gb["center"],float); a,b,lf=ends(fb); w,e=(a,b) if np.linalg.norm(a-P)<np.linalg.norm(b-P) else (b,a)
    c,d,lu=ends(ub); sh=c if np.linalg.norm(c-e)>np.linalg.norm(d-e) else d
    return sh,e,w,lf,lu
def ik(sh,w,hint,lu,lf):
    d=w-sh; D=float(np.clip(np.linalg.norm(d),abs(lu-lf)+.02,lu+lf-.01)); n=d/max(np.linalg.norm(d),1e-6); a=(lu*lu-lf*lf+D*D)/(2*D); h=np.sqrt(max(lu*lu-a*a,0)); p=hint-n*(hint@n); p=p/max(np.linalg.norm(p),1e-6)
    return sh+n*a+p*h, sh+n*D
for k in KEYS:
    gt=f"d10/gt/{k}.npz"; tt=np.load(gt)["t"] if os.path.exists(gt) and os.path.exists(f"d10/gt/{k}.fit.json") else None
    Ws=L.load(k); S={}; log=dict(runs=[],fixed=[]); FPS=15
    Bx={}; cov={}; order=[]
    for w in Ws:
        s=json.load(open(f"{w.N}/{IN}")); S[w.a]=s; cf=json.load(open(w.N+"/cameras.json"))["frames"]
        cov[w.a]=set() if tt is None else {f for f,c in enumerate(cf) if np.abs(tt-c["t"]).min()<.05}
        P=wearer_ids(s); Bx[w.a]={i:{int(b["frame"]):b for b in o.get("boxes") or []} for i,o in P.items()}
    # runs per side over the whole recording; global time a*15+f
    runs={}
    for sd in "LR":
        G=sorted((w.a*FPS+f,w,f) for w in Ws for f in Bx[w.a].get(f"wearer_grip_{sd}",{}) if f not in cov[w.a]) if False else sorted(((w.a*FPS+f,id(w),f,w) for w in Ws for f in Bx[w.a].get(f"wearer_grip_{sd}",{}) if f not in cov[w.a]),key=lambda x:x[0])
        r=[]
        for g,_,f,w in G:
            if r and g-r[-1][-1][0]<=GAPF: r[-1].append((g,f,w))
            else: r.append([(g,f,w)])
        runs[sd]=r
    bad=[]
    for sd in "LR":
        for r in runs[sd]:
            own=opp=0
            for g,f,w in r[::STEP]:
                if not L.sam(w,k): continue
                c=np.array(Bx[w.a][f"wearer_grip_{sd}"][f]["center"],float)[None]; u,v,ok=L.pix(w,c,f)
                if not ok[0] or v[0]>VMAX*w.H: continue
                e=armlib.entry(w,f,u[0],v[0])
                if e is None or abs(e[0]-u[0])<=GAP*w.W: continue
                left=e[0]<u[0]; own+=left==(sd=="L"); opp+=left!=(sd=="L")
            rec=dict(side=sd,t0=round(float(r[0][0])/FPS,2),t1=round(float(r[-1][0])/FPS,2),n=len(r),own=int(own),opp=int(opp)); log["runs"].append(rec)
            O_="L" if sd=="R" else "R"; both=sum(f in Bx[w.a].get(f"wearer_grip_{O_}",{}) for g,f,w in r)/len(r); rec["both"]=round(both,2)
            if own+opp>=MINV and opp>=RATIO*(own+opp) and both<=BOTH: bad.append((sd,r,rec))   # both hands drawn most of the run: both real, the vote reaches the other arm (Loc47 lost 1179 hands without this)
    badf={(sd,g) for sd,r,_ in bad for g,_,_ in r}
    # good reference frames per side, camera frame
    ref={"L":[],"R":[]}
    for w in Ws:
        T=w.T
        for sd in "LR":
            g_,f_,u_=(Bx[w.a].get(f"wearer_{p}_{sd}",{}) for p in("grip","forearm","uarm"))
            for f in g_:
                if f in f_ and f in u_ and (sd,w.a*FPS+f) not in badf:
                    sh,e,wr,lf,lu=joints(g_[f],f_[f],u_[f]); C=T[f]; ref[sd].append((w.a*FPS+f,(sh-C[:3,3])@C[:3,:3],(e-C[:3,3])@C[:3,:3],lf,lu,np.array(g_[f]["R"],float).reshape(3,3).T@C[:3,:3] if False else C[:3,:3].T@np.array(g_[f]["R"],float).reshape(3,3)))
    tmpl={}
    for w in Ws:
        for o in S[w.a]["objects"]:
            i=str(o.get("id",""))
            if re.match(r"wearer_(grip|forearm|uarm)_[LR]$",i) and i not in tmpl: tmpl[i]={x:y for x,y in o.items() if x!="boxes"}
    for sd,r,rec in bad:
        O="L" if sd=="R" else "R"
        if not ref[O]: log["fixed"].append(dict(rec,skip="no reference of the other side")); continue
        gs=np.array([x[0] for x in ref[O]]); moved=dropped=0
        # two ends of the run may touch different references: use the nearest to the run's end that touches the other side, else nearest overall
        mid=r[len(r)//2][0]; R0=ref[O][int(np.argmin(np.minimum(abs(gs-r[0][0]),abs(gs-r[-1][0]))))]
        rsh,rel,lf,lu,rgR=R0[1],R0[2],R0[3],R0[4],R0[5]
        for g,f,w in r:
            GB=Bx[w.a]; gb=GB[f"wearer_grip_{sd}"].pop(f); fb=GB.get(f"wearer_forearm_{sd}",{}).pop(f,None); ub=GB.get(f"wearer_uarm_{sd}",{}).pop(f,None)
            if f in GB.get(f"wearer_grip_{O}",{}): dropped+=1; continue
            C=w.T[f]; Rc=C[:3,:3]; t=C[:3,3]; P=(np.array(gb["center"],float)-t)@Rc; sh=rsh.copy(); wr=P-PALM*(P-sh)/np.linalg.norm(P-sh)
            for _ in range(2):
                e,wr2=ik(sh,wr,rel-rsh,lu,lf); ax=(P-e)/max(np.linalg.norm(P-e),1e-6); wr=P-PALM*ax
            e,wr2=ik(sh,wr,rel-rsh,lu,lf); W=lambda q:q@Rc.T+t
            gw=dict(gb,R=np.round(Rc@frame(ax,rgR[:,1]),5).tolist())
            fw=dict(fb or gb,frame=f,center=[round(float(x),4) for x in W((e+wr2)/2)],size=[round(float(np.linalg.norm(wr2-e)),3),.055,.055],R=np.round(frame(Rc@(wr2-e),np.array([0,0,1.])),5).tolist())
            uw=dict(ub or gb,frame=f,center=[round(float(x),4) for x in W((sh+e)/2)],size=[round(float(np.linalg.norm(e-sh)),3),.07,.07],R=np.round(frame(Rc@(e-sh),np.array([0,0,1.])),5).tolist())
            for p,b in (("grip",gw),("forearm",fw),("uarm",uw)): GB.setdefault(f"wearer_{p}_{O}",{})[f]=b
            moved+=1
        log["fixed"].append(dict(rec,to=O,moved=moved,dropped=dropped,ref_t=round(float(R0[0])/FPS,2)))
    for w in Ws:
        s=S[w.a]; rest=[o for o in s["objects"] if not re.match(r"wearer_(grip|forearm|uarm)_[LR]$",str(o.get("id","")))]; old={str(o["id"]):o for o in s["objects"] if str(o.get("id","")) .startswith("wearer_")}
        for i,B in Bx[w.a].items():
            if not B: continue
            T=old.get(i) or tmpl.get(i) or dict(tmpl[i.replace("_L","_#").replace("_R","_L").replace("_#","_R")],id=i)
            rest.append(dict(T,boxes=[B[f] for f in sorted(B)]))
        t_=f"{w.N}/.{OUT}.tmp"; json.dump(dict(s,objects=rest),open(t_,"w")); os.replace(t_,f"{w.N}/{OUT}")
    json.dump(log,open(f"d12/armside/{k}.json","w")); print(k,"runs",len(log["runs"]),"wrong",len(bad),log["fixed"],flush=True)
