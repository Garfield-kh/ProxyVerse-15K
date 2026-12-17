#!/usr/bin/env python
"""cdet.py OUT.json SCENEFILES KEY...: frame-by-frame continuity of what is drawn, whole recording, 15 fps, across window joins.
Entities: people, wearer hand/forearm/phone, other dynamic objects. Frame t -> t+1 is matched by physical place, not by id.
appear / vanish : entity with no partner on the next/previous frame, well inside the picture (at a picture edge it may just walk out)
recolor         : partner has another draw colour (colour comes from the id hash, so a new id can recolour a person)
jump            : same id moves more than the limit in one frame
Occlusion is not known here: an appear/vanish can be a person passing behind a wall. Counts are upper bounds until occ.py filters them."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,glob,json,os,re,collections
import numpy as np
P=(V2B_PROJ); sys.path.insert(0,f"{P}/code/common/scripts")
import gpu_render as GR
os.chdir((V2B_HV + "/help9"))
out=sys.argv[1]; SF=sys.argv[2].split(","); keys=sys.argv[3:]
LIM=dict(person=.40,hand=.30,obj=.40); MATCH=dict(person=.70,hand=.35,obj=.50); MARG=.04; MINH=45
def cls(o):
    i=str(o.get("id",""))
    if o.get("kind")=="human": return "person"
    if i.startswith("wearer_"): return "hand"
    if o.get("kind")=="dynamic" and o.get("category")!="front_tape": return "obj"
def colour(o):
    if o.get("kind")=="human": return int(GR.h01(o["id"])*len(GR.SHIRTS))
    if str(o.get("id","")).startswith("wearer_"): return 0
    return str(o.get("category")).split("__#")[0]
def base(i): return re.sub(r"_h\d+$","",str(i))
def windows(k):
    r=[]
    for d in glob.glob(f"pp10/{k}_*_*/row.mp4"):
        m=re.search(r"_(\d+)_(\d+)/row.mp4$",d)
        if m and d.split("/")[1]==f"{k}_{m.group(1)}_{m.group(2)}": r.append((int(m.group(1)),int(m.group(2))))
    r=sorted(r)
    if k=="ego_cab_h_tables_r1": r=[w for w in r if w[1]!=18]
    return r
R={}
for k in keys:
    seq=[]  # one entry per frame: t, cam, K, W, H, list of (class,id,colour,pos3,bbox)
    for a,b in windows(k):
        N=f"pp10/{k}_{a}_{b}"; f=next((x for x in SF if os.path.exists(f"{N}/{x}")),None)
        s=json.load(open(f"{N}/{f}")); cj=json.load(open(N+"/cameras.json")); cf=cj["frames"]; W,H=cj["width"],cj["height"]
        per=collections.defaultdict(list)
        for o in s["objects"]:
            c=cls(o)
            if not c: continue
            col=colour(o); ps=o.get("poses") or {}
            for bx in o.get("boxes") or []:
                g=int(bx.get("frame",-1))
                if g<0: continue
                J=np.array(ps[str(g)],float)[:24] if str(g) in ps else None
                per[g].append((c,str(o["id"]),col,J[0] if J is not None else np.array(bx["center"],float),J if J is not None else np.array(bx["center"],float)[None]+np.array([[0,0,0]])))
        for g,fr in enumerate(cf):
            seq.append(dict(t=fr["t"],T=np.array(fr["c2w"],float),K=np.array(fr["K"],float),W=W,H=H,e=per.get(g,[])))
    def vis(q,e):
        P3=e[4]; T=q["T"]; c=(P3-T[:3,3])@T[:3,:3]; z=c[:,2]
        if (z>.12).mean()<.6: return None
        u=q["K"][0,0]*c[:,0]/np.maximum(z,.05)+q["K"][0,2]; v=q["K"][1,1]*c[:,1]/np.maximum(z,.05)+q["K"][1,2]; W,H=q["W"],q["H"]
        cu,cv=np.median(u),np.median(v); m=MARG
        inner=m*W<cu<(1-m)*W and m*H<cv<(1-m)*H
        return inner,float(v.max()-v.min()),float(u.min()),float(u.max()),float(v.min()),float(v.max())
    def pan(i,e,step):
        """the camera brought it in or took it out: within 6 frames this spot is out of the picture"""
        P3=e[3][None]
        for j in range(1,7):
            q=i+step*j
            if not 0<=q<len(seq): return False
            r=seq[q]; T=r["T"]; c=(P3-T[:3,3])@T[:3,:3]; z=c[0,2]
            if z<.12: return True
            u=r["K"][0,0]*c[0,0]/z+r["K"][0,2]; v=r["K"][1,1]*c[0,1]/z+r["K"][1,2]
            if not(0<=u<r["W"] and 0<=v<r["H"]): return True
        return False
    ev=[]; C=collections.Counter()
    for i in range(len(seq)-1):
        A,B=seq[i],seq[i+1]
        if B["t"]-A["t"]>.2: C["time_gap"]+=1; continue
        for cl in ("person","hand","obj"):
            a=[e for e in A["e"] if e[0]==cl]; b=[e for e in B["e"] if e[0]==cl]; ua=set(range(len(a))); ub=set(range(len(b)))
            prs=sorted((float(np.linalg.norm(x[3]-y[3])),p,q) for p,x in enumerate(a) for q,y in enumerate(b))
            # hands: same part only
            for d,p,q in prs:
                if p in ua and q in ub and d<MATCH[cl] and (cl!="hand" or base(a[p][1]).rsplit("_",1)[0]==base(b[q][1]).rsplit("_",1)[0]):
                    ua.discard(p); ub.discard(q)
                    x,y=a[p],b[q]
                    if x[2]!=y[2]:
                        v=vis(B,y)
                        if v: ev.append(dict(type="recolor",cl=cl,t=round(B["t"],2),a=x[1],b=y[1])); C[f"recolor_{cl}"]+=1
                    if base(x[1])==base(y[1]) and d>LIM[cl]:
                        if vis(B,y): ev.append(dict(type="jump",cl=cl,t=round(B["t"],2),a=x[1],d=round(d,2))); C[f"jump_{cl}"]+=1
            for p in ua:
                x=a[p]
                if any(base(y[1])==base(x[1]) for y in b):  # same id still there: jump larger than match limit
                    y=next(y for y in b if base(y[1])==base(x[1]))
                    if vis(B,y): ev.append(dict(type="jump",cl=cl,t=round(B["t"],2),a=x[1],d=round(float(np.linalg.norm(x[3]-y[3])),2))); C[f"jump_{cl}"]+=1
                    continue
                v=vis(A,x)
                if v and v[0] and (cl!="person" or v[1]>=MINH) and not (cl=="person" and pan(i,x,1)):
                    ev.append(dict(type="vanish",cl=cl,t=round(A["t"],2),a=x[1],h=round(v[1]),p=[round(float(z),3) for z in x[3]])); C[f"vanish_{cl}"]+=1
            for q in ub:
                y=b[q]
                if any(base(x[1])==base(y[1]) for x in a): continue
                v=vis(B,y)
                if v and v[0] and (cl!="person" or v[1]>=MINH) and not (cl=="person" and pan(i+1,y,-1)):
                    ev.append(dict(type="appear",cl=cl,t=round(B["t"],2),a=y[1],h=round(v[1]),p=[round(float(z),3) for z in y[3]])); C[f"appear_{cl}"]+=1
    R[k]=dict(c=dict(C),ev=ev,sec=round(seq[-1]["t"]-seq[0]["t"],1) if seq else 0); print(k,dict(C),flush=True)
json.dump(R,open(out,"w"))
