#!/usr/bin/env python
"""idm.py IN OUT KEY...: one person = one id = one colour over the whole recording.
join : a ends, b starts within GAP frames, within NEAR m, never on screen together -> same id
dup  : a and b overlap, roots stay within DUP m through the overlap -> same body drawn twice; shorter copy loses the overlap frames, then join
After joining, people on screen together must not share a colour: an id is re-hashed if so. Reads pp10/WIN/IN, writes pp10/WIN/OUT."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,json,glob,os,re,collections
import numpy as np
P=(V2B_PROJ); sys.path.insert(0,f"{P}/code/common/scripts")
import gpu_render as GR
os.chdir((V2B_HV + "/help9"))
IN,OUT=sys.argv[1:3]; KEYS=sys.argv[3:]; GAP=4; NEAR=.6; DUP=.25
def wins(k):
    r=[]
    for d in glob.glob(f"pp10/{k}_*_*/row.mp4"):
        m=re.search(r"_(\d+)_(\d+)/row.mp4$",d)
        if m and d.split("/")[1]==f"{k}_{m.group(1)}_{m.group(2)}": r.append((int(m.group(1)),int(m.group(2))))
    return sorted(r)
def col(i): return int(GR.h01(i)*len(GR.SHIRTS))
for k in KEYS:
    W=[]; base=0; tl=collections.defaultdict(dict)   # id -> global frame -> root
    for a,b in wins(k):
        N=f"pp10/{k}_{a}_{b}"; f=N+"/"+IN
        if not os.path.exists(f): f=N+"/scene_q.json"
        if not os.path.exists(f): f=N+"/scene_m.json"
        s=json.load(open(f)); n=len(json.load(open(N+"/cameras.json"))["frames"]); W.append((N,s,base))
        for o in s["objects"]:
            if o.get("kind")!="human": continue
            ps=o.get("poses") or {}
            for bx in o.get("boxes") or []:
                g=int(bx.get("frame",-1))
                if 0<=g<n: tl[str(o["id"])][base+g]=np.array(ps[str(g)],float)[0] if str(g) in ps else np.array(bx["center"],float)
        base+=n
    par={i:i for i in tl}
    def find(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    members=lambda r:[i for i in tl if find(i)==r]
    drop=collections.defaultdict(set); nj=nd=0
    ids=sorted(tl,key=lambda i:min(tl[i]))
    for a in ids:
        for b in ids:
            if a==b or find(a)==find(b): continue
            A,B=tl[a],tl[b]; ov=sorted((set(A)-drop[a])&(set(B)-drop[b]))
            if ov:
                if len(ov)>=2 and float(np.median([np.linalg.norm(A[f]-B[f]) for f in ov]))<DUP and min(A)<=min(B):
                    lose=b if len(A)>=len(B) else a
                    drop[lose]|=set(ov); nd+=1
                    ga=[i for r in (find(a),find(b)) for i in members(r)]
                    if not any(set(tl[x])-drop[x]&(set(tl[y])-drop[y]) for x in ga for y in ga if x<y): par[find(b)]=find(a)
                continue
            ea=max(A); sb=min(B)
            if 0<sb-ea<=GAP and float(np.linalg.norm(A[ea]-B[sb]))<NEAR:
                ga=members(find(a))+members(find(b))
                if not any((set(tl[x])-drop[x])&(set(tl[y])-drop[y]) for x in ga for y in ga if x<y): par[find(b)]=find(a); nj+=1
    # name of each group: its longest member
    name={}
    for r in {find(i) for i in tl}:
        m=members(r); name[r]=max(m,key=lambda i:len(tl[i]))
    frames={r:set().union(*[set(tl[i])-drop[i] for i in members(r)]) for r in name}
    used=[]; rn=0
    for r in sorted(name,key=lambda r:-len(frames[r])):
        c=name[r]; t=0
        while any(col(c)==col(name[q]) and frames[r]&frames[q] for q in used):
            t+=1; c=f"{name[r]}c{t}"; rn+=1
            if t>40: break
        name[r]=c; used.append(r)
    for N,s,b0 in W:
        out=[]; byid={}
        for o in s["objects"]:
            if o.get("kind")!="human": out.append(o); continue
            i=str(o["id"]); kill=drop.get(i,set())
            o=dict(o); o["boxes"]=[x for x in o.get("boxes") or [] if b0+int(x.get("frame",-1)) not in kill]
            o["poses"]={f:v for f,v in (o.get("poses") or {}).items() if b0+int(f) not in kill}
            if not o["boxes"]: continue
            n=name[find(i)] if i in par else i; o["id_before"]=i; o["id"]=n
            if n in byid:   # two pieces of one person inside this window
                q=byid[n]; q["boxes"]=sorted(q["boxes"]+o["boxes"],key=lambda x:x.get("frame",0)); q["poses"].update(o["poses"])
            else: byid[n]=o; out.append(o)
        s=dict(s,objects=out); t=N+"/."+OUT+".tmp"; json.dump(s,open(t,"w")); os.replace(t,N+"/"+OUT)
    print(k,"ids",len(tl),"->",len(name),"joined",nj,"dups",nd,"recolour",rn,flush=True)
