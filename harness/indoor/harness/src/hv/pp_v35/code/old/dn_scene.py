"""dn_scene.py IN OUT DN MODE: sparse post scene -> scene on the dense frames of DN (copy only).
MODE hold: what the current video shows: each dense frame shows the nearest key frame's people, nothing in between. Reference column.
MODE lerp: joints interpolated between key frames of a track when the two are <= LERP s apart; otherwise nearest key frame within HOLD s."""
import sys,os,json,numpy as np
I,O,DN,MODE=sys.argv[1:5]; LERP=float(os.environ.get("DN_LERP",1.5)); HOLD=float(os.environ.get("DN_HOLD",.35)); VMAX=2.5
sc=json.load(open(I)); cam=json.load(open(DN+"/cameras.json"))["frames"]; kf=sc["frames"]; tk=np.array([float(f["t"]) for f in kf]); fk=np.array([int(f["frame"]) for f in kf]); td=np.array([float(f["t"]) for f in cam]); n=len(cam)
near=[int(fk[np.argmin(np.abs(tk-t))]) for t in td]; tf={int(f):float(t) for f,t in zip(fk,tk)}
sc["frames"]=[dict(frame=j,t=float(td[j]),image=f"{DN}/frames/{j:05d}.jpg",K=c["K"],c2w=c["c2w"]) for j,c in enumerate(cam)]
out=[]
for o in sc["objects"]:
    bs=o.get("boxes") or []
    if str(o.get("id")).startswith("wearer_"): continue
    if not any(int(b.get("frame",-1))>=0 for b in bs): out.append(o); continue
    bm={int(b["frame"]):b for b in bs if int(b.get("frame",-1))>=0}; ps={int(k):np.array(v,float) for k,v in (o.get("poses") or {}).items()}; nb=[]; np_={}
    fs=sorted(ps) if ps else sorted(bm)
    for j,t in enumerate(td):
        k=near[j]
        if MODE=="hold" or not ps:
            if k in bm:
                b=dict(bm[k]); b["frame"]=j; nb.append(b)
                if k in ps: np_[j]=ps[k]
            continue
        i=np.searchsorted(fs,k); a=[f for f in fs if tf[f]<=t][-1:] ; b_=[f for f in fs if tf[f]>t][:1]; J=None
        if a and b_ and tf[b_[0]]-tf[a[0]]<=LERP and np.linalg.norm(ps[a[0]][0]-ps[b_[0]][0])<=.5+VMAX*(tf[b_[0]]-tf[a[0]]):
            w=(t-tf[a[0]])/(tf[b_[0]]-tf[a[0]]); J=(1-w)*ps[a[0]]+w*ps[b_[0]]
        else:
            c=[f for f in a+b_ if abs(tf[f]-t)<=HOLD]
            if c: J=ps[min(c,key=lambda f:abs(tf[f]-t))]
        if J is None: continue
        src=bm.get(a[0] if a else b_[0]) or next(iter(bm.values())); b=dict(src); hz=float(np.ptp(J[:,2])+.17); b.update(frame=j,center=[float(J[:,0].mean()),float(J[:,1].mean()),float(J[:,2].min()-.05+hz/2)],size=[.5,.5,hz]); nb.append(b); np_[j]=J
    if not nb: continue
    o=dict(o); o["boxes"]=nb
    if ps: o["poses"]={str(j):np.round(J,4).tolist() for j,J in np_.items()}
    out.append(o)
sc["objects"]=out; json.dump(sc,open(O,"w")); print(O.split("/")[-1],MODE,len(cam),[(str(o["id"])[:14],len(o["poses"])) for o in out if o.get("poses")][:10])
