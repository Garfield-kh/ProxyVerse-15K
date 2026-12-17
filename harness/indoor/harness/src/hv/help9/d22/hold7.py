#!/usr/bin/env python
"""hold.py [--dry] KEY...: person drawn only part of the time the photo shows them (Loc29 97.9 seen). Hold the first/last pose of a track, frame by frame, as long as the held body stays on a SAM person mask (>=40% of body on mask, 3 misses allowed, at most 2 s), also over a window join when nobody picks the person up there. Refuses when another drawn person is on the same spot. Only tracks seam3.py flagged (d7/seam3.json). Writes scene_m.json."""
import sys,glob,json,os,numpy as np,collections,copy
dry="--dry" in sys.argv; keys=[a for a in sys.argv[1:] if a!="--dry"]
PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]; BC=np.array(PAR[1:]); BK=np.arange(1,24); BW=np.linspace(.1,.9,5)[None,:,None]; MAXH=30; TH=.4
def bodyJ(v,o):
    J=np.array(v,float)[:24]*float(o.get("pose_units_to_m",1.)); return np.vstack([J,(J[BC][:,None]*(1-BW)+J[BK][:,None]*BW).reshape(-1,3)])
class Wn: pass
def load(k,a,b):
    w=Wn(); w.a,w.b=a,b; w.N=f"pp10/{k}_{a}_{b}"; f=next(x for x in("scene_m.json","scene_l.json","scene_r.json") if os.path.exists(f"{w.N}/{x}")); w.s=json.load(open(f"{w.N}/{f}"))
    cj=json.load(open(w.N+"/cameras.json")); c=cj["frames"]; w.W,w.H=cj["width"],cj["height"]; w.T=np.array([x["c2w"] for x in c],float); w.K=np.array(c[0]["K"],float); w.n=len(c)
    sd=json.load(open(f"{w.N}/sam/{k}.json")); w.SM=np.load(f"{w.N}/sam/{k}.npz")["m"]; w.PM=collections.defaultdict(list); w.mk={}; w.dirty=False
    for r in sd["dets"]:
        if r["prompt"]=="person": w.PM[int(r["frame"])].append(r["row"])
    return w
def mask(w,f):
    if f not in w.mk:
        u=np.zeros((w.H,w.W),bool)
        for r in w.PM.get(f,[]): u|=np.unpackbits(w.SM[r])[:w.W*w.H].reshape(w.H,w.W).astype(bool)
        w.mk[f]=u
    return w.mk[f]
def pts(w,B,f):
    q=(B-w.T[f][:3,3])@w.T[f][:3,:3]; z=q[:,2]; ok=z>.12; u=w.K[0,0]*q[:,0]/np.maximum(z,.05)+w.K[0,2]; v=w.K[1,1]*q[:,1]/np.maximum(z,.05)+w.K[1,2]; i=ok&(u>=0)&(u<w.W)&(v>=0)&(v<w.H); return u[i].astype(int),v[i].astype(int)
def onmask(w,B,f):
    u,v=pts(w,B,f)
    if len(u)<12: return None
    return max(mask(w,g)[v,u].mean() for g in (f-1,f,f+1) if 0<=g<w.n)
def others(w,B,f,me):
    for o in w.s["objects"]:
        if o.get("kind")=="human" and o is not me and str(f) in o.get("poses",{}):
            if np.linalg.norm(bodyJ(o["poses"][str(f)],o)[0]-B[0])<.6: return True
    return False
def walk(w,o,pv,B,f,step,left,box):
    """extend from frame f in direction step inside window w; returns (frames added, reached edge, left)"""
    add=[]; miss=0; g=f
    while left>0 and 0<=g+step<w.n:
        g+=step; left-=1
        if str(g) in o.get("poses",{}): break
        c=onmask(w,B,g)
        if c is None or others(w,B,g,o): break
        if c<TH:
            miss+=1
            if miss>3: break
        else: miss=0
        add.append(g)
    while add and (onmask(w,B,add[-1]) or 0)<TH: add.pop()
    for g in add:
        o["poses"][str(g)]=pv; o["boxes"].append(dict(box,frame=g))
    if add: w.dirty=True
    edge=bool(add) and add[-1] in (0,w.n-1)
    return len(add),edge,left
tot=collections.Counter(); log=[]
EV=[e for e in json.load(open("d22/s3/"+__import__("os").environ["D22K"]+".json")) if e["type"]!="fake" and e["type"]!="gap"]
def flagged(k,oid,t,step):
    want=("pop_start","join_appear") if step<0 else ("pop_end","join_vanish")
    return any(e["k"]==k and e["obj"]==oid and e["type"] in want and abs(e["t"]-t)<=.3 for e in EV)
for k in keys:
    ws=[]
    for d in glob.glob(f"pp10/{k}_*_*/row.mp4"):
        s=d.split("/")[1][len(k)+1:].split("_")
        if len(s)==2 and all(x.isdigit() for x in s): ws.append((int(s[0]),int(s[1])))
    W=[load(k,a,b) for a,b in sorted(ws)]
    for i,w in enumerate(W):
        for o in [x for x in w.s["objects"] if x.get("kind")=="human" and x.get("poses") and not str(x["id"]).endswith("_h")]:
            fr=sorted(int(x) for x in o["poses"] if int(x)<w.n)
            if not fr: continue
            bx={int(b["frame"]):b for b in o["boxes"]}
            for f,step in ((fr[0],-1),(fr[-1],1)):
                pv=o["poses"][str(f)]; B=bodyJ(pv,o); box=bx.get(f) or o["boxes"][0]
                if onmask(w,B,f) is None or not flagged(k,o["id"],w.a+f/15,step): continue
                n,edge,left=walk(w,o,pv,B,f,step,MAXH,box)
                if n: tot["held"]+=1; tot["frames"]+=n; log.append((k[4:9],round(w.a+f/15,1),step,round(n/15,1),o["id"]))
                at_edge=edge or f==(0 if step<0 else w.n-1)
                j=i+step
                if at_edge and 0<=j<len(W):
                    x=W[j]; g=x.n-1 if step<0 else 0
                    if x.b==w.a or x.a==w.b:
                        if others(x,B,g,None) or (onmask(x,B,g) or 0)<TH: continue
                        c=copy.deepcopy(o); c["id"]=str(o["id"])+"_h"+str(w.a); c["poses"]={str(g):pv}; c["boxes"]=[dict(box,frame=g)]; x.s["objects"].append(c)
                        n2,_,_=walk(x,c,pv,B,g,step,left,box); tot["crossed"]+=1; tot["frames"]+=n2+1; x.dirty=True; log.append((k[4:9],"join",w.a if step<0 else w.b,step,round((n2+1)/15,1),o["id"]))
    for w in W:
        if w.dirty:
            tot["windows"]+=1
            if not dry:
                t=w.N+"/.scene_m.tmp"; json.dump(w.s,open(t,"w")); os.replace(t,w.N+"/scene_m.json")
print(dict(tot)); print(log); json.dump(log,open("d22/s3/hold_"+__import__("os").environ["D22K"]+".json","w"))
