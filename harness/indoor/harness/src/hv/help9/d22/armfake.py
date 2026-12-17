#!/usr/bin/env python
"""armfake.py [--fix] [KEY...]: wearer arm/hand drawn on screen while the photo has no arm/hand/person mask near it, runs >=0.4 s. Seen at Loc24 165, Loc29 246. --fix drops those boxes from scene_m.json (all wearer arm pieces of that side for those frames)."""
import sys,glob,json,os,numpy as np,collections
fix="--fix" in sys.argv; keys=[a for a in sys.argv[1:] if a!="--fix"] or sorted({d.split("/")[1].rsplit("_",2)[0] for d in glob.glob("pp10/nym_*_*_*/row.mp4")})
tot=collections.Counter(); out=[]
for k in keys:
    for d in sorted(glob.glob(f"pp10/{k}_*_*/row.mp4")):
        N=os.path.dirname(d); s_=N.split("_"); a=int(s_[-2]); f=next(x for x in("scene_m.json","scene_l.json","scene_r.json") if os.path.exists(f"{N}/{x}")); s=json.load(open(f"{N}/{f}"))
        cj=json.load(open(N+"/cameras.json")); c=cj["frames"]; W,H=cj["width"],cj["height"]; T=np.array([x["c2w"] for x in c],float); K=np.array(c[0]["K"],float)
        sd=json.load(open(f"{N}/sam/{k}.json")); SM=np.load(f"{N}/sam/{k}.npz")["m"]; PM=collections.defaultdict(list)
        for r in sd["dets"]: PM[int(r["frame"])].append(r["row"])
        mk={}
        def M(g):
            if g not in mk:
                u=np.zeros((H,W),bool)
                for r in PM.get(g,[]): u|=np.unpackbits(SM[r])[:W*H].reshape(H,W).astype(bool)
                mk[g]=u
            return mk[g]
        dirty=False
        for side in "LR":
            P=[o for o in s["objects"] if o.get("id") in (f"wearer_forearm_{side}",f"wearer_grip_{side}")]
            fo=[o for o in P if "forearm" in o["id"]]
            if not fo: continue
            bad=[]
            for b in fo[0].get("boxes",[]):
                fr=int(b["frame"])
                if fr<0 or fr>=len(c): continue
                q=(np.array(b["center"],float)-T[fr][:3,3])@T[fr][:3,:3]
                if q[2]<.05: continue
                u,v=K[0,0]*q[0]/q[2]+K[0,2],K[1,1]*q[1]/q[2]+K[1,2]
                if not(0<=u<W and 0<=v<H): continue
                x0,x1,y0,y1=int(max(0,u-.08*W)),int(min(W,u+.08*W)),int(max(0,v-.08*H)),int(min(H,v+.08*H))
                hit=any(M(g)[y0:y1,x0:x1].mean()>.05 for g in (fr-1,fr,fr+1) if g in PM)
                if not hit: bad.append(fr)
            runs=[]; 
            for fr in bad:
                if runs and fr-runs[-1][-1]<=2: runs[-1].append(fr)
                else: runs.append([fr])
            runs=[r for r in runs if len(r)>=6]
            for r in runs:
                out.append((k[4:9],a,side,round(a+r[0]/15,1),round(len(r)/15,1))); tot["runs"]+=1; tot["sec"]+=len(r)/15
                if fix:
                    S=set(r)
                    for o in P+[x for x in s["objects"] if x.get("id")==f"wearer_uarm_{side}"]:
                        o["boxes"]=[b for b in o["boxes"] if int(b["frame"]) not in S]
                    dirty=True
        if fix and dirty: json.dump(s,open(N+"/scene_m.json","w"))
print(dict(tot)); print(out); json.dump(out,open("d22/s3/arm_"+__import__("os").environ["D22K"]+".json","w"))
