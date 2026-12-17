#!/usr/bin/env python
"""seam3.py [KEY...]: people-only checks on every window join and inside windows, Nymeria + EgoBody.
 join: a person on screen at the end of window A with nobody within 0.6 m at the start of B (or the reverse), body well inside the picture = pop.
 pop : a drawn person whose track starts/ends inside a window, well inside the picture, while the track does not continue over a join.
 fake: a drawn person on screen, big enough, with no SAM person mask on the body for >=1 s (candidates: walls can hide a real person, so look at them).
 Photo evidence is written next to each event: phot = SAM person mask still on that spot on the other side of the event."""
import sys,glob,json,os,numpy as np,collections
PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]; BC=np.array(PAR[1:]); BK=np.arange(1,24); BW=np.linspace(.1,.9,5)[None,:,None]
def body(o,f):
    v=o["poses"].get(str(f))
    if v is None: return None
    J=np.array(v,float)*float(o.get("pose_units_to_m",1.))
    if J.ndim!=2 or J.shape[0]<24: return None
    J=J[:24]; return np.vstack([J,(J[BC][:,None]*(1-BW)+J[BK][:,None]*BW).reshape(-1,3)])
def proj(P,T,K):
    q=(P-T[:3,3])@T[:3,:3]; z=q[:,2]; ok=z>.12; return K[0,0]*q[:,0]/np.maximum(z,.05)+K[0,2],K[1,1]*q[:,1]/np.maximum(z,.05)+K[1,2],ok
def scr(B,T,K,W,H):
    u,w,ok=proj(B,T,K); i=ok&(u>=0)&(u<W)&(w>=0)&(w<H)
    if i.sum()<12: return None
    x0,x1,y0,y1=u[i].min(),u[i].max(),w[i].min(),w[i].max(); inner=x0>.06*W and x1<.94*W and y0>.04*H and y1<.96*H
    return dict(u=u[i].astype(int),w=w[i].astype(int),area=(x1-x0)*(y1-y0)/(W*H),inner=inner,frac=i.mean(),c=(float((x0+x1)/2/W),float((y0+y1)/2/H)))
keys=sys.argv[1:] or sorted({d.split("/")[1].rsplit("_",2)[0] for d in glob.glob("pp10/*_*_*/row.mp4")})
EV=[]; tot=collections.Counter()
for k in keys:
    Wn=[]
    for d in glob.glob(f"pp10/{k}_*_*/row.mp4"):
        s=d.split("/")[1][len(k)+1:].split("_")
        if len(s)==2 and all(x.isdigit() for x in s): Wn.append((int(s[0]),int(s[1])))
    Wn.sort(); prev=None; ev=[]
    for wi,(a,b) in enumerate(Wn):
        N=f"pp10/{k}_{a}_{b}"; cj=json.load(open(N+"/cameras.json")); c=cj["frames"]; W,H=cj["width"],cj["height"]; T=np.array([x["c2w"] for x in c],float); K=np.array(c[0]["K"],float); ts=[x["t"] for x in c]; n=len(c)
        sf=next(x for x in("scene_m.json","scene_l.json","scene_r.json","scene_pp.json") if os.path.exists(f"{N}/{x}")); s=json.load(open(f"{N}/{sf}"))
        hum=[o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")]
        sd=json.load(open(f"{N}/sam/{k}.json")); SM=np.load(f"{N}/sam/{k}.npz")["m"]; PM=collections.defaultdict(list)
        for r in sd["dets"]:
            if r["prompt"]=="person": PM[int(r["frame"])].append(r["row"])
        mk={}
        def masks(f):
            if f not in mk:
                u=np.zeros((H,W),bool)
                for r in PM.get(f,[]): u|=np.unpackbits(SM[r])[:W*H].reshape(H,W).astype(bool)
                mk[f]=u
            return mk[f]
        def photo_near(f,S):
            for g in (f,f-1,f+1):
                if 0<=g<n and g in PM and masks(g)[S["w"],S["u"]].mean()>.15: return True
            return False
        tot["windows"]+=1; tot["people_objs"]+=len(hum)
        for oi,o in enumerate(hum):
            fr=sorted(int(x) for x in o["poses"] if int(x)<n)
            if not fr: continue
            # fake: run of frames on screen with no mask
            run=0; st=None
            for f in fr[::3]:
                B=body(o,f); S=scr(B,T[f],K,W,H) if B is not None else None
                bad=S is not None and S["area"]>=.015 and S["frac"]>.5 and f in PM|{} and not photo_near(f,S) if False else (S is not None and S["area"]>=.015 and S["frac"]>.5 and not photo_near(f,S))
                if bad:
                    if st is None: st=f
                    run+=1
                else:
                    if st is not None and run*3>=15: ev.append(dict(k=k,type="fake",t=round(ts[st],2),dur=round(run*3/15,1),obj=o.get("id"),win=f"{a}_{b}"))
                    st=None; run=0
            if st is not None and run*3>=15: ev.append(dict(k=k,type="fake",t=round(ts[st],2),dur=round(run*3/15,1),obj=o.get("id"),win=f"{a}_{b}"))
            for f0,f1 in zip(fr,fr[1:]):
                if f1-f0>3:
                    B0,B1=body(o,f0),body(o,f1); S0=scr(B0,T[f0],K,W,H) if B0 is not None else None; S1=scr(B1,T[f1],K,W,H) if B1 is not None else None
                    if S0 and S1 and S0["inner"] and S1["inner"] and min(S0["area"],S1["area"])>=.01: ev.append(dict(k=k,type="gap",t=round(ts[f0],2),dur=round((f1-f0)/15,2),obj=o.get("id"),win=f"{a}_{b}",phot=bool(photo_near((f0+f1)//2,S0))))
            # pop inside the window
            for f,side in ((fr[0],"start"),(fr[-1],"end")):
                if (side=="start" and f<=1) or (side=="end" and f>=n-2): continue
                B=body(o,f); S=scr(B,T[f],K,W,H) if B is not None else None
                if S and S["inner"] and S["area"]>=.01:
                    g=f-5 if side=="start" else f+5
                    ph=0<=g<n and photo_near(g,S)
                    ev.append(dict(k=k,type="pop_"+side,t=round(ts[f],2),area=round(S["area"],3),phot=bool(ph),obj=o.get("id"),win=f"{a}_{b}"))
        def on(f):
            R=[]
            for o in hum:
                B=body(o,f)
                if B is None: continue
                S=scr(B,T[f],K,W,H)
                if S and S["area"]>=.01: R.append(dict(p=B[0],S=S,id=o.get("id")))
            return R
        cur=dict(end=on(n-1),beg=on(0),tb=ts[0],m0=photo_near,n=n)
        allb=lambda f:[body(o,f) for o in hum if body(o,f) is not None]
        if prev:
            tot["joins"]+=1
            j=0
            for x in prev["end"]:
                if x["S"]["inner"] and not any(np.linalg.norm(y[0]-x["p"])<.6 for y in allb(0)):
                    ev.append(dict(k=k,type="join_vanish",t=b if False else a,area=round(x["S"]["area"],3),phot=bool(photo_near(0,x["S"])),obj=x["id"])); j=1
            for x in cur["beg"]:
                if x["S"]["inner"] and not any(np.linalg.norm(y-x["p"])<.6 for y in prev["allp"]):
                    ev.append(dict(k=k,type="join_appear",t=a,area=round(x["S"]["area"],3),phot=bool(prev["ph"](x["S"])),obj=x["id"])); j=1
            tot["joins_flag"]+=j
        cur["allp"]=[B[0] for B in allb(n-1)]
        cur["ph"]=(lambda S,PM=PM,SM=SM,n=n,W=W,H=H:any(g in PM and (sum(np.unpackbits(SM[r])[:W*H].reshape(H,W).astype(bool) for r in PM[g])>0)[S["w"],S["u"]].mean()>.15 for g in (n-1,n-2)))
        prev=cur
    c=collections.Counter(e["type"] for e in ev); print(k,len(Wn),dict(c),flush=True); EV+=ev
    for e in ev: tot[e["type"]]+=1
print("TOTAL",dict(tot)); json.dump(EV,open("d22/s3/"+__import__("os").environ["D22K"]+".json","w"))
