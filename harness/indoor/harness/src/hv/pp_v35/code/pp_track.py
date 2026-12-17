


import sys,json,numpy as np,cv2
from scipy.optimize import linear_sum_assignment as LSA
N,K,SC=sys.argv[1:4]; PSC=.3; LOWTOP=.6; GAP=.5; MINT=.4; IOU=.15
sc=json.load(open(SC)); d=json.load(open(f"{N}/sam/{K}.json")); M=np.load(f"{N}/sam/{K}.npz")["m"]; W,H=d["W"],d["H"]
cam=json.load(open(N+"/cameras.json"))["frames"]; n=len(cam); ts=np.array([c["t"] for c in cam]); fps=(n-1)/max(ts[-1]-ts[0],1e-6)
mask=lambda r:np.unpackbits(M[r["row"]])[:W*H].reshape(H,W).astype(bool)
byf={}
for r in d["dets"]: byf.setdefault(r["frame"],[]).append(r)
DISP=[]
for o in sc["objects"]:
    if "display" in str(o.get("category","")) or "tv" in str(o.get("category","")).lower() or "picture" in str(o.get("category","")):
        for b in (o.get("boxes") or []):
            if "center" in b and "size" in b: DISP.append((np.array(b["center"],float),np.array(b.get("R",np.eye(3)),float),np.array(b["size"],float),"picture" in str(o.get("category",""))))
UB=np.array([[a,b,c] for a in(-.5,.5) for b in(-.5,.5) for c in(-.5,.5)])
def disp_mask(f,pic=False):
    T=np.array(cam[f]["c2w"],float); Kc=np.array(cam[f]["K"],float); g=np.zeros((H,W),np.uint8)
    for c,R,s,ip in DISP:
        if ip!=pic: continue
        P=c+(UB*s)@R.T; q=(P-T[:3,3])@T[:3,:3]
        if (q[:,2]<.1).any(): continue
        u=q[:,:2]/q[:,2:]*[Kc[0,0],Kc[1,1]]+Kc[:2,2]; cv2.fillConvexPoly(g,cv2.convexHull(u.astype(np.int32)),1)
    return g>0
DET={}; rep=dict(wearer=0,screen=0,dup=0)
for f in range(n):
    L=byf.get(f,[]); ha=np.zeros((H,W),bool)
    for r in L:
        if r["prompt"]!="person" and r["score"]>=.3: ha|=mask(r)
    dm=disp_mask(f) if DISP else None; dp_=disp_mask(f,True) if DISP else None; out=[]
    for r in sorted([r for r in L if r["prompt"]=="person" and r["score"]>=PSC],key=lambda r:-r["score"]):
        m=mask(r); c,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); g=np.zeros_like(m)
        for i in range(1,c):
            if st[i,4]<120: continue
            x,y,w,h,a=st[i]; pc=lab==i; edge=(y+h>=H-6) or x<=5 or x+w>=W-6; cov=(pc&ha).sum()/a
            if edge and ((cov>.5 and y>.55*H) or (y>LOWTOP*H and y+h>=H-6 and h<.45*H and cov>.3)): rep["wearer"]+=1; continue                                                                                                           
            g|=pc
        if g.sum()<250: continue
        ys,xs=np.nonzero(g)
        if ys.max()-ys.min()<30: continue
        if dm is not None and (g&dm).sum()>.7*g.sum(): rep["screen"]+=1; continue                                                                               
        sf=float((g&cv2.dilate(dm.astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)).sum()/g.sum()) if dm is not None else 0.
        dup=False
        for o in out:
            i_=(g&o["m"]).sum()
            if i_>.6*min(g.sum(),o["m"].sum()): dup=True; rep["dup"]+=1; break
        if not dup: out.append(dict(m=g,score=r["score"],f=f,sf=sf,cov=float((g&ha).sum()/g.sum())))
    for o in out:
        ys,xs=np.nonzero(o["m"]); o["box"]=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],float); o["s"]=cv2.resize(o["m"].astype(np.uint8),(W//4,H//4),interpolation=cv2.INTER_NEAREST)>0
    DET[f]=out
act=[]; TR=[]
for f in range(n):
    cs=list(DET[f]); act=[t for t in act if ts[f]-ts[t[-1]["f"]]<=GAP]
    if act and cs:
        D=np.ones((len(act),len(cs)))
        for i,t in enumerate(act):
            for j,c in enumerate(cs):
                a,b=t[-1]["s"],c["s"]; u=(a|b).sum(); it_=(a&b).sum(); D[i,j]=1-max(it_/max(u,1),.7*it_/max(min(a.sum(),b.sum()),1))                                                                                                
        r,q=LSA(D); used=set()
        for a_,b_ in zip(r,q):
            if 1-D[a_,b_]>=IOU: act[a_].append(cs[b_]); used.add(b_)
        cs=[c for k,c in enumerate(cs) if k not in used]
    for c in cs: t=[c]; act.append(t); TR.append(t)
TR=[t for t in TR if ts[t[-1]["f"]]-ts[t[0]["f"]]>=MINT and len(t)>=5]
n0=len(TR); TR=[t for t in TR if np.mean([c["sf"]>.6 for c in t])<.5]; rep["screen_tracks"]=n0-len(TR)
it=[];pk=[];meta=[]
for q,t in enumerate(TR):
    meta.append(dict(id=q,f0=t[0]["f"],f1=t[-1]["f"],n=len(t),h=float(np.median([c["box"][3]-c["box"][1] for c in t])),cov=float(np.median([c["cov"] for c in t]))))
    for c in t: it.append([q,c["f"]]); pk.append(np.packbits(c["m"].ravel()))
np.savez_compressed(N+"/tracks.npz",items=np.array(it,np.int32).reshape(-1,2),m=np.array(pk) if pk else np.zeros((0,1),np.uint8))
json.dump(dict(W=W,H=H,n=n,fps=fps,tracks=meta,rep=rep),open(N+"/tracks.json","w"))
print(K,rep,"tracklets",len(TR),[(m["f0"],m["f1"],m["n"],int(m["h"])) for m in meta][:30],flush=True)
