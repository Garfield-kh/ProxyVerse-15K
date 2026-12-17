"""[handfix4 xs_build_g6.py = xs_build_g.py + xgate6: (b) edge-band hands without skin/sleeve colour dropped (XS_EDGEON=1),
 (a) runs of NEW hand frames < XS_MINNEW=3 dropped (after the v2 MINRUN rule). rep["filt"] = frames removed by each filter.]
[handfix4 xs_build_g.py = handfix3 xs_build.py v2 + xgate.py bad-case barrier (XS_GATEON=1 default); gate log -> OUT.gate.json]
xs_build.py WIN BASE_FINAL OUT_JSON REPORT_JSON   (handfix3, method A)
Wearer forearm + hand blocks from the wearer XSens body (nym_wearer.py head-locked wearer_body.npz) projected with the window cameras.
 - frame/side kept when the HAND CENTRE (wrist+0.09 m along forearm; XS_GATE=wrist -> wrist) projects inside the image with a 5 % margin and camera depth 0.2-0.9 m
 - fixed correction (calib.tsv, side-matched site hands, 39 windows / 5201 boxes, all 9 seqs agree on y -0.06..-0.15 except bn89qe): shift the whole arm by C_CAM in camera x,y (m)
 - v2: bottom band OFF by default (XS_EDGE=1 to enable; it only made invisible boxes / slivers), runs < XS_MINRUN=6 frames dropped
 - bottom band (hand centre 0.95-1.08 H, i.e. hand cut by the lower image edge) kept only when a SAM hand det within SNAP px exists within +-GAP frames
 - SAM fine-tune: a SAM hand / gloved hand det (score>=0.5) of that frame whose box centre is within SNAP px of the projected hand centre
   -> move the arm (same depth) so the hand centre lands on the det centre; one det per frame per side; deltas interpolated over gaps of
   <= GAP frames and smoothed (5-frame median)
 - only frames where the base has no wearer hand of that side get an A hand; base wearer objects are untouched
Objects: wearer_xhand_R/L (human_hand, hand_v4 template parts, box 0.15x0.0833x0.0333) and wearer_xforearm_R/L (human_forearm cyl)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,copy,numpy as np
sys.path.insert(0,(V2B_HV + "/help9/R8/fix_v38/refine_v41/handfix3/code")); from xlib import *
sys.path.insert(0,__file__.rsplit("/",1)[0]); import xgate as xg, xgate6 as xg6, cv2, os
EDGEON=int(os.environ.get("XS_EDGEON","1")); MINNEW=int(os.environ.get("XS_MINNEW","3")); FILT={}
W_,B,OUT,REP=sys.argv[1:5]
C_CAM=np.array([0.025,-0.091,0.0]); EDGE=int(__import__("os").environ.get("XS_EDGE","0")); MINRUN=int(__import__("os").environ.get("XS_MINRUN","6")); GATE=__import__("os").environ.get("XS_GATE","hand"); SNAP=80.; GAP=8; HB=0.09
TPL=json.load(open(RF+"/handfix3/code/tpl_hand.json"))
X=load(W_); s=json.load(open(B)); n=len(s["frames"]); rep=dict(win=W_,base=B,n=n)
if X is None: rep["note"]="no wearer body"; json.dump(s,open(OUT,"w")); json.dump(rep,open(REP,"w"),indent=1); print(json.dumps(rep)); sys.exit(0)
assert len(X["K"])==n
Wd,Hd=s["width"],s["height"]; K_=s["seq"]
have={"R":set(),"L":set()}
for o in s["objects"]:
    i=str(o.get("id",""))
    if i.startswith("wearer_") and o.get("category")=="human_hand":
        for b in o.get("boxes",[]): have["R" if i.endswith("R") else "L"].add(b.get("frame",-1))
try: sam=json.load(open(f"{PP}/{W_}/sam/{K_}.json"))
except Exception: sam={"dets":[]}
DET={}
for d in sam["dets"]:
    if d.get("prompt") in ("hand","gloved hand") and d["score"]>=.5:
        b=d["box"]; DET.setdefault(int(d["j"]),[]).append(np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]))
GATEON=int(os.environ.get("XS_GATEON","1")); G=xg.prep(s); GL=[]; DETL={}; PER={}
for d in sam["dets"]:
    if d.get("prompt")=="person" and d["score"]>=.5: PER.setdefault(int(d["j"]),[]).append(d["box"])
    if d.get("prompt") in ("hand","gloved hand") and d["score"]>=xg.SC:
        b_=d["box"]; DETL.setdefault(int(d["j"]),[]).append(np.array([(b_[0]+b_[2])/2,(b_[1]+b_[3])/2,b_[3]]))
rep.update(xs_cover=float(X["ok"].mean()),frames={},snap={})
objs=[]; NE={"R":0,"L":0}
for sd in "RL":
    E=X[sd]["E"].copy(); Wr=X[sd]["W"].copy()
    ok=np.zeros(n,bool); dl=np.full((n,3),np.nan); Z=np.zeros(n)
    for j in range(n):
        if not X["ok"][j]: continue
        K,M=X["K"][j],X["c2w"][j]; sh=M[:3,:3]@C_CAM; E[j]+=sh; Wr[j]+=sh
        d=(Wr[j]-E[j])/np.linalg.norm(Wr[j]-E[j]); hc=Wr[j]+HB*d
        uw,zw,_=proj(K,M,Wr[j]); uh,zh,ph=proj(K,M,hc)
        if uh is None: continue
        core=inframe(uh,zh,Wd,Hd) if GATE=="hand" else inframe(uw,zw,Wd,Hd,PER)
        near=[q for jj in range(j-GAP,j+GAP+1) for q in DET.get(jj,[]) if np.linalg.norm(q-uh)<SNAP]
        edge=(not core) and .05*Wd<=uh[0]<=.95*Wd and .95*Hd<uh[1]<=1.08*Hd and .2<=zh<=.9 and len(near)>0   # bottom band: only with a SAM hand nearby
        if not (core or (edge and EDGE)): continue
        ok[j]=True; NE[sd]+=int(edge)
        Z[j]=zh; c=[q for q in DET.get(j,[]) if np.linalg.norm(q-uh)<SNAP]
        if c:
            q=min(c,key=lambda q:np.linalg.norm(q-uh)); p2=np.array([(q[0]-K[0,2])*ph[2]/K[0,0],(q[1]-K[1,2])*ph[2]/K[1,1],ph[2]])
            dl[j]=M[:3,:3]@(p2-ph)
    # interpolate deltas over short gaps, smooth, zero elsewhere
    idx=np.where(~np.isnan(dl[:,0]))[0]; D=np.zeros((n,3))
    for j in range(n):
        if not ok[j] or len(idx)==0: continue
        k=np.searchsorted(idx,j)
        lo=idx[k-1] if k>0 else None; hi=idx[k] if k<len(idx) else None
        if hi is not None and hi==j: D[j]=dl[j]; continue
        if lo is not None and hi is not None and hi-lo<=GAP: a=(j-lo)/(hi-lo); D[j]=(1-a)*dl[lo]+a*dl[hi]
        elif lo is not None and j-lo<=GAP//2: D[j]=dl[lo]
        elif hi is not None and hi-j<=GAP//2: D[j]=dl[hi]
    Ds=D.copy()
    for j in range(n):
        if ok[j]: w=[i for i in range(max(0,j-2),min(n,j+3)) if ok[i]]; Ds[j]=np.median(D[w],axis=0)
    # handfix4 barrier: drop A frames with no SAM-hand/skin support whose ray hits a horizontal surface at/in front of the hand
    if GATEON:
        for j in range(n):
            if not ok[j] or j in have[sd]: continue
            e=E[j]+Ds[j]; wr=Wr[j]+Ds[j]; dd=(wr-e)/np.linalg.norm(wr-e); hc=wr+HB*dd
            drop,info=xg.gate(G,j,X["K"][j],X["c2w"][j],hc,DETL,cv2.imread(f"{PP}/{W_}/frames/{j:05d}.jpg"),Wd,Hd,PER)
            info.update(side=sd,frame=j,drop=bool(drop)); GL.append(info)
            if drop: ok[j]=False
    new0=int(sum(1 for j in range(n) if ok[j] and j not in have[sd]))
    # v6 (b): edge-band hands need skin/sleeve colour support
    ne=0
    if EDGEON and "ARM" not in globals(): ARM=xg6.arm_index(sam,f"{PP}/{W_}/sam/{K_}.npz")
    if EDGEON:
        for j in range(n):
            if not ok[j] or j in have[sd]: continue
            e=E[j]+Ds[j]; wr=Wr[j]+Ds[j]; dd=(wr-e)/np.linalg.norm(wr-e); hc=wr+HB*dd
            up=np.array([0,0,1.]); c1=np.cross(up,dd); c1=c1/np.linalg.norm(c1) if np.linalg.norm(c1)>1e-3 else np.array([1.,0,0]); c2=np.cross(dd,c1)
            drop,info=xg6.edge(j,X["K"][j],X["c2w"][j],hc,np.stack([dd,c1,c2],1),TPL["hand"]["size"],cv2.imread(f"{PP}/{W_}/frames/{j:05d}.jpg"),Wd,Hd,ARM)
            if info["edge"]: info.update(side=sd,frame=j,drop=bool(drop),kind="edge"); GL.append(info)
            if drop: ok[j]=False; ne+=1
    newA=np.array([ok[j] and j not in have[sd] for j in range(n)])
    # v2: drop runs shorter than MINRUN frames (1-frame pops read as flicker)
    # runs counted on (A ok OR base already has a hand of this side), so 1-frame gap fills next to base hands stay, isolated pops go
    c=ok|np.array([j in have[sd] for j in range(n)]); j=0
    while j<n:
        if c[j]:
            k=j
            while k<n and c[k]: k+=1
            if k-j<MINRUN: ok[j:k]=False
            j=k
        else: j+=1
    nm=int((newA&~ok).sum())
    # v6 (a): runs of NEW hand frames shorter than MINNEW dropped
    j=0; na=0
    while j<n:
        if ok[j] and j not in have[sd]:
            k=j
            while k<n and ok[k] and k not in have[sd]: k+=1
            if k-j<MINNEW: ok[j:k]=False; na+=k-j
            j=k
        else: j+=1
    FILT[sd]=dict(after_gate=new0,edge=ne,minrun=nm,minnew=na)
    hb=[];fb=[]
    for j in range(n):
        if not ok[j] or j in have[sd]: continue
        e=E[j]+Ds[j]; wr=Wr[j]+Ds[j]; d=(wr-e)/np.linalg.norm(wr-e)
        up=np.array([0,0,1.]); c1=np.cross(up,d); c1=c1/np.linalg.norm(c1) if np.linalg.norm(c1)>1e-3 else np.array([1.,0,0]); c2=np.cross(d,c1)
        R=np.stack([d,c1,c2],1).round(5).tolist()
        hb.append(dict(frame=j,center=(wr+HB*d).round(4).tolist(),size=list(TPL["hand"]["size"]),R=R))
        L=float(np.linalg.norm(wr-e)); fb.append(dict(frame=j,center=((e+wr)/2).round(4).tolist(),size=[round(L,4),.055,.055],R=R))
    rep["frames"][sd]=len(hb); rep["snap"][sd]=int(len(idx)); rep.setdefault("edge",{})[sd]=NE[sd]
    if hb:
        h=copy.deepcopy(TPL["hand"]["obj"]); h.update(id=f"wearer_xhand_{sd}",boxes=hb); objs.append(h)
        f=copy.deepcopy(TPL["forearm"]["obj"]); f.update(id=f"wearer_xforearm_{sd}",boxes=fb); objs.append(f)
GL0=[x for x in GL if x.get("kind")!="edge"]
rep["gate"]=dict(checked=len(GL0),dropped=sum(1 for x in GL0 if x["drop"]),plane=sum(1 for x in GL0 if x["plane"])); rep["filt"]=FILT
json.dump(GL,open(OUT+".gate.json","w"))
for o in objs: o["provenance"]={"src":"handfix3 method A: wearer XSens (nym_wearer head-locked) projected, C_CAM %s, SAM snap %dpx"%(C_CAM.tolist(),SNAP)}
s["objects"]+=objs; s.setdefault("post",{})["handfix3"]=dict(frames=rep["frames"],snap=rep["snap"])
json.dump(s,open(OUT,"w")); json.dump(rep,open(REP,"w"),indent=1); print(json.dumps(dict(win=W_,cover=round(rep["xs_cover"],2),gate=rep.get("gate"),filt=FILT,frames=rep["frames"],snap=rep["snap"],edge=rep.get("edge"))))
