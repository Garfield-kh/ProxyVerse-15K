#!/usr/bin/env python
"""h_build3.py KEY BASE_SCENE OUT_SCENE: wearer hands v3. Test copies only, production untouched. Needs a GPU for the scene depth pass.
Changes vs v2 (each from a looked-at frame):
 person masks are split into connected pieces before deciding low/tall (Loc17 221.8: one det held the arm and a far fragment, its box looked like a tall person);
 a piece that is mostly hand+arm dets is an arm, not a person (Loc17 286); a tall-blob "hand at foot" uses the piece's own box (Loc14 104.0);
 arm_from_above is skipped when the camera looks steeply down, world down is then along the ray (Loc14 144.0);
 on a scene person: kept when the hand's size implies it is much nearer than that person (Loc17 286);
 pose: silhouette search per hand over angle, depth, roll, tilt, open/grip against the masks. Depth z >= ZMIN caps the hand's size; spill onto pixels outside hand/arm masks is penalised, so a hand holding a phone takes the grip pose instead of covering it (Loc17 91.4);
 two nearby hands share a depth; time: side continuity, isolated hands dropped, depth and rotation smoothed, gaps <= GAP s interpolated in camera coordinates."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,os,json,time,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
P=(V2B_PROJ); H=P+"/data/indoor_v30/route_tpl/gold_help/_a_view/p5t/hand"
K_,base,out=sys.argv[1:4]
SC=.40; SC_MIN=.25; MINPX=26; TOP=.22; ZMIN,ZMAX=.28,.72; ZREACH=.85; HL,HW=.18,.09; FA_L,FA_D=.26,.045; UA_L=.29; SKIN=[.80,.58,.42]; GAP=2.4; ZTYP=.42
UP=np.array([0,0,1.])
SD=os.environ["DN_SAM"]; d=json.load(open(f"{SD}/{K_}.json")); M=np.load(f"{SD}/{K_}.npz")["m"]; W,Hh=d["W"],d["H"]
sc=json.load(open(base)); Fr={int(F["frame"]):F for F in sc["frames"]}; ALLF=sorted(Fr); TF={f:float(Fr[f]["t"]) for f in ALLF}
def mask(r): return np.unpackbits(M[r["row"]])[:W*Hh].reshape(Hh,W).astype(bool)
byf={}
for r in d["dets"]: byf.setdefault(r["frame"],[]).append(r)
iou=lambda a,b:(lambda w,h:(w*h)/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h,1))(max(0,min(a[2],b[2])-max(a[0],b[0])),max(0,min(a[3],b[3])-max(a[1],b[1])))
on_edge=lambda b:b[3]>=Hh-6 or b[0]<=5 or b[2]>=W-6
why={}; cand={}; rejlog=[]
def rej_(k,w):
    why[w]=why.get(w,0)+1; rejlog.append(dict(t=k["t"],why=w,score=k["score"],box=k["box"]))
def edge(m):
    ys,xs=np.nonzero(m); return len(ys)>0 and (ys.max()>=Hh-6 or xs.min()<=5 or xs.max()>=W-6)
def entry_of(m,arm,ctr):
    u=m|arm; yu,xu=np.nonzero(u); bot=yu>=Hh-6; bd=bot|(xu<=5)|(xu>=W-6)
    for sel in (bot,bd):
        if sel.any():
            X=np.c_[xu[sel],yu[sel]].astype(float); dd=np.hypot(*(X-ctr).T); return X[dd<dd.min()+60].mean(0),True
    return np.array([ctr[0],Hh-1.]),False
def down_at(F,uv):
    """image direction of world down at pixel uv, and the cosine between the ray and world down."""
    T=np.array(F["c2w"],float); K=np.array(F["K"],float); R=T[:3,:3]; rc=np.array([(uv[0]-K[0,2])/K[0,0],(uv[1]-K[1,2])/K[1,1],1.]); dn=R.T@(-UP); cs=float(rc@dn/np.linalg.norm(rc))
    q=rc+.05*dn
    if q[2]<.01: return np.array([0,1.]),cs
    a=(q[:2]/q[2]-rc[:2]); return a/(np.linalg.norm(a)+1e-9),cs
sys.path.insert(0,f"{P}/code/common/scripts"); sys.path.insert(0,f"{P}/code/blockout_gold/blk_v17"); sys.path.insert(0,f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd")
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
s0=json.loads(json.dumps(sc)); s0["objects"]=[e for e in s0["objects"] if not str(e.get("id")).startswith("wearer_")]; DS=.5; DEP={}; HUM={}; ras=GR.Raster("cuda"); t0=time.time()
isH=np.zeros(len(s0["objects"])+1,bool)
for i_,o_ in enumerate(s0["objects"]):
    if "poly" not in o_ and (o_.get("kind")=="human" or "person" in str(o_.get("category","")) or "pedestrian" in str(o_.get("category",""))): isH[i_+1]=True
for k in range(0,len(ALLF),16):
    r=GR.passes(json.loads(json.dumps(s0)),ALLF[k:k+16],DS,raster=ras,scene_dir=os.path.dirname(base))
    for f_,v in r.items(): DEP[f_]=v[0]; HUM[f_]=cv2.dilate(isH[v[1]].astype(np.uint8),np.ones((15,15),np.uint8))>0
tdep=time.time()-t0; SU=np.array([sc["width"]/W,sc["height"]/Hh])
def sample(a,m):
    ys,xs=np.nonzero(m); return a[(ys*SU[1]*DS).astype(int).clip(0,a.shape[0]-1),(xs*SU[0]*DS).astype(int).clip(0,a.shape[1]-1)]
def pieces(rs):
    """a person det's pieces; the det is judged by its largest piece: mbox. A far fragment must not make an arm look like a tall person (Loc17 221.8), and a seated person's cut-off forearm piece must still count as that person (Loc14 5.4, 52.6)."""
    out=[]
    for ri,r in enumerate(rs):
        mp=mask(r); n,lab,st,_=cv2.connectedComponentsWithStats(mp.astype(np.uint8),connectivity=8); big=1+int(np.argmax(st[1:,4])) if n>1 else 0
        for i in range(1,n):
            if st[i,4]<150: continue
            x,y,w_,h_=st[i,:4]; mx,my,mw,mh=st[big,:4]; out.append(dict(det=ri,score=r["score"],box=[int(mx),int(my),int(mx+mw),int(my+mh)],mask=lab==i))
    return out
WR={}; TBX={}; PHB={}
# a phone held up in front of the lens: the hands on it are the wearer's, whoever stands behind them; with a phone in frame a hand far from it inside a tracked person is that person's (Loc24 39 s)
_pp=os.path.dirname(os.path.abspath(out))+f"/sam_phone/{K_}.json"
if os.path.exists(_pp):
    for r in json.load(open(_pp))["dets"]:
        b_=r["box"]
        if r["score"]>=.4 and b_[3]>.45*Hh and b_[3]-b_[1]>=60 and (int(r["frame"]) not in PHB or r["score"]>PHB[int(r["frame"])]["score"]): PHB[int(r["frame"])]=r
def on_phone(f,b):
    p=PHB.get(f)
    return p is not None and min(b[2],p["box"][2]+30)>max(b[0],p["box"][0]-30) and min(b[3],p["box"][3]+30)>max(b[1],p["box"][1]-30)
if os.path.exists(os.path.dirname(os.path.abspath(out))+"/phmr.pkl"):
    import pickle
    COV_={m["id"]:m.get("cov",0) for m in json.load(open(os.path.dirname(os.path.abspath(out))+"/tracks.json"))["tracks"]}
    for t_ in pickle.load(open(os.path.dirname(os.path.abspath(out))+"/phmr.pkl","rb"))["tracks"]:
        kp=t_["kp2d"]
        if np.median(kp[:,[0,15,16,17,18],2].max(1))<.6 and np.median(t_["boxes"][:,1])>60 and np.mean(t_["boxes"][:,3]>=Hh-8)>.3: continue      # the wearer arm taken for a person; its wrist must not delete the wearer hand (Loc26 74 s)
        for i_,f_ in enumerate(t_["frames"]):
            TBX.setdefault(int(f_),[]).append(t_["boxes"][i_])
            for j_ in (4,7):
                if kp[i_,j_,2]>.4: WR.setdefault(int(f_),[]).append(kp[i_,j_,:2].astype(float))
for f,L in byf.items():
    hdet=[r for r in L if r["prompt"] in("hand","gloved hand") and r["score"]>=SC_MIN]; hs=sorted(hdet,key=lambda r:-r["score"]); keep=[]
    for r in hs:
        hit=[k for k in keep if iou(k["box"],r["box"])>.3]
        if hit: hit[0]["others"].append(r); continue
        keep.append(dict(r,others=[]))
    mk_={id(k):cv2.dilate(mask(k).astype(np.uint8),np.ones((11,11),np.uint8))>0 for k in keep}; k2=[]
    for k in keep: k["area"]=int(mask(k).sum())
    for k in keep:
        hit=[q for q in k2 if (mk_[id(q)]&mk_[id(k)]).sum()>0 and not (q["area"]>2000 and k["area"]>2000 and q["score"]>=.6 and k["score"]>=.6)]   # two large confident masks that touch are two hands (Loc14 104.0)
        if hit: hit[0]["others"].append(k); hit[0]["others"]+=k["others"]; mk_[id(hit[0])]=mk_[id(hit[0])]|mk_[id(k)]
        else: k2.append(k)
    keep=k2
    arms=[r for r in L if r["prompt"]=="human arm" and r["score"]>=SC_MIN]; ppl=pieces([r for r in L if r["prompt"]=="person" and r["score"]>=SC_MIN])
    HA=np.zeros((Hh,W),bool)
    for r in hdet+arms: HA|=mask(r)
    for di in {q["det"] for q in ppl}:
        P_=[q for q in ppl if q["det"]==di]; a_=sum(q["mask"].sum() for q in P_); o_=sum((q["mask"]&HA).sum() for q in P_)
        for q in P_: q["armish"]=o_>.7*a_
    out_=[]
    for k in keep:
        m0=mask(k); m=m0.copy()
        for o in k["others"]:
            mo=mask(o)
            if mo.sum()<=3*max(m0.sum(),1): m=m|mo      # a det much larger than the main one holds the sleeve; it counts as arm below, not as hand
        b=k["box"]; cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2; rej=None; A=m.sum(); arm=np.zeros_like(m); pm=None; low=[]
        for q in ppl:
            bq=q["box"]; bh=bq[3]-bq[1]
            at_foot=bh>=.3*Hh and bq[0]<=cx<=bq[2] and bq[1]<=cy<=bq[3] and (cy-bq[1])/bh>.7
            if q["armish"] or (on_edge(bq) and bq[1]>.35*Hh and not at_foot) or (bh<.3*Hh and on_edge(bq)): low.append(q); continue
            if q["score"]<.5 or bh<.3*Hh: continue
            pm=q["mask"] if pm is None else pm|q["mask"]
        ys,xs=np.nonzero(m); ctr=np.array([xs.mean(),ys.mean()]); cut=edge(m); wd_=max(xs.max()-xs.min(),1); hd_=max(ys.max()-ys.min(),1)
        fx=float(np.array(Fr[f]["K"])[0,0]); zimp=fx/max(max(wd_,hd_)/HL,min(wd_,hd_)/HW)
        inlow=k["score"]>=.3 and any(q["score"]>=.5 and q["box"][3]>=Hh-6 and (q["mask"]&m).sum()>.5*A for q in low)
        near=cy>.55*Hh and max(b[2]-b[0],b[3]-b[1])>=40 and ys.max()>=.8*Hh     # big, low, reaching the lower picture: in front of whoever stands behind it (Loc14 28 s right hand)
        onp=on_phone(f,b)
        if not onp and any(np.hypot(*(w_-ctr))<70 for w_ in WR.get(f,[])): rej="other_wrist"       # the wrist of a tracked person (Loc32 5 s)
        elif max(b[2]-b[0],b[3]-b[1])<MINPX: rej="small"
        elif cy<TOP*Hh: rej="too_high"
        elif not onp and f in PHB and any(q_[0]-5<=cx<=q_[2]+5 and q_[1]-5<=cy<=q_[3]+5 for q_ in TBX.get(f,[])): rej="in_person_phone_elsewhere"
        elif not near and not onp and pm is not None and (m&pm).sum()>.5*A: rej="other_person"
        elif not near and f in HUM and sample(HUM[f],m).mean()>.3 and not (ys.max()>=Hh-6 and wd_>=45): rej="on_scene_person"
        elif not cut and zimp>ZREACH and not inlow: rej="too_far"
        if not rej:
            dm=cv2.dilate(m.astype(np.uint8),np.ones((21,21),np.uint8))>0
            for a in arms:
                am=mask(a)
                if (am&dm).sum()>30: arm|=am
            for q in low:
                if (q["mask"]&dm).sum()>30: arm|=q["mask"]
            for o in k["others"]:
                if mask(o).sum()>3*max(m0.sum(),1): arm|=mask(o)
            if pm is not None: arm&=~pm
            if not (cut or edge(m|arm)): rej="not_joined_to_edge"
            else:
                ent,_=entry_of(m,arm,ctr); dv=ent-ctr; nd=np.linalg.norm(dv); dn,cs=down_at(Fr[f],ctr)
                if nd>25 and not cut and cs<.7 and (dv/nd)@dn<-.2: rej="arm_from_above"
        if rej: rej_(k,rej); continue
        leak=cut and not edge(m0); shp=m0 if leak else m
        out_.append(dict(score=k["score"],box=b,mask=shp,arm=arm,cx=cx,cy=cy,t=k["t"],j=k["j"],f=f,cut=edge(shp),inlow=inlow))
    cand[f]=sorted(out_,key=lambda c:-c["score"])[:3]
fs=sorted(cand); strong=[(c["t"],c["cx"],c["cy"]) for f in fs for c in cand[f] if c["score"]>=SC]; S_=np.array(strong) if strong else np.zeros((0,3))
for f in fs:
    kp=[]
    for c in cand[f]:
        ok=c["score"]>=SC or c["inlow"]
        if not ok and len(S_):
            q=(np.abs(S_[:,0]-c["t"])<1.5)&(np.abs(S_[:,0]-c["t"])>0)&(np.hypot(S_[:,1]-c["cx"],S_[:,2]-c["cy"])<160); ok=bool(q.any())
        if ok: kp.append(c)
        else: rej_(c,"low_no_support")
    cand[f]=kp
def shape(c):
    m=c["mask"]; ys,xs=np.nonzero(m); ctr=np.array([xs.mean(),ys.mean()]); entry,has=entry_of(m,c["arm"],ctr)
    cv=np.cov(np.stack([xs,ys]).astype(float)) if len(xs)>5 else np.eye(2); w_,v_=np.linalg.eigh(cv); a=v_[:,1]; d0=ctr-entry; n0=np.linalg.norm(d0)
    if n0>25:
        d1=d0/n0
        if abs(a@d1)<.7: a=d1
    if a@d0<0: a=-a
    if ys.max()>=Hh-6 and abs(a[0])>.8: a=np.array([0,-1.])
    elif (xs.min()<=5 or xs.max()>=W-6) and abs(a[1])>.8 and ys.max()<Hh-6: a=np.array([1. if xs.min()<=5 else -1.,0])
    pa=(np.stack([xs,ys],1)-ctr)@a
    return ctr,a,float(np.percentile(pa,98)),entry,has
# rigid templates in the box frame: x wrist->tips, y across (thumb +y on the right hand), z back of the hand
def lparts(sd,grip):
    sg=1. if sd=="R" else -1.; PR=[]
    def seg(p,q,dia):
        p=np.array(p,float); q=np.array(q,float); p[1]*=sg; q[1]*=sg; v=q-p; L=np.linalg.norm(v); x=v/L; y=np.array([0,1.,0])-x*x[1]; y/=np.linalg.norm(y); R=np.c_[x,y,np.cross(x,y)]
        PR.append(dict(shape="cyl",axis=0,center=((p+q)/2).round(4).tolist(),size=[round(L+dia*.5,4),dia,dia],R=R.round(5).tolist(),rgb=SKIN))
    PR.append(dict(shape="box",center=[-.04,0,0],size=[.10,.082,.026],R=np.eye(3).tolist(),rgb=SKIN))
    for y,L,yaw in [(.030,.078,.10),(.010,.085,.03),(-.010,.08,-.03),(-.030,.062,-.10)]:
        p0=np.array([.008,y,0.])
        if grip:      # fingers closed toward the palm, away from the viewer
            j=p0+np.array([.028,0,-.016]); seg(p0,j,.019); seg(j,j+np.array([-.008,0,-.038]),.017)
        else:
            dr=np.array([np.cos(yaw),np.sin(yaw),0.]); j=p0+dr*L*.55; dd=dr*np.cos(.5)-np.array([0,0,1.])*np.sin(.5); seg(p0,j,.019); seg(j,j+dd*L*.45,.017)
    p0=np.array([-.065,.034,-.006]); dr=np.array([.72,.62,-.3]) if not grip else np.array([.8,.25,-.55]); dr/=np.linalg.norm(dr); j=p0+dr*.05; seg(p0,j,.024); seg(j,j+(np.array([.9,.3,-.3]) if not grip else np.array([.7,-.2,-.6]))*.038,.02)
    return PR
TIPX={0:.093,1:.04}; UB=np.array([[a,b,c] for a in(-.5,.5) for b in(-.5,.5) for c in(-.5,.5)])
CORN={(sd,g):np.stack([np.array(p["center"])+(UB*np.array(p["size"]))@np.array(p["R"]).T for p in lparts(sd,g)]) for sd in "LR" for g in (0,1)}
def frame_R(a,tilt,roll,rd1):
    ac=np.array([a[0],a[1],0.]); x=ac+tilt*rd1; x/=np.linalg.norm(x); nv=-rd1-x*(-rd1@x); nv/=np.linalg.norm(nv); y=np.cross(nv,x); cr,sr=np.cos(roll),np.sin(roll); return x,y*cr+nv*sr,-y*sr+nv*cr
def sil(Pc_,x,y,nv,sd,g,Kc):
    S=np.zeros((Hh//2,W//2),np.uint8); Rc_=np.c_[x,y,nv]; C=CORN[(sd,g)]; Q=C@Rc_.T+Pc_
    if Q[...,2].min()<.04: return None
    u=(Q[...,:2]/Q[...,2:])*Kc[0,0]+Kc[:2,2]; u=(u*.5).astype(np.int32)
    for p in u: cv2.fillConvexPoly(S,cv2.convexHull(p),1)
    return S>0
def fit(h,zs,Kc,sd):
    """silhouette search. score = hand mask covered - spill outside hand+arm - excess beyond the hand mask - depth prior. Cut hands get no extra-term discount: the border clips the silhouette."""
    T=cv2.resize(h["mask"].astype(np.uint8),(W//2,Hh//2),interpolation=cv2.INTER_NEAREST)>0
    Al=cv2.resize(cv2.dilate((h["mask"]|h["arm"]).astype(np.uint8),np.ones((7,7),np.uint8)),(W//2,Hh//2),interpolation=cv2.INTER_NEAREST)>0; nT=max(T.sum(),1); best=None
    ray=lambda p:np.array([(p[0]-Kc[0,2])/Kc[0,0],(p[1]-Kc[1,2])/Kc[1,1],1.]); ctr,a0,tip=h["ctr"],h["a"],h["tip"]
    for dth in np.radians([0,25,-25,50,-50]):
        cs,sn=np.cos(dth),np.sin(dth); a=np.array([a0[0]*cs-a0[1]*sn,a0[0]*sn+a0[1]*cs]); tipuv=ctr+a0*tip
        for z in zs:
            for g in (0,1):
                for roll in np.radians([0,50,-50]):
                    for tilt in (.58,1.3):
                        for anc in (0,1):
                            r0=ray(ctr*SU); x,y,nv=frame_R(a,tilt,roll,r0/np.linalg.norm(r0))
                            Pc_=ray(tipuv*SU)*z-x*TIPX[g] if anc==0 else r0*z
                            S=sil(Pc_,x,y,nv,sd,g,Kc)
                            if S is None: continue
                            ns=max(S.sum(),1); rec=(S&T).sum()/nT; spill=(S&~Al).sum()/ns; ext=(S&~T).sum()/ns; sc_=rec-1.2*spill-.25*ext-.25*abs(np.log(z/ZTYP))+(.08 if g==0 else 0.)   # open unless closing it really avoids spill
                            if best is None or sc_>best["fit"]: best=dict(fit=float(sc_),rec=float(rec),spill=float(spill),z=float(z),x=x,nv=nv,y=y,Pc=Pc_,grip=g)
    return best
# ---- pp_hand tail: whole-window tracks instead of frame-by-frame sides. No forearm object. ----
from scipy.optimize import linear_sum_assignment as LSA
from scipy import sparse
from scipy.sparse.linalg import spsolve
import pp_util as U
ts=np.array([TF[f] for f in ALLF]); nF=len(ALLF); fidx={f:i for i,f in enumerate(ALLF)}; fps=(nF-1)/max(ts[-1]-ts[0],1e-6); Kc0=np.array(Fr[ALLF[0]]["K"],float)
ZLO,ZHI=.32,.6; LINK=float(os.environ.get("PP_LINK",70)); GAPL=.35; MINT=.3; FILLG=1.5; SEP=1.
C=[]
for f in fs:
    for c in cand[f]:
        c["ctr"],c["a"],c["tip"],c["entry"],c["has_arm"]=shape(c); ys,xs=np.nonzero(c["mask"]); d=np.stack([xs,ys],1)-c["ctr"]; p=np.array([-c["a"][1],c["a"][0]]); sel=(d@c["a"])>c["tip"]-110; dd_=(d[sel]@p) if sel.sum()>20 else d@p; c["wpx"]=float(np.percentile(dd_,92)-np.percentile(dd_,8)); c["fi"]=fidx[f]; C.append(c)
# two hands holding a phone often come as one wide mask: split it at its middle (Loc26 74 s)
wm=float(np.median([c["wpx"] for c in C])) if C else 0.; nsplit=0
for f in fs:
    if len(cand[f])==1 and cand[f][0]["wpx"]>1.6*wm and wm>0:
        c=cand[f][0]; ys,xs=np.nonzero(c["mask"]); mx=float(np.median(xs)); two=[]
        for sgn in (-1,1):
            m_=c["mask"].copy(); m_[:,:int(mx)]=m_[:,:int(mx)] if sgn<0 else False; m_[:,int(mx):]=False if sgn<0 else m_[:,int(mx):]
            if m_.sum()<150: continue
            d_=dict(c); d_["mask"]=m_; d_["arm"]=c["arm"]; d_["ctr"],d_["a"],d_["tip"],d_["entry"],d_["has_arm"]=shape(d_); ys2,xs2=np.nonzero(m_); dd2=np.stack([xs2,ys2],1)-d_["ctr"]; p2=np.array([-d_["a"][1],d_["a"][0]]); d_["wpx"]=float(np.percentile(dd2@p2,92)-np.percentile(dd2@p2,8)); two.append(d_)
        if len(two)==2: cand[f]=two; nsplit+=1
# 1 tracklets: frame-to-frame Hungarian on palm position, nothing about sides yet
act=[]; TR=[]
for i in range(nF):
    cs=[c for c in cand.get(ALLF[i],[])]
    act=[t for t in act if ts[i]-ts[t[-1]["fi"]]<=GAPL]
    if act and cs:
        D=np.array([[np.linalg.norm(c["ctr"]-t[-1]["ctr"]) for c in cs] for t in act]); r,q=LSA(D); used=set()
        for a_,b_ in zip(r,q):
            if D[a_,b_]<=LINK: act[a_].append(cs[b_]); used.add(b_)
        cs=[c for k,c in enumerate(cs) if k not in used]
    for c in cs: t=[c]; act.append(t); TR.append(t)
span=lambda t:ts[t[-1]["fi"]]-ts[t[0]["fi"]]
TR=[t for t in TR if span(t)>=MINT or max(c["score"] for c in t)>=.7 and len(t)>=3]
# 2 sides per tracklet: arm entry and image half vote, then concurrent tracklets are ordered left-to-right
def prior(t):
    v=[(np.tanh((c["entry"][0]-W/2)/120)+np.tanh((c["ctr"][0]-W/2)/120))*c["score"] for c in t]; return float(np.mean(v))
for t in TR: t_side=None
S=[("L" if prior(t)<0 else "R") for t in TR]; PR_=[prior(t) for t in TR]
for _ in range(6):
    ch=0
    for a_ in range(len(TR)):
        for b_ in range(a_+1,len(TR)):
            fa={c["fi"]:c for c in TR[a_]}; fb={c["fi"]:c for c in TR[b_]}; co=set(fa)&set(fb)
            if len(co)<2: continue
            dx=np.median([fa[i]["ctr"][0]-fb[i]["ctr"][0] for i in co]); want=("L","R") if dx<0 else ("R","L")
            if (S[a_],S[b_])!=want: S[a_],S[b_]=want; ch+=1
    if not ch: break
# a tracklet that picks up where another stopped keeps its side unless its own vote is strong
order=sorted(range(len(TR)),key=lambda k:TR[k][0]["fi"])
for k in order:
    prev=[j for j in order if TR[j][-1]["fi"]<TR[k][0]["fi"] and ts[TR[k][0]["fi"]]-ts[TR[j][-1]["fi"]]<1. and np.linalg.norm(TR[j][-1]["ctr"]-TR[k][0]["ctr"])<90]
    if prev and abs(PR_[k])<.5:
        j=prev[-1]; co=[m for m in range(len(TR)) if m!=k and S[m]==S[j] and set(c["fi"] for c in TR[m])&set(c["fi"] for c in TR[k])]
        if not co: S[k]=S[j]
rep=dict(key=K_,n=nF,split=nsplit,tracklets=len(TR),sides=dict(L=S.count("L"),R=S.count("R")),rejected=why)
# 3 per side: one observation per frame, whole-window smooth. Observed per frame: palm pixel (tip minus hand length along the axis), axis angle, hand width
EV={}
for f,L in byf.items():
    e_=np.zeros((Hh,W),bool)
    for r in L:
        if r["score"]<.3: continue
        if r["prompt"]!="person" or (r["box"][1]>.35*Hh and r["box"][3]>=Hh-6): e_|=mask(r)
    EV[f]=e_
SD={}
for sd in "LR":
    ob={}
    for t,s_ in zip(TR,S):
        if s_!=sd: continue
        for c in t:
            if c["fi"] not in ob or c["score"]>ob[c["fi"]]["score"]: ob[c["fi"]]=c
    if not ob: continue
    idx=np.array(sorted(ob)); runs=np.split(idx,np.where(np.diff(ts[idx])>FILLG)[0]+1); oL=[]
    wp=np.array([ob[i]["wpx"] for i in idx]); wcut=np.array([ob[i]["cut"] for i in idx]); w_med=float(np.median(wp[~wcut])) if (~wcut).sum()>5 else float(np.median(wp))
    zglob=float(np.clip(Kc0[0,0]*HW/max(w_med,1),ZLO,ZHI))
    for r in runs:
        a0,b0=int(r[0]),int(r[-1]); m=np.arange(a0,b0+1)
        if len(m)<4: continue
        ang=np.unwrap([np.arctan2(ob[i]["a"][1],ob[i]["a"][0]) for i in r]); wt=np.array([.2+ob[i]["score"] for i in r])
        wpx=np.array([ob[i]["wpx"] for i in r]); zz=np.log(np.clip(Kc0[0,0]*HW/np.maximum(wpx,8),ZLO,ZHI)); 
        lam_p=U.lam(.12*fps); lam_a=U.lam(.25*fps); lam_z=U.lam(.9*fps)
        ang_s=U.whit(r-a0,ang,wt,len(m),lam_a); zs=np.exp(U.whit(r-a0,zz,wt,len(m),lam_z)); zs=1.15*(.3*zs+.7*zglob)
        a_u=np.stack([np.cos(ang_s),np.sin(ang_s)],1)
        # anchor: palm centre = fingertips minus 55% of the hand length in pixels; mask centre if the tip is not trustworthy
        Lpx=Kc0[0,0]*HL/zs
        tips=np.array([ob[i]["ctr"]+ob[i]["a"]*ob[i]["tip"] for i in r]); pal=tips-(a_u[r-a0]*(.55*Lpx[r-a0])[:,None])
        cc=np.array([ob[i]["ctr"] for i in r]); big=np.array([ob[i]["mask"].sum()>1.3*Lpx[k]*Lpx[k]*.5 for k,i in enumerate(r)]); obs=np.where(big[:,None],pal,.5*pal+.5*cc)
        uv=np.stack([U.whit(r-a0,obs[:,k],wt,len(m),lam_p,robust=True) for k in (0,1)],1)
        good=np.zeros(len(m),bool); good[r-a0]=True
        for k,i in enumerate(m):
            if good[k]: continue
            ev=EV.get(ALLF[i]); x,y=int(uv[k,0]),int(uv[k,1])
            good[k]=ev is None or ev[max(y-30,0):y+30,max(x-30,0):x+30].any()
        oL.append(dict(m=m,uv=uv,ang=ang_s,z=zs,good=good,ob={int(i):ob[int(i)] for i in r}))
    SD[sd]=oL
# 4 per-frame book: hands kept apart, then the same smooth once more on the pushed path
B={"L":{}, "R":{}}
for sd,L_ in SD.items():
    for q in L_:
        for k,i in enumerate(q["m"]):
            if q["good"][k]: B[sd][int(i)]=dict(uv=q["uv"][k].copy(),ang=float(q["ang"][k]),z=float(q["z"][k]),ob=q["ob"].get(int(i)))
zc={}
for sd in "LR":
    for i,h in B[sd].items(): zc.setdefault(i,[]).append(h["z"])
if zc:
    ii=np.array(sorted(zc)); zm=U.whit(ii-ii[0],np.log([np.mean(zc[i]) for i in ii]),np.ones(len(ii)),int(ii[-1]-ii[0]+1),U.lam(1.2*fps)); 
    for sd in "LR":
        for i,h in B[sd].items(): h["z"]=float(np.exp(zm[i-ii[0]]))
nsep=0; nswap=0
for i in sorted(set(B["L"])&set(B["R"])):
    l,r=B["L"][i],B["R"][i]; wpx=Kc0[0,0]*HW/np.sqrt(l["z"]*r["z"]); d=r["uv"]-l["uv"]; n=np.linalg.norm(d)
    if d[0]<0: nswap+=1
    if n<SEP*wpx or d[0]<0:
        need=SEP*wpx-(d[0] if d[0]>0 else 0); l["uv"][0]-=need/2; r["uv"][0]+=need/2; nsep+=1
for sd in "LR":
    fsd=sorted(B[sd]);
    if not fsd: continue
    for run in np.split(np.array(fsd),np.where(np.diff(fsd)>1)[0]+1):
        if len(run)<4: continue
        P_=np.array([B[sd][int(i)]["uv"] for i in run]); w=np.ones(len(run)); Q=np.stack([U.whit(np.arange(len(run)),P_[:,k],w,len(run),U.lam(.08*fps)) for k in (0,1)],1)
        for k,i in enumerate(run): B[sd][int(i)]["uv"]=Q[k]
    # runs too short after the checks are not drawn: a hand that blinks is worse than none
    for run in np.split(np.array(fsd),np.where(np.diff(fsd)>1)[0]+1):
        if (ts[run[-1]]-ts[run[0]])<MINT:
            for i in run: del B[sd][int(i)]
TILT=float(os.environ.get("PP_TILT",.8))
def pose_(h,f):
    Kc=np.array(Fr[f]["K"],float); a=np.array([np.cos(h["ang"]),np.sin(h["ang"])]); r0=np.array([(h["uv"][0]*SU[0]-Kc[0,2])/Kc[0,0],(h["uv"][1]*SU[1]-Kc[1,2])/Kc[1,1],1.]); x,y,nv=frame_R(a,TILT,0.,r0/np.linalg.norm(r0)); return Kc,r0,x,y,nv
def hand_part(o_,z):
    # the hand end of the mask only: a mask that runs down the arm must not pull the hand
    ys,xs=np.nonzero(o_["mask"]); pa=(np.stack([xs,ys],1)-o_["ctr"])@o_["a"]; sel=pa>o_["tip"]-1.05*Kc0[0,0]*HL/z; m=np.zeros((Hh//2,W//2),bool); m[(ys[sel]//2).clip(0,Hh//2-1),(xs[sel]//2).clip(0,W//2-1)]=True; return m
def measure(sd,i):
    h=B[sd][i]; o_=h.get("ob")
    if o_ is None: return None
    f=ALLF[i]; Kc,r0,x,y,nv=pose_(h,f); S_=sil(r0*h["z"],x,y,nv,sd,1,Kc); T_=hand_part(o_,h["z"])
    if S_ is None or S_.sum()<20 or T_.sum()<20: return None
    a=np.array(np.nonzero(S_))[::-1].mean(1)*2; b=np.array(np.nonzero(T_))[::-1].mean(1)*2; return b-a,float((S_&T_).sum()/max((S_|T_).sum(),1))
AL={}
for it_ in range(3):
    for sd in "LR":
        ks=sorted(B[sd])
        if not ks: continue
        v=[(j,measure(sd,i)) for j,i in enumerate(ks) if j%2==0]; v=[(j,m) for j,m in v if m is not None]
        if it_==0: AL[sd+"_before"]=(round(float(np.median([np.linalg.norm(m[0]) for _,m in v])),1),round(float(np.median([m[1] for _,m in v])),2)) if v else None
        if len(v)<4: continue
        jj=np.array([j for j,_ in v]); D_=np.array([m[0] for _,m in v]); sm_=np.stack([U.whit(jj,D_[:,k],np.ones(len(jj)),len(ks),U.lam(.1*fps),robust=True) for k in (0,1)],1)
        for j,i in enumerate(ks): B[sd][i]["uv"]=B[sd][i]["uv"]+sm_[j]
# alignment may pull both hands onto one mask: keep them a hand apart, one smooth pass
for i in sorted(set(B["L"])&set(B["R"])):
    l,r=B["L"][i],B["R"][i]; wpx=Kc0[0,0]*HW/np.sqrt(l["z"]*r["z"]); d=r["uv"][0]-l["uv"][0]
    if d<1.1*wpx: need=1.1*wpx-d; l["uv"]=l["uv"]-[need/2,0]; r["uv"]=r["uv"]+[need/2,0]
for sd in "LR":
    fsd=sorted(B[sd])
    for run in np.split(np.array(fsd),np.where(np.diff(fsd)>1)[0]+1) if fsd else []:
        if len(run)<4: continue
        P_=np.array([B[sd][int(i)]["uv"] for i in run]); Q=np.stack([U.whit(np.arange(len(run)),P_[:,k],np.ones(len(run)),len(run),U.lam(.08*fps)) for k in (0,1)],1)
        for k,i in enumerate(run): B[sd][int(i)]["uv"]=Q[k]
for sd in "LR":
    v=[measure(sd,i) for i in sorted(B[sd])[::2]]; v=[m for m in v if m is not None]
    AL[sd+"_after"]=(round(float(np.median([np.linalg.norm(m[0]) for m in v])),1),round(float(np.percentile([np.linalg.norm(m[0]) for m in v],90)),1),round(float(np.median([m[1] for m in v])),2)) if v else None
for sd in "LR":
    ks=sorted(B[sd])
    if not ks: continue
    sc_g=np.full(len(ks),np.nan)
    for j,i in enumerate(ks):
        h=B[sd][i]; o_=h.get("ob")
        if o_ is None or j%3: continue
        f=ALLF[i]; Kc=np.array(Fr[f]["K"],float); a=np.array([np.cos(h["ang"]),np.sin(h["ang"])]); r0=np.array([(h["uv"][0]*SU[0]-Kc[0,2])/Kc[0,0],(h["uv"][1]*SU[1]-Kc[1,2])/Kc[1,1],1.]); x,y,nv=frame_R(a,TILT,0.,r0/np.linalg.norm(r0)); T_=cv2.resize(o_["mask"].astype(np.uint8),(W//2,Hh//2),interpolation=cv2.INTER_NEAREST)>0; v=[]
        for g in (0,1):
            S_=sil(r0*h["z"],x,y,nv,sd,g,Kc); v.append((S_&T_).sum()/max(S_.sum(),1) if S_ is not None else 0.)
        sc_g[j]=v[1]-v[0]-.03
    ok=~np.isnan(sc_g)
    gs=U.whit(np.where(ok)[0],sc_g[ok],np.ones(ok.sum()),len(ks),U.lam(1.*fps)) if ok.sum()>3 else np.zeros(len(ks))
    g=(gs>-.15).astype(int)      # holding the phone is the usual pose here: open only when the open hand clearly fits better
    for j,i in enumerate(ks): B[sd][i]["g"]=int(g[j])
O={}
def add(id_,f,c,sz,R,o0):
    o=O.setdefault(id_,dict(id=id_,kind="dynamic",layer="human",boxes=[],wearer=True,template="hand_v4",provenance=dict(src="pp_hand: SAM3 masks, whole-window tracks, template hand, no finger pose"),**o0))
    o["boxes"].append(dict(frame=f,center=np.round(c,4).tolist(),size=np.round(sz,4).tolist(),R=np.round(R,5).tolist()))
BOX=np.array([HL,.10,.04])
for sd in "LR":
    for i,h in sorted(B[sd].items()):
        f=ALLF[i]; F=Fr[f]; T=np.array(F["c2w"],float); Rc,tc=T[:3,:3],T[:3,3]; Kc=np.array(F["K"],float); z=h["z"]; a=np.array([np.cos(h["ang"]),np.sin(h["ang"])])
        r0=np.array([(h["uv"][0]*SU[0]-Kc[0,2])/Kc[0,0],(h["uv"][1]*SU[1]-Kc[1,2])/Kc[1,1],1.]); x,y,nv=frame_R(a,TILT,0.,r0/np.linalg.norm(r0)); Pc=r0*z
        dep=DEP.get(f); s=1.
        if dep is not None:
            cu,cv_=int(np.clip(h["uv"][0]*SU[0]*DS,0,dep.shape[1]-1)),int(np.clip(h["uv"][1]*SU[1]*DS,0,dep.shape[0]-1)); pt=np.asarray(dep[max(cv_-6,0):cv_+6,max(cu-6,0):cu+6]).ravel(); pt=pt[pt>0]
            if len(pt) and np.percentile(pt,10)*.9<Pc[2]: s=max(.4,np.percentile(pt,10)*.9/Pc[2])
        g=h.get("g",0); add(f"wearer_{'grip' if g else 'hand'}_{sd}",f,Rc@(Pc*s)+tc,BOX*s,Rc@np.c_[x,y,nv],dict(category="human_hand",lparts=lparts(sd,g),lparts_size=BOX.tolist()))
# forearm and upper arm from the shoulder (second round): the arm comes from where the wearer's shoulder is, below the lens and to the side, not straight up from the lower edge (Loc26 78 s).
# Shoulder = camera + .24 m world down, .19 m to the side on the level, .06 m back. Elbow by two-bone IK, pushed out and down. Wrist is the hand's wrist. Colour: the arm masks of this side.
FD,UD=.055,.07; SHD,SHS,SHB=.24,.19,.06; ZN=.09
def ik2(S_,Wc,pole):
    d_=Wc-S_; D=np.linalg.norm(d_); D2=min(D,UA_L+FA_L-1e-3); u_=d_/max(D,1e-6); xx=(UA_L**2-FA_L**2+D2*D2)/(2*D2); rr=np.sqrt(max(UA_L**2-xx*xx,0.)); pv=pole-u_*(pole@u_); pv/=np.linalg.norm(pv)+1e-9; return S_+u_*xx+pv*rr
def sleeve(sd):
    v=[]; ks=[i for i in sorted(B[sd]) if B[sd][i].get("ob") is not None]
    for i in ks[::max(len(ks)//24,1)]:
        o_=B[sd][i]["ob"]; am=o_["arm"]&~cv2.dilate(o_["mask"].astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        if am.sum()<200: continue
        im=cv2.imread(Fr[ALLF[i]]["image"]); im=cv2.resize(im,(W,Hh)) if im.shape[:2]!=(Hh,W) else im; v.append(np.median(im[am],0))
    return [round(float(c)/255,3) for c in np.median(v,0)[::-1]] if len(v)>=4 else SKIN
ARMS={}
for sd in "LR":
    ks=sorted(B[sd])
    if not ks: continue
    sg=-1. if sd=="L" else 1.; col=sleeve(sd); rep.setdefault("sleeve",{})[sd]=col
    for run in np.split(np.arange(len(ks)),np.where(np.diff(ks)>1)[0]+1):
        if len(run)<2: continue
        Sx=[];Ex=[];Wx=[]
        for j in run:
            i=ks[j]; h=B[sd][i]; f=ALLF[i]; Kc,r0,x,y,nv=pose_(h,f); T_=np.array(Fr[f]["c2w"],float); Rc=T_[:3,:3]; dn=Rc.T@(-UP); rw=Rc[:,0].copy(); rw[2]=0; rw/=np.linalg.norm(rw)+1e-9; fw=np.cross(UP,rw); rc_=Rc.T@rw; fc=Rc.T@fw
            S_=dn*SHD+rc_*(sg*SHS)-fc*SHB; Wc=r0*h["z"]-x*.09; E_=ik2(S_,Wc,dn*.8+rc_*(sg*.6)-fc*.2); Sx.append(S_);Ex.append(E_);Wx.append(Wc)
        Sx,Ex,Wx=np.array(Sx),np.array(Ex),np.array(Wx); nn=len(run)
        if nn>=4: Ex=np.stack([U.whit(np.arange(nn),Ex[:,k],np.ones(nn),nn,U.lam(.12*fps)) for k in range(3)],1); Sx=np.stack([U.whit(np.arange(nn),Sx[:,k],np.ones(nn),nn,U.lam(.12*fps)) for k in range(3)],1)
        for q,j in enumerate(run):
            i=ks[j]; f=ALLF[i]; T_=np.array(Fr[f]["c2w"],float); Rc,tc=T_[:3,:3],T_[:3,3]
            for nm,a_,b_,dia in (("forearm",Wx[q],Ex[q],FD),("uarm",Ex[q],Sx[q],UD)):
                if a_[2]<ZN and b_[2]<ZN: continue
                if b_[2]<ZN: b_=a_+(b_-a_)*(a_[2]-ZN)/(a_[2]-b_[2])      # nothing through the lens
                if a_[2]<ZN: a_=b_+(a_-b_)*(b_[2]-ZN)/(b_[2]-a_[2])
                v=b_-a_; L_=np.linalg.norm(v)
                if L_<.02: continue
                xf=v/L_; yf=np.cross([0,0,1.],xf); yf/=np.linalg.norm(yf)+1e-9; Rf=np.c_[xf,yf,np.cross(xf,yf)]
                add(f"wearer_{nm}_{sd}",f,Rc@((a_+b_)/2)+tc,[L_,dia,dia],Rc@Rf,dict(category="human_forearm",lparts=[dict(shape="cyl",axis=0,center=[0,0,0],size=[FA_L,FA_D,FA_D],R=np.eye(3).tolist(),rgb=col)],lparts_size=[FA_L,FA_D,FA_D]))
# phone: only where SAM3 sees a phone next to a wearer hand (the checker's example: "only hands and a phone"). Whole-window tracks, no phone without a mask.
PN=os.path.dirname(os.path.abspath(out))+"/sam_phone"; PL,PW,PT=.15,.075,.012; rep["phone"]=dict(frames=0)
if os.path.exists(f"{PN}/{K_}.json"):
    dp=json.load(open(f"{PN}/{K_}.json")); Mp=np.load(f"{PN}/{K_}.npz")["m"]; PO={}
    for r in dp["dets"]:
        i=fidx.get(int(r["frame"]))
        if i is None or r["score"]<.4: continue
        hs=[B[sd][i] for sd in "LR" if i in B[sd]]; b=r["box"]; c=np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]); lng=max(b[2]-b[0],b[3]-b[1])
        if not hs:      # the hand under it can be hidden; a large phone reaching low in the picture is still the wearer's (Loc14 49 s)
            if ALLF[i] in PHB and b[3]>.6*Hh and lng>=80 and PO.get(i,dict(score=0))["score"]<r["score"]: PO[i]=dict(r,c=c,z=ZTYP)
            continue
        wpx=Kc0[0,0]*HW/np.mean([h["z"] for h in hs]); near=min(np.linalg.norm(h["uv"]-c) for h in hs)
        if near>1.8*wpx or c[1]<.25*Hh or lng>2.5*wpx*PL/HW or lng<.5*wpx: continue
        if i not in PO or r["score"]>PO[i]["score"]: PO[i]=dict(r,c=c,z=float(np.mean([h["z"] for h in hs])))
    ii=np.array(sorted(PO),int)
    if len(ii):
        for run in np.split(ii,np.where(np.diff(ts[ii])>.5)[0]+1):
            if ts[run[-1]]-ts[run[0]]<.4 or len(run)<4: continue
            a0=int(run[0]); nn=int(run[-1])-a0+1; ang=[]; lp=[]
            for i in run:
                m_=np.unpackbits(Mp[PO[int(i)]["row"]])[:W*Hh].reshape(Hh,W); ys,xs=np.nonzero(m_); cv=np.cov(np.stack([xs,ys]).astype(float)) if len(xs)>5 else np.eye(2); w_,v_=np.linalg.eigh(cv); a=v_[:,1]; a=a if a[1]<=0 else -a; ang.append(float(np.arctan2(a[1],a[0]))); lp.append(float(np.ptp((np.stack([xs,ys],1)@a)))*PO[int(i)]["z"]*1.03/Kc0[0,0]*(W/sc["width"]))
            ang=np.array(ang); ang=np.where(ang>0,ang-np.pi,ang); wt=np.array([PO[int(i)]["score"] for i in run]); sm=[U.whit(run-a0,np.array([PO[int(i)]["c"][k] for i in run]),wt,nn,U.lam(.15*fps),robust=True) for k in (0,1)]; am=U.whit(run-a0,ang,wt,nn,U.lam(.3*fps),robust=True); zz=U.whit(run-a0,np.array([PO[int(i)]["z"] for i in run]),wt,nn,U.lam(.6*fps))
            PLr=float(np.clip(np.percentile(lp,70),.12,.24)); PWr=.48*PLr; rep["phone"]["len_m"]=round(PLr,3)     # the mask gives the size at the hands' depth; the hands' depth is the weak number, so the phone takes the size it shows
            for q in range(nn):
                i=a0+q; f=ALLF[i]; F=Fr[f]; T_=np.array(F["c2w"],float); Rc,tc=T_[:3,:3],T_[:3,3]; Kc=np.array(F["K"],float); r0=np.array([(sm[0][q]*SU[0]-Kc[0,2])/Kc[0,0],(sm[1][q]*SU[1]-Kc[1,2])/Kc[1,1],1.]); rn=r0/np.linalg.norm(r0); a3=np.array([np.cos(am[q]),np.sin(am[q]),0.]); x=a3-rn*(a3@rn); x/=np.linalg.norm(x); nv=-rn; y=np.cross(nv,x)
                add("wearer_phone",f,Rc@(r0*zz[q]*1.03)+tc,[PLr,PWr,PT],Rc@np.c_[x,y,nv],dict(category="phone",lparts=[dict(shape="box",center=[0,0,0],size=[PL,PW,PT],R=np.eye(3).tolist(),rgb=[.09,.09,.11])],lparts_size=[PL,PW,PT])); rep["phone"]["frames"]+=1
rep["align"]=AL
for o in O.values(): o["boxes"].sort(key=lambda q:-max(q["size"]))
rep.update(frames_L=len(B["L"]),frames_R=len(B["R"]),sep_fixes=nsep,order_swaps=nswap,any_hand=len(set(B["L"])|set(B["R"])))
def jit(sd):
    k=sorted(B[sd]); v=[]; 
    for a_,b_,c_ in zip(k,k[1:],k[2:]):
        if c_-a_==2: v.append(np.linalg.norm(B[sd][a_]["uv"]-2*B[sd][b_]["uv"]+B[sd][c_]["uv"]))
    return round(float(np.percentile(v,95)),2) if v else None
rep["jitter_p95_px"]={s_:jit(s_) for s_ in "LR"}
sc["objects"]=[e for e in sc["objects"] if not str(e.get("id")).startswith("wearer_")]+list(O.values()); sc.setdefault("post",{})["wearer_hands"]="hand_v4"
os.makedirs(os.path.dirname(os.path.abspath(out)),exist_ok=True); json.dump(sc,open(out+".new","w")); os.replace(out+".new",out); json.dump(rep,open(out+".hand.json","w"),indent=0)
print(rep)
