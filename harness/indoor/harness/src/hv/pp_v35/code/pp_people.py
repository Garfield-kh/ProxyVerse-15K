




import sys,os,json,pickle,numpy as np,cv2,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import pp_util as U
P=os.environ["V2B_PROJ"]; sys.path.insert(0,f"{P}/code/common/scripts"); sys.path.insert(0,f"{P}/code/blockout_gold/blk_v17"); sys.path.insert(0,f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd")
import gpu_render as GR,people_patch,hd_patch
people_patch.install(GR); hd_patch.install(GR)
N,KEY,SC,OUT=sys.argv[1:5]; E=os.environ.get
FILL=float(E("PP_FILL",.4)); STILLG=float(E("PP_STILLG",3.)); STILLD=.4; GS=.05
PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]; TORSO=[0,3,6,9,12,15]
sc=json.load(open(SC)); cj=json.load(open(N+"/cameras.json")); cam=cj["frames"]; n=len(cam); ts=np.array([c["t"] for c in cam]); T=np.array([c["c2w"] for c in cam],float); Kc=np.array(cam[0]["K"],float); W,H=cj["width"],cj["height"]; fps=(n-1)/max(ts[-1]-ts[0],1e-6)
ph=pickle.load(open(N+"/phmr.pkl","rb")); TK=ph["tracks"]; rep=dict(key=KEY,tracklets=len(TK),dropped=[])
                               
OBST=('wall','cabinet','table','seat','chair','sofa','bed','counter','appliance','shelf','sink','fireplace','display','box','desk','bench','wardrobe','fridge','stool'); SIT=('seat','chair','sofa','bed','bench','stool')
ob=[]; fl=[]; SEATS=[]
for o in sc["objects"]:
    c=str(o.get("category","")).lower()
    if c=="floor" and "poly" in o: p=np.array(o["poly"],float); fl.append((p[:,:2],float(np.median(p[:,2]))))
    if o.get("kind") in("human","dynamic") or not any(t in c for t in OBST): continue
    for b in (o.get("parts") or o.get("boxes") or []):
        if "center" in b and "size" in b: ob.append((np.array(b["center"],float),np.array(b.get("R",np.eye(3)),float),np.abs(np.array(b["size"],float))/2,any(t in c for t in SIT)))
    if any(t in c for t in SIT):
                                                                                                                                                         
        ps=[(np.array(b["center"],float),np.array(b.get("R",np.eye(3)),float),np.abs(np.array(b["size"],float))/2) for b in (o.get("parts") or o.get("boxes") or []) if "center" in b and "size" in b]
        if ps:
            sp=max(ps,key=lambda x:x[2][0]*x[2][1]); up=[x for x in ps if x is not sp and x[0][2]>sp[0][2]+.1 and x[2][2]>.15]; bk=max(up,key=lambda x:x[2][0]*x[2][1]+x[2][1]*x[2][2]+x[2][0]*x[2][2])[0] if up else None
            top=sp[0][2]+float(np.abs(sp[1][2])@sp[2]); SEATS.append(dict(c=sp[0],R=sp[1],h=sp[2],top=top,fw=None if bk is None else (lambda v:v/(np.linalg.norm(v)+1e-9))(np.r_[(sp[0]-bk)[:2],0.]),id=str(o.get("id")),tall=len(ps)==1))
if not fl:
    for o in sc["objects"]:
        if str(o.get("category")).lower()=="floor":
            for b in (o.get("boxes") or o.get("parts") or []):
                c_=np.array(b["center"],float); s_=np.array(b["size"],float)/2; fl.append((np.array([[c_[0]-s_[0],c_[1]-s_[1]],[c_[0]+s_[0],c_[1]-s_[1]],[c_[0]+s_[0],c_[1]+s_[1]],[c_[0]-s_[0],c_[1]+s_[1]]]),float(c_[2]+s_[2])))
assert fl,"no floor"
fz=sorted(set(round(z,2) for _,z in fl)); allp=np.vstack([p for p,_ in fl]); lo=allp.min(0)-1; hi=allp.max(0)+1; gw,gh=[int(v) for v in np.ceil((hi-lo)/GS)]; G={}
for z in fz:
    g=np.zeros((gh,gw),np.uint8)
    for p,zz in fl:
        if round(zz,2)==z: cv2.fillPoly(g,[np.round((p-lo)/GS).astype(np.int32)],1)
    G[z]=cv2.dilate(g,np.ones((9,9),np.uint8))
def floor_at(xy,zp):
    i=np.clip(((np.asarray(xy)-lo)/GS).astype(int),0,[gw-1,gh-1]); c=[z for z in fz if G[z][i[1],i[0]] and z<zp-.3]
    return max(c) if c else np.nan
OC=torch.tensor(np.array([x[0] for x in ob]).reshape(-1,3),dtype=torch.float32); OR=torch.tensor(np.array([x[1] for x in ob]).reshape(-1,3,3),dtype=torch.float32); OH=torch.tensor(np.array([x[2] for x in ob]).reshape(-1,3),dtype=torch.float32); OS=torch.tensor([x[3] for x in ob],dtype=torch.bool)
def pen(Pts):

    q=torch.einsum('nij,...ni->...nj',OR,Pts[...,None,:]-OC); d=OH-q.abs(); return torch.relu(d.min(-1).values)
for s_ in SEATS:                                                              
    if s_["tall"]:
        z0=max([z for z in fz if z<s_["top"]-.2] or [s_["top"]-.45]); s_["top"]=min(s_["top"],z0+.48)
def seat_top(xy):
    best=None
    for s_ in SEATS:
        q=s_["R"].T@np.r_[np.asarray(xy)-s_["c"][:2],0.]
        if abs(q[0])<s_["h"][0]+.15 and abs(q[1])<s_["h"][1]+.15 and (best is None or s_["top"]>best): best=s_["top"]
    return best
def seat_runs(J,camp,hr,okf,st,fixed):


    L=len(J); out=[]; sc_=st/1.7
    for s_ in SEATS:
        hit=np.zeros(L,bool); lo=np.r_[-s_["h"][0]-.1,-s_["h"][1]-.1,s_["top"]+.36*sc_]; hi=np.r_[s_["h"][0]+.1,s_["h"][1]+.1,s_["top"]+.74*sc_]; Rt=s_["R"].T
        for i in np.where(okf)[0]:
            o=np.r_[Rt@np.r_[(camp[i]-s_["c"])[:2],0.]][:2]; d=(Rt@np.r_[hr[i,:2],0.])[:2]; o3=np.r_[o,camp[i,2]]; d3=np.r_[d,hr[i,2]]
            if fixed: p=np.r_[(Rt@np.r_[(J[i,15]-s_["c"])[:2],0.])[:2],J[i,15,2]]; hit[i]=bool((p>=lo).all() and (p<=hi).all()); continue
            with np.errstate(divide="ignore",invalid="ignore"):
                a=(lo-o3)/d3; b=(hi-o3)/d3
            n_=np.minimum(a,b); x_=np.maximum(a,b); n_=np.where(np.abs(d3)<1e-6,np.where((o3>=lo)&(o3<=hi),-1e9,1e9),n_); x_=np.where(np.abs(d3)<1e-6,np.where((o3>=lo)&(o3<=hi),1e9,-1e9),x_); t0_=max(n_.max(),.3); t1_=x_.min()
            hit[i]=t0_<t1_
        ii=np.where(hit)[0]
        if len(ii)<int(1.*fps): continue
        for r_ in np.split(ii,np.where(np.diff(ii)>int(1.5*fps))[0]+1):
            if ts[r_[-1]]-ts[r_[0]]<1. or len(r_)<int(.7*fps): continue
            if fixed: X=np.median(J[r_,15],0); res=0.
            else:
                A=np.zeros((3,3)); B=np.zeros(3); w0=np.r_[s_["c"][:2],s_["top"]+.55*sc_]; lam_=.02*len(r_)
                for i in r_: Pj=np.eye(3)-np.outer(hr[i],hr[i]); A+=Pj; B+=Pj@camp[i]
                X=np.linalg.solve(A+lam_*np.eye(3),B+lam_*w0)
                q=s_["R"].T@np.r_[(X-s_["c"])[:2],0.]; q=np.clip(q[:2],-s_["h"][:2],s_["h"][:2]); X[:2]=s_["c"][:2]+(s_["R"]@np.r_[q,0.])[:2]; X[2]=np.clip(X[2],s_["top"]+.36*sc_,s_["top"]+.74*sc_)
                v=X-camp[r_]; al=np.einsum("ij,ij->i",v,hr[r_]); res=float(np.median(np.linalg.norm(v-hr[r_]*al[:,None],axis=1)))
                if res>.16: rep.setdefault("seat_rej",[]).append((s_["id"],round(float(ts[r_[0]]),1),round(float(ts[r_[-1]]),1),round(res,2))); continue
                dX_=np.median(np.linalg.norm(X-camp[r_],axis=1)); dJ_=np.median(np.linalg.norm(J[r_,15]-camp[r_],axis=1))
                if dX_>1.2*dJ_ and dJ_<2.5: rep.setdefault("seat_rej",[]).append((s_["id"],round(float(ts[r_[0]]),1),"far_behind_body")); continue                                                                             
                if np.median(al)<.7 or dX_<.8*dJ_: rep.setdefault("seat_rej",[]).append((s_["id"],round(float(ts[r_[0]]),1),"nearer_than_body")); continue                                                                                             
            out.append(dict(i0=int(r_[0]),i1=int(r_[-1]),X=X,seat=s_,res=res,al=float(np.median(np.linalg.norm(X-camp[r_],axis=1)))))
    out.sort(key=lambda r:(round(r["res"]/.05),-r["al"])); keep=[]                                                                                                                        
    for r in out:
        if all(r["i1"]<k["i0"] or r["i0"]>k["i1"] for k in keep): keep.append(r)
    return sorted(keep,key=lambda r:r["i0"])
             
items=np.load(N+"/tracks.npz")["items"]; Mz=np.load(N+"/tracks.npz")["m"]
def hist(t):
    fr=[f for f,s in zip(t["frames"],t["src"]) if s=="key"]; hs=[]; sel=np.where(items[:,0]==t["id"]-1)[0]; hv={int(items[j,1]):j for j in sel}
    for f in fr[::max(len(fr)//8,1)]:
        im=cv2.imread(f"{N}/frames/{int(f):05d}.jpg"); m=np.unpackbits(Mz[hv[int(f)]])[:W*H].reshape(H,W); ys=np.nonzero(m.any(1))[0]; a,b=ys[0],ys[-1]; m=m.copy(); m[:a+(b-a)//6]=0; m[a+(b-a)*3//5:]=0
        hs.append(cv2.normalize(cv2.calcHist([cv2.cvtColor(im,cv2.COLOR_BGR2HSV)],[0,1],m,[12,4],[0,180,0,256]),None,1,0,cv2.NORM_L1))
    return np.mean(hs,0) if hs else None
A=[]; COV={m["id"]:m.get("cov",0) for m in json.load(open(N+"/tracks.json"))["tracks"]}
for t in TK:
    kp=t["kp2d"]; cf=float(np.nanmean(kp[...,2])) if kp is not None and kp.ndim==3 else 1.; J=t["Jw"]; f=t["frames"]; h=np.median(t["boxes"][:,3]-t["boxes"][:,1]); v=np.median(np.linalg.norm(np.diff(J[:,0],axis=0),axis=1))*fps if len(f)>1 else 0
    why=None
    if cf<.25: why="pose_conf"
    elif not 1.1<t["stature"]<2.2: why="stature"
    elif v>3.: why="speed"
    elif len(f)<int(.5*fps) and h<80: why="short_small"
    elif kp is not None and kp.ndim==3 and np.median(kp[:,[0,15,16,17,18],2].max(1))<.6 and np.median(t["boxes"][:,1])>60 and np.mean(t["boxes"][:,3]>=H-8)>.3: why="no_head_low"                                                                          
    if why: rep["dropped"].append((t["id"],why,int(f[0]),int(f[-1]))); continue
    A.append(dict(id=t["id"],f=t["frames"].astype(int),J=J.astype(float),st=t["stature"],src=t["src"],hist=hist(t),conf=cf,leg=np.maximum(kp[:,11,2],kp[:,14,2]) if kp is not None and kp.ndim==3 else np.ones(len(f))))
                                                              
                                                                                                                   
for a in A:
    J=a["J"]; e=np.array([ (lambda z:np.nan if np.isnan(z) else z-min(J[i,10,2],J[i,11,2]))(floor_at(J[i,0,:2],J[i,0,2])) for i in range(len(J))])
    th=np.mean([np.abs(J[:,k,2]-J[:,j,2])/(np.linalg.norm(J[:,k]-J[:,j],axis=1)+1e-6) for j,k in((1,4),(2,5))],0); e=np.where((th>.7)&(a["leg"]>=.4),e,np.nan); ok=~np.isnan(e); a["P"]=J[:,0].copy()
    if ok.sum()>3:
        s=np.interp(np.arange(len(J)),np.where(ok)[0],U.whit(np.where(ok)[0],e[ok],np.ones(ok.sum()),len(J),U.lam(fps))[np.where(ok)[0]])
        r=J[:,0]-T[a["f"],:3,3]; r/=np.linalg.norm(r,axis=1,keepdims=True)+1e-9; k=np.clip(s/np.where(np.abs(r[:,2])<.15,1e9,r[:,2]),-1.2,1.2); a["P"]=J[:,0]+r*k[:,None]
                                                                                                       
B_=[]
for a in A:
    st_=np.linalg.norm(np.diff(a["P"],axis=0),axis=1); cut=np.where(st_>.3)[0]+1; prev=0
    for c_ in list(cut)+[len(a["f"])]:
        if c_-prev>=5:
            b=dict(a); 
            for k in ("f","J","src","leg","P"): b[k]=a[k][prev:c_]
            B_.append(b)
        prev=c_
    rep["cuts"]=rep.get("cuts",0)+len(cut)
A=B_
                           
OBS=None; seq=json.load(open(f"{P}/data/indoor_v30/nymeria_work/segs/{KEY}/seg.json"))["seq"] if KEY.startswith("nym_") else None
if seq and os.path.exists(f"{P}/data/indoor_v30/nymeria_work/raw/{seq}/observer_head.npz"):
    z=np.load(f"{P}/data/indoor_v30/nymeria_work/raw/{seq}/observer_head.npz"); td=np.array([c["t_device_s"] for c in cam]); OBS=np.stack([np.interp(td,z["t"],z["p"][:,k]) for k in range(3)],1)
    if not (z["t"][0]<=td[0]<=z["t"][-1]): OBS=None; rep["observer"]="clock_miss"
def proj(X,f):
    q=(X-T[f][:3,3])@T[f][:3,:3]; return np.array([Kc[0,0]*q[0]/max(q[2],.05)+Kc[0,2],Kc[1,1]*q[1]/max(q[2],.05)+Kc[1,2]]),q[2]
if OBS is not None:
    for a in A:
        d=[];
        for i,f in enumerate(a["f"]):
            u,z_=proj(OBS[f],f); v,_=proj(a["J"][i,15],f); 
            if z_>.2: d.append(np.linalg.norm(u-v))
        a["obs"]=bool(d) and float(np.median(d))<45
def same2d(a,b,co):

    ia=np.searchsorted(a["f"],co); ib=np.searchsorted(b["f"],co); d=[np.linalg.norm(proj(a["J"][x,15],f)[0]-proj(b["J"][y,15],f)[0]) for x,y,f in zip(ia,ib,co)]; return float(np.median(d))<45
pair=[]
for i,a in enumerate(A):
    for j,b in enumerate(A):
        if i==j or a["f"][0]>b["f"][0]: continue
        co=np.intersect1d(a["f"],b["f"])
        if len(co)>3:
            ia=np.searchsorted(a["f"],co); ib=np.searchsorted(b["f"],co); d=np.median(np.linalg.norm(a["P"][ia]-b["P"][ib],axis=1))
            if d<.35 or same2d(a,b,co): pair.append((min(d,.3),i,j))
            continue
        dt=ts[b["f"][0]]-ts[a["f"][-1]]
        if 0<=dt<2:                                                                                                                                                                       
            fb_=int(b["f"][0]); u1,z1=proj(a["J"][-1,15],fb_); u2,z2=proj(b["J"][0,15],fb_); d2=float(np.linalg.norm(u1-u2)) if z1>.2 and z2>.2 else 1e9
            if d2<70: pair.append((.05+d2/400+.05*dt,i,j)); continue
            if d2<1e8 and d2>120+150*dt: continue
        d=np.linalg.norm(a["P"][-1]-b["P"][0]); cs=float(cv2.compareHist(a["hist"],b["hist"],cv2.HISTCMP_CORREL)) if a["hist"] is not None and b["hist"] is not None else .5
        if dt>25 or abs(a["st"]-b["st"])>.15 or d>.6+1.2*max(dt,0): continue
        if cs<(.3 if dt<2 else .55): continue
        pair.append((d+.5*(1-cs)+.02*dt,i,j))
pair.sort(); grp={i:{i} for i in range(len(A))}
def clash(x,y):
    for i in x:
        for j in y:
            co=np.intersect1d(A[i]["f"],A[j]["f"])
            if len(co)>3:
                ia=np.searchsorted(A[i]["f"],co); ib=np.searchsorted(A[j]["f"],co)
                if np.median(np.linalg.norm(A[i]["P"][ia]-A[j]["P"][ib],axis=1))>=.35 and not same2d(A[i],A[j],co): return True
    return False
for _,i,j in pair:
    if grp[i] is grp[j] or clash(grp[i],grp[j]): continue
    if A[i].get("obs")!=A[j].get("obs") and (A[i].get("obs") or A[j].get("obs")): continue
    u=grp[i]|grp[j]
    for k in u: grp[k]=u
if OBS is not None:
    og=set(i for i,a in enumerate(A) if a.get("obs"))
    for k in og: grp[k]=og
G_=[]; seen=set()
for i in range(len(A)):
    if id(grp[i]) in seen: continue
    seen.add(id(grp[i])); G_.append(sorted(grp[i]))
                                       
s0=json.loads(json.dumps(sc)); s0["objects"]=[o for o in s0["objects"] if not (o.get("kind") in("human","dynamic") or str(o.get("id")).startswith("wearer_"))]; ras=GR.Raster("cuda"); DEP={}; DS=.25; fr_=[f["frame"] for f in sc["frames"]]
for k in range(0,n,16):
    r=GR.passes(json.loads(json.dumps(s0)),fr_[k:k+16],DS,raster=ras,scene_dir=os.path.dirname(os.path.abspath(SC)))
    for f_,v in r.items(): DEP[int(f_)]=np.asarray(v[0].cpu() if hasattr(v[0],"cpu") else v[0])
BW=np.linspace(.1,.9,5)[None,:,None]; BC=np.array(PAR[1:]); BK=np.arange(1,24)
def status(Jf,f):

    Pb=(Jf[BC][:,None]*(1-BW)+Jf[BK][:,None]*BW).reshape(-1,3); Pb=np.vstack([Jf,Pb]); q=(Pb-T[f][:3,3])@T[f][:3,:3]; z=q[:,2]; okz=z>.12; u=Kc[0,0]*q[:,0]/np.maximum(z,.05)+Kc[0,2]; v=Kc[1,1]*q[:,1]/np.maximum(z,.05)+Kc[1,2]; mg=Kc[0,0]*.2/np.maximum(z,.05); inn=okz&(u>=-mg)&(u<W+mg)&(v>=-mg)&(v<H+mg)                                                                                
    if inn.sum()<4: return "O"
    dp=DEP[f]; dd=dp[(v[inn].clip(0,H-1)*DS).astype(int).clip(0,dp.shape[0]-1),(u[inn].clip(0,W-1)*DS).astype(int).clip(0,dp.shape[1]-1)]; vis=(dd<=0)|(dd>z[inn]-.25)
    return "O" if vis.sum()<4 else "U"
SD_=json.load(open(f"{N}/sam/{KEY}.json")); PB={}; MS_=np.load(f"{N}/sam/{KEY}.npz")["m"]; MSKF={}
for r_ in SD_["dets"]:
    if r_["prompt"]=="person": PB.setdefault(int(r_["frame"]),[]).append(r_["box"])
    if r_["prompt"] in("person","human arm","hand"): MSKF.setdefault(int(r_["frame"]),[]).append(r_["row"])
UMC={}
def nomask(Jf,f):

    Pb=(Jf[BC][:,None]*(1-BW)+Jf[BK][:,None]*BW).reshape(-1,3); Pb=np.vstack([Jf,Pb]); q=(Pb-T[f][:3,3])@T[f][:3,:3]; z=q[:,2]; okz=z>.12; u=Kc[0,0]*q[:,0]/np.maximum(z,.05)+Kc[0,2]; v=Kc[1,1]*q[:,1]/np.maximum(z,.05)+Kc[1,2]; mg=Kc[0,0]*.15/np.maximum(z,.05); inn=okz&(u>=-mg)&(u<W+mg)&(v>=-mg)&(v<H+mg)
    if inn.sum()<10: return False
    uu=u[inn].clip(0,W-1); vv=v[inn].clip(0,H-1); dp=DEP[f]; dd=dp[(vv*DS).astype(int).clip(0,dp.shape[0]-1),(uu*DS).astype(int).clip(0,dp.shape[1]-1)]; vis=(dd<=0)|(dd>z[inn]-.25)
    if vis.sum()<10: return False
    if f not in UMC:
        g=np.zeros((H,W),np.uint8)
        for r_ in MSKF.get(f,[]): g|=np.unpackbits(MS_[r_])[:W*H].reshape(H,W)
        UMC[f]=cv2.dilate(g,np.ones((15,15),np.uint8))>0
    return float(UMC[f][vv[vis].astype(int),uu[vis].astype(int)].mean())<.15
BOXF={}; TKB={t_["id"]:dict(zip([int(x) for x in t_["frames"]],t_["boxes"])) for t_ in TK}
for a_ in A:                                                                                                                                           
    for f_ in a_["f"]: BOXF.setdefault(int(f_),[]).append((a_["id"],TKB[a_["id"]][int(f_)]))
def evidence(Jf,f,mine=()):

    q=(Jf-T[f][:3,3])@T[f][:3,:3]; ok=q[:,2]>.12
    if ok.sum()<3: return False
    u=Kc[0,0]*q[ok,0]/q[ok,2]+Kc[0,2]; v=Kc[1,1]*q[ok,1]/q[ok,2]+Kc[1,2]; a=[max(u.min(),0),max(v.min(),0),min(u.max(),W),min(v.max(),H)]
    if a[2]<=a[0] or a[3]<=a[1]: return False
    oth=[bb for k,bb in BOXF.get(f,[]) if k not in mine]
    for b in PB.get(f,[]):
        w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
        ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h
        if w*h>.25*ua and not any(max(0,min(b[2],o[2])-max(b[0],o[0]))*max(0,min(b[3],o[3])-max(b[1],o[1]))>.5*(b[2]-b[0])*(b[3]-b[1]) for o in oth): return True
    return False
              
def met(J,F,stand,sit,draw):
    fm=np.minimum(J[:,10,2],J[:,11,2])-F-.03; ok=stand&~np.isnan(F)&draw; d=dict()
    d["float_cm"]=round(float(np.median(np.abs(fm[ok]))*100),1) if ok.any() else None; d["float_gt5"]=round(float(np.mean(np.abs(fm[ok])>.05)),2) if ok.any() else None
    d["under_cm"]=round(float(np.max(np.r_[0,-fm[draw&~np.isnan(F)]])*100),1)
    with torch.no_grad():
        pp=pen(torch.tensor(J[:,TORSO],dtype=torch.float32)); s_=torch.tensor(sit)[:,None,None]&OS[None,None,:]; pp=pp.masked_fill(s_,0.).amax((1,2)).numpy()
    d["pen_frames"]=round(float(np.mean(pp[draw]>.03)),3); d["pen_cm"]=round(float(pp[draw].max()*100),1) if draw.any() else 0
    sl=[]
    for k in (10,11):
        p=J[:,k]; v=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)*fps; c=((p[:-1,2]-F[:-1])<.08)&stand[:-1]&draw[:-1]&draw[1:]; sl+=list(v[c])
    d["slide_cms"]=round(float(np.median(sl)*100),1) if sl else None
    st=np.linalg.norm(np.diff(J[:,0],axis=0),axis=1); dd=draw[:-1]&draw[1:]; d["step_cm"]=round(float(st[dd].max()*100),1) if dd.any() else 0; d["jumps"]=int((st[dd]>.25).sum()); return d
def ik(h,a,k0,l1,l2):
    d=a-h; D=np.linalg.norm(d); D2=min(max(D,abs(l1-l2)+1e-3),l1+l2-1e-3); u=d/max(D,1e-6); x=(l1*l1-l2*l2+D2*D2)/(2*D2); r=np.sqrt(max(l1*l1-x*x,0)); pv=(k0-h)-u*((k0-h)@u); m=np.linalg.norm(pv); pv=pv/m if m>1e-5 else np.array([1.,0,0]); return h+u*x+pv*r,h+u*D2
                 
objs=[]; rp=[]
for pi,g in enumerate(sorted(G_,key=lambda g:-sum(len(A[i]["f"]) for i in g))):
    isobs=any(A[i].get("obs") for i in g); rows={}; pi_mine={A[i]["id"] for i in g}
    for i in sorted(g,key=lambda i:len(A[i]["f"])):
        for k,f in enumerate(A[i]["f"]): rows[int(f)]=(A[i]["J"][k],A[i]["src"][k],A[i]["P"][k]-A[i]["J"][k,0],A[i]["leg"][k])
    fsd=sorted(rows); f0,f1=(0,n-1) if isobs else (fsd[0],fsd[-1])
    if not isobs:                                                                                                                                                                           
        for sg_ in (1,-1):
            e_=f1 if sg_>0 else f0; Jl=rows[e_][0]+0.; k_=0
            while 0<=e_+sg_<n and k_<int(.7*fps) and evidence(Jl,e_+sg_,pi_mine): e_+=sg_; k_+=1
            if sg_>0: f1=e_
            else: f0=e_
    L=f1-f0+1
    if not isobs and (ts[fsd[-1]]-ts[fsd[0]]<.5): rep["dropped"].append((pi,"short_person",f0,f1)); continue
    if not isobs and np.mean([status(rows[f][0],f)=="O" for f in fsd])>.7: rep["dropped"].append((pi,"behind_scene",f0,f1)); continue
    idx=np.array(fsd)-f0; have=np.zeros(L,bool); have[idx]=True; J=np.zeros((L,24,3)); Jd=np.array([rows[f][0] for f in fsd]); C0=np.array([rows[f][2] for f in fsd]); src=np.array([rows[f][1] for f in fsd])
    R0=Jd[:,0]+C0                                                       
    rt=np.stack([np.interp(np.arange(L),idx,R0[:,k]) for k in range(3)],1); rel=Jd-Jd[:,:1]; 
    for k in range(24):
        for c in range(3): J[:,k,c]=np.interp(np.arange(L),idx,rel[:,k,c])
    J=J+rt[:,None]
    legf=float(np.mean([rows[f][3]>.4 for f in fsd])); forced=False; st_=float(np.median([A[i]["st"] for i in g]))
    camp=T[f0:f1+1,:3,3]
    if isobs:
        hd=OBS[f0:f1+1]; J=J+(hd-J[:,15])[:,None]
    else:
                                                                                          
        from scipy.ndimage import median_filter as MF
        rr=J[:,0]-camp; dp=np.linalg.norm(rr,axis=1); rr/=dp[:,None]; ds=U.whit(np.arange(L),MF(dp,size=max(int(fps)|1,3),mode="nearest"),np.ones(L),L,U.lam(.4*fps),robust=True); J=J+(rr*(ds-dp)[:,None])[:,None]
        pass
                                                                                                                                                    
    hr=J[:,15]-camp; hr/=np.linalg.norm(hr,axis=1,keepdims=True)+1e-9; inimg=np.zeros(L,bool)
    for i_ in np.where(have)[0]:
        u_,z_=proj(J[i_,15],i_+f0); inimg[i_]=z_>.2 and -20<=u_[0]<W+20 and -20<=u_[1]<H+20
    th0=np.mean([np.abs(J[:,k,2]-J[:,j,2])/(np.linalg.norm(J[:,k]-J[:,j],axis=1)+1e-6) for j,k in((1,4),(2,5))],0); legv=np.zeros(L); legv[idx]=[rows[f][3] for f in fsd]
    runs_=seat_runs(J,camp,hr,inimg if not isobs else np.ones(L,bool),st_,isobs); fsit=np.zeros(L,bool); SEATR=[]
                                                                                                                                                                                                         
    if not isobs:
        for r_ in runs_:
            for sg in (1,-1):
                i_=r_["i1"] if sg>0 else r_["i0"]; miss=0
                while 0<=i_+sg<L and miss<int(.7*fps):
                    i_+=sg
                    if not have[i_]: miss+=1; continue
                    u1,z1=proj(r_["X"],i_+f0); u2,z2=proj(J[i_,15],i_+f0)
                    if z1<.15 or z2<.15 or np.linalg.norm(u1-u2)>110: break
                    miss=0
                    if sg>0: r_["i1"]=i_
                    else: r_["i0"]=i_
                                                                                                                                                        
        hv=np.where(have)[0]
        for r_ in list(runs_):
            for sg_ in (np.split(hv,np.where(np.diff(hv)>1)[0]+1) if len(hv) else []):
                if any(q["i0"]<=sg_[0]<=q["i1"] or q["i0"]<=sg_[-1]<=q["i1"] for q in runs_) or len(sg_)<5: continue
                dd=[np.linalg.norm(proj(r_["X"],i_+f0)[0]-proj(J[i_,15],i_+f0)[0]) for i_ in sg_[::3] if proj(r_["X"],i_+f0)[1]>.15 and proj(J[i_,15],i_+f0)[1]>.15]
                if dd and float(np.median(dd))<90: runs_.append(dict(r_,i0=int(sg_[0]),i1=int(sg_[-1])))
        runs_.sort(key=lambda r:r["i0"]); mg=[]
        for r_ in runs_:
            if mg and mg[-1]["seat"] is r_["seat"] and np.linalg.norm(mg[-1]["X"]-r_["X"])<.5: mg[-1]["i1"]=max(mg[-1]["i1"],r_["i1"]); continue
            if mg and r_["i0"]<=mg[-1]["i1"]: r_["i0"]=mg[-1]["i1"]+1
            if r_["i0"]<r_["i1"]: mg.append(r_)
        runs_=mg
    for r_ in runs_:
        a_,b_=r_["i0"],r_["i1"]; seen=have[a_:b_+1]
        if np.mean((th0[a_:b_+1][seen]>.8)&(legv[a_:b_+1][seen]>.6))>.6: rep.setdefault("seat_rej",[]).append((r_["seat"]["id"],"legs_straight",a_+f0,b_+f0)); continue                                                        
        SEATR.append(r_); fsit[a_:b_+1]=True
        if not isobs:
            al=np.einsum("ij,ij->i",r_["X"]-camp[a_:b_+1],hr[a_:b_+1]); pt=camp[a_:b_+1]+hr[a_:b_+1]*al[:,None]; ok_=have[a_:b_+1]; pt[~ok_]=r_["X"]
            pt=np.stack([U.whit(np.arange(b_-a_+1),pt[:,c],np.ones(b_-a_+1),b_-a_+1,U.lam(.3*fps)) for c in range(3)],1); J[a_:b_+1]+=(pt-J[a_:b_+1,15])[:,None]
    forced=fsit.any()
              
    st=np.array(["O"]*L); key=np.zeros(L,bool); key[idx[src=="key"]]=True
    for i in range(L):
        st[i]="S" if have[i] else status(J[i],i+f0)
    draw=st!="U"; 
    if not isobs:
        draw&=True; i=0
        while i<L:
            if st[i]!="U": i+=1; continue
            j=i
            while j+1<L and st[j+1]=="U": j+=1
            dur=(j-i+1)/fps; mv=np.linalg.norm(J[j,0]-J[i,0])
            ga=i
            while ga>0 and not have[ga-1]: ga-=1
            gb=j
            while gb+1<L and not have[gb+1]: gb+=1
            gap_d=(gb-ga+1)/fps; touch=(i>0 and have[i-1]) or (j+1<L and have[j+1])                                                                                                                                    
            evd=np.mean([evidence(J[k],k+f0,pi_mine) for k in range(i,j+1)])
            if (dur<=FILL and touch) or (gap_d<=STILLG and mv<STILLD and evd>=.3): draw[i:j+1]=True
            i=j+1
                                                                               
        i=0
        while i<L:
            if have[i]: i+=1; continue
            j=i
            while j+1<L and not have[j+1]: j+=1
            if i>0 and j+1<L and np.linalg.norm(J[j+1,0]-J[i-1,0])>.5+2.*(j-i+2)/fps: draw[i:j+1]=False
            i=j+1
    else: draw[:]=True
                           
    th=np.mean([np.abs(J[:,k,2]-J[:,j,2])/(np.linalg.norm(J[:,k]-J[:,j],axis=1)+1e-6) for j,k in((1,4),(2,5))],0); ths=U.whit(np.arange(L),th,np.ones(L),L,U.lam(.3*fps)); sit=(ths<.6)|fsit; stand=~sit
    F=np.array([floor_at(J[i,0,:2],J[i,0,2]) for i in range(L)]); F=np.where(np.isnan(F),np.nanmedian(F) if (~np.isnan(F)).any() else np.nan,F)
    if np.isnan(F).all(): F[:]=np.percentile(J[:,[10,11],2],5)
    F=U.whit(np.arange(L),F,np.ones(L),L,1.) if len(fz)==1 else F
    STOP=np.array([ (seat_top(J[i,0,:2]) if sit[i] else None) or np.nan for i in range(L)],float)
    Jraw=J.copy(); b4=met(Jraw,F,stand,sit,draw)
    from scipy.ndimage import gaussian_filter1d as GF1
    lsn=GF1(np.interp(np.arange(L),idx,[rows[f][3] for f in fsd]),sigma=.3*fps)>.3; unrel=(~lsn)&~fsit; rep.setdefault("unseen_feet_low",[]).append((pi,int(unrel.sum())))
                             
    Jt=torch.tensor(J,dtype=torch.float32); Ft=torch.tensor(F,dtype=torch.float32); cam_c=torch.tensor(T[f0:f1+1,:3,3],dtype=torch.float32); r=Jt[:,0]-cam_c; r=r/r.norm(dim=1,keepdim=True); Dp=torch.zeros(L,3,requires_grad=not isobs); fst=torch.tensor(fsit); stm=torch.tensor(stand&draw&~unrel); uok=torch.tensor(~unrel); rh=Jt[:,15]-cam_c; rh=rh/rh.norm(dim=1,keepdim=True); sitm=torch.tensor(sit&draw); hv=torch.tensor(have); Stp=torch.tensor(STOP,dtype=torch.float32); Sok=~torch.isnan(Stp)&sitm&~torch.tensor(fsit)
    sitT=torch.tensor(sit)[:,None,None]&OS[None,None,:]; stT=torch.tensor(stand,dtype=torch.float32)[:,None,None]
    def loss():
        Z=Jt+Dp[:,None]; along=(Dp*r).sum(1); perp=Dp-along[:,None]*r; l=(perp**2).sum(1).mean()/.03**2+(along**2).mean()/.6**2
        if fst.any(): l=l+(Dp[fst]**2).sum(1).mean()/.01**2
        if ~uok.all():                                                                                                                                            
            hz_=Z[~uok,15]-cam_c[~uok]; hd_=rh[~uok]; l=l+((hz_-(hz_*hd_).sum(1,keepdim=True)*hd_)**2).sum(1).mean()/.015**2+(((Dp[~uok]*hd_).sum(1))**2).mean()/.1**2
        fm=torch.minimum(Z[:,10,2],Z[:,11,2])-Ft
        if stm.any(): l=l+(fm[stm]**2).mean()/.02**2
        l=l+(torch.relu(-fm[uok])**2).mean()/.01**2 if uok.any() else l
        if Sok.any(): l=l+((Z[Sok,0,2]-Stp[Sok]-.09)**2).mean()/.04**2
        pp=pen(Z[:,TORSO]).masked_fill(sitT,0.); l=l+(pp**2).sum((1,2)).mean()/.02**2
        pl=pen(Z[:,[4,5,7,8]])*stT; l=l+(pl**2).sum((1,2)).mean()/.03**2
        d1=Dp[1:]-Dp[:-1]; d2=d1[1:]-d1[:-1]; l=l+(d2**2).sum()/ (.002**2)/L+(d1**2).sum()/(.02**2)/L
        return l
    if not isobs and L>3:
        op=torch.optim.LBFGS([Dp],lr=.8,max_iter=250,history_size=30,line_search_fn="strong_wolfe")
        def cl():
            op.zero_grad(); l=loss(); l.backward(); return l
        op.step(cl)
    J=J+Dp.detach().numpy()[:,None]
                               
    rt=np.stack([U.whit(np.arange(L),J[:,0,c],np.ones(L),L,U.lam(.05*fps)) for c in range(3)],1) if not isobs else J[:,0]
    rel=J-J[:,:1]; rel=np.stack([np.stack([U.whit(np.arange(L),rel[:,k,c],np.ones(L),L,U.lam(.06*fps)) for c in range(3)],1) for k in range(24)],1); J=rel+rt[:,None]
    bl=np.array([0.]+[np.median(np.linalg.norm(J[:,k]-J[:,PAR[k]],axis=1)) for k in range(1,24)]); Q=J.copy()
    for k in range(1,24):
        d=J[:,k]-J[:,PAR[k]]; Q[:,k]=Q[:,PAR[k]]+d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-9)*bl[k]
    J=Q
                                                                                                                                    
    for r_ in SEATR:
        a_,b_=r_["i0"],r_["i1"]; se=r_["seat"]; fr_=np.arange(a_,b_+1); seen=have[a_:b_+1]; lg=float(np.mean(legv[a_:b_+1][seen]>.5)) if seen.any() else 0.
        for i_ in fr_:
            hd=J[i_,15].copy(); v=J[i_,0]-hd; Lv=np.linalg.norm(v); fw=se["fw"]
            if fw is None:
                hp=J[i_,2]-J[i_,1]; fw=np.cross([0,0,1.],hp); fw/=np.linalg.norm(fw)+1e-9; fw=fw*(1 if fw@(J[i_,15]-J[i_,0])>=0 else -1)
            rz=se["top"]+.1; dz=min(hd[2]-rz,Lv*.98); rxy=np.sqrt(max(Lv*Lv-dz*dz,0.)); tgt=np.r_[hd[:2]+fw[:2]*rxy,hd[2]-dz]
            q=se["R"].T@np.r_[(tgt-se["c"])[:2],0.]; q=np.clip(q[:2],-se["h"][:2],se["h"][:2]); tgt[:2]=se["c"][:2]+(se["R"]@np.r_[q,0.])[:2]
            v2=tgt-hd; v2=v2/np.linalg.norm(v2)*Lv; ax=np.cross(v,v2); sn=np.linalg.norm(ax); cs=float(v@v2)/(Lv*Lv)
            if sn>1e-9:
                ax/=sn; an=np.arctan2(sn/(Lv*Lv),cs); Kx=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); Rr=np.eye(3)+np.sin(an)*Kx+(1-np.cos(an))*Kx@Kx; J[i_]=(J[i_]-hd)@Rr.T+hd
            if lg<.7:
                for hp_,kn,an_,ft in ((1,4,7,10),(2,5,8,11)):
                    J[i_,kn]=J[i_,hp_]+fw*bl[kn]; J[i_,an_]=J[i_,kn]-np.array([0,0,1.])*bl[an_]; J[i_,ft]=J[i_,an_]+fw*bl[ft]
                                                           
    from scipy.ndimage import gaussian_filter1d as GF0
    if SEATR and not isobs: J=np.where((np.abs(np.diff(np.r_[False,fsit,False].astype(int)))[:L]>0)[:,None,None],GF0(J,sigma=1.5,axis=0),J)
                                                                          
    for hp,kn,an,ft in ((1,4,7,10),(2,5,8,11)):
        l1,l2=bl[kn],bl[an]; p=J[:,ft]; v=np.r_[0,np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)*fps]; c=((p[:,2]-F)<.1)&(v<.45)&stand
        ii=np.where(c)[0]
        if not len(ii): continue
        for sg in np.split(ii,np.where(np.diff(ii)>1)[0]+1):
            if len(sg)<3: continue
            tg=np.median(p[sg],0); tg[2]=np.median(F[sg])+.03; off=J[sg,an]-J[sg,ft]
            for q,i in enumerate(sg):
                w=min(1,(q+1)/3,(len(sg)-q)/3); nt=(1-w)*J[i,ft]+w*tg; na=nt+off[q]; kk,aa=ik(J[i,hp],na,J[i,kn],l1,l2); J[i,kn]=kk; J[i,an]=aa; J[i,ft]=nt+(aa-na)
                                                                                                                                        
    from scipy.ndimage import gaussian_filter1d as GF, maximum_filter1d as MX
    for hp,kn,an,ft in ((1,4,7,10),(2,5,8,11)):
        lift=np.maximum(F+.03-J[:,ft,2],0.); lift=GF(MX(lift,size=max(int(.3*fps),3)),sigma=.1*fps)
        l1,l2=bl[kn],bl[an]
        for i in np.where(lift>.005)[0]:
            off=J[i,an]-J[i,ft]; nt=J[i,ft]+np.array([0,0,lift[i]]); na=nt+off; kk,aa=ik(J[i,hp],na,J[i,kn],l1,l2); J[i,kn]=kk; J[i,an]=aa; J[i,ft]=nt+(aa-na)
    gh_=[i_ for i_ in np.where(draw&~have)[0] if nomask(J[i_],i_+f0)]; draw[gh_]=False; rep["ghost_removed"]=rep.get("ghost_removed",0)+len(gh_)
    af=met(J,F,stand,sit,draw); fl_=int(((draw[1:]!=draw[:-1])).sum())
    r_=dict(person=pi,obs=isobs,tracklets=len(g),frames=int(draw.sum()),have=int(have.sum()),sit=round(float(sit.mean()),2),gaps=fl_,stature=round(float(np.median([A[i]["st"] for i in g])),2),seat=int(Sok.sum()),legs=round(legf,2),forced=bool(forced),seat_runs=[(s_["id"] if 0 else r_["seat"]["id"],round(float(ts[r_["i0"]+f0]),1),round(float(ts[r_["i1"]+f0]),1),round(r_["res"],2)) for r_ in SEATR],before=b4,after=af); rp.append(r_); print(r_,flush=True)
    hz=float(np.median(np.ptp(J[:,:,2],axis=1))+.17); oid=f"pp_p{pi}"; poses={}; boxes=[]
    for i in np.where(draw)[0]:
        f=int(i+f0); Jn=J[i]; poses[str(f)]=np.round(Jn,4).tolist(); h=float(np.ptp(Jn[:,2])+.17); boxes.append(dict(frame=f,center=[float(Jn[:,0].mean()),float(Jn[:,1].mean()),float(Jn[:,2].min()-.05+h/2)],size=[.5,.5,h]))
    objs.append(dict(id=oid,category="person",kind="human",layer="dynamic",boxes=boxes,poses=poses,pose_units_to_m=1.,person_h_m=r_["stature"],is_observer=isobs,src="pp_people: PromptHMR-Vid on 15 fps, whole-track optimised"+(", root from GT head" if isobs else ""),state=dict(sit=[int(x) for x in sit],seat=[int(x) for x in fsit],f0=int(f0))))
sc["objects"]=[o for o in sc["objects"] if not (o.get("kind")=="human" and not str(o.get("id")).startswith("gt_"))]+objs
sc.setdefault("post",{})["pp_people"]="v1"; json.dump(sc,open(OUT,"w")); rep["persons"]=rp; json.dump(rep,open(OUT+".rep.json","w"),indent=0,default=str); print("dropped",rep["dropped"][:12],"persons",len(rp),flush=True)
