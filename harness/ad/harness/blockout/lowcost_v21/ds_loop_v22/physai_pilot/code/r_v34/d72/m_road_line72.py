

import argparse,json,math,os,sys
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from scipy.ndimage import median_filter,percentile_filter,gaussian_filter1d,maximum_filter1d as mx,label as nlabel
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely import contains_xy,distance as sdist,points as spts
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0,PP+"/code/road45")
from r45_common import smooth_ref
STG=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_staging")
F=lambda k,d:float(os.environ.get(k,d))
DS,DD,DMAX,GAP=.5,.25,40.,3.
RR,ISL,MED,SIG,LPS=F("RE9_R",1.5),F("RE9_ISL",60),F("RE9_MED",61),F("RE9_SIG",12),F("RE9_LP",3)
MAXG=F("RE9_MAXG",3);MKD=F("RE9_MKD",4.5);PQ=F("RE9_PQ",15);EG=F("RE9_EG",3);EGF=F("RE9_EGF",3);LMAX=F("RE9_LMAX",1.5);FIT=F("RE9_FIT",0);KEEPD,DEEP,ANG=F("RE9_KEEPD",9),F("RE9_DEEP",6),F("RE9_ANG",25)
BAND,SLOPE,DROP,GRID,ZTOL,TD=1.5,.5,.06,4.,1.5,.03
CAR=("car","vehicle","truck","bus","van","trailer","motorcycle","bicycle")
BLKC=("building","wall","fence","guard","barrier","sidewalk","curb","rail","hedge")
a=argparse.ArgumentParser();a.add_argument("--key",required=True);a.add_argument("--in",dest="i",required=True);a.add_argument("--out",required=True);x=a.parse_args()
S=json.load(open(x.i));os.makedirs(x.out,exist_ok=True);LOG=dict(key=x.key);O=S["objects"]
parts=lambda g:[g] if g.geom_type=="Polygon" else [p for p in getattr(g,"geoms",[]) if p.geom_type=="Polygon"]
cat=lambda o:str(o.get("category")).lower()
def fin(**k):
    LOG.update(k);json.dump(S,open(x.out+"/scene.json","w"));json.dump(LOG,open(x.out+"/edge.json","w"),indent=1);print("ROAD_LINE72",{q:v for q,v in LOG.items() if q!="rest"});raise SystemExit
def P2(o):
    g=Polygon(np.asarray(o["poly"],float)[:,:2]);return g if g.is_valid else g.buffer(0)
RO=[o for o in O if cat(o)=="road" and len(o.get("poly") or [])>=3]
if not RO: fin(skip="noroad")
G=[P2(o) for o in RO];U=unary_union([g.buffer(.02) for g in G]).buffer(-.02)
if sum(1 for o in O if cat(o)=="ceiling")>50: fin(skip="tunnel")
C=np.array([np.array(f["c2w"])[:3,3] for f in json.load(open(f"{STG}/{x.key}/materials/cameras.json"))["frames"]])

vt=[];pk=[]
for o in O:
    if not any(c in cat(o) for c in CAR): continue
    if o.get("boxes"):
        q=np.array([b["center"][:2] for b in o["boxes"]],float)
        if np.linalg.norm(q.max(0)-q.min(0))>=3: vt.append(q)
        else: pk.append(q.mean(0)[None])
    else:
        c=o.get("center") or (o.get("box") or {}).get("center")
        if c: pk.append(np.array(c[:2],float)[None])
VEH=np.vstack(vt) if vt else np.zeros((0,2));PARK=np.vstack(pk) if pk else np.zeros((0,2))
mk=[np.asarray(o["poly"],float)[:,:2] for o in O if cat(o)=="marking" and len(o.get("poly") or [])>=3]
MK=np.vstack(mk) if mk else np.zeros((0,2))
bl=[]
for o in O:
    c=cat(o)
    if not any(k in c for k in BLKC): continue
    if len(o.get("poly") or [])>=3: bl.append(P2(o))
    for p in o.get("parts") or []:
        if "center" in p and "size" in p:
            h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float)
            q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float);g=Polygon(q[:,:2]).buffer(0)
            if not g.is_empty: bl.append(g)
BLK=unary_union(bl) if bl else None

dd=np.arange(-DMAX,DMAX+1e-6,DD);c0=int(DMAX/DD)
def runs(I):
    n=I.shape[0];Lf=np.full(n,np.nan);Rf=np.full(n,np.nan);gp=int(GAP/DD)
    for i in range(n):
        nz=np.where(I[i])[0]
        if not len(nz): continue
        j0=int(np.argmin(abs(nz-c0)))
        if abs(nz[j0]-c0)*DD>4: continue
        br=np.where(np.diff(nz)>gp+1)[0];st=np.r_[0,br+1];en=np.r_[br,len(nz)-1];j=np.searchsorted(st,j0,side="right")-1
        Rf[i]=nz[st[j]];Lf[i]=nz[en[j]]
    return (Lf-c0)*DD,(Rf-c0)*DD
def unroll(g,xy,nrm):
    P=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:];return runs(contains_xy(g,P[...,0],P[...,1]))
def lowf(e,sg=0):

    ok=np.isfinite(e);ei=np.interp(np.arange(len(e)),np.where(ok)[0],e[ok]);n=int(MED/DS)|1
    b=median_filter(ei,size=n,mode="nearest") if sg==0 else percentile_filter(ei,50-sg*PQ,size=n,mode="nearest")
    return gaussian_filter1d(b,SIG/DS,mode="nearest")
def normals(xy):
    t=np.gradient(xy,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-6);return np.c_[-t[:,1],t[:,0]]
def prov(o):
    p=o.get("provenance");return str(p.get("module")) if isinstance(p,dict) else ""
def clean(g):
    g=g.buffer(RR).buffer(-2*RR).buffer(RR);gs=sorted(parts(g),key=lambda q:-q.area);return unary_union([q for i,q in enumerate(gs) if i==0 or q.area>=ISL])
U1=clean(U)

Gc=[g for o,g in zip(RO,G) if not prov(o).startswith(("m_road_skin","m_road_end"))]
Uc=clean(unary_union([g.buffer(.02) for g in Gc]).buffer(-.02)) if Gc else U1
ref=smooth_ref(C[:,:2],step=DS,sigma_m=15.,extend_m=170.);xy,nrm=ref["xy"],ref["nrm"]
Lf,Rf=unroll(U1,xy,nrm);Le,Ri=unroll(Uc,xy,nrm);ok=np.isfinite(Lf)&np.isfinite(Rf);oc=np.isfinite(Le)&np.isfinite(Ri)
if oc.sum()<40: fin(skip="norows")

mo=(lowf(Le)+lowf(Ri))/2;mf=(lowf(Lf)+lowf(Rf))/2;mid=gaussian_filter1d(np.where(oc,mo,mf),10/DS,mode="nearest");xy=xy+mid[:,None]*nrm;xy=gaussian_filter1d(xy,4/DS,axis=0,mode="nearest");nrm=normals(xy)
Lf,Rf=unroll(U1,xy,nrm);Le,Ri=unroll(Uc,xy,nrm);ok=np.isfinite(Lf)&np.isfinite(Rf);oc=np.isfinite(Le)&np.isfinite(Ri)

GAPL=F("RL7_G",.45);SHR=F("RL7_SHR",1.5);OUTM=F("RL7_OUT",8);RAMP=F("RL7_RAMP",15);RUNM=F("RL7_RUN",30);LZ=F("RL7_LZ",.35);LIN=F("RL7_IN",3);FSL=F("RL7_FSL",.2);FRS=F("RL7_FRS",.15)
STRONG=("building","wall","fence","guard","barrier","rail","hedge","kiosk")
sb=[]
for o in O:
    c=cat(o)
    if not any(k in c for k in STRONG): continue
    if len(o.get("poly") or [])>=3: sb.append(P2(o))
    for p in o.get("parts") or []:
        if "center" in p and "size" in p:
            h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float);q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float);g=Polygon(q[:,:2]).buffer(0)
            if not g.is_empty: sb.append(g)
    if any(k in c for k in("fence","guard","barrier","kiosk")) or str(o.get("src"))=="street_box_v1":
        for p in o.get("boxes") or []:
            if p.get("frame",-1)<0 and "center" in p and "size" in p:
                h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float);q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float);g=Polygon(q[:,:2]).buffer(0)
                if not g.is_empty: sb.append(g)
SOL=unary_union(sb) if sb else None
n_=len(xy);tree=cKDTree(xy);tan=np.c_[nrm[:,1],-nrm[:,0]]
pts=[]
for o in O:
    if cat(o)!="marking" or len(o.get("poly") or [])<3 or prov(o)=="m_lane_infer72": continue
    q=np.asarray(o["poly"],float)[:,:2];c=q.mean(0);_,_,vt=np.linalg.svd(q-c,full_matrices=False);pr=(q-c)@vt[0];w_=(q-c)@vt[1];ext=float(np.ptp(pr));wd=float(np.ptp(w_))
    if ext<1. or ext/max(wd,.05)<2: continue
    i0=int(tree.query(c)[1])
    if abs(float(vt[0]@tan[i0]))<.9: continue
    for t in np.linspace(pr.min(),pr.max(),max(2,int(ext/2)+1)):
        p=c+t*vt[0];i=int(tree.query(p)[1]);pts.append((i*DS,float((p-xy[i])@nrm[i]),float(prov(o)=="m_lane_fit3")))
pts=sorted(pts);T_=[]
for s_,d_,f_ in pts:
    best=None;bc=1e9
    for t in T_:
        g_=s_-t["s"][-1]
        if g_>20: continue
        sl=0.
        if len(t["s"])>=4 and t["s"][-1]-t["s"][-4]>2: sl=float(np.clip((t["d"][-1]-t["d"][-4])/(t["s"][-1]-t["s"][-4]),-.2,.2))
        e_=abs(d_-t["d"][-1]-sl*g_)
        if e_<=.3+.03*g_ and e_<bc: best=t;bc=e_
    if best is None: T_.append(dict(s=[s_],d=[d_],f=[f_]))
    else: best["s"].append(s_);best["d"].append(d_);best["f"].append(f_)
T_=[t for t in T_ if t["s"][-1]-t["s"][0]>=(20 if np.mean(t["f"])>=.7 else RUNM) and len(t["s"])>=6]
LOG.update(ntrk=len(T_),trk=[(round(t["s"][0]),round(t["s"][-1]),round(float(np.mean(t["d"])),1),round(float(np.mean(t["f"])),2)) for t in T_])
if not T_: fin(skip="noline")
rows=np.arange(n_)*DS;Mid=gaussian_filter1d(np.interp(rows,rows[ok],((Lf+Rf)/2)[ok]),4/DS,mode="nearest");TD_=[]
for t in T_:
    a0,a1=int(t["s"][0]/DS),min(int(t["s"][-1]/DS)+1,n_);ss,ix=np.unique(t["s"],return_index=True);dv=np.interp(rows[a0:a1],ss,np.array(t["d"])[ix]);dv=gaussian_filter1d(median_filter(dv,size=int(11/DS)|1,mode="nearest"),4/DS,mode="nearest");cov=float((np.abs(rows[a0:a1,None]-np.array(t["s"])[None,:]).min(1)<=1.).mean());TD_.append((a0,a1,dv,float(np.mean(t["f"])),cov))
try:
    GL=np.load(f"{__import__('os').environ['V2B_PROJ']}/blockout/gold_seqrun_v20/v2far/_adref/{x.key}/ground.npz")["G"].astype(float);GL=GL[::max(1,len(GL)//800000)];GT=cKDTree(GL[:,:2])
except Exception: GL=None
RVv=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in RO]);RT=cKDTree(RVv[:,:2])
WHY={}
def rzq(p,k=6):
    d_,i_=RT.query(p,k=k);return RVv[i_,2]
def flat(i,d0,d1,sg):

    if GL is None: return None
    nb=RT.query_ball_point(xy[i]+d1*nrm[i],7.)
    if nb and float(np.ptp(RVv[nb,2]))>2.5: WHY["layer"]=WHY.get("layer",0)+1;return False
    ds_=np.arange(d0-sg*2.,d1+sg*.01,sg*.5);zs=[];sv=[]
    for d in ds_:
        ix=GT.query_ball_point(xy[i]+d*nrm[i],.6)
        if ix: zs.append(float(np.median(GL[ix,2])));sv.append(float(d))
    if len(zs)<max(4,int(.6*len(ds_))): return None
    z=np.array(zs);s_=np.array(sv);from scipy.stats import theilslopes as TS
    b_,a_=TS(z,s_)[:2];inl=float((np.abs(z-(a_+b_*s_))<=FRS).mean());ok_=abs(b_)<=FSL and inl>=.6
    if not ok_: WHY.setdefault("bad",[]).append((int(i*DS),round(float(d1),1),round(float(b_),2),round(inl,2)))
    return bool(ok_)
edge={}
dsw=cKDTree(C[::3,:2]).query(xy)[0]
for E0,sg,nm in ((Lf,1,"L"),(Rf,-1,"R")):
    env=np.full(n_,np.nan);ver=np.zeros(n_)
    for a0,a1,dv,fr,cov in sorted(TD_,key=lambda t:-float(np.median(t[2]))*sg):
        r=np.arange(a0,a1)
        if cov<.4: continue
        if cov<.7 and np.nanmedian(np.abs(dv-E0[r]))>1.5: continue
        if np.nanmedian((dv-E0[r])*sg)>2.:
            sk=False
            for b0,b1,dw,_,cw in TD_:
                lo_,hi_=max(a0,b0),min(a1,b1)
                if hi_-lo_<.5*(a1-a0) or cw<.7 or b0==a0 and b1==a1: continue
                q_=np.arange(lo_,hi_);dq=dw[lo_-b0:hi_-b0]
                if np.nanmedian(np.abs(dq-E0[q_]))<=1.5 and np.median((dq-Mid[q_])*sg)>=1.5: sk=True
            if sk: continue
        m=np.isfinite(E0[r])&((dv-Mid[r])*sg>=1.)&(((E0[r]-dv)*sg<=LIN))&(((dv-E0[r])*sg<=OUTM))
        out=(dv-E0[r])*sg>.5;m&=(~out)|(fr>=.5)
        rr=r[m];v=dv[m];free=~np.isfinite(env[rr]);env[rr[free]]=v[free];ver[rr[free]]=fr

    idx=np.where(np.isfinite(env))[0];runs_=[]
    if len(idx):
        st=0
        for j in range(1,len(idx)):
            gpn=(idx[j]-idx[j-1])*DS
            if gpn>25 or abs(env[idx[j]]-env[idx[j-1]])>1.5+.05*gpn: runs_.append(idx[st:j]);st=j
        runs_.append(idx[st:])
    runs_=[r for r in runs_ if (r[-1]-r[0])*DS>=20]
    kp=[True]*len(runs_)
    for q in range(len(runs_)-1):
        A_,B_=runs_[q],runs_[q+1]
        if (B_[0]-A_[-1])*DS<=25 and abs(env[B_[0]]-env[A_[-1]])>1.5: kp[q+1 if (env[B_[0]]-env[A_[-1]])*sg<0 else q]=False
    runs_=[r for r,k in zip(runs_,kp) if k]
    Ln=np.full(n_,np.nan);Mk=np.zeros(n_,bool);FB=np.zeros(n_,bool);nr=0;nflat=0;nnone=0;blk=int(10/DS)
    for r in runs_:
        a,b=r[0],r[-1];rr=np.arange(a,b+1);ev=np.interp(rr,r,env[r]);ev=gaussian_filter1d(median_filter(ev,size=int(21/DS)|1,mode="nearest"),5/DS,mode="nearest");tg=ev+sg*GAPL;old=E0[rr];good=np.isfinite(old)
        for k0 in range(0,len(rr),blk):
            k=min(k0+blk//2,len(rr)-1)
            if good[k] and (tg[k]-old[k])*sg>.8:
                fl=flat(rr[k],old[k],tg[k],sg)
                if fl is not True: good[k0:k0+blk]=False;nflat+=1;nnone+=fl is None
        good&=~((old-tg)*sg>SHR)
        FB[rr[~good]]=True
        if (good&((tg-old)*sg>.3)).sum()*DS<10: continue
        lab,nl=nlabel(good)
        for q in range(1,nl+1):
            ix=np.where(lab==q)[0]
            if len(ix)*DS<15: continue
            Ln[rr[ix]]=tg[ix];Mk[rr[ix]]=True;nr+=len(ix);nramp=int(RAMP/DS)
            for e_,step in ((ix[0],-1),(ix[-1],1)):
                g0=rr[e_];d0=float(tg[e_]-E0[g0]);L_=0
                while L_<nramp-1 and 0<=g0+step*(L_+1)<n_ and np.isfinite(E0[g0+step*(L_+1)]) and not FB[g0+step*(L_+1)] and not Mk[g0+step*(L_+1)]: L_+=1
                for k in range(1,L_+1):
                    j=g0+step*k;Ln[j]=E0[j]+d0*(1-k/(L_+1));Mk[j]=True
                if L_<nramp-1:
                    nb_=min(nramp-1-L_,len(ix)//2)
                    for k in range(nb_):
                        j=g0-step*k;Ln[j]=E0[j]+(Ln[j]-E0[j])*(L_+k+1)/(L_+nb_+1) if np.isfinite(E0[j]) else Ln[j]
    edge[nm]=(Ln,Mk,nr,nflat,len(runs_),nnone)
LOG.update(why=WHY);LOG.update(rowsL=edge["L"][2],rowsR=edge["R"][2],flatL=edge["L"][3],flatR=edge["R"][3],noneL=edge["L"][5],noneR=edge["R"][5],runsL=edge["L"][4],runsR=edge["R"][4])
def band(da,db,m):
    idx=np.where(m)[0];qs=[]
    for p,q in zip(idx[:-1],idx[1:]):
        if q-p>2: continue
        g=Polygon([xy[p]+da[p]*nrm[p],xy[q]+da[q]*nrm[q],xy[q]+db[q]*nrm[q],xy[p]+db[p]*nrm[p]]).buffer(0)
        if not g.is_empty and g.area>0: qs.append(g)
    return unary_union(qs) if qs else Polygon()
Ln,ML=edge["L"][:2];Rn,MR=edge["R"][:2]
LA=np.where(np.isfinite(Lf),np.minimum(Lf,Ln-1.5),Ln-1.5);RA=np.where(np.isfinite(Rf),np.maximum(Rf,Rn+1.5),Rn+1.5);add=unary_union([band(LA,Ln,ML),band(Rn,RA,MR)]);cutg=unary_union([band(Ln,Ln+SHR+2.5,ML),band(Rn-SHR-2.5,Rn,MR)])
dcam=dsw
VP=np.vstack([VEH[::2],PARK]) if len(VEH)+len(PARK) else np.zeros((0,2))
from shapely.geometry import MultiPoint,LineString
swl=[LineString(C[::2,:2]).buffer(1.5)]
for o in O:
    if any(c in cat(o) for c in CAR) and o.get("boxes"):
        q=np.array([b["center"][:2] for b in o["boxes"]],float)
        swl.append(LineString(q).buffer(1.8) if len(q)>=2 and np.linalg.norm(q.max(0)-q.min(0))>=.5 else Point(q[0]).buffer(1.8))
    elif any(c in cat(o) for c in CAR):
        c_=o.get("center") or (o.get("box") or {}).get("center")
        if c_: swl.append(Point(c_[:2]).buffer(1.8))
sw=unary_union(swl)
cutg=cutg.difference(sw)
if SOL is not None: add=add.difference(SOL.buffer(F("RL7_SB",.2)))
def tidy(g,a):
    g=g.buffer(-.05).buffer(.05);return unary_union([p for p in parts(g) if p.area>=a]) if parts(g) else Polygon()
add=tidy(add.difference(U.buffer(.02)),.5);cutg=tidy(cutg.intersection(U),.3)
R=unary_union([U,add]).difference(cutg).buffer(.1).buffer(-.1).buffer(0)
def nohole(g):
    Az=add.buffer(.5);old=unary_union([Polygon(h) for p in parts(U) for h in p.interiors]) if any(p.interiors for p in parts(U)) else Polygon()
    return unary_union([Polygon(p.exterior,[h for h in p.interiors if Polygon(h).area>=2. or not Polygon(h).intersects(Az) or Polygon(h).intersects(old)]) for p in parts(g)])
R=nohole(R).buffer(0)
fc=0.
if SOL is not None:
    fn=[]
    for o in O:
        if any(k in cat(o) for k in("fence","guard","barrier")):
            for p in o.get("parts") or []:
                if "center" in p and "size" in p:
                    h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float);q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float);g=Polygon(q[:,:2]).buffer(0)
                    if not g.is_empty: fn.append(g)
            for p in o.get("boxes") or []:
                if p.get("frame",-1)<0 and "center" in p and "size" in p:
                    h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float);q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float);g=Polygon(q[:,:2]).buffer(0)
                    if not g.is_empty: fn.append(g)
    if fn and (add.area>0 or cutg.area>0):
        cf=unary_union(fn).buffer(F("RL7_FB",.15)).difference(sw);A0=R.area;R=R.difference(cf).buffer(0);fc=A0-R.area
LOG.update(add_m2=round(add.area,1),cut_m2=round(cutg.area,1),fence_m2=round(fc,1),n_add=len(parts(add)))
if add.area+cutg.area+fc<1: fin(skip="nochange")
dropA=0.;br=[];rec=[];add_=add;add=[]

RV=np.unique(np.vstack([np.asarray(o["poly"],float)[:,:3] for o in RO]).round(3),axis=0);T=cKDTree(RV[:,:2])
def rz(p):
    d,i=T.query(p,k=min(6,len(RV)));z=RV[i,2];zm=np.median(z,axis=1,keepdims=True);w_=1/np.maximum(d,.3)**2*(np.abs(z-zm)<ZTOL);return (w_*z).sum(1)/np.maximum(w_.sum(1),1e-9)
def tile_poly(p,q):
    c=np.asarray(p.exterior.coords)[:-1];A=np.c_[q[:,:2],np.ones(len(q))];co=np.linalg.lstsq(A,q[:,2],rcond=None)[0];z=c[:,0]*co[0]+c[:,1]*co[1]+co[2];z=np.clip(z,q[:,2].min(),q[:,2].max())
    try:
        zi=LinearNDInterpolator(q[:,:2],q[:,2])(c);z=np.where(np.isfinite(zi),zi,z)
    except Exception: pass
    d,i=cKDTree(q[:,:2]).query(c);z=np.where(d<.02,q[i,2],z);return [[round(float(u),3),round(float(v),3),round(float(t),4)] for (u,v),t in zip(c,z)]

ncl=nmk=nmk_d=0;AU=add_;MT=cKDTree(np.array([np.asarray(o["poly"],float)[:,:2].mean(0) for o in O if cat(o)=="marking" and len(o.get("poly") or [])>=3]));TPT=cKDTree(np.vstack([xy[np.minimum((np.array(t["s"])/DS).astype(int),n_-1)]+np.array(t["d"])[:,None]*nrm[np.minimum((np.array(t["s"])/DS).astype(int),n_-1)] for t in T_]))
if not AU.is_empty:
    AB=AU.bounds
    for o in O:
        c_=cat(o)
        if c_ in("sidewalk","curb","terrain") and len(o.get("poly") or [])>=3:
            q=np.asarray(o["poly"],float)[:,:3]
            if q[:,0].max()<AB[0] or q[:,0].min()>AB[2] or q[:,1].max()<AB[1] or q[:,1].min()>AB[3]: continue
            g=P2(o);ia=g.intersection(AU).area;tiny=.6 if c_!="terrain" else .05
            if c_!="terrain" and g.area<tiny and g.distance(AU)<.5: o["_del"]=1;ncl+=1;continue
            if ia<.02: continue
            ps=sorted(parts(g.difference(AU.buffer(.02))),key=lambda p:-p.area)
            if not ps or ps[0].area<tiny: o["_del"]=1;ncl+=1;continue
            if ps[0].interiors:
                if ia>.5*g.area: o["_del"]=1;ncl+=1
                continue
            o["poly"]=tile_poly(ps[0],q);ncl+=1
    for o in O:
        if cat(o)=="marking" and len(o.get("poly") or [])>=3:
            q=np.asarray(o["poly"],float);c=q[:,:2].mean(0)
            if AU.buffer(.3).contains(Point(c)):
                if float(np.linalg.norm(q[:,:2].max(0)-q[:,:2].min(0)))<4 and TPT.query(c)[0]>1. and len(MT.query_ball_point(c,5.))<=1: o["_del"]=1;nmk_d+=1;continue
                if TPT.query(c)[0]>1.: continue
                z=rz(q[:,:2]);o["poly"]=[[float(a_),float(b_),round(float(z_)+.03,4)] for a_,b_,z_ in zip(q[:,0],q[:,1],z)];nmk+=1
LOG.update(clip=ncl,mk_lift=nmk,mk_del=nmk_d)
new=[];nchg=ndel=nhole=0;nter=0
def to_ter(o,g,q):
    global nter
    for p in parts(g.difference(R)):
        if p.area<.02 or p.interiors: continue
        v=tile_poly(p,q);v=[[a_,b_,round(c_-TD,4)] for a_,b_,c_ in v];new.append(dict(id=f"e72_ter_{nter:05d}",category="terrain",kind="stuff",thickness=float(o.get("thickness") or .3),provenance=dict(module="m_road_line72",src=str(o.get("id"))),poly=v));nter+=1
for o,g in zip(RO,G):
    h=g.intersection(R)
    if h.is_empty: to_ter(o,g,np.asarray(o["poly"],float)[:,:3]);o["_del"]=1;ndel+=1;continue
    if h.area>g.area-1e-3 and len(parts(h))==1: continue
    if any(p.interiors for p in parts(h)): nhole+=1;continue
    ps=[p for p in parts(h) if p.area>.02]
    q=np.asarray(o["poly"],float)[:,:3];to_ter(o,g,q)
    if not ps: o["_del"]=1;ndel+=1;continue
    o["poly"]=tile_poly(ps[0],q);nchg+=1
    for j,p in enumerate(ps[1:]): new.append(dict(o,id=f'{o.get("id")}_e{j}',poly=tile_poly(p,q)))
gap=R.difference(unary_union(G).buffer(.01));nf=0
if not gap.is_empty:
    b=gap.bounds
    for gx in np.arange(math.floor(b[0]/GRID)*GRID,b[2],GRID):
        for gy in np.arange(math.floor(b[1]/GRID)*GRID,b[3],GRID):
            c=Polygon([(gx,gy),(gx+GRID,gy),(gx+GRID,gy+GRID),(gx,gy+GRID)]).intersection(gap)
            for p in parts(c):
                if p.area<.002: continue
                cc=np.asarray(p.exterior.coords)[:-1];zz=rz(cc);new.append(dict(id=f"e72_fill_{nf:05d}",category="road",kind="stuff",thickness=.3,provenance=dict(module="m_road_line72"),poly=[[round(float(u),3),round(float(v),3),round(float(w),4)] for (u,v),w in zip(cc,zz)]));nf+=1
S["objects"]=[o for o in O if not o.get("_del")]+new
tv=[];own=[]
for n,o in enumerate(S["objects"]):
    if cat(o)=="terrain" and o.get("poly"):
        for j,v in enumerate(o["poly"]):
            if len(v)>2: tv.append(v[:3]);own.append((n,j))
nt=0;mxz=0.
if tv:
    tv=np.array(tv,float);gz=R.difference(U.buffer(.05)).buffer(BAND);sel=np.where(contains_xy(gz,tv[:,0],tv[:,1]))[0] if not gz.is_empty else np.zeros(0,int)
    if len(sel):
        pts=tv[sel];d=sdist(R,spts(pts[:,:2]));z0=rz(pts[:,:2]);same=np.abs(pts[:,2]-z0)<ZTOL;lim=np.where(d<=0,z0-DROP,z0-DROP+SLOPE*d);dn=np.minimum(pts[:,2],lim);m=same&(dn<pts[:,2]-1e-3)
        for s,zn in zip(sel[m],dn[m]):
            n,j=own[s];mxz=max(mxz,tv[s,2]-zn);S["objects"][n]["poly"][j][2]=round(float(zn),4);nt+=1
fin(nter=nter,cut=nchg,dele=ndel,hole=nhole,fill=nf,ter=nt,ter_max=round(mxz,2))
