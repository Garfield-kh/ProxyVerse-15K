

import argparse,json,os,sys
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d,label as nlabel,percentile_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0,PP+"/code/road45")
from r45_common import smooth_ref
STG=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_staging")
DS,DD,DMAX,G=.5,.25,30.,.45
a=argparse.ArgumentParser();a.add_argument("--key",required=True);a.add_argument("--in",dest="i",required=True);a.add_argument("--base",required=True);a.add_argument("--out",required=True);x=a.parse_args()
S=json.load(open(x.i));B=json.load(open(x.base));os.makedirs(x.out,exist_ok=True);LOG=dict(key=x.key)
cat=lambda o:str(o.get("category")).lower()
def prov(o):
    p=o.get("provenance");return str(p.get("module")) if isinstance(p,dict) else ""
def fin(**k):
    LOG.update(k);json.dump(S,open(x.out+"/scene.json","w"));json.dump(LOG,open(x.out+"/infer.json","w"),indent=1);print("LANE_INFER72",LOG);raise SystemExit
def P2(o):
    g=Polygon(np.asarray(o["poly"],float)[:,:2]);return g if g.is_valid else g.buffer(0)
C=np.array([np.array(f["c2w"])[:3,3] for f in json.load(open(f"{STG}/{x.key}/materials/cameras.json"))["frames"]])
ref=smooth_ref(C[:,:2],step=DS,sigma_m=15.,extend_m=0.);xy,nrm=ref["xy"],ref["nrm"];n_=len(xy);tree=cKDTree(xy);tan=np.c_[nrm[:,1],-nrm[:,0]];rows=np.arange(n_)*DS
Uc=unary_union([P2(o).buffer(.02) for o in B["objects"] if cat(o)=="road" and len(o.get("poly") or [])>=3 and not prov(o).startswith("m_road_end")]).buffer(-.02)
Un=unary_union([P2(o).buffer(.02) for o in S["objects"] if cat(o)=="road" and len(o.get("poly") or [])>=3]).buffer(-.02)
dd=np.arange(-DMAX,DMAX+1e-6,DD);c0=int(DMAX/DD);I=contains_xy(Uc,(xy[:,None,0]+dd[None,:]*nrm[:,None,0]),(xy[:,None,1]+dd[None,:]*nrm[:,None,1]));Le=np.full(n_,np.nan);Ri=np.full(n_,np.nan)
for i in range(n_):
    nz=np.where(I[i])[0]
    if not len(nz): continue
    j0=int(np.argmin(abs(nz-c0)))
    if abs(nz[j0]-c0)*DD>4: continue
    br=np.where(np.diff(nz)>4)[0];st=np.r_[0,br+1];en=np.r_[br,len(nz)-1];j=np.searchsorted(st,j0,side="right")-1;Ri[i]=(nz[st[j]]-c0)*DD;Le[i]=(nz[en[j]]-c0)*DD
pts=[]
for o in S["objects"]:
    if cat(o)!="marking" or len(o.get("poly") or [])<3 or prov(o)=="m_lane_infer72": continue
    q=np.asarray(o["poly"],float)[:,:2];c=q.mean(0);_,_,vt=np.linalg.svd(q-c,full_matrices=False);pr=(q-c)@vt[0];ext=float(np.ptp(pr));wd=float(np.ptp((q-c)@vt[1]))
    if ext<1. or ext/max(wd,.05)<2: continue
    i0=int(tree.query(c)[1])
    if abs(float(vt[0]@tan[i0]))<.9: continue
    for t in np.linspace(pr.min(),pr.max(),max(2,int(ext/2)+1)):
        p=c+t*vt[0];d0,i=tree.query(p)
        if d0<DMAX: pts.append((int(i)*DS,float((p-xy[int(i)])@nrm[int(i)])))
pts=sorted(pts);T=[]
for s_,d_ in pts:
    best=None;bc=1e9
    for t in T:
        g=s_-t["s"][-1]
        if g>20: continue
        sl=0.
        if len(t["s"])>=4 and t["s"][-1]-t["s"][-4]>2: sl=float(np.clip((t["d"][-1]-t["d"][-4])/(t["s"][-1]-t["s"][-4]),-.2,.2))
        e=abs(d_-t["d"][-1]-sl*g)
        if e<=.3+.03*g and e<bc: best=t;bc=e
    if best is None: T.append(dict(s=[s_],d=[d_]))
    else: best["s"].append(s_);best["d"].append(d_)
okw=np.isfinite(Le)&np.isfinite(Ri)
if okw.sum()<120: fin(skip="norows")
W=np.where(okw,Le-Ri,np.nan);Wi=np.interp(rows,rows[okw],W[okw]);nw=int(61/DS)|1;iqr=percentile_filter(Wi,75,size=nw,mode="nearest")-percentile_filter(Wi,25,size=nw,mode="nearest")
Mid=gaussian_filter1d(np.interp(rows,rows[okw],((Le+Ri)/2)[okw]),4/DS,mode="nearest")
occ={1:np.zeros(n_,bool),-1:np.zeros(n_,bool)}
for s_,d_ in pts:
    i=int(s_/DS)
    if 0<=i<n_ and abs(d_-Mid[i])>=1.: occ[1 if d_>Mid[i] else -1][max(i-20,0):i+21]=True
new=[];rec=[]
for t in T:
    if t["s"][-1]-t["s"][0]<60 or len(t["s"])<10: continue
    a0,a1=int(t["s"][0]/DS),min(int(t["s"][-1]/DS)+1,n_);r=np.arange(a0,a1);ss,ix=np.unique(t["s"],return_index=True);dv=np.interp(rows[r],ss,np.array(t["d"])[ix]);dv=gaussian_filter1d(median_filter(dv,size=int(11/DS)|1,mode="nearest"),4/DS,mode="nearest")
    cov=float((np.abs(rows[r,None]-np.array(t["s"])[None,:]).min(1)<=1.).mean());side=1 if np.median(dv-Mid[r])>0 else -1;Em=Le if side>0 else Ri;Eo=Ri if side>0 else Le;sg=-side
    near=np.nanmedian(np.abs(dv-Em[r]))
    LOG.setdefault("trk",[]).append((int(t["s"][0]),int(t["s"][-1]),round(float(np.median(dv)),1),round(cov,2),None if not np.isfinite(near) else round(float(near),2),side))
    if not np.isfinite(near) or near>.8 or cov<.4: continue
    gapm=float(np.nanmedian(np.abs(Em[r]-dv)));ok=okw[r]&(iqr[r]<=1.5)&(Wi[r]>=5.)&~occ[sg][r]
    if ok.sum()*DS<30: rec.append(dict(s0=int(rows[a0]),s1=int(rows[a1-1]),why="rule",n=int(ok.sum())));continue
    Wb=float(np.median(Wi[r][ok]));din=dv+sg*(Wb-gapm-G)
    n0=int(ok.sum());ok&=np.abs((din+sg*G)-np.where(np.isfinite(Eo[r]),Eo[r],np.inf))<=1.5;n1=int(ok.sum())
    P=xy[r]+din[:,None]*nrm[r];ok&=contains_xy(Un,P[:,0],P[:,1]);lab,nl=nlabel(ok);LOG.setdefault("cnt",[]).append((len(r),int(okw[r].sum()),int((iqr[r]<=1.5).sum()),int((~occ[sg][r]).sum()),n0,n1,int(ok.sum()),nl,round(Wb,2),round(gapm,2)))
    for q in range(1,nl+1):
        ix=np.where(lab==q)[0]
        if len(ix)*DS<40: continue
        ix=ix[int(5/DS):-int(5/DS)]
        occ[sg][r[ix]]=True;rec.append(dict(s0=int(rows[r[ix[0]]]),s1=int(rows[r[ix[-1]]]),side=sg,W=round(Wb,2),gap=round(gapm,2),meas_len=int(t["s"][-1]-t["s"][0]),m=round(len(ix)*DS)));new.append((r[ix],din[ix]))
if not new: fin(n=0,rec=rec)
RV=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if cat(o)=="road" and len(o.get("poly") or [])>=3]);RT=cKDTree(RV[:,:2]);k=0;ol=[]
for r,d in new:
    for b in range(0,len(r)-1,int(6/DS)):
        e=min(b+int(6/DS),len(r)-1);u=np.arange(b,e+1)
        if len(u)<3: continue
        c=xy[r[u]]+d[u,None]*nrm[r[u]];L=c+.075*nrm[r[u]];Rr=c-.075*nrm[r[u]];pl=np.vstack([L,Rr[::-1]]);z=np.median(RV[RT.query(pl[:,:2],k=4)[1],2],axis=1)+.03
        ol.append(dict(id=f"lfi_{k:04d}",category="marking",kind="stuff",thickness=.008,color="white",provenance=dict(module="m_lane_infer72",inferred=True,note="inferred edge line: measured line + road width, not observed in photos"),poly=[[round(float(p),3),round(float(q),3),round(float(w),4)] for (p,q),w in zip(pl,z)]));k+=1
S["objects"]=[o for o in S["objects"] if prov(o)!="m_lane_infer72"]+ol;fin(n=k,m=round(sum(len(r) for r,_ in new)*DS),rec=rec)
