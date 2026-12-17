

import json,sys,os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d,label
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy
from concurrent.futures import ProcessPoolExecutor as E
sys.path.insert(0,(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45"))
from r45_common import smooth_ref
STG=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_staging")
DS,DD,DMAX,GAP=.5,.25,40.,3.
def cams(K): return np.array([np.array(f["c2w"])[:3,3] for f in json.load(open(f"{STG}/{K}/materials/cameras.json"))["frames"]])
def union(S):
    g=[]
    for o in S["objects"]:
        if str(o.get("category")).lower()=="road" and len(o.get("poly") or [])>=3:
            p=Polygon(np.array(o["poly"],float)[:,:2]); g.append(p if p.is_valid else p.buffer(0))
    return unary_union([x.buffer(.05) for x in g]).buffer(-.05)
def runs(I,c0):
    n=I.shape[0];Lf=np.full(n,np.nan);Rf=np.full(n,np.nan);gp=int(GAP/DD)
    for i in range(n):
        nz=np.where(I[i])[0]
        if not len(nz): continue
        k=nz[np.argmin(abs(nz-c0))]
        if abs(k-c0)*DD>4: continue
        br=np.where(np.diff(nz)>gp+1)[0]; st=np.r_[0,br+1]; en=np.r_[br,len(nz)-1]
        j=np.searchsorted(st,np.where(nz==k)[0][0],side="right")-1
        Rf[i]=nz[st[j]];Lf[i]=nz[en[j]]
    return (Lf-c0)*DD,(Rf-c0)*DD
def base(e):
    ok=np.isfinite(e);ei=np.interp(np.arange(len(e)),np.where(ok)[0],e[ok]);return gaussian_filter1d(median_filter(ei,size=int(61/DS)|1,mode="nearest"),12/DS,mode="nearest"),ei
def segs(m):
    l,n=label(m);return [np.where(l==i)[0] for i in range(1,n+1)]
def ev(a):
    tag,K,p=a;S=json.load(open(p));U=union(S);C=cams(K)
    ref=smooth_ref(C[:,:2],step=DS,sigma_m=15.,extend_m=170.);xy,nrm=ref["xy"],ref["nrm"]
    dd=np.arange(-DMAX,DMAX+1e-6,DD);P=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:];I=contains_xy(U,P[...,0],P[...,1]);Lf,Rf=runs(I,int(DMAX/DD))
    ok=np.isfinite(Lf);r=dict(tag=tag,key=K,rows=int(ok.sum()),m2=round(U.area))
    if ok.sum()<40: r.update(skip=1);return r
    dc=np.min(np.linalg.norm(xy[:,None,:]-C[None,::5,:2],axis=2),axis=1);inr=dc<3
    nb=deep=0;bump_m=0.;ls=[]
    for e,sg in((Lf,1),(Rf,-1)):
        b,ei=base(e);res=(ei-b)*sg
        for sgn in(1,-1):
            for ix in segs((sgn*res>=1.)&ok):
                ln=len(ix)*DS;am=float(np.abs(res[ix]).max())
                if ln<3 or ln>60: continue
                if am>=9: deep+=1
                else: nb+=1;bump_m+=ln
                ls.append((round(float(ix[0]*DS)),round(ln),round(sgn*am,1),int(inr[ix].any())))
    tooth=[];teeth=0
    for e in(Lf,Rf):
        ei=np.interp(np.arange(len(e)),np.where(ok)[0],e[ok]);hf=ei-median_filter(ei,size=int(11/DS)|1,mode="nearest");tooth.append(np.abs(hf[ok]));
        sgn=np.where(hf>.25,1,np.where(hf<-.25,-1,0));v=sgn[sgn!=0];teeth+=int((np.diff(v)!=0).sum())
    W=Lf-Rf;Wi=np.interp(np.arange(len(W)),np.where(ok)[0],W[ok]);w=int(10/DS);dW=np.abs(Wi[w:]-Wi[:-w]);wj=len([s for s in segs((dW>=2)&ok[w:]) if len(s)>=2])
    r.update(bump=nb,bump_m=round(bump_m),deep=deep,tooth95=round(float(np.percentile(np.r_[tooth[0],tooth[1]],95)),2),teeth=teeth,wjump=wj,wmed=round(float(np.nanmedian(W)),1),wp90=round(float(np.nanpercentile(W,90)),1),top=sorted(ls,key=lambda t:-abs(t[2]))[:5])
    r["score"]=nb+wj+teeth/10
    if NPZ: np.savez_compressed(f"{NPZ}/{tag}_{K}.npz",xy=xy,nrm=nrm,L=Lf,R=Rf,inr=inr)
    return r
NPZ=None
if __name__=="__main__":
    a=sys.argv[1:]
    if "--npz" in a: i=a.index("--npz");NPZ=a[i+1];os.makedirs(NPZ,exist_ok=True);del a[i:i+2]
    jobs=[tuple(x.split(":",2)) for x in a[1:]]
    with E(12) as ex: R=list(ex.map(ev,jobs))
    with open(a[0],"w") as f:
        for r in R: f.write(json.dumps(r)+"\n")
    for r in sorted(R,key=lambda r:-r.get("score",0)): print(r["tag"],r["key"][7:13],{k:r.get(k) for k in("bump","bump_m","deep","wjump","teeth","tooth95","wmed","wp90","m2")},r.get("top",[])[:3])
