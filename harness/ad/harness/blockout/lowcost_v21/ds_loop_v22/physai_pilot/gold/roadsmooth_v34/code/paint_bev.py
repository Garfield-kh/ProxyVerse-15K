

import json,os,sys
os.environ.setdefault("OMP_NUM_THREADS","1")
LIB=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/gold/snowlane_v34/code")
sys.path.insert(0,LIB)
import numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor as E
from scipy.spatial import cKDTree
import snow_road_lib as L
FSTEP=int(os.environ.get("PB_FSTEP","2"));DS_,DD_=.25,.05;DMAX=25.0;ZMAX=32.0

def zgrid(O,frames,res=1.0):
    P=[np.array(o["poly"],float) for o in O if o.get("kind")=="stuff" and o.get("category") in("road",) and len(o.get("poly") or [])>=3]
    A=np.vstack(P);lo=A[:,:2].min(0)-5;n=np.ceil((A[:,:2].max(0)+5-lo)/res).astype(int)[::-1]
    Z=np.full(n,np.nan,np.float32)
    for p in P:
        q=np.round((p[:,:2]-lo)/res).astype(np.int32);m=np.zeros(n,np.uint8);cv2.fillPoly(m,[q],1);jj,ii=np.nonzero(m)

        A_=np.c_[p[:,:2]-p[:,:2].mean(0),np.ones(len(p))]
        co=np.linalg.lstsq(A_,p[:,2],rcond=None)[0]
        Z[jj,ii]=co[0]*(lo[0]+ii*res-p[:,0].mean())+co[1]*(lo[1]+jj*res-p[:,1].mean())+co[2]

    pp=os.path.join(os.path.dirname(os.path.dirname(frames[0]["image"])),"points.npz")
    if os.path.exists(pp):
        Pt=np.load(pp)["P"];ii=((Pt[:,0]-lo[0])/res).astype(int);jj=((Pt[:,1]-lo[1])/res).astype(int);ok=(ii>=0)&(jj>=0)&(ii<n[1])&(jj<n[0])&(Pt[:,2]>np.nanmin(Z)-2)&(Pt[:,2]<np.nanmax(Z)+1)
        key=jj[ok].astype(np.int64)*n[1]+ii[ok];zv=Pt[ok,2];o_=np.lexsort((zv,key));key,zv=key[o_],zv[o_];u,st,ct=np.unique(key,return_index=True,return_counts=True)
        good=ct>=6;val=zv[st[good]+(ct[good]*0.1).astype(int)];ZL=Z.copy();ZL.ravel()[u[good]]=val

        d_=np.abs(ZL-Z);Z=np.where(np.isfinite(d_)&(d_<.6),ZL,Z)
    w=np.isfinite(Z).astype(np.float32);Zs=cv2.GaussianBlur(np.nan_to_num(Z)*w,(0,0),2.5)/np.maximum(cv2.GaussianBlur(w,(0,0),2.5),1e-3);Z=np.where(w>0,Zs,np.nan).astype(np.float32)
    return Z,lo,res

def accum(S,xy,nrm,step):
    O=S["objects"];Z,lo,res=zgrid(O,S["frames"]);tree=cKDTree(xy)
    ns=int(len(xy)*step/DS_)+1;nd=int(2*DMAX/DD_)
    HIT=np.zeros((ns,nd),np.float32);OBS=np.zeros((ns,nd),np.float32)
    F=S["frames"]
    def lookup(x,y,z0):
        i=((x-lo[0])/res).astype(int);j=((y-lo[1])/res).astype(int);ok=(i>=0)&(j>=0)&(i<Z.shape[1])&(j<Z.shape[0]);z=np.full(len(x),z0,float)
        v=Z[j[ok],i[ok]];zz=z[ok];zz[np.isfinite(v)]=v[np.isfinite(v)];z[ok]=zz;return z
    for f in F[::FSTEP]:
        im=cv2.imread(f["image"])
        if im is None: continue
        h,w=im.shape[:2];sx=w/f.get("width",S["width"]);sy=h/f.get("height",S["height"]);K=np.array(f["K"],float);K=np.diag([sx,sy,1])@K;Ki=np.linalg.inv(K)
        c=np.array(f["c2w"],float);Rw=c[:3,:3];C=c[:3,3]
        Lc=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[...,0]
        k=max(9,int(w/40))|1;th=cv2.morphologyEx(Lc,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(k,1)))

        pa=(th>=np.maximum(14,0.18*cv2.blur(Lc,(k,k))))

        vs,us=np.mgrid[0:h:2,0:w:2];vs=vs.ravel();us=us.ravel()
        d=(Rw@(Ki@np.c_[us+.5,vs+.5,np.ones(len(us))].T)).T;dn=d[:,2]<-1e-3;us,vs,d=us[dn],vs[dn],d[dn]
        z0=float(lookup(C[:2][None,0],C[:2][None,1],C[2]-1.5)[0]);t=(z0-C[2])/d[:,2]
        m=(t>0)&(t*np.linalg.norm(d,axis=1)<ZMAX);us,vs,d,t=us[m],vs[m],d[m],t[m]
        for _ in range(2):
            x=C[0]+t*d[:,0];y=C[1]+t*d[:,1];zz=lookup(x,y,z0);t=(zz-C[2])/d[:,2]
        x=C[0]+t*d[:,0];y=C[1]+t*d[:,1]
        i=tree.query(np.c_[x,y],distance_upper_bound=DMAX+1)[1];ok=(i<len(xy))&(t>0);i=i[ok]
        dv=((np.c_[x,y][ok]-xy[i])*nrm[i]).sum(1);a=(i*step/DS_).astype(int);b=((dv+DMAX)/DD_).astype(int);g=(b>=0)&(b<nd)&(a<ns)

        key=a[g].astype(np.int64)*nd+b[g];uo=np.unique(key);OBS[uo//nd,uo%nd]+=1
        hit=pa[vs[ok][g],us[ok][g]];uh=np.unique(key[hit]);HIT[uh//nd,uh%nd]+=1
    R=HIT/np.maximum(OBS,1);R[OBS<3]=0
    return dict(R=R,HIT=HIT,OBS=OBS,ds=DS_,dd=DD_,dmax=DMAX)

def ev(a):
    tag,K,sc=a;cv2.setNumThreads(1);out=OUT
    S=json.load(open(sc));cams=np.array([np.array(f["c2w"])[:3,3] for f in S["frames"]]);U=L.road_union(S["objects"])
    if U.is_empty: return K,"noroad"
    A=L.analyze(U,cams);xy,nrm,step=A["xy"],A["nrm"],A["step"];G=accum(S,xy,nrm,step)
    ic=cKDTree(xy).query(cams[:,:2])[1];a0=int(max(0,ic.min()*step/DS_-100));a1=int(min(G["R"].shape[0],ic.max()*step/DS_+100))
    b0=int((25-20)/DD_);b1=int((25+20)/DD_);R=G["R"][a0:a1,b0:b1]

    from scipy.ndimage import uniform_filter
    Rp=uniform_filter(R,size=(9,1));Rp=cv2.resize(Rp,(int(Rp.shape[1]/2.5),Rp.shape[0]),interpolation=cv2.INTER_AREA)
    im=np.clip(Rp/.35*255,0,255).astype(np.uint8).T[::-1].copy();im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)

    RES=.08;org=xy.min(0)-25;sz=np.ceil((xy.max(0)-xy.min(0)+50)/RES).astype(int)[::-1]
    if sz.prod()>1.2e8: RES=.12;sz=np.ceil((xy.max(0)-xy.min(0)+50)/RES).astype(int)[::-1]
    Mm=np.zeros(sz,np.uint8);Mr=np.zeros(sz,np.uint8)
    for o in S["objects"]:
        if o.get("kind")=="stuff" and len(o.get("poly") or [])>=3:
            q=np.round((np.array(o["poly"],float)[:,:2]-org)/RES).astype(np.int32)
            if o.get("category")=="marking": cv2.fillPoly(Mm,[q],1)
            elif o.get("category")=="road": cv2.fillPoly(Mr,[q],1)
    H_,W_=im.shape[:2];rows=np.clip((a0+np.arange(W_))*DS_/step,0,len(xy)-1).astype(int);dv_=np.linspace(20,-20,H_)
    Pw=xy[rows,None,:]+dv_[None,:,None]*nrm[rows,None,:];mx=((Pw[...,0]-org[0])/RES).astype(np.float32);my=((Pw[...,1]-org[1])/RES).astype(np.float32)
    mm=cv2.remap(Mm,mx,my,cv2.INTER_NEAREST).T;mr=cv2.remap(Mr,mx,my,cv2.INTER_NEAREST).T
    ed=cv2.dilate(mr,np.ones((3,3),np.uint8))-mr
    ov=np.zeros_like(im);ov[...,1]=im[...,0];ov[...,2]=mm*255;ov[...,0]=ed*255;ov[mr>0]=np.maximum(ov[mr>0],25);im=ov
    x=[int(i*step/DS_)-a0 for i in ic]
    for fi,xx in enumerate(x):
        if fi%20==0 and 0<=xx<im.shape[1]: cv2.line(im,(xx,0),(xx,8),(0,255,255),1);cv2.putText(im,str(fi//10),(xx+2,18),0,.45,(0,255,255),1)
    cv2.putText(im,K[7:]+" paint votes",(30,im.shape[0]-8),0,.55,(0,230,255),1)
    cv2.imwrite(f"{out}/{K[7:]}_p.png",im);np.savez_compressed(f"{out}/{K[7:]}.npz",R=G["R"].astype(np.float16),OBS=G["OBS"].astype(np.uint8))
    return K,"ok"
OUT=None
if __name__=="__main__":
    a=sys.argv[1:];OUT=a.pop(0);a.pop(0);J=[l.split() for l in open(a.pop(0)) if l.strip()];os.makedirs(OUT,exist_ok=True)
    with E(int(os.environ.get("RS_PAR","8"))) as ex:
        for k,s in ex.map(ev,J): print(k,s,flush=True)
    print("PAINT_DONE")
