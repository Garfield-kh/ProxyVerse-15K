

import json,os,sys
import numpy as np,cv2
from shapely.geometry import MultiPoint,Polygon
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
AD=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref")
sys.path.insert(0,PP+"/code/road45"); import r45_common as RC
CATS=("wall","building","bridge","beam","canopy","roof","ceiling")
def units(o):

    out=[]
    for fld in ("parts","boxes"):
        for i,b in enumerate(o.get(fld) or []):
            if fld=="boxes" and b.get("frame",-1)!=-1: continue
            if b.get("shape","box")!="box" or "center" not in b or b.get("size") is None: continue
            out.append((fld,i,np.array(b["center"],float),np.abs(np.array(b["size"],float))/2,np.array(b.get("R",np.eye(3)),float)))
        if out: return out
    p=o.get("poly")
    if p and len(p)>=3:
        p=np.array(p,float); h=float(o.get("height") or 0)
        if p.shape[1]==3 and h>0:
            g=Polygon(p[:,:2]); g=g if g.is_valid else g.buffer(0)
            r=g.minimum_rotated_rectangle
            if r.geom_type!="Polygon": return out
            q=np.array(r.exterior.coords)[:4]; a=q[1]-q[0]; b=q[3]-q[0]; la,lb=np.linalg.norm(a),np.linalg.norm(b)
            if la<1e-3 or lb<1e-3: return out
            ux=a/la; R=np.array([[ux[0],-ux[1],0],[ux[1],ux[0],0],[0,0,1.]]); z0=p[:,2].min(); c=np.r_[q.mean(0),z0+h/2]
            out.append(("poly",0,c,np.array([la/2,lb/2,h/2]),R))
    return out
def samples(c,e,R,step=1.0):

    Q=[]
    for ax in range(3):
        o1,o2=[a for a in range(3) if a!=ax]
        n1=max(2,int(2*e[o1]/step)+1); n2=max(2,int(2*e[o2]/step)+1)
        A,B=np.meshgrid(np.linspace(-e[o1],e[o1],n1),np.linspace(-e[o2],e[o2],n2))
        for sg in (-1,1):
            q=np.zeros((A.size,3)); q[:,o1]=A.ravel(); q[:,o2]=B.ravel(); q[:,ax]=sg*e[ax]; Q.append(q)
    Q=np.vstack(Q)
    if len(Q)>4000: Q=Q[np.random.RandomState(0).choice(len(Q),4000,replace=False)]
    return Q@R.T+c
class Ev:
    def __init__(s,k,step=6):
        s.k=k; s.seq=RC.seq_of(k); s.Kc,s.C=RC.cams(s.seq); m=json.load(open(f"{PP}/labels/_seqrun/physai/{s.seq}/meta.json")); s.IW,s.IH=float(m["W"]),float(m["H"]); s.segs={}
        for f in range(0,len(s.C),step):
            q=f"{PP}/labels/_seqrun/physai/{s.seq}/seg/{f:05d}.png"
            if os.path.exists(q): s.segs[f]=cv2.imread(q,cv2.IMREAD_UNCHANGED)
        s.W={f:np.linalg.inv(s.C[f]) for f in s.segs}; s.cam=np.array([np.array(c)[:3,3] for c in s.C])
        d=np.load(f"{AD}/{k}/lidar_rays.npz"); s.X=d["X"].astype(np.float64); s.Oi=d["O"].astype(np.float64)[d["fi"]]
        from scipy.spatial import cKDTree
        G=np.load(f"{AD}/{k}/ground.npz")["G"].astype(np.float64); G=G[::max(1,len(G)//200000)]; T=cKDTree(G[:,:2]); dd,ii=T.query(s.X[:,:2],k=1,workers=2); s.gz=np.where(dd<6,G[ii,2],s.X[:,2]-9); s.ag=s.X[:,2]-s.gz; s.up=s.ag>.4
    def seg(s,X):

        n=len(X); nh=np.zeros(n); cnt=np.zeros((5,n))
        for f,sg in s.segs.items():
            w=s.W[f]; pc=X@w[:3,:3].T+w[:3,3]; z=pc[:,2]; ok=(z>2)&(z<250)&(X[:,2]>s.C[f][2,3]+1.0); zz=np.maximum(z,1e-3); hh,ww=sg.shape[:2]
            u=(s.Kc[f][0,0]*pc[:,0]/zz+s.Kc[f][0,2])*(ww/s.IW); v=(s.Kc[f][1,1]*pc[:,1]/zz+s.Kc[f][1,2])*(hh/s.IH); ok&=(u>=0)&(u<ww-1)&(v>=0)&(v<hh-1)
            if not ok.any(): continue
            i=np.nonzero(ok)[0]; l=sg[v[ok].astype(int),u[ok].astype(int)]; nh[i]+=1; cnt[0,i]+=l==10; cnt[1,i]+=np.isin(l,(2,3,4)); cnt[2,i]+=l==8; cnt[3,i]+=np.isin(l,(0,1,9)); cnt[4,i]+=~np.isin(l,(10,2,3,4,8,0,1,9))
        seen=nh>0
        if not seen.any(): return dict(see=0,sky=0.,ev=0.,veg=0.,gnd=0.,oth=0.,skyany=0.)
        fr=cnt[:,seen]/nh[seen]
        return dict(see=int(seen.sum()),sky=round(float(fr[0].mean()),3),ev=round(float(fr[1].mean()),3),veg=round(float(fr[2].mean()),3),gnd=round(float(fr[3].mean()),3),oth=round(float(fr[4].mean()),3),skyany=round(float((fr[0]>0.5).mean()),3))
    def rays(s,c,e,R,lo=.0):

        e2=np.maximum(e,.25); bb=np.linalg.norm(e2)+1
        Xl=(s.X-c)@R; Ol=(s.Oi-c)@R; Dl=Xl-Ol
        with np.errstate(divide="ignore",invalid="ignore"):
            t1=(-e2-Ol)/Dl; t2=(e2-Ol)/Dl
        tin=np.nanmax(np.minimum(t1,t2),axis=1); tout=np.nanmin(np.maximum(t1,t2),axis=1)
        L=np.linalg.norm(Dl,axis=1); cross=(tin<tout)&(tout>0)&(tin<1)&(tin>0)
        beyond=(1-tout)*L; ps=cross&(beyond>1.0)
        hit=np.all(np.abs(Xl)<=e2+.75,axis=1)&s.up
        return int(ps.sum()),int(hit.sum())
    def dtraj(s,xy): return float(np.sqrt(((s.cam[:,:2]-xy)**2).sum(1)).min())
def rows(k,S,E=None):
    E=E or Ev(k); R_=[]
    for o in S["objects"]:
        if o.get("kind")=="dynamic" or str(o.get("category")) not in CATS: continue
        for fld,i,c,e,R in units(o):
            up=int(np.argmax(np.abs(R[2]))); hh=[a for a in range(3) if a!=up]; sz=2*e; L=max(sz[hh]); W=min(sz[hh]); Hh=sz[up]
            X=samples(c,e,R); sg=E.seg(X); ps,hit=E.rays(c,e,R)
            r=dict(key=k,id=str(o["id"]),cat=str(o.get("category")),fld=fld,i=i,cx=round(float(c[0]),1),cy=round(float(c[1]),1),z0=round(float(c[2]-e[up]),1),L=round(float(L),1),W=round(float(W),1),H=round(float(Hh),1),d=round(E.dtraj(c[:2]),1),ps=ps,hit=hit,pf=round(ps/max(ps+hit,1),3),**sg)
            pv=o.get("provenance"); r["src"]=str(pv.get("module") or pv.get("geometry") or "")[:30] if isinstance(pv,dict) else str(pv)[:30]
            R_.append(r)
    return R_
def fixbox(o):

    C=[]
    for p in o.get("parts") or []:
        if "center" not in p or p.get("size") is None: continue
        c=np.array(p["center"],float); e=np.abs(np.array(p["size"],float))/2; R=np.array(p.get("R",np.eye(3)),float)
        C.append(np.array([[a,b,g] for a in(-1,1) for b in(-1,1) for g in(-1,1)])*e@R.T+c)
    if not C: return o
    C=np.vstack(C); lo,hi=C.min(0),C.max(0)
    o["boxes"]=[dict(frame=-1,center=((lo+hi)/2).tolist(),size=(hi-lo).tolist(),R=np.eye(3).tolist())]; return o
if __name__=="__main__":
    k,sc,out=sys.argv[1:4]; S=json.load(open(sc)); R=rows(k,S)
    with open(out,"w") as f:
        for r in R: f.write(json.dumps(r)+"\n")
    print(k,len(R))
