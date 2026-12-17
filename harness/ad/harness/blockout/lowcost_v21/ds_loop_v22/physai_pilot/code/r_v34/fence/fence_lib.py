

import json,os,sys
import numpy as np
from scipy.spatial import cKDTree
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
CLS=["road","sidewalk","building","wall","fence","pole","traffic_light","traffic_sign","vegetation","terrain","sky","person","rider","car","truck","bus","train","motorcycle","bicycle"]
GC=("road","sidewalk","terrain")
COVER=("wall","fence","guardrail","guard rail","railing","barrier","building","hedge","bridge")
def load(K):
    d=np.load(f"{PP}/a6/pts/{K}.npz"); return d["X"].astype(np.float64),d["L"].astype(int),CLS
def ground(X,sem,cls,C,cell=2.):
    g=np.isin(sem,[cls.index(c) for c in GC if c in cls]); G=X[g]
    lo=X[:,:2].min(0)-1; ij=np.floor((G[:,:2]-lo)/cell).astype(int); key=ij[:,0]*100000+ij[:,1]; o=np.argsort(key,kind="stable"); key=key[o]; z=G[o,2]
    u,st=np.unique(key,return_index=True); en=np.r_[st[1:],len(key)]
    gz=np.array([np.percentile(z[a:b],15) if b-a>=5 else np.nan for a,b in zip(st,en)]); ok=~np.isnan(gz)
    pts=np.c_[(u[ok]//100000+.5)*cell+lo[0],(u[ok]%100000+.5)*cell+lo[1]]; zz=gz[ok]
    pts=np.vstack([pts,C[:,:2]]); zz=np.r_[zz,C[:,2]-1.6]
    t=cKDTree(pts); return lambda q:zz[t.query(q,k=1)[1]]
def covered(P,objs,tol=.4):
    m=np.zeros(len(P),bool)
    for o in objs:
        if str(o.get("category")).lower() not in COVER: continue
        for p in o.get("parts") or []:
            s=p.get("size"); c=p.get("center")
            if not s or c is None: continue
            c=np.asarray(c,float); R=np.asarray(p.get("R") or np.eye(3),float); r=np.linalg.norm(s[:2])/2+tol
            i=np.where((np.abs(P[:,0]-c[0])<r)&(np.abs(P[:,1]-c[1])<r))[0]
            if not len(i): continue
            l=(P[i]-c)@R; h=np.asarray(s,float)/2
            m[i[(np.abs(l[:,0])<h[0]+tol)&(np.abs(l[:,1])<h[1]+tol)]]=True
    return m
def seq_lines(Q,rng,tol=.22,minlen=4.,gap=2.5,it=400):

    out=[]; alive=np.ones(len(Q),bool); T=cKDTree(Q)
    for _ in range(80):
        idx=np.where(alive)[0]
        if len(idx)<15: break
        best=None
        for _ in range(it):
            a=idx[rng.integers(len(idx))]; nb=[j for j in T.query_ball_point(Q[a],7.) if alive[j]]
            if len(nb)<8: continue
            b=nb[rng.integers(len(nb))]; v=Q[b]-Q[a]; l=np.linalg.norm(v)
            if l<2: continue
            v/=l; d=Q[idx]-Q[a]; lat=np.abs(d[:,0]*v[1]-d[:,1]*v[0]); inl=idx[lat<tol]
            t=np.sort((Q[inl]-Q[a])@v); br=np.where(np.diff(t)>gap)[0]; s=np.r_[0,br+1]; e=np.r_[br,len(t)-1]; w=np.argmax(t[e]-t[s]); L=t[e[w]]-t[s[w]]
            if best is None or L>best[0]: best=(L,Q[a].copy(),v,t[s[w]],t[e[w]])
        if best is None or best[0]<minlen: break
        L,a,v,t0,t1=best; d=Q-a; tt=d@v; lat=np.abs(d[:,0]*v[1]-d[:,1]*v[0]); sel=np.where(alive&(lat<tol*1.6)&(tt>t0-.3)&(tt<t1+.3))[0]

        c=Q[sel].mean(0); ev,V=np.linalg.eigh(np.cov((Q[sel]-c).T)); v=V[:,1]; tt=(Q[sel]-c)@v
        out.append((sel,c+v*tt.min(),c+v*tt.max())); alive[sel]=False
    return out
def runs(K,C,objs=(),maxd=30.,seed=1106):
    X,sem,cls=load(K); gz=ground(X,sem,cls,C); rng=np.random.default_rng(seed); R=[]
    ids=[cls.index(c) for c in ("fence","wall") if c in cls]
    m=np.isin(sem,ids); P=X[m]; S=sem[m]
    if len(P)<50: return R
    h=P[:,2]-gz(P[:,:2]); k=(h>.1)&(h<3.2); P,S,h=P[k],S[k],h[k]
    dc=cKDTree(C[:,:2]).query(P[:,:2])[0]; k=(dc<maxd)&(dc>1.0); P,S,h=P[k],S[k],h[k]
    if objs: k=~covered(P,objs); P,S,h=P[k],S[k],h[k]
    if len(P)<50: return R
    cell=.2; ij=np.floor(P[:,:2]/cell).astype(np.int64); o0=ij.min(0); ij=ij-o0; key=ij[:,0]*10000000+ij[:,1]; u,inv,cnt=np.unique(key,return_inverse=True,return_counts=True)
    keep=cnt>=3; Q=np.c_[(u[keep]//10000000+o0[0]+.5)*cell,(u[keep]%10000000+o0[1]+.5)*cell]
    if len(Q)<20: return R
    pc=keep[inv]; lut=-np.ones(len(u),int); lut[keep]=np.arange(keep.sum()); cid=lut[inv]
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    pr=cKDTree(Q).query_pairs(1.5,output_type="ndarray"); n,lab=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(Q),len(Q))),directed=False)
    for c in range(n):
        ii=np.where(lab==c)[0]
        if len(ii)<15: continue
        for sel,p0,p1 in seq_lines(Q[ii],rng):
            gi=ii[sel]; pm=np.isin(cid,gi); hp=h[pm]; v=(p1-p0); L=float(np.linalg.norm(v)); v=v/max(L,1e-6); d=P[pm,:2]-p0; lat=d[:,0]*v[1]-d[:,1]*v[0]; t=d@v
            occ=len(np.unique(np.floor(t/.5).astype(int)))*.5/max(L,.5)
            R.append(dict(p0=p0.tolist(),p1=p1.tolist(),len=round(L,1),n=int(pm.sum()),top=round(float(np.percentile(hp,92)),2),bot=round(float(np.percentile(hp,8)),2),wid=round(float(np.percentile(lat,90)-np.percentile(lat,10)),2),occ=round(float(occ),2),fr=round(float((S[pm]==cls.index("fence")).mean()) if "fence" in cls else 0,2),gz0=round(float(gz(p0[None])[0]),2),gz1=round(float(gz(p1[None])[0]),2)))
    return [r for r in R if r["occ"]>=.4 and r["wid"]<=.7]
