
import sys,os,json,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import det_veg73 as V
D=V.D
from scipy.spatial import cKDTree
def part_pts(p,n=120):
    s=np.asarray(p["size"],float);c=np.asarray(p["center"],float);R=D.Rm(p.get("R"));st=max((np.prod(s)/n)**(1/3),.12)
    a=[np.arange(-h+st/2,h,st) for h in s/2]
    if min(len(x) for x in a)==0: return c[None]
    g=np.meshgrid(*a,indexing="ij");X=c+np.c_[g[0].ravel(),g[1].ravel(),g[2].ravel()]@R.T;X=X[D.inside(X,p)]
    return X if len(X) else c[None]
def photo(S,key,objs):

    M=f"{V.PP}/_staging/{key}/materials";W,H=S["width"],S["height"];ids=list(objs);A=np.vstack([objs[i] for i in ids]);own=np.repeat(np.arange(len(ids)),[len(objs[i]) for i in ids])
    res=np.zeros((len(ids),5),int)
    for fi,fr in enumerate(S["frames"]):
        if fi%2: continue
        Mi=np.linalg.inv(np.asarray(fr["c2w"],float));p=A@Mi[:3,:3].T+Mi[:3,3];m=(p[:,2]>4)&(p[:,2]<40)
        if not m.any(): continue
        Kk=np.asarray(fr["K"],float);uv=(p[:,:2]/np.maximum(p[:,2:3],.1))*[Kk[0,0],Kk[1,1]]+[Kk[0,2],Kk[1,2]];m&=(uv[:,0]>=2)&(uv[:,0]<W-2)&(uv[:,1]>=2)&(uv[:,1]<H-2)
        if not m.any(): continue
        sp=f"{M}/labels/seg/{fi:05d}.png";dp=f"{M}/sensor_depth/{fi:05d}.png"
        if not os.path.exists(sp): continue
        sg=cv2.imread(sp,-1);Dp=cv2.imread(dp,-1) if os.path.exists(dp) else None
        i=np.where(m)[0];c=sg[(uv[i,1]*sg.shape[0]/H).astype(int),(uv[i,0]*sg.shape[1]/W).astype(int)]
        far=np.zeros(len(i),bool)
        if Dp is not None:
            d=Dp[(uv[i,1]*Dp.shape[0]/H).astype(int),(uv[i,0]*Dp.shape[1]/W).astype(int)]/1000.;far=(d>0)&(d<60)&(d>p[i,2]+1.5)
        o=own[i];veg=(c==8)
        np.add.at(res,(o[veg&~far],0),1);np.add.at(res,(o[far],1),1);np.add.at(res,(o[(c>=13)&(c<=18)&~far],2),1);np.add.at(res,(o[(c<=1)&~far],3),1);np.add.at(res,(o,np.full(len(o),4)),1)
    return {ids[k]:res[k].tolist() for k in range(len(ids))}
def pvol(p):
    return float(np.prod(p["size"]))*{"ell":.524,"cyl":.785,"cone":.262}.get(p.get("shape"),1.)
def stat(S,key,res):

    M=f"{V.PP}/_staging/{key}/materials";Z0=np.load(M+"/points.npz")["P"].astype(float);Z=Z0
    for c,s,R in V.park_boxes(S): Z=Z[~(np.abs((Z-c)@R)<=s/2).all(1)]
    ZT=cKDTree(Z[:,:2]);O={};B,_=V.bodies(S)
    for (oid,pi),r in res.items(): O.setdefault(oid,r["o"])
    pts={};wts={};out={}
    for oid,o in O.items():
        ps=[p for p in o["parts"] if "center" in p and "size" in p];base=min(D.zr(p)[0] for p in ps);n=0;vol=sum(pvol(p) for p in ps);Xs=[];Ws=[]
        for p in ps:
            q=part_pts(p);Xs.append(q);Ws.append(np.full(len(q),pvol(p)/len(q)))
            c=np.asarray(p["center"],float);i=ZT.query_ball_point(c[:2],float(max(p["size"]))*.75)
            if i:
                u=Z[i];u=u[D.inside(u,p)];n+=int((u[:,2]>base+.35).sum())
        X=np.vstack(Xs);W=np.concatenate(Ws);pts[oid]=X;wts[oid]=W;cov=np.zeros(len(X),bool);cm=cov.copy();cp=cov.copy()
        for vid,f,c,s,R,m in B:
            if np.abs(X[:,:2]-c[:2]).min()>max(s)+.5: continue
            h=(np.abs((X-c)@R)<=s/2).all(1);cov|=h
            if m: cm|=h
            else: cp|=h
        w=W.sum();out[oid]=dict(fin=round(float(W[cov].sum()/w),2),fmv=round(float(W[cm].sum()/w),2),fpk=round(float(W[cp].sum()/w),2),nl=n,den=round(n/max(vol,.05),1))
    ids=list(pts);A=np.vstack([pts[i] for i in ids]);_,fr,_,se=V.evidence(S,key,A);a=0
    for i in ids:
        n=len(pts[i]);w=wts[i];out[i]["free"]=round(float(w[fr[a:a+n]>=2].sum()/w.sum()),2);out[i]["seen"]=round(float(w[se[a:a+n]>0].sum()/w.sum()),2);a+=n
    ph=photo(S,key,pts)
    for k,v in ph.items():
        out[k].update(vs=round(v[0]/max(v[4],1),2),bg=round(v[1]/max(v[4],1),2),car=round(v[2]/max(v[4],1),2),rd=round(v[3]/max(v[4],1),2),ph=v[4])
    return out
if __name__=="__main__":
    for s in sys.argv[1:]:
        k,p=s.split(":",1);S=json.load(open(p));res,_=V.hits(S);st=stat(S,k,res)
        for oid,v in sorted(st.items(),key=lambda x:-x[1]["fin"]):
            o=next(r["o"] for kk,r in res.items() if kk[0]==oid);nv=sum(len(r["vox"]) for kk,r in res.items() if kk[0]==oid);print(k[7:13],oid[:18],o.get("category"),"nvox",nv,v,flush=True)
