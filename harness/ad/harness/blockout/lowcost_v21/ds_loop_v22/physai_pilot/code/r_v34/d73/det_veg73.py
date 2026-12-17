

import json,sys,os,glob,numpy as np,cv2
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","d72"))
import det_hit as D
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely import STRtree
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
VEG=("tree","shrub","hedge","bush","palm","vegetation")
STEP=.25
def isveg(o): return str(o.get("category")).lower() in VEG and o.get("kind")!="dynamic"
def bodies(S):
    out=[];mv={}
    for o in S["objects"]:
        if o.get("kind")!="dynamic" or str(o.get("category")).lower() not in D.VEH: continue
        B=[b for b in o.get("boxes") or [] if b.get("frame",-1)>=0]
        if not B: continue
        C=np.array([b["center"][:2] for b in B],float);m=len(C)>=2 and np.linalg.norm(C.max(0)-C.min(0))>=3;mv[o["id"]]=bool(m)
        for b in B: out.append((o["id"],int(b["frame"]),np.asarray(b["center"],float),np.asarray(b["size"],float),D.Rm(b.get("R")),bool(m)))
    F=[np.asarray(f["c2w"],float) for f in S["frames"]];X=np.array([m[:3,3] for m in F])
    for i in range(len(X)):
        j=min(i+3,len(X)-1);k=max(j-6,0);d=X[j,:2]-X[k,:2]
        if np.linalg.norm(d)<.2: continue
        a=np.arctan2(d[1],d[0]);R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        out.append(("ego",i,X[i]-[0,0,.6],np.array([4.4,1.9,1.8]),R,True))
    return out,mv
def grid(s):
    a=[np.arange(-h+STEP/2,h,STEP) for h in s/2];g=np.meshgrid(*a,indexing="ij");return np.c_[g[0].ravel(),g[1].ravel(),g[2].ravel()]
def hits(S):

    parts=[]
    for o in S["objects"]:
        if not isveg(o): continue
        for pi,p in enumerate(o.get("parts") or []):
            if "center" not in p or "size" not in p or len(p["size"])<3: continue
            g=D.rect(p["center"],p["size"],p.get("R"))
            if g.is_empty or g.area<=0: continue
            parts.append((o,pi,p,g)+D.zr(p))
    res={}
    if not parts: return res,parts
    T=STRtree([x[3] for x in parts]);B,mv=bodies(S)
    for vid,f,c,s,R,m in B:
        g=D.rect(c,s,R);zlo=c[2]-s[2]/2+.2;zhi=c[2]+s[2]/2;pts=None
        for i in T.query(g):
            o,pi,p,pg,lo,hi=parts[i]
            if hi<zlo or lo>zhi: continue
            if pts is None: pts=c+grid(s)@R.T;pts=pts[pts[:,2]>=zlo]
            q=pts[D.inside(pts,p)]
            if len(q)==0: continue
            r=res.setdefault((o["id"],pi),dict(o=o,pi=pi,p=p,vox={},veh={},f0=f,f1=f))
            r["f0"]=min(r["f0"],f);r["f1"]=max(r["f1"],f)
            for k in map(tuple,np.round(q/STEP).astype(int)):
                e=r["vox"].get(k)
                if e is None: r["vox"][k]=[1 if m else 0,1 if not m else 0]
                else: e[0 if m else 1]+=1
            r["veh"].setdefault(vid,dict(mv=m,n=0,sz=s.tolist()));r["veh"][vid]["n"]+=1
    return res,parts
def park_boxes(S):
    o_=[]
    for o in S["objects"]:
        if o.get("kind")!="dynamic" or str(o.get("category")).lower() not in D.VEH: continue
        B=[b for b in o.get("boxes") or [] if b.get("frame",-1)>=0]
        if not B: continue
        C=np.array([b["center"][:2] for b in B],float)
        if np.linalg.norm(C.max(0)-C.min(0))<3: o_.append((np.asarray(B[len(B)//2]["center"],float),np.asarray(B[len(B)//2]["size"],float)+.3,D.Rm(B[len(B)//2].get("R"))))
    return o_
def evidence(S,key,V):

    M=f"{PP}/_staging/{key}/materials";Z=np.load(M+"/points.npz")["P"].astype(np.float32)
    lo=V.min(0)-1;hi=V.max(0)+1;Z=Z[((Z>=lo)&(Z<=hi)).all(1)].astype(float)
    for c,s,R in park_boxes(S):
        if len(Z): Z=Z[~(np.abs((Z-c)@R)<=s/2).all(1)]
    occ=np.zeros(len(V),bool)
    if len(Z):
        t=cKDTree(Z);occ=np.array([len(x)>=2 for x in t.query_ball_point(V,.3)])
    free=np.zeros(len(V),int);vegf=np.zeros(len(V),int);seen=np.zeros(len(V),int);W,H=S["width"],S["height"]
    for fi,fr in enumerate(S["frames"]):
        Mi=np.linalg.inv(np.asarray(fr["c2w"],float));p=V@Mi[:3,:3].T+Mi[:3,3];m=(p[:,2]>3)&(p[:,2]<45)
        if not m.any(): continue
        Kk=np.asarray(fr["K"],float);uv=(p[:,:2]/np.maximum(p[:,2:3],.1))*[Kk[0,0],Kk[1,1]]+[Kk[0,2],Kk[1,2]]
        m&=(uv[:,0]>=4)&(uv[:,0]<W-4)&(uv[:,1]>=4)&(uv[:,1]<H-4)
        if not m.any(): continue
        if not os.path.exists(f"{M}/sensor_depth/{fi:05d}.png"): continue
        Dp=cv2.imread(f"{M}/sensor_depth/{fi:05d}.png",-1);sg=cv2.imread(f"{M}/labels/seg/{fi:05d}.png",-1)
        if Dp is None or sg is None: continue
        sx=Dp.shape[1]/W;sy=Dp.shape[0]/H;gx=sg.shape[1]/W;gy=sg.shape[0]/H
        for i in np.where(m)[0]:
            u=int(uv[i,0]*sx);v=int(uv[i,1]*sy);w=Dp[max(v-1,0):v+2,max(u-1,0):u+2].astype(float)/1000;w=w[(w>0)&(w<60)]
            if len(w)==0: continue
            d=float(np.median(w));z=p[i,2];seen[i]+=1
            if d>z+1.5: free[i]+=1
            elif abs(d-z)<=1 and sg[int(uv[i,1]*gy),int(uv[i,0]*gx)]==8: vegf[i]+=1
    return occ,free,vegf,seen
def gtsize(key):
    r={}
    for fn in glob.glob(f"{PP}/_staging/{key}/materials/labels/*_seq/objects_gt.json"):
        d=json.load(open(fn));d=d if isinstance(d,list) else d["objects"]
        for o in d:
            t=o.get("track") or []
            if t: r[str(o.get("src_id"))]=np.median([x["size"] for x in t],axis=0).tolist()
    return r
def classify(fo,fv,ff):
    if fo>=.4: return "real"
    if ff>=.5 and fo<=.25: return "big_veg"
    return "unknown"
def scan(path,key):
    S=json.load(open(path));res,parts=hits(S);rows=[]
    if not res: return rows
    allv=[];idx=[]
    for k,r in res.items():
        ks=list(r["vox"].keys());allv+=ks;idx.append((k,len(ks)))
    V=np.array(allv,float)*STEP;occ,free,vegf,seen=evidence(S,key,V);a=0
    for k,n in idx:
        r=res[k];sl=slice(a,a+n);a+=n;o=r["o"];p=r["p"];oc=occ[sl];fr=free[sl];vf=vegf[sl];se=seen[sl]
        kk=np.array(list(r["vox"].values()));ismv=kk[:,0]>0
        fo=float(oc.mean());ff=float((fr>=2).mean());fv=float((vf>=2).mean())
        trunk=p.get("shape")=="cyl" and max(p["size"][:2])<.8
        rows.append(dict(id=o["id"],cat=o.get("category"),pi=r["pi"],shape=p.get("shape"),trunk=bool(trunk),nvox=n,occ=round(fo,2),free=round(ff,2),veg=round(fv,2),seen=round(float((se>0).mean()),2),mv_frac=round(float(ismv.mean()),2),cls=classify(fo,fv,ff),f0=r["f0"],f1=r["f1"],at=[round(float(x),1) for x in p["center"][:2]],sz=[round(float(x),1) for x in p["size"]],veh=[(v[:10],int(e["mv"]),e["n"],[round(x,1) for x in e["sz"]]) for v,e in list(r["veh"].items())[:4]]))
    return rows
if __name__=="__main__":
    out=open(sys.argv[1],"a")
    for s in sys.argv[2:]:
        tag,k,p=s.split(":",2);rows=scan(p,k)
        out.write(json.dumps(dict(tag=tag,k=k,rows=rows))+"\n");out.flush()
        c={}
        for r in rows: c[r["cls"]]=c.get(r["cls"],0)+1
        print(tag,k[7:13],"parts",len(rows),"objs",len({r["id"] for r in rows}),c,"mv_vox",sum(r["nvox"]*r["mv_frac"] for r in rows)//1,flush=True)
