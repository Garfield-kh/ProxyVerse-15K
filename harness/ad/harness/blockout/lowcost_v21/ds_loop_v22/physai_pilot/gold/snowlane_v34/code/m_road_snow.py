

import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
sys.path.insert(0,(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/gold/rfix/h6"))
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon
from shapely.ops import unary_union
import snow_road_lib as L
import m_road_regpoly_v2 as V2
PTS=None
VEH=None
SMOOTH_M=float(os.environ.get("SR_SMOOTH_M","4"))

def lowpass(g,sig=SMOOTH_M,step=1.0):

    out=[]
    for p in getattr(g,"geoms",[g]):
        if p.geom_type!="Polygon" or p.area<1: continue
        n=max(8,int(p.exterior.length/step));c=np.array([p.exterior.interpolate(i*p.exterior.length/n).coords[0][:2] for i in range(n)])
        c=gaussian_filter1d(c,sig/step,axis=0,mode="wrap");q=Polygon(c).buffer(0)
        if not q.is_empty: out.append(q)
    return unary_union(out) if out else Polygon()

def regularize(U,ref,**kw):
    xy,nrm=ref["xy"],ref["nrm"];dd=np.arange(-L.DMAX,L.DMAX+1e-6,L.DD)
    step=float(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1))) if len(xy)>1 else L.DS
    from shapely import contains_xy
    Pg=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:];I=contains_xy(U,Pg[...,0],Pg[...,1])
    Le,Ri=L.runs(I,dd,int(L.DMAX/L.DD));Ls,okL=L.smooth_edge(Le,step);Rs,okR=L.smooth_edge(Ri,step);ok=okL&okR

    lim=dict(n=0)
    if PTS is not None and os.environ.get("SR_LIDAR","1")=="1":
        eL,eR=L.lidar_edges(PTS,xy,nrm,step)
        a=np.isfinite(eL)&ok;b=np.isfinite(eR)&ok;M=float(os.environ.get("SR_MARGIN","0.5"))
        if a.sum()>10 and b.sum()>10:
            eLs,_=L.smooth_edge(eL,step);eRs,_=L.smooth_edge(eR,step)
            L0,R0=Ls.copy(),Rs.copy()
            Ls=np.where(a,np.minimum(Ls,eLs+M),Ls);Rs=np.where(b,np.maximum(Rs,eRs-M),Rs)
            from scipy.ndimage import gaussian_filter1d as gf
            Ls=gf(Ls,L.SIG/step,mode="nearest");Rs=gf(Rs,L.SIG/step,mode="nearest")
            lim=dict(n=int(((L0-Ls)>.3).sum()+((Rs-R0)>.3).sum()),w0=round(float(np.median((L0-R0)[ok])),1),w1=round(float(np.median((Ls-Rs)[ok])),1),lidar_w=round(float(np.nanmedian((eLs-eRs)[ok])),1))

    nv=0
    if VEH is not None and len(VEH):
        from scipy.spatial import cKDTree
        from scipy.ndimage import maximum_filter1d as mx,gaussian_filter1d as gf
        i=cKDTree(xy).query(VEH)[1];dv=((VEH-xy[i])*nrm[i]).sum(1)
        m=np.abs(dv)<=max(float(np.nanmedian(Ls[ok])),-float(np.nanmedian(Rs[ok])))+5
        eL=np.full(len(xy),-1e3);eR=np.full(len(xy),1e3)
        np.maximum.at(eL,i[m],dv[m]+1.0);np.minimum.at(eR,i[m],dv[m]-1.0)
        w=int(15/step)|1;eL=mx(eL,size=w,mode="nearest");eR=-mx(-eR,size=w,mode="nearest")
        Ls2=np.maximum(Ls,eL);Rs2=np.minimum(Rs,eR);nv=int(((Ls2-Ls)>.05).sum()+((Rs-Rs2)>.05).sum())
        Ls=np.maximum(gf(Ls2,6/step,mode="nearest"),Ls);Rs=np.minimum(gf(Rs2,6/step,mode="nearest"),Rs)
    S=L.strip_poly(xy,nrm,Ls,Rs,ok)
    B,spill,br=L.split_rest(U,S,xy,nrm)
    parts=[S]
    if br:
        parts+=[lowpass(g) for g in br]
    R=unary_union(parts).buffer(3,join_style="round").buffer(-3,join_style="round").simplify(0.1).buffer(0)
    if R.geom_type=="MultiPolygon": R=max(R.geoms,key=lambda g:g.area)

    R=Polygon(R.exterior)
    info=dict(module="m_road_snow",m2_in=round(U.area,1),m2_out=round(R.area,1),iou=round(U.intersection(R).area/max(U.union(R).area,1e-6),3),
              lim=lim,veh_rows=nv,n_branch=len(br),spill_m2=round(spill.area,1),width_med=round(float(np.nanmedian((Ls-Rs)[ok])),2))
    return R,info

V2.R2.regularize=regularize
SW_D=float(os.environ.get("SR_SW_D","2"))
def post(out_dir):
    import json
    p=f"{out_dir}/scene.json";S=json.load(open(p))

    TH=float(os.environ.get("SR_THICK","1.5"));nt=0
    for o in S["objects"]:
        if o.get("kind")=="stuff" and o.get("category") in("terrain","sidewalk","curb") and o.get("poly") and float(o.get("thickness") or 0)<TH:
            o["thickness"]=TH;nt+=1
    print("thick",nt)

    if os.environ.get("SR_ZFIELD","0")=="1" and os.environ.get("SR_THICK_ONLY")!="1":
        from scipy.ndimage import gaussian_filter,map_coordinates
        G=[o for o in S["objects"] if o.get("kind")=="stuff" and o.get("category") in("terrain","sidewalk","curb","road") and len(o.get("poly") or [])>=3]
        A=np.vstack([np.array(o["poly"],float) for o in G]);lo=A[:,:2].min(0)-3;hi=A[:,:2].max(0)+3;res=1.5
        xs=np.arange(lo[0],hi[0],res);ys=np.arange(lo[1],hi[1],res);X,Y=np.meshgrid(xs,ys);sf=V2.Surf([o["poly"] for o in G]);zg,dg=sf(np.c_[X.ravel(),Y.ravel()])
        Z=zg.reshape(X.shape);w=(dg.reshape(X.shape)<=res).astype(float);Z=np.where(w>0,Z,0);sg=float(os.environ.get("SR_ZSIG","2"));Zs=gaussian_filter(Z*w,sg)/np.maximum(gaussian_filter(w,sg),1e-3)
        cl=float(os.environ.get("SR_ZCLAMP","0.5"));dzs=[]
        for o in G:
            pp=np.array(o["poly"],float);z1=map_coordinates(Zs,[(pp[:,1]-lo[1])/res,(pp[:,0]-lo[0])/res],order=1,mode="nearest");dz=np.clip(z1-pp[:,2],-cl,cl);dzs.append(dz);pp[:,2]+=dz;o["poly"]=pp.tolist()
        dzs=np.concatenate(dzs);print("zfield",round(float(np.percentile(np.abs(dzs),50)),3),round(float(np.percentile(np.abs(dzs),99)),3))
    if os.environ.get("SR_THICK_ONLY")=="1":
        json.dump(S,open(p,"w"));return 0
    R=L.road_union(S["objects"]);sw=[o for o in S["objects"] if o.get("category")=="sidewalk" and o.get("kind")=="stuff" and len(o.get("poly") or [])>=3]
    if not sw:
        json.dump(S,open(p,"w"));return 0
    U=unary_union([Polygon(np.array(o["poly"])[:,:2]).buffer(0) for o in sw]).buffer(.3).buffer(-.3)
    keep=[g for g in getattr(U,"geoms",[U]) if g.geom_type=="Polygon" and g.distance(R)<=SW_D and g.area>=4]
    n=0
    for o in sw:
        c=Polygon(np.array(o["poly"])[:,:2]).buffer(0).representative_point()
        if not any(g.contains(c) or g.distance(c)<.3 for g in keep):
            o["category"]="terrain";o.setdefault("provenance",{});
            if isinstance(o["provenance"],dict): o["provenance"]["sw_to_terrain"]="m_road_snow"
            n+=1
    json.dump(S,open(p,"w"));return n
if __name__=="__main__":
    import json as _j
    _i=sys.argv.index("--in");_S0=_j.load(open(sys.argv[_i+1]));_f=_S0["frames"][0]["image"]
    _v=[]
    for _o in _S0["objects"]:
        if _o.get("kind")=="dynamic" and _o.get("category") in("car","vehicle","truck","bus") and _o.get("boxes"):
            _c=np.array([b["center"][:2] for b in _o["boxes"]],float)
            if np.linalg.norm(_c.max(0)-_c.min(0))>=5: _v.append(_c)
    VEH=np.vstack(_v) if _v else None
    _p=os.path.join(os.path.dirname(os.path.dirname(_f)),"points.npz")
    if os.path.exists(_p): PTS=np.load(_p)["P"]
    if os.environ.get("SR_THICK_ONLY")=="1":
        _o=sys.argv[sys.argv.index("--out")+1];os.makedirs(_o,exist_ok=True);_j.dump(_j.load(open(sys.argv[_i+1])),open(_o+"/scene.json","w"))
    else:
        V2.main()
    i=sys.argv.index("--out");print("sidewalk_to_terrain",post(sys.argv[i+1]))
