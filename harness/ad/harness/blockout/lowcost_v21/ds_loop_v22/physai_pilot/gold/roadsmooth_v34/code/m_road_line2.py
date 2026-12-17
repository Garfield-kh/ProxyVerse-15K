

import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
G=os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0,HERE);sys.path.insert(0,G+"/snowlane_v34/code");sys.path.insert(0,G+"/rfix/h6")
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely import contains_xy
import snow_road_lib as L
import m_road_regpoly_v2 as V2
F=lambda k,d:float(os.environ.get(k,d))
RR,ISL,HOLE,LID,MARG,SIG,GATE,THICK=F("RL_R",1.5),F("RL_ISL",60),F("RL_HOLE",8),F("RL_LID",.7),F("RL_MARGIN",1.0),F("RL_SIG",3),F("RL_GATE",.01),F("RL_THICK",1.5)
PTS=VEH=MK=PARK=BAR=None;VEHMIN=F("RL_VEHMIN",5);LOG={};TUNNEL=False;DEEP=F("RL_DEEP",6);ANG=F("RL_ANG",25);KEEPD=F("RL_KEEPD",9)
CAR=("car","vehicle","truck","bus","van","trailer","motorcycle","bicycle")

def ring_lp(c,sig,step=1.0):
    r=Polygon(c).exterior;n=max(8,int(r.length/step));p=np.array([r.interpolate(i*r.length/n).coords[0][:2] for i in range(n)])
    return gaussian_filter1d(p,sig/step,axis=0,mode="wrap")

def lowpass(g,sig):
    out=[]
    for p in getattr(g,"geoms",[g]):
        if p.geom_type!="Polygon" or p.is_empty: continue
        hs=[ring_lp(h.coords,sig) for h in p.interiors if Polygon(h).area>=HOLE]
        q=Polygon(ring_lp(p.exterior.coords,sig),hs).buffer(0)
        if not q.is_empty: out.append(q)
    return unary_union(out) if out else Polygon()

def strip_edges(U1,ref):

    from scipy.ndimage import maximum_filter1d as mx
    xy,nrm=ref["xy"],ref["nrm"];dd=np.arange(-L.DMAX,L.DMAX+1e-6,L.DD);step=float(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1)))
    Pg=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:];I=contains_xy(U1,Pg[...,0],Pg[...,1]);Le,Ri=L.runs(I,dd,int(L.DMAX/L.DD))
    lid=0
    if PTS is not None:
        eL,eR=L.lidar_edges(PTS,xy,nrm,step)
        a=np.isfinite(eL)&np.isfinite(Le);b=np.isfinite(eR)&np.isfinite(Ri);lid=int(a.sum()+b.sum())
        Le=np.where(a,np.minimum(Le,eL+MARG),Le);Ri=np.where(b,np.maximum(Ri,eR-MARG),Ri)
    Ls,okL=L.smooth_edge(Le,step);Rs,okR=L.smooth_edge(Ri,step);ok=okL&okR;tree=cKDTree(xy);w=int(15/step)|1;wid=[]
    for P,pad in ((VEH,1.0),(MK,.6)):
        if P is None or not len(P): continue
        i=tree.query(P)[1];d=((P-xy[i])*nrm[i]).sum(1);m=(d<=Ls[i]+3)&(d>=Rs[i]-3)
        eA=np.full(len(xy),-1e3);eB=np.full(len(xy),1e3);np.maximum.at(eA,i[m],d[m]+pad);np.minimum.at(eB,i[m],d[m]-pad)
        eA=mx(eA,size=w,mode="nearest");eB=-mx(-eB,size=w,mode="nearest")
        Ls=np.maximum(gaussian_filter1d(np.maximum(Ls,eA),6/step,mode="nearest"),Ls);Rs=np.minimum(gaussian_filter1d(np.minimum(Rs,eB),6/step,mode="nearest"),Rs)
    return Ls,Rs,ok,dict(lidar_rows=lid,w=round(float(np.median((Ls-Rs)[ok])),1) if ok.any() else None)

def keep_rest(U1,S,xy,nrm):

    rest=U1.difference(S.buffer(.05));keep=[];drop=[];rec=[]
    L.BR_D,L.BR_ANG=DEEP,ANG
    _,_,br=L.split_rest(U1,S,xy,nrm);Bu=unary_union(br).buffer(2.5) if br else Polygon()
    for g in getattr(rest,"geoms",[rest]):
        if g.geom_type!="Polygon" or g.is_empty: continue
        why=None
        if g.intersection(Bu).area>.3*g.area: why="branch"
        elif VEH is not None and len(VEH) and contains_xy(g,VEH[:,0],VEH[:,1]).any(): why="veh"
        elif MK is not None and len(MK) and contains_xy(g,MK[:,0],MK[:,1]).any(): why="mark"
        elif PARK is not None and len(PARK) and contains_xy(g,PARK[:,0],PARK[:,1]).sum()>=2: why="park"
        elif g.distance(S)>1.5: why="apart"
        elif max(S.distance(Point(p)) for p in np.array(g.exterior.coords)[::max(1,len(g.exterior.coords)//80)])>=KEEPD: why="deep"
        (keep if why else drop).append(g);rec.append((round(g.area),why))
    return keep,drop,sorted(rec,key=lambda r:-r[0])[:12]

def regularize(U,ref,**kw):
    per=max(U.length,1);tooth=U.difference(U.buffer(-1).buffer(1)).area/per
    U1=U.buffer(RR).buffer(-2*RR).buffer(RR)
    gs=sorted([g for g in getattr(U1,"geoms",[U1]) if g.geom_type=="Polygon"],key=lambda g:-g.area)
    U1=unary_union([g for i,g in enumerate(gs) if i==0 or g.area>=ISL]);LOG.update(tooth=round(tooth,3),tunnel=TUNNEL)
    drop_m2=0
    if TUNNEL: R0=U1
    else:
        xy,nrm=ref["xy"],ref["nrm"];Ls,Rs,ok,inf=strip_edges(U1,ref);S=L.strip_poly(xy,nrm,Ls,Rs,ok);keep,drop,rec=keep_rest(U1,S,xy,nrm)
        drop_m2=sum(g.area for g in drop);LOG.update(strip=inf,rest=rec,drop_m2=round(drop_m2),grow_m2=round(S.difference(U1).area))
        R0=unary_union([S]+keep).buffer(1).buffer(-1)
    if tooth<GATE and drop_m2<.02*U.area:
        LOG["skip"]="gate";return U,dict(module="m_road_line",skip="gate")
    gs=[g for g in getattr(R0,"geoms",[R0]) if g.geom_type=="Polygon" and g.area>=ISL]
    R=lowpass(unary_union(gs),SIG).simplify(.05).buffer(0)
    if not TUNNEL:
        idx=np.where(ok)[0];n=int(8/.5)
        if len(idx)>2*n:
            m1=np.zeros(len(ok),bool);m1[idx[:n]]=True;m1[idx[-n:]]=True
            R=unary_union([R,L.strip_poly(xy,nrm,Ls,Rs,m1)]).buffer(.5).buffer(-.5)
    if BAR is not None:
        cut=BAR.buffer(.3).difference(U)
        if not cut.is_empty:
            R1=R.difference(cut).buffer(-.3).buffer(.3).buffer(0);LOG.update(bar_cut_m2=round(R.area-R1.area,1));R=R1
    if os.environ.get("RL_NARROW","0")=="1":
        D=U.difference(R.buffer(.2));add=[]
        for g in getattr(D,"geoms",[D]):
            if g.geom_type!="Polygon" or g.area<30: continue
            c=np.array(g.exterior.coords)[::max(1,len(g.exterior.coords)//60)];dep=max(R.distance(Point(p)) for p in c)
            if dep>=9 and g.area/dep>=1.8: add.append(g)
        if add:
            A=unary_union(add).buffer(.4).intersection(U.buffer(.4));R=unary_union([R,A]).buffer(.3).buffer(-.3).buffer(0);LOG.update(narrow_back_m2=round(sum(g.area for g in add)))
    LOG.update(m2_in=round(U.area,1),m2_out=round(R.area,1),iou=round(U.intersection(R).area/max(U.union(R).area,1e-6),3),n_poly=len(getattr(R,"geoms",[R])))
    return R,dict(LOG)

V2.R2.regularize=regularize

def post(inp,out_dir):
    p=f"{out_dir}/scene.json";S=json.load(open(p));S0=json.load(open(inp));o0={o["id"]:o for o in S0["objects"]};nt=nr=0;dz=0.
    for i,o in enumerate(S["objects"]):
        k=o.get("kind");c=str(o.get("category"))
        if k=="dynamic" or (k=="static" and any(x in c for x in CAR)):
            if o["id"] in o0 and o!=o0[o["id"]]: S["objects"][i]=o0[o["id"]];nr+=1
        elif k=="stuff" and c in("terrain","sidewalk","curb") and ("_rp" in o["id"] or o["id"].startswith("rp_gap")) and float(o.get("thickness") or 0)<THICK:
            o["thickness"]=THICK;nt+=1
    json.dump(S,open(p,"w"));LOG.update(thick=nt,car_restored=nr);json.dump(LOG,open(f"{out_dir}/road_line.json","w"),indent=1)

if __name__=="__main__":
    i=sys.argv.index("--in");inp=sys.argv[i+1];out=sys.argv[sys.argv.index("--out")+1];S0=json.load(open(inp));v=[]
    for o in S0["objects"]:
        if o.get("kind")=="dynamic" and str(o.get("category")) in CAR and o.get("boxes"):
            c=np.array([b["center"][:2] for b in o["boxes"]],float)
            if np.linalg.norm(c.max(0)-c.min(0))>=VEHMIN: v.append(c)
    VEH=np.vstack(v) if v else None
    pk=[]
    for o in S0["objects"]:
        if o.get("kind") in("static","dynamic") and any(x in str(o.get("category")) for x in CAR):
            c=o.get("center") or (o.get("boxes") or [{}])[0].get("center") or (o.get("box") or {}).get("center")
            if c: pk.append(c[:2])
    PARK=np.array(pk,float) if pk else None
    bl=[]
    for o in S0["objects"]:
        if o.get("kind")=="static" and any(x in str(o.get("category")) for x in("guard","fence","barrier")):
            for p in o.get("parts") or []:
                if "center" in p and "size" in p:
                    h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float)
                    q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float)
                    g=Polygon(q[:,:2]).buffer(0)
                    if not g.is_empty: bl.append(g)
    BAR=unary_union(bl) if (bl and os.environ.get("RL_BAR","1")=="1") else None
    m=[np.array(o["poly"],float)[:,:2].mean(0) for o in S0["objects"] if o.get("category")=="marking" and len(o.get("poly") or [])>=3]
    MK=np.array(m) if m else None
    TUNNEL=sum(1 for o in S0["objects"] if o.get("category")=="ceiling")>50
    pp=os.path.join(os.path.dirname(os.path.dirname(S0["frames"][0]["image"])),"points.npz")
    if os.path.exists(pp): PTS=np.load(pp)["P"]
    V2.main();post(inp,out);print(LOG)
