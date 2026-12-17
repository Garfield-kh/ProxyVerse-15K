

import argparse,json,os,sys
import numpy as np,cv2
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,LineString,MultiPoint,Point
from shapely.ops import unary_union
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import b48_evlib as E
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); a.add_argument("--dry",action="store_true"); x=a.parse_args()
CELL=float(os.environ.get("BF_CELL",.5)); COR=float(os.environ.get("BF_COR",8)); FLAT=float(os.environ.get("BF_FLAT",.6)); AMIN=float(os.environ.get("BF_AMIN",22)); ZLO,ZHI=3.2,14.; LLO,LHI=.5,2.6
PP=E.PP; S=json.load(open(x.i)); k=x.key
z=np.load(f"{PP}/a6/pts/{k}.npz"); X=z["X"].astype(np.float64); Lb=z["L"]
cam=np.array([np.array(f["c2w"],float)[:3,3] for f in S["frames"]])
keep=~np.isin(Lb,[8,10]+list(range(11,19))); X=X[keep]; Lb=Lb[keep]
G=np.load(f"{E.AD}/{k}/ground.npz")["G"].astype(np.float64); G=G[::max(1,len(G)//200000)]; T=cKDTree(G[:,:2])

Tc=cKDTree(cam[:,:2]); dc,_=Tc.query(X[:,:2],k=1,workers=2); m=dc<60; X=X[m]; Lb=Lb[m]
dd,ii=T.query(X[:,:2],k=1,workers=2); ag=np.where(dd<5,X[:,2]-G[ii,2],np.nan)
x0,y0=X[:,:2].min(0)-2; nx,ny=(((X[:,:2].max(0)+2)-[x0,y0])/CELL).astype(int)+1
ix=((X[:,0]-x0)/CELL).astype(int); iy=((X[:,1]-y0)/CELL).astype(int)
hi=(ag>=ZLO)&(ag<=ZHI); lo=(ag>=LLO)&(ag<=LHI)
Hc=np.zeros((ny,nx),np.int32); Lc=np.zeros((ny,nx),np.int32); np.add.at(Hc,(iy[hi],ix[hi]),1); np.add.at(Lc,(iy[lo],ix[lo]),1)
Sz=np.zeros((ny,nx)); Szz=np.zeros((ny,nx)); zh=X[hi,2]; np.add.at(Sz,(iy[hi],ix[hi]),zh); np.add.at(Szz,(iy[hi],ix[hi]),zh*zh)
with np.errstate(divide="ignore",invalid="ignore"): sd=np.sqrt(np.maximum(Szz/np.maximum(Hc,1)-(Sz/np.maximum(Hc,1))**2,0))

d_=np.load(f"{E.AD}/{k}/lidar_rays.npz"); RX=d_["X"].astype(np.float64); RO=d_["O"].astype(np.float64)[d_["fi"]]; ms=(RX[:,0]>x0)&(RX[:,0]<x0+nx*CELL)&(RX[:,1]>y0)&(RX[:,1]<y0+ny*CELL); RX=RX[ms]; RO=RO[ms]
gi=((G[:,0]-x0)/CELL).astype(int); gj=((G[:,1]-y0)/CELL).astype(int); gm=(gi>=0)&(gi<nx)&(gj>=0)&(gj<ny); GZ=np.full((ny,nx),np.nan); o_=np.argsort(-G[gm,2]); GZ[gj[gm][o_],gi[gm][o_]]=G[gm,2][o_]
from scipy.ndimage import distance_transform_edt as DT
_,(jj,ii_)=DT(np.isnan(GZ),return_indices=True); GZ=GZ[jj,ii_]
F=np.zeros((ny,nx),np.int32); Lr=np.linalg.norm(RX-RO,axis=1)
for t in np.arange(.05,.98,.04):
    q_=RO+(RX-RO)*t; a_=((q_[:,0]-x0)/CELL).astype(int); b_=((q_[:,1]-y0)/CELL).astype(int); ok=(a_>=0)&(a_<nx)&(b_>=0)&(b_<ny); a_,b_,zq=a_[ok],b_[ok],q_[ok,2]; h_=zq-GZ[b_,a_]; w_=(h_>=.5)&(h_<=2.6); np.add.at(F,(b_[w_],a_[w_]),1)
el=((Hc>=2)&(Lc<=.15*Hc)&(sd<=float(os.environ.get("BF_SD",.8)))&(F>=float(os.environ.get("BF_F",20)))).astype(np.uint8)
el=cv2.morphologyEx(el,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); el=cv2.morphologyEx(el,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
n,lab,st,_=cv2.connectedComponentsWithStats(el,connectivity=8)
Zm={};
order=np.argsort(iy[hi]*nx+ix[hi]);
bridges=[]; rej=[]; EV_=E.Ev(k); DENS=float(os.environ.get("BF_DENS",50))
hidx=np.nonzero(hi)[0]; hix=ix[hi]; hiy=iy[hi]; Mz=Sz/np.maximum(Hc,1)
def cand(msk,c,sub=False):
    A=int(msk.sum())*CELL*CELL
    if A<AMIN: return
    cs,_=cv2.findContours(msk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cn=max(cs,key=cv2.contourArea)
    ap=cv2.approxPolyDP(cn,2.5,True)[:,0,:].astype(float); W=ap*CELL+[x0,y0]+CELL/2
    if len(W)<3: return
    pg=Polygon(W); pg=pg if pg.is_valid else pg.buffer(0)
    if pg.geom_type!="Polygon" or pg.area<AMIN: return
    dcam=np.array([pg.distance(Point(p)) for p in cam[::3,:2]]).min()
    q=X[hidx[msk[hiy,hix]>0]]
    if len(q)<50: return
    A_=np.c_[q[:,:2]-q[:,:2].mean(0),np.ones(len(q))]; w=np.ones(len(q),bool)
    for _ in range(4):
        co,*_r=np.linalg.lstsq(A_[w],q[w,2],rcond=None); r=q[:,2]-A_@co; w=np.abs(r)<max(1.,np.percentile(np.abs(r),70))
    res=float((np.abs(r)<.8).mean()); mq=np.array(pg.minimum_rotated_rectangle.exterior.coords); e1=np.linalg.norm(mq[1]-mq[0]); e2=np.linalg.norm(mq[2]-mq[1]); sp=float(max(e1,e2)); wd=float(min(e1,e2))
    info=dict(c=int(c),sub=sub,A=round(pg.area,1),span=round(sp,1),wid=round(wd,1),res=round(res,2),dcam=round(float(dcam),1),n=len(q),zm=round(float(np.median(q[:,2])),1),cen=[round(v,1) for v in pg.centroid.coords[0]],dens=round(len(q)/pg.area),free=round(float((F[msk>0]>=20).mean()),2))
    if res<FLAT and not sub:
        zc=Mz[msk>0]; hh,ed=np.histogram(zc,bins=np.arange(zc.min()-.5,zc.max()+1,.5)); md=ed[int(np.argmax(hh))]+.25
        m2=(msk>0)&(np.abs(Mz-md)<=1.2); m2=cv2.morphologyEx(m2.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))&msk; m2=cv2.morphologyEx(m2,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        n3,l3,_s,_c=cv2.connectedComponentsWithStats(m2,connectivity=8)
        for j in range(1,n3): cand((l3==j).astype(np.uint8),c,True)
        rej.append(info); return
    if dcam>COR or res<FLAT or sp<8 or sp>90 or wd>.75*sp+12 or info["zm"]-float(np.median(G[T.query(q[:200,:2],k=1)[1],2]))<3.2 or info["dens"]<DENS: rej.append(info); return
    gx_,gy_=np.meshgrid(np.arange(pg.bounds[0],pg.bounds[2],1.),np.arange(pg.bounds[1],pg.bounds[3],1.)); Pp=np.c_[gx_.ravel(),gy_.ravel()]; Pp=Pp[[pg.contains(Point(p)) for p in Pp]]
    if len(Pp)<8: return
    Zp=co[0]*(Pp[:,0]-q[:,0].mean())+co[1]*(Pp[:,1]-q[:,1].mean())+co[2]; sg=EV_.seg(np.c_[Pp,Zp]); info.update(ev=sg["ev"],veg=sg["veg"],sky=sg["sky"],see=sg["see"])
    under=dcam<=2 and info["dens"]>=100
    if (sg["veg"]>=(.65 if under else .4)) or sg["ev"]<(.15 if under else .25): rej.append(info); return
    bridges.append((pg,co,q[:,:2].mean(0),info))
for c in range(1,n): cand((lab==c).astype(np.uint8),c)
def grow(b):

    pg,co,mu,info=b
    if info["wid"]>5.5: return b
    mq=np.array(pg.minimum_rotated_rectangle.exterior.coords)[:4]; e1=mq[1]-mq[0]; e2=mq[2]-mq[1]; ax=e1 if np.linalg.norm(e1)>=np.linalg.norm(e2) else e2; pr=e2 if np.linalg.norm(e1)>=np.linalg.norm(e2) else e1; wd=np.linalg.norm(pr); L=np.linalg.norm(ax); ax=ax/L; pr=pr/wd; ctr=mq.mean(0); lim=[-L/2,L/2]
    def has(t):
        c=ctr+ax*t; ok=0
        for u in np.arange(-wd/2,wd/2+.1,.5):
            p=c+pr*u; a_,b_=int((p[0]-x0)/CELL),int((p[1]-y0)/CELL)
            if 0<=a_<nx and 0<=b_<ny and Hc[b_,a_]>=1 and abs(Mz[b_,a_]-(co[0]*(p[0]-mu[0])+co[1]*(p[1]-mu[1])+co[2]))<1.2: ok+=1
        return ok>=1
    for sgn,idx in ((1,1),(-1,0)):
        t=lim[idx]
        while abs(t)<45:
            if any(has(t+sgn*s_) for s_ in np.arange(.5,3.1,.5)): t+=sgn*.5
            else: break
        lim[idx]=t
    if lim[1]-lim[0]>L+1:
        Q=[ctr+ax*lim[0]+pr*wd/2,ctr+ax*lim[1]+pr*wd/2,ctr+ax*lim[1]-pr*wd/2,ctr+ax*lim[0]-pr*wd/2]; info["grown"]=round(float(lim[1]-lim[0]),1); pg=Polygon(Q)
    return (pg,co,mu,info)
bridges=[grow(b) for b in bridges]
if x.dry:
    v=np.zeros((ny,nx,3),np.uint8); v[...,1]=np.clip(Hc*8,0,255); v[...,2]=(el*255); cv2.imwrite(f"/tmp/b48bf_{k[7:13]}.png",v[::-1])
print("BRIDGE_FIT",k[7:13],"n",len(bridges),[b[3] for b in bridges],"rej",rej[:6])
if x.dry: raise SystemExit
os.makedirs(x.out,exist_ok=True)
if not bridges: raise SystemExit
ev=EV_
def zat(b,p): pg,co,mu,_=b; return float(co[0]*(p[0]-mu[0])+co[1]*(p[1]-mu[1])+co[2])
BU=unary_union([b[0] for b in bridges]); BB=BU.buffer(2.5); new=[]; rmlog=[]; rm={}
dropobj=set()
for o in S["objects"]:
    cat=str(o.get("category")); oid=str(o["id"])
    if o.get("kind")=="dynamic": continue
    if "rail" in oid and ("deck" in oid or "bridge" in oid) and cat in ("fence","guardrail","railing","building","beam","bridge","canopy"):
        ps=[np.array(p["center"][:2]) for p in (o.get("parts") or []) if "center" in p]
        if ps and BB.contains(MultiPoint(ps).centroid): dropobj.add(oid); rmlog.append((oid,"rail")); continue
    if cat not in ("building","wall","bridge","beam"): continue
    for fld,i,c,e,R in E.units(o):
        up=int(np.argmax(np.abs(R[2]))); C8=np.array([[p,q_,g] for p in(-1,1) for q_ in(-1,1) for g in(-1,1)])*e@R.T+c; fp=MultiPoint(C8[:,:2]).convex_hull
        if fp.area<.5: continue
        ov=fp.intersection(BU).area/fp.area; dd2,ii2=T.query(c[:2],k=1); zb=float(C8[:,2].min()-G[ii2,2])
        ps,hit=ev.rays(c,e,R); pf=ps/max(ps+hit,1)
        thin=float(2*e.min())<.1
        if (thin and zb>=1.5 and fp.intersects(BB)) or (ov>=.15 and zb>=2) or (fp.intersects(BB) and pf>=.5 and ps+hit>=50) or (ov>=.5 and pf>=.3):
            rm.setdefault(oid,[]).append((fld,i)); rmlog.append((oid,i,round(ov,2),round(zb,1),round(pf,2),round(fp.area)))
ob=[]
for o in S["objects"]:
    oid=str(o["id"])
    if oid in dropobj: continue
    r=rm.get(oid)
    if not r: ob.append(o); continue
    fld=r[0][0]
    if fld=="poly": continue
    idx={i for _,i in r}; L=[p for j,p in enumerate(o[fld]) if j not in idx]
    if L: o[fld]=L; ob.append(E.fixbox(o) if fld=="parts" else o)
GREY=[.55,.55,.56]
def bx(c,s,yaw,role):
    cy,sy=np.cos(yaw),np.sin(yaw); R=[[cy,-sy,0],[sy,cy,0],[0,0,1]]
    return dict(shape="box",center=[float(v) for v in c],size=[float(v) for v in s],R=R,rgb=GREY,role=role)
for bi,b in enumerate(bridges):
    pg,co,mu,info=b; XY=np.array(pg.exterior.coords)[:-1]
    ob.append(dict(id=f"b48_bridge_{bi}_deck",category="canopy",kind="stuff",poly=[[float(p[0]),float(p[1]),zat(b,p)+.2] for p in XY],thickness=.4,provenance=dict(module="m_bridge_fit",**info)))

    bx0,by0,bx1,by1=pg.bounds; gx,gy=np.meshgrid(np.arange(bx0,bx1,1.),np.arange(by0,by1,1.)); P=np.c_[gx.ravel(),gy.ravel()]; P=P[[pg.contains(Point(p)) for p in P]]
    if len(P)<8: continue
    ctr=P.mean(0); w_,V=np.linalg.eigh(np.cov((P-ctr).T)); ax=V[:,1]; pr=V[:,0]; yaw=float(np.arctan2(ax[1],ax[0]))
    t=(P-ctr)@pr; t0,t1=t.min(),t.max(); nr=max(2,int((t1-t0)/2.5)+1); parts=[]
    for f in np.linspace(.02,.98,nr):
        off=t0+f*(t1-t0); l=LineString([ctr+pr*off-ax*400,ctr+pr*off+ax*400]).intersection(pg)
        if l.is_empty: continue
        gs=[l] if l.geom_type=="LineString" else [g for g in l.geoms if g.geom_type=="LineString"]
        for g in gs:
            p0,p1=np.array(g.coords[0]),np.array(g.coords[-1]); Ls=np.linalg.norm(p1-p0)
            if Ls<3: continue
            m_=(p0+p1)/2; parts.append(bx([m_[0],m_[1],zat(b,m_)-.65],[Ls,.3,.9],yaw,"girder"))

    pm=(ag>=LLO)&(ag<=LHI); qq=X[pm];
    if len(qq):
        ins=np.array([False]*len(qq)); bbx=pg.buffer(1.5).bounds; sel=np.nonzero((qq[:,0]>=bbx[0])&(qq[:,0]<=bbx[2])&(qq[:,1]>=bbx[1])&(qq[:,1]<=bbx[3]))[0]
        if len(sel):
            g2=pg.buffer(1.5); sel=sel[[g2.contains(Point(p)) for p in qq[sel[::1],:2]]] if len(sel)<60000 else sel[:0]
            if len(sel):
                im=np.zeros((int((bbx[3]-bbx[1])/.5)+2,int((bbx[2]-bbx[0])/.5)+2),np.int32); np.add.at(im,(((qq[sel,1]-bbx[1])/.5).astype(int),((qq[sel,0]-bbx[0])/.5).astype(int)),1)
                bm=(im>=6).astype(np.uint8); n2,l2,s2,c2=cv2.connectedComponentsWithStats(bm,connectivity=8)
                for j in range(1,n2):
                    if s2[j,cv2.CC_STAT_AREA]<3: continue
                    w2=s2[j,cv2.CC_STAT_WIDTH]*.5; h2=s2[j,cv2.CC_STAT_HEIGHT]*.5; cx=bbx[0]+(s2[j,0]+s2[j,2]/2)*.5; cy=bbx[1]+(s2[j,1]+s2[j,3]/2)*.5
                    if max(w2,h2)>2.5: continue
                    d3,i3=T.query([cx,cy],k=1); gz=float(G[i3,2]); zt=zat(b,[cx,cy])
                    mm=(np.abs(X[:,0]-cx)<=max(w2,.6)/2+.3)&(np.abs(X[:,1]-cy)<=max(h2,.6)/2+.3)&(X[:,2]>gz+2.8)&(X[:,2]<zt-.6)
                    if int(mm.sum())<8: continue
                    parts.append(dict(shape="box",center=[cx,cy,(gz+zt)/2],size=[max(w2,.6),max(h2,.6),zt-gz],R=np.eye(3).tolist(),rgb=GREY,role="pier"))
    if info["wid"]<=5.5:
        ring=pg.buffer(10).difference(pg.buffer(.3)); bb=ring.bounds; sel=np.nonzero((X[:,0]>=bb[0])&(X[:,0]<=bb[2])&(X[:,1]>=bb[1])&(X[:,1]<=bb[3])&(ag>=1.)&(ag<=zat(b,pg.centroid.coords[0])-np.nanmedian(G[T.query(np.array(pg.exterior.coords)[:,:2],k=1)[1],2])+1))[0]
        if len(sel)>=200:
            cm=np.zeros((ny,nx),np.int32); np.add.at(cm,(iy[sel],ix[sel]),1); c2=(cm>=3).astype(np.uint8)&(F>=10).astype(np.uint8); c2=cv2.morphologyEx(c2,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            n4,l4,s4,_c=cv2.connectedComponentsWithStats(c2,connectivity=8)
            for j in range(1,n4):
                if s4[j,cv2.CC_STAT_AREA]*CELL*CELL<6: continue
                cj=l4[iy[sel],ix[sel]]==j; Q=X[sel[cj]]
                if len(Q)<100: continue
                mu2=Q[:,:2].mean(0); w2,V2=np.linalg.eigh(np.cov((Q[:,:2]-mu2).T)); a2=V2[:,1]; tt=(Q[:,:2]-mu2)@a2; ww=(Q[:,:2]-mu2)@V2[:,0]; Ls=float(np.percentile(tt,99)-np.percentile(tt,1)); Ws=float(np.percentile(ww,97)-np.percentile(ww,3))
                if Ls<5 or Ls>16 or Ws>3.5: continue
                pc_=np.polyfit(tt,Q[:,2],1); rs=np.abs(Q[:,2]-np.polyval(pc_,tt)); sl=abs(float(pc_[0]))
                if sl<.25 or sl>.9 or float((rs<.7).mean())<.7: continue
                t0_,t1_=np.percentile(tt,[1,99]); tm=(t0_+t1_)/2; cxy=mu2+a2*tm; zc=float(np.polyval(pc_,tm)); yaw2=float(np.arctan2(a2[1],a2[0])); cy,sy=np.cos(yaw2),np.sin(yaw2); th=float(np.arctan(pc_[0])); Rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]]); Ry=np.array([[np.cos(th),0,-np.sin(th)],[0,1,0],[np.sin(th),0,np.cos(th)]]); Rr=(Rz@Ry).tolist()
                parts.append(dict(shape="box",center=[float(cxy[0]),float(cxy[1]),zc],size=[Ls/np.cos(th),max(Ws,1.4),.3],R=Rr,rgb=GREY,role="stair")); info["stairs"]=info.get("stairs",0)+1
    if parts: ob.append(E.fixbox(dict(id=f"b48_bridge_{bi}_ribs",category="canopy",kind="static",parts=parts,provenance=dict(module="m_bridge_fit"))))
S["objects"]=ob; print("BRIDGE_FIT rm",len(rmlog),rmlog[:20]); json.dump(S,open(x.out+"/scene.json","w")); json.dump(dict(bridges=[b[3] for b in bridges],rm=rmlog),open(x.out+"/bf.json","w"))
