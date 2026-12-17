#!/usr/bin/env python3
"""m_road_edge69.py --key K --in scene.json --out DIR (D69, candidate). Orbit view of n06e: a road stretch suddenly widens, with bulges and sawtooth on the edge ("the road edge needs smoothing").
Root cause: the grow step of m_road_skin2 merges 0.5 m grid blocks by vote map without smoothing along the road.
Fit left and right road edges as a whole: axis = trajectory, then one more pass with the smoothed centreline (l+r)/2 -> l(s), r(s) median 61 m + Gaussian 12 m -> markings, vehicles and ego only widen -> blocks outside the road band are kept as intersections / branches, shallow long bulges are pulled back -> outer outline low-pass.
The outline logic is rewritten from code/lane_lib/m_road_line2.py (code; does not read gold scenes). m_road_line2 recomputes z with regpoly_v2 layer swapping; not used here: old tiles are clipped in place, vertex z kept, cut points take the tile plane, road height unchanged.
Inputs are only the scene and cameras. Segment names are not used. Environment variables RE9_*."""
import argparse,json,math,os,sys
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from scipy.ndimage import median_filter,percentile_filter,gaussian_filter1d,maximum_filter1d as mx,label as nlabel
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely import contains_xy,distance as sdist,points as spts
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0,PP+"/code/road45")
from r45_common import smooth_ref
STG=(os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
F=lambda k,d:float(os.environ.get(k,d))
DS,DD,DMAX,GAP=.5,.25,40.,3.
RR,ISL,MED,SIG,LPS=F("RE9_R",1.5),F("RE9_ISL",60),F("RE9_MED",61),F("RE9_SIG",12),F("RE9_LP",3)
MAXG=F("RE9_MAXG",3);MKD=F("RE9_MKD",4.5);PQ=F("RE9_PQ",15);EG=F("RE9_EG",3);EGF=F("RE9_EGF",3);LMAX=F("RE9_LMAX",1.5);FIT=F("RE9_FIT",0);KEEPD,DEEP,ANG=F("RE9_KEEPD",9),F("RE9_DEEP",6),F("RE9_ANG",25)
BAND,SLOPE,DROP,GRID,ZTOL,TD=1.5,.5,.06,4.,1.5,.03
CAR=("car","vehicle","truck","bus","van","trailer","motorcycle","bicycle")
BLKC=("building","wall","fence","guard","barrier","sidewalk","curb","rail","hedge")
a=argparse.ArgumentParser();a.add_argument("--key",required=True);a.add_argument("--in",dest="i",required=True);a.add_argument("--out",required=True);x=a.parse_args()
S=json.load(open(x.i));os.makedirs(x.out,exist_ok=True);LOG=dict(key=x.key);O=S["objects"]
parts=lambda g:[g] if g.geom_type=="Polygon" else [p for p in getattr(g,"geoms",[]) if p.geom_type=="Polygon"]
cat=lambda o:str(o.get("category")).lower()
def fin(**k):
    LOG.update(k);json.dump(S,open(x.out+"/scene.json","w"));json.dump(LOG,open(x.out+"/edge.json","w"),indent=1);print("ROAD_EDGE69",{q:v for q,v in LOG.items() if q!="rest"});raise SystemExit
def P2(o):
    g=Polygon(np.asarray(o["poly"],float)[:,:2]);return g if g.is_valid else g.buffer(0)
RO=[o for o in O if cat(o)=="road" and len(o.get("poly") or [])>=3]
if not RO: fin(skip="noroad")
G=[P2(o) for o in RO];U=unary_union([g.buffer(.02) for g in G]).buffer(-.02)
if sum(1 for o in O if cat(o)=="ceiling")>50: fin(skip="tunnel")
C=np.array([np.array(f["c2w"])[:3,3] for f in json.load(open(f"{STG}/{x.key}/materials/cameras.json"))["frames"]])
# evidence
vt=[];pk=[]
for o in O:
    if not any(c in cat(o) for c in CAR): continue
    if o.get("boxes"):
        q=np.array([b["center"][:2] for b in o["boxes"]],float)
        if np.linalg.norm(q.max(0)-q.min(0))>=3: vt.append(q)
        else: pk.append(q.mean(0)[None])
    else:
        c=o.get("center") or (o.get("box") or {}).get("center")
        if c: pk.append(np.array(c[:2],float)[None])
VEH=np.vstack(vt) if vt else np.zeros((0,2));PARK=np.vstack(pk) if pk else np.zeros((0,2))
mk=[np.asarray(o["poly"],float)[:,:2] for o in O if cat(o)=="marking" and len(o.get("poly") or [])>=3]
MK=np.vstack(mk) if mk else np.zeros((0,2))
bl=[]
for o in O:
    c=cat(o)
    if not any(k in c for k in BLKC): continue
    if len(o.get("poly") or [])>=3: bl.append(P2(o))
    for p in o.get("parts") or []:
        if "center" in p and "size" in p:
            h=np.array(p["size"],float)/2;Rm=np.array(p.get("R") or np.eye(3),float)
            q=np.array([[-h[0],-h[1],0],[h[0],-h[1],0],[h[0],h[1],0],[-h[0],h[1],0]])@Rm.T+np.array(p["center"],float);g=Polygon(q[:,:2]).buffer(0)
            if not g.is_empty: bl.append(g)
BLK=unary_union(bl) if bl else None
# unroll
dd=np.arange(-DMAX,DMAX+1e-6,DD);c0=int(DMAX/DD)
def runs(I):
    n=I.shape[0];Lf=np.full(n,np.nan);Rf=np.full(n,np.nan);gp=int(GAP/DD)
    for i in range(n):
        nz=np.where(I[i])[0]
        if not len(nz): continue
        j0=int(np.argmin(abs(nz-c0)))
        if abs(nz[j0]-c0)*DD>4: continue
        br=np.where(np.diff(nz)>gp+1)[0];st=np.r_[0,br+1];en=np.r_[br,len(nz)-1];j=np.searchsorted(st,j0,side="right")-1
        Rf[i]=nz[st[j]];Lf[i]=nz[en[j]]
    return (Lf-c0)*DD,(Rf-c0)*DD
def unroll(g,xy,nrm):
    P=xy[:,None,:]+dd[None,:,None]*nrm[:,None,:];return runs(contains_xy(g,P[...,0],P[...,1]))
def lowf(e,sg=0):
    # sg=+1 left, -1 right: bulges mostly protrude outward, so the baseline uses an inner percentile; sg=0 median
    ok=np.isfinite(e);ei=np.interp(np.arange(len(e)),np.where(ok)[0],e[ok]);n=int(MED/DS)|1
    b=median_filter(ei,size=n,mode="nearest") if sg==0 else percentile_filter(ei,50-sg*PQ,size=n,mode="nearest")
    return gaussian_filter1d(b,SIG/DS,mode="nearest")
def normals(xy):
    t=np.gradient(xy,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-6);return np.c_[-t[:,1],t[:,0]]
def prov(o):
    p=o.get("provenance");return str(p.get("module")) if isinstance(p,dict) else ""
def clean(g):
    g=g.buffer(RR).buffer(-2*RR).buffer(RR);gs=sorted(parts(g),key=lambda q:-q.area);return unary_union([q for i,q in enumerate(gs) if i==0 or q.area>=ISL])
U1=clean(U)
# road edges are estimated only from observed road surface: fill grown by skin votes and geometrically extended end tiles are not evidence (growth sources and extensions are not observations)
Gc=[g for o,g in zip(RO,G) if not prov(o).startswith(("m_road_skin","m_road_end"))]
Uc=clean(unary_union([g.buffer(.02) for g in Gc]).buffer(-.02)) if Gc else U1
ref=smooth_ref(C[:,:2],step=DS,sigma_m=15.,extend_m=170.);xy,nrm=ref["xy"],ref["nrm"]
Lf,Rf=unroll(U1,xy,nrm);Le,Ri=unroll(Uc,xy,nrm);ok=np.isfinite(Lf)&np.isfinite(Rf);oc=np.isfinite(Le)&np.isfinite(Ri)
if oc.sum()<40: fin(skip="norows")
# centreline: observed centreline where observed, current road centreline where extended; median suppresses one-sided bulges
mo=(lowf(Le)+lowf(Ri))/2;mf=(lowf(Lf)+lowf(Rf))/2;mid=gaussian_filter1d(np.where(oc,mo,mf),10/DS,mode="nearest");xy=xy+mid[:,None]*nrm;xy=gaussian_filter1d(xy,4/DS,axis=0,mode="nearest");nrm=normals(xy)
Lf,Rf=unroll(U1,xy,nrm);Le,Ri=unroll(Uc,xy,nrm);ok=np.isfinite(Lf)&np.isfinite(Rf);oc=np.isfinite(Le)&np.isfinite(Ri)
Ls,Rs=lowf(Le,1),lowf(Ri,-1);tree=cKDTree(xy);w=int(15/DS)|1
# extensions: width inherited from the nearest 40 m of observations, centreline follows the current road (lowf keeps end values for nan rows); 20 m transition
dcm=cKDTree(C[::3,:2]).query(xy)[0];ci=np.where(oc&(dcm<6))[0];n40=int(40/DS)
if len(ci)<n40: ci=np.where(oc)[0]     # only rows driven by the ego count as width observations: segmented road far ahead tends to be widened (n06e 17 m vs 8 m)
W0=(Ls-Rs)
wa=float(np.median(W0[ci[0]:ci[0]+n40]));wb=float(np.median(W0[ci[-1]-n40:ci[-1]+1]));ext=~oc&ok
midf=(lowf(Lf)+lowf(Rf))/2;Wf=lowf(Lf)-lowf(Rf);Wx=np.minimum(Wf,np.where(np.arange(len(oc))<ci[0],wa,np.where(np.arange(len(oc))>ci[-1],wb,W0)))     # inheritance only narrows, never widens
Lx=midf+Wx/2;Rx=midf-Wx/2;outer=(np.arange(len(oc))<ci[0])|(np.arange(len(oc))>ci[-1])
wgt=gaussian_filter1d(outer.astype(float),10/DS,mode="nearest");Ls=(1-wgt)*Ls+wgt*Lx;Rs=(1-wgt)*Rs+wgt*Rx
MKu=MK[contains_xy(U.buffer(.5),MK[:,0],MK[:,1])] if len(MK) else MK   # only markings on the original road surface; fake lines outside the road do not widen
# Road edge line: on sections with a long continuous line near the curb, the road edge is parallel to the line (gold: road edge and line strictly parallel). gap is median over this section, 15 m transition at the ends.
pc=[]
for o in O:
    if cat(o)=="marking" and len(o.get("poly") or [])>=3:
        q=np.asarray(o["poly"],float)[:,:2]
        if np.linalg.norm(q.max(0)-q.min(0))>=1.2: pc.append(np.r_[q.mean(0),float(prov(o)=="m_lane_fit3")])
pc=np.array(pc) if pc else np.zeros((0,3))
# Photo-verified lines (m_lane_fit3) are strong evidence and can carry the road edge outward (ne9ff line 4 m outside the road surface); old lines are only recognized inside the road surface
if len(pc): pc=pc[contains_xy(U.buffer(.5),pc[:,0],pc[:,1])|((pc[:,2]>0)&(FIT>0))]    # FIT=1 tried: bumps return and fragments appear; default off
pf=pc[:,2].copy() if len(pc) else None;pc=pc[:,:2]
lane_rows=0
if len(pc):
    i_=tree.query(pc)[1];d_=((pc-xy[i_])*nrm[i_]).sum(1);s_=i_*DS;n_=len(xy);o_=np.argsort(s_);T_=[]   # join line pieces into lines: endpoint difference <=.3+.03*gap, gap <=20 m
    for k in o_:
        best=None;bc=1e9
        for t in T_:
            g_=s_[k]-t["s"][-1]
            if g_>20: continue
            e_=abs(d_[k]-t["d"][-1])
            if e_<=.3+.03*g_ and e_<bc: best=t;bc=e_
        if best is None: T_.append(dict(s=[s_[k]],d=[d_[k]],f=[pf[k]]))
        else: best["s"].append(s_[k]);best["d"].append(d_[k]);best["f"].append(pf[k])
    T_=[t for t in T_ if t["s"][-1]-t["s"][0]>=30 and len(t["s"])>=6]
    for E_,sg in ((Ls,1),(Rs,-1)):
        dl=np.full(n_,np.nan);rows=np.arange(n_)*DS
        for t in T_:
            a0,a1=int(t["s"][0]/DS),int(t["s"][-1]/DS)+1;ss,ix=np.unique(t["s"],return_index=True);dv=np.interp(rows[a0:a1],ss,gaussian_filter1d(np.array(t["d"])[ix],2,mode="nearest"))
            near=np.abs(E_[a0:a1]-dv)<=(EGF if np.mean(t["f"])>=.7 else EG);cur=dl[a0:a1];better=near&(~np.isfinite(cur)|((dv-cur)*sg>0));cur[better]=dv[better]
        lab,nl=nlabel(np.isfinite(dl));new_e=E_.copy();wgt=np.zeros(n_)
        for r in range(1,nl+1):
            ix=np.where(lab==r)[0]
            if len(ix)*DS<30: continue
            dr=gaussian_filter1d(median_filter(dl[ix],size=int(11/DS)|1,mode="nearest"),8/DS,mode="nearest");g=max(float(np.median((E_[ix]-dr)*sg)),.4);cand=dr+sg*g
            good=np.abs(cand-E_[ix])<=LMAX;new_e[ix]=np.where(good,cand,E_[ix]);wgt[ix]=good;lane_rows+=int(good.sum())
        wgt=gaussian_filter1d(wgt,5/DS,mode="nearest");wgt=np.clip(wgt*1.5,0,1);E_[:]=(1-wgt)*E_+wgt*new_e
LOG.update(lane_rows=lane_rows,ntrk=len(T_) if len(pc) else 0)
for Pz,pad in ((C[:,:2],2.),(VEH,1.),(MKu,.6)):
    if not len(Pz): continue
    i=tree.query(Pz)[1];d=((Pz-xy[i])*nrm[i]).sum(1);m=(d<=Ls[i]+3)&(d>=Rs[i]-3)
    eA=np.full(len(xy),-1e3);eB=np.full(len(xy),1e3);np.maximum.at(eA,i[m],d[m]+pad);np.minimum.at(eB,i[m],d[m]-pad)
    eA=mx(eA,size=w,mode="nearest");eB=-mx(-eB,size=w,mode="nearest")
    Ls=np.maximum(gaussian_filter1d(np.maximum(Ls,eA),6/DS,mode="nearest"),Ls);Rs=np.minimum(gaussian_filter1d(np.minimum(Rs,eB),6/DS,mode="nearest"),Rs)
def strip(xy,nrm,Ls,Rs,ok):
    idx=np.where(ok)[0];qs=[]
    for p,q in zip(idx[:-1],idx[1:]):
        if q-p>6: continue
        g=Polygon([xy[p]+Ls[p]*nrm[p],xy[q]+Ls[q]*nrm[q],xy[q]+Rs[q]*nrm[q],xy[p]+Rs[p]*nrm[p]]).buffer(0)
        if not g.is_empty: qs.append(g)
    return unary_union(qs).buffer(.1).buffer(-.1) if qs else Polygon()
if os.environ.get("RE9_DBG"): np.savez(x.out+"/dbg.npz",xy=xy,nrm=nrm,Ls=Ls,Rs=Rs,Le=Le,Ri=Ri,Lf=Lf,Rf=Rf,ok=ok,oc=oc)
St=strip(xy,nrm,Ls,Rs,ok)
# blocks outside the road band
rest=U1.difference(St.buffer(.05));core=rest.buffer(-2,join_style="mitre").buffer(2,join_style="mitre");br=[]
for g in parts(core):
    if g.area<60 or g.distance(St)>1.5: continue
    mr=np.array(g.minimum_rotated_rectangle.exterior.coords);p=np.linalg.norm(mr[1]-mr[0]);q=np.linalg.norm(mr[2]-mr[1])
    if max(p,q)<15: continue
    ex=np.array(g.exterior.coords)
    if max(St.distance(Point(v)) for v in ex[::max(1,len(ex)//60)])<DEEP: continue
    ax=(mr[1]-mr[0]) if p>=q else (mr[2]-mr[1]);ax=ax/np.linalg.norm(ax);i=int(tree.query(np.array(g.centroid.coords[0]))[1]);t=np.array([-nrm[i,1],nrm[i,0]])
    if np.degrees(np.arccos(min(1,abs(float(ax@t)))))<ANG and max(p,q)/max(min(p,q),1e-3)>=1.5: continue
    br.append(g)
Bu=unary_union(br).buffer(2.5) if br else Polygon();keep=[];rec=[];dropA=0.
for g in parts(rest):
    if g.is_empty: continue
    why=None;ex=np.array(g.exterior.coords);dep=max(St.distance(Point(v)) for v in ex[::max(1,len(ex)//80)])
    if g.intersection(Bu).area>.3*g.area: why="branch"
    elif len(VEH) and contains_xy(g,VEH[:,0],VEH[:,1]).any() and dep>=KEEPD: why="veh"
    elif len(MKu) and contains_xy(g,MKu[:,0],MKu[:,1]).sum()>=4 and dep>=MKD: why="mark"     # narrow strips along the road always contain markings; shallow ones do not count; widening the road band keeps lines inside
    elif len(PARK) and contains_xy(g,PARK[:,0],PARK[:,1]).sum()>=2: why="park"
    elif g.distance(St)>1.5: why="apart"
    elif dep>=KEEPD: why="deep"
    if why: keep.append(g)
    else: dropA+=g.area
    rec.append((round(g.area),why))
R0=unary_union([St]+keep).buffer(1).buffer(-1)
R0=R0.intersection(U.buffer(MAXG))     # fill gaps only within MAXG
VP=np.vstack([VEH[::2],PARK]) if len(VEH)+len(PARK) else np.zeros((0,2))
if len(VP):     # keep road under moving/parked vehicles (keep this strip even in shallow pack, not the whole block)
    from shapely.geometry import MultiPoint
    sw=MultiPoint(VP).buffer(1.8).intersection(U);R0=unary_union([R0,sw]).buffer(1.5).buffer(-1.5).buffer(0)
if BLK is not None:   # new road must not enter sidewalk, curb, building, wall, or guardrail; clip before low-pass so edges stay smooth
    cut=BLK.buffer(.1).difference(U)
    if not cut.is_empty:
        A0=R0.area;R0=R0.difference(cut).buffer(-.5).buffer(.5).buffer(0);LOG.update(blk_cut=round(A0-R0.area,1))
def ring(c):
    r=Polygon(c).exterior;n=max(8,int(r.length));p=np.array([r.interpolate(i*r.length/n).coords[0][:2] for i in range(n)]);return gaussian_filter1d(p,LPS,axis=0,mode="wrap")
out=[]
for p in parts(R0):
    if p.area<ISL: continue
    q=Polygon(ring(p.exterior.coords),[ring(h.coords) for h in p.interiors if Polygon(h).area>=8]).buffer(0)
    if not q.is_empty: out.append(q)
R=unary_union(out).simplify(.05).buffer(0)
if len(VP): R=unary_union([R,sw]).buffer(.5).buffer(-.5).buffer(0)     # low-pass erodes narrow protection strips; merge once more here
idx=np.where(ok)[0];n8=16
if len(idx)>2*n8:
    m1=np.zeros(len(ok),bool);m1[idx[:n8]]=True;m1[idx[-n8:]]=True;R=unary_union([R,strip(xy,nrm,Ls,Rs,m1)]).buffer(.5).buffer(-.5)
# add back narrow long branches (removed by opening)
D=U.difference(R.buffer(.2));add=[]
for g in parts(D):
    if g.area<30: continue
    c=np.array(g.exterior.coords)[::max(1,len(g.exterior.coords)//60)];dep=max(R.distance(Point(p)) for p in c)
    if dep>=KEEPD and g.area/dep>=1.8: add.append(g)
if add: R=unary_union([R,unary_union(add).buffer(.4).intersection(U.buffer(.4))]).buffer(.3).buffer(-.3).buffer(0)
if BLK is not None:
    cut=BLK.buffer(.05).difference(U.buffer(.02))
    if not cut.is_empty: R=R.difference(cut).buffer(0)
LOG.update(m2_in=round(U.area),m2_out=round(R.area),iou=round(U.intersection(R).area/max(U.union(R).area,1e-6),3),shrink=round(U.difference(R).area),grow=round(R.difference(U).area),drop=round(dropA),nbr=len(br),narrow=len(add),rest=sorted(rec,key=lambda r:-r[0])[:10])
# set on ground: z unchanged
RV=np.unique(np.vstack([np.asarray(o["poly"],float)[:,:3] for o in RO]).round(3),axis=0);T=cKDTree(RV[:,:2])
def rz(p):
    d,i=T.query(p,k=min(6,len(RV)));z=RV[i,2];zm=np.median(z,axis=1,keepdims=True);w_=1/np.maximum(d,.3)**2*(np.abs(z-zm)<ZTOL);return (w_*z).sum(1)/np.maximum(w_.sum(1),1e-9)
def tile_poly(p,q):
    c=np.asarray(p.exterior.coords)[:-1];A=np.c_[q[:,:2],np.ones(len(q))];co=np.linalg.lstsq(A,q[:,2],rcond=None)[0];z=c[:,0]*co[0]+c[:,1]*co[1]+co[2];z=np.clip(z,q[:,2].min(),q[:,2].max())
    try:
        zi=LinearNDInterpolator(q[:,:2],q[:,2])(c);z=np.where(np.isfinite(zi),zi,z)     # triangulate from the original tile; plane is only a fallback
    except Exception: pass
    d,i=cKDTree(q[:,:2]).query(c);z=np.where(d<.02,q[i,2],z);return [[round(float(u),3),round(float(v),3),round(float(t),4)] for (u,v),t in zip(c,z)]
new=[];nchg=ndel=nhole=0;nter=0
def to_ter(o,g,q):   # recovered road becomes terrain at the same height: mostly no ground below (measured 76% empty); deleting exposes holes
    global nter
    for p in parts(g.difference(R)):
        if p.area<.02 or p.interiors: continue
        v=tile_poly(p,q);v=[[a_,b_,round(c_-TD,4)] for a_,b_,c_ in v];new.append(dict(id=f"e69_ter_{nter:05d}",category="terrain",kind="stuff",thickness=float(o.get("thickness") or .3),provenance=dict(module="m_road_edge69",src=str(o.get("id"))),poly=v));nter+=1
for o,g in zip(RO,G):
    h=g.intersection(R)
    if h.is_empty: to_ter(o,g,np.asarray(o["poly"],float)[:,:3]);o["_del"]=1;ndel+=1;continue
    if h.area>g.area-1e-3 and len(parts(h))==1: continue
    if any(p.interiors for p in parts(h)): nhole+=1;continue
    ps=[p for p in parts(h) if p.area>.02]
    q=np.asarray(o["poly"],float)[:,:3];to_ter(o,g,q)
    if not ps: o["_del"]=1;ndel+=1;continue
    o["poly"]=tile_poly(ps[0],q);nchg+=1
    for j,p in enumerate(ps[1:]): new.append(dict(o,id=f'{o.get("id")}_e{j}',poly=tile_poly(p,q)))
gap=R.difference(unary_union(G).buffer(.01));nf=0
if not gap.is_empty:
    b=gap.bounds
    for gx in np.arange(math.floor(b[0]/GRID)*GRID,b[2],GRID):
        for gy in np.arange(math.floor(b[1]/GRID)*GRID,b[3],GRID):
            c=Polygon([(gx,gy),(gx+GRID,gy),(gx+GRID,gy+GRID),(gx,gy+GRID)]).intersection(gap)
            for p in parts(c):
                if p.area<.02 or p.interiors: continue
                cc=np.asarray(p.exterior.coords)[:-1];zz=rz(cc);new.append(dict(id=f"e69_fill_{nf:05d}",category="road",kind="stuff",thickness=.3,provenance=dict(module="m_road_edge69"),poly=[[round(float(u),3),round(float(v),3),round(float(w),4)] for (u,v),w in zip(cc,zz)]));nf+=1
S["objects"]=[o for o in O if not o.get("_del")]+new
tv=[];own=[]
for n,o in enumerate(S["objects"]):
    if cat(o)=="terrain" and o.get("poly"):
        for j,v in enumerate(o["poly"]):
            if len(v)>2: tv.append(v[:3]);own.append((n,j))
nt=0;mxz=0.
if tv:
    tv=np.array(tv,float);gz=R.difference(U.buffer(.05)).buffer(BAND);sel=np.where(contains_xy(gz,tv[:,0],tv[:,1]))[0] if not gz.is_empty else np.zeros(0,int)
    if len(sel):
        pts=tv[sel];d=sdist(R,spts(pts[:,:2]));z0=rz(pts[:,:2]);same=np.abs(pts[:,2]-z0)<ZTOL;lim=np.where(d<=0,z0-DROP,z0-DROP+SLOPE*d);dn=np.minimum(pts[:,2],lim);m=same&(dn<pts[:,2]-1e-3)
        for s,zn in zip(sel[m],dn[m]):
            n,j=own[s];mxz=max(mxz,tv[s,2]-zn);S["objects"][n]["poly"][j][2]=round(float(zn),4);nt+=1
fin(nter=nter,cut=nchg,dele=ndel,hole=nhole,fill=nf,ter=nt,ter_max=round(mxz,2))
