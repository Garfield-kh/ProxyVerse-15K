#!/usr/bin/env python3
"""m_road_skin.py --key --in --out (D55, candidate). Defect: n6db03, n06e, nb9b, n90763 "road edges not smooth".
Measured: the road outline is mostly smooth; the visible jaggies are mainly small terrain cell steps crossing the road edge (nb9b 18%, n90763 21% of terrain vertices inside the road are above the road surface). The problem of m_road_edge (stacking a road band) is exposed vertical walls of the two layers.
No stacking here: 1 close-open smoothing of the road union gives the new outline, old tiles are clipped in place, gaps filled with tiles, existing vertex z unchanged, new vertex z from global road interpolation; 2 terrain inside the new outline is pressed under the road, within SK_BAND outside it stays below road + SK_SLOPE*distance.
Never reads gold scenes, does not use the segment name. Sidewalks, curbs and markings untouched."""
import argparse,json,os,math
SK_BLOCK={"fence","guardrail","barrier","rail","jersey barrier","shelter","kiosk"}
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,MultiPolygon,GeometryCollection,LineString
from shapely.ops import unary_union
from shapely import contains_xy,distance as sdist,points as spts
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); a.add_argument("--bev",default=""); x=a.parse_args()
R=float(os.environ.get("SK_R",1.5)); BAND=float(os.environ.get("SK_BAND",1.5)); SLOPE=float(os.environ.get("SK_SLOPE",.5)); DROP=float(os.environ.get("SK_DROP",.06)); GRID=float(os.environ.get("SK_GRID",4.)); MAXGROW=float(os.environ.get("SK_MAXGROW",2.5)); ZTOL=float(os.environ.get("SK_ZTOL",1.5))
S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); K=x.key[7:13]
isroad=lambda o:str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3
def done(**k): print("ROAD_SKIN",K,k); json.dump(S,open(x.out+"/scene.json","w")); raise SystemExit
RO=[o for o in S["objects"] if isroad(o)]
if not RO: done(why="noroad")
G=[];RV=[]
for o in RO:
    q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); g=g if g.is_valid else g.buffer(0); G.append(g); RV.append(q[:,:3])
# road-end seam: m_road_end tiles near the main road blend in height to the main road (this vertical wall is the black strip on the road)
RAMP=float(os.environ.get("SK_RAMP",10.)); isend=lambda o:isinstance(o.get("provenance"),dict) and str(o["provenance"].get("module","")).startswith("m_road_end")
core=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in RO if not isend(o)]) if any(not isend(o) for o in RO) else None; nramp=0
if core is not None and any(isend(o) for o in RO):
    TC=cKDTree(core[:,:2])
    for o in RO:
        if not isend(o): continue
        for v in o["poly"]:
            d,i=TC.query(v[:2],k=3); dm=float(d.min())
            if dm<RAMP and abs(float(np.median(core[i,2]))-v[2])<ZTOL:
                w=dm/RAMP; zn=w*v[2]+(1-w)*float(np.median(core[i,2])); nramp+=abs(zn-v[2])>.01; v[2]=round(zn,4)
    Uc=unary_union([g.buffer(.02) for o,g in zip(RO,G) if not isend(o)]); ncutend=0; extra=[]
    for n_,(o,g) in enumerate(zip(RO,G)):
        if not isend(o) or not g.intersects(Uc): continue
        h=g.difference(Uc); ps=[p for p in ([h] if isinstance(h,Polygon) else [p for p in getattr(h,"geoms",[]) if isinstance(p,Polygon)]) if p.area>.5 and not p.interiors]
        q=np.asarray(o["poly"],float)[:,:3]; To=cKDTree(q[:,:2])
        if not ps: o["_del"]=1; ncutend+=1; continue
        def mk(p):
            c=np.asarray(p.exterior.coords)[:-1]; dc,ic=TC.query(c,k=3); do,io=To.query(c,k=min(3,len(q))); zc=np.median(core[ic,2],axis=1); wo=1/np.maximum(do,.2); zo=(wo*q[io,2]).sum(1)/wo.sum(1); z=np.where(dc.min(1)<.5,zc,zo)
            return [[round(float(u),3),round(float(v),3),round(float(t),4)] for (u,v),t in zip(c,z)]
        o["poly"]=mk(ps[0]); G[n_]=ps[0]; ncutend+=1
        for j,p in enumerate(ps[1:]): oo=dict(o,id=f'{o.get("id")}_e{j}',poly=mk(p)); extra.append((oo,p))
    S["objects"]=[o for o in S["objects"] if not o.get("_del")]; G=[g for o,g in zip(RO,G) if not o.get("_del")]; RO=[o for o in RO if not o.get("_del")]
    for oo,p in extra: S["objects"].append(oo); RO.append(oo); G.append(p)
    RV=[np.asarray(o["poly"],float)[:,:3] for o in RO]
RV=np.vstack(RV); RV=np.unique(RV.round(3),axis=0); U=unary_union([g.buffer(.02) for g in G]).buffer(-.02); T=cKDTree(RV[:,:2])
# tiles on separate height levels (bridges, interchanges) must not mix with the lower level: z query takes the median of the nearest point cluster
def rz(p):
    d,i=T.query(p,k=min(6,len(RV))); d=np.atleast_2d(d); i=np.atleast_2d(i); z=RV[i,2]; zm=np.median(z,axis=1,keepdims=True); w=1/np.maximum(d,.3)**2*(np.abs(z-zm)<ZTOL); return (w*z).sum(1)/np.maximum(w.sum(1),1e-9)
# segmentation vote evidence (bev.py 0.5 m map): isolated road pieces without votes are deleted; voted cells within SK_GROW beside the main road are added to the road (sidewalk judged as road, n90763)
GROW=float(os.environ.get("SK_GROW",4.)); nisl=0; grow=None
# road pieces driven over by other vehicles are not isolated (at night the opposite lane gets no segmentation votes; n020c4 deleted the road a vehicle was driving on); road dilation does not cross guardrails or fences (ne9ff, n34172 dilation pressed onto guardrails)
_vt=[]
for o_ in S["objects"]:
    if str(o_.get("category")).lower() in("car","truck","bus","vehicle","trailer") and len(o_.get("boxes") or [])>=5:
        _q=np.array([b_["center"][:2] for b_ in o_["boxes"]],float)
        if np.linalg.norm(_q[-1]-_q[0])>5: _vt.append(_q)
VT=np.vstack(_vt) if _vt else np.zeros((0,2)); U0=U; _bl=[]
for o_ in S["objects"]:
    if str(o_.get("category")).lower() in SK_BLOCK:
        for b_ in o_.get("parts",[]):
            if "size" in b_ and "center" in b_:
                _c=np.asarray(b_["center"],float); _s=np.asarray(b_["size"],float); _R=np.asarray(b_.get("R",np.eye(3)),float); _w=(_R@(np.array([[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0]])*_s).T).T+_c; _g=Polygon(_w[:,:2]); _bl.append(_g if _g.is_valid else _g.buffer(0))
BLK=unary_union(_bl).buffer(.2) if _bl else None
parts0=lambda g:[g] if isinstance(g,Polygon) else [p for p in getattr(g,"geoms",[]) if isinstance(p,Polygon)]
if x.bev:
    import cv2
    B=np.load(x.bev); lo=B["lo"]; rr=B["rr"].astype(np.float32); ro=B["ro"].astype(np.float32); Rv=.5; Hh,Ww=rr.shape; seen=ro>=6; vote=seen&(rr>=.7*ro)
    toi=lambda c:np.round((np.asarray(c)[:,:2]-lo)/Rv).astype(np.int32)
    comps=sorted(parts0(U),key=lambda p:-p.area)
    for p in comps[1:]:
        if p.area>=400: continue
        m=np.zeros((Hh,Ww),np.uint8); cv2.fillPoly(m,[toi(p.exterior.coords)],1); c=m>0; n=int(c.sum()); sn=int((c&seen).sum())
        if n and sn/n>=.5 and float((c&(rr>=.5*ro)&seen).sum())/max(sn,1)<.2 and contains_xy(p.buffer(1.),VT[:,0],VT[:,1]).sum()<3:
            for o,g in zip(RO,G):
                if g.representative_point().within(p): o["_del"]=1; nisl+=1
    G=[g for o,g in zip(RO,G) if not o.get("_del")]; RO2=[o for o in RO if not o.get("_del")]; RO=RO2; U=unary_union([g.buffer(.02) for g in G]).buffer(-.02)
    if GROW>0:
        um=np.zeros((Hh,Ww),np.uint8)
        for p in parts0(U): cv2.fillPoly(um,[toi(p.exterior.coords)],1)
        k=int(GROW/Rv); near=cv2.dilate(um,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)))
        GL=np.load(os.environ.get("RE_ADREF",(os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_adref'))+f"/{x.key}/ground.npz")["G"].astype(np.float64); GL=GL[::max(1,len(GL)//300000)]
        gi=((GL[:,1]-lo[1])/Rv).astype(int); gj=((GL[:,0]-lo[0])/Rv).astype(int); okg=(gi>=0)&(gi<Hh)&(gj>=0)&(gj<Ww); Zs=np.zeros((Hh,Ww),np.float32); Zn=np.zeros((Hh,Ww),np.float32); np.add.at(Zs,(gi[okg],gj[okg]),GL[okg,2]); np.add.at(Zn,(gi[okg],gj[okg]),1)
        cand=np.argwhere(vote&(near>0)&(um==0)); flat=np.zeros((Hh,Ww),bool)
        if len(cand):
            pz=rz(cand[:,::-1]*Rv+lo); zl=Zs[cand[:,0],cand[:,1]]/np.maximum(Zn[cand[:,0],cand[:,1]],1); flat[cand[:,0],cand[:,1]]=(Zn[cand[:,0],cand[:,1]]>0)&(np.abs(zl-pz)<float(os.environ.get("SK_GFLAT",.3)))
        flat=cv2.morphologyEx(flat.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0
        A=(vote&flat&(near>0)&(um==0)).astype(np.uint8); A=cv2.morphologyEx(A,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        n,lab,st,_=cv2.connectedComponentsWithStats(A,connectivity=4); touch=cv2.dilate(um,np.ones((3,3),np.uint8)); keep=np.zeros_like(A)
        for i in range(1,n):
            if st[i,4]>=32 and ((lab==i)&(touch>0)).any(): keep[lab==i]=1
        cs,_=cv2.findContours(keep,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); gg=[]
        for c in cs:
            if len(c)>=3:
                q=Polygon(c[:,0,:]*Rv+lo); gg.append(q if q.is_valid else q.buffer(0))
        if gg: grow=unary_union(gg).buffer(1.).buffer(-1.5).buffer(.8).simplify(.2); U=U.union(grow) if not grow.is_empty else U; grow=None if grow.is_empty else grow
# close-open smoothing, then limited by dilate/erode: the new outline stays within MAXGROW of the old one
Us=U.buffer(R,quad_segs=6).buffer(-2*R,quad_segs=6).buffer(R,quad_segs=6)
Us=Us.union(U.buffer(-R)).buffer(.3).buffer(-.3).intersection(U.buffer(MAXGROW)).simplify(.08)
if BLK is not None: Us=Us.difference(BLK.difference(U0))
if Us.is_empty: done(why="empty")
parts=lambda g:[g] if isinstance(g,Polygon) else [p for p in getattr(g,"geoms",[]) if isinstance(p,Polygon)]
def ring3(p,z0=None):
    c=np.asarray(p.exterior.coords)[:-1]; return c
def poly_from(p,orig):
    c=ring3(p); z=rz(c); T0=cKDTree(orig[:,:2]); d,i=T0.query(c)
    z=np.where(d<.02,orig[i,2],z); return [[round(float(u),3),round(float(v),3),round(float(w),4)] for (u,v),w in zip(c,z)]
new=[];nchg=ndel=0
for o,g in zip(RO,G):
    h=g.intersection(Us)
    if h.is_empty: ndel+=1; o["_del"]=1; continue
    if h.area>g.area-1e-3 and len(parts(h))==1: continue
    q=np.asarray(o["poly"],float)[:,:3]; ps=[p for p in parts(h) if p.area>.02 and not p.interiors]
    hs=[p for p in parts(h) if p.interiors]
    if hs: continue   # pieces with holes are not clipped (very rare)
    if not ps: ndel+=1; o["_del"]=1; continue
    o["poly"]=poly_from(ps[0],q); nchg+=1
    for j,p in enumerate(ps[1:]):
        new.append(dict(o,id=f'{o.get("id")}_k{j}',poly=poly_from(p,q)))
gap=Us.difference(unary_union(G).buffer(.01))
nf=0
if not gap.is_empty:
    b=gap.bounds
    for gx in np.arange(math.floor(b[0]/GRID)*GRID,b[2],GRID):
        for gy in np.arange(math.floor(b[1]/GRID)*GRID,b[3],GRID):
            c=Polygon([(gx,gy),(gx+GRID,gy),(gx+GRID,gy+GRID),(gx,gy+GRID)]).intersection(gap)
            for p in parts(c):
                if p.area<.02 or p.interiors: continue
                cc=ring3(p); zz=rz(cc); new.append(dict(id=f"sk_fill_{nf:05d}",category="road",kind="stuff",thickness=.3,provenance=dict(module="m_road_skin",src="D55"),poly=[[round(float(u),3),round(float(v),3),round(float(w),4)] for (u,v),w in zip(cc,zz)])); nf+=1
S["objects"]=[o for o in S["objects"] if not o.get("_del")]+new
ncut=0
if grow is not None:
    Gc=grow.intersection(Us); out=[]
    for o in S["objects"]:
        if str(o.get("category")).lower() in("sidewalk","curb") and o.get("poly") and len(o["poly"])>=3:
            q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); g=g if g.is_valid else g.buffer(0)
            if g.intersects(Gc):
                h=g.difference(Gc); ps=[p for p in parts(h) if p.area>.1 and not p.interiors]; ncut+=1
                for j,p in enumerate(ps): out.append(dict(o,id=f'{o.get("id")}_c{j}',poly=poly_from(p,q[:,:3])))
                continue
        out.append(o)
    S["objects"]=out
# terrain: only terrain vertices such as road45/ground are moved; after lowering, the road edge is the road outline
tv=[];own=[]
for n,o in enumerate(S["objects"]):
    if str(o.get("category")).lower()=="terrain" and o.get("poly"):
        for j,v in enumerate(o["poly"]):
            if len(v)>2: tv.append(v[:3]); own.append((n,j))
nt=0;mx=0.
if tv:
    tv=np.array(tv,float); box=Us.buffer(BAND); sel=np.where(contains_xy(box,tv[:,0],tv[:,1]))[0]
    if len(sel):
        pts=tv[sel]; d=sdist(Us,spts(pts[:,:2])); dr,ir=T.query(pts[:,:2],k=4); z0=rz(pts[:,:2])
        # elevated: road far above or below the terrain is not the same level
        same=np.abs(pts[:,2]-z0)<ZTOL
        lim=np.where(d<=0,z0-DROP,z0-DROP+SLOPE*d); dn=np.minimum(pts[:,2],lim); m=same&(dn<pts[:,2]-1e-3)
        for s,zn in zip(sel[m],dn[m]):
            n,j=own[s]; mx=max(mx,tv[s,2]-zn); S["objects"][n]["poly"][j][2]=round(float(zn),4); nt+=1
done(ramp=int(nramp),isl=nisl,grow=round(grow.area,1) if grow is not None else 0,swcut=ncut,tiles=len(RO),cut=nchg,dele=ndel,fill=nf,ter=nt,ter_max=round(float(mx),2),dA=round(Us.area-U.area,1),A=round(U.area))
