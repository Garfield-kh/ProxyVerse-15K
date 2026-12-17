#!/usr/bin/env python3
"""cw_zebra.py --key K --in scene.json --bev BEV.npz --out DIR [--detect-only] (R_v37 v13x crosswalks v3)
Evidence = the top-down photo white-frequency map from cw_photo_bev.py (0.1 m cells; height from GT LiDAR road points). Never reads gold scenes, does not use the segment name.
Constraint: generate only when grouped repeating stripes are seen; with insufficient evidence report the miss, never fill with a template.
Detection: 12 directions; smoothed 1.5 m along the stripe direction; across stripes a windowed Fourier transform (window = 4 periods) measures the stripe amplitude A for periods .8-1.8 m.
  A cell is striped if A >= ATH, observation coverage in the window >= .9, mean white frequency in the window .15-.85. Striped cells form blobs (same direction); a blob must have:
  lateral span >= NMIN periods, length along the stripes >= 1.5 m, area >= 3 m^2.
Generation: stripes laid out by the measured period and phase inside the blob, width = period x measured duty cycle (limited to .3-.8 m), length = blob span along the stripes (limited to 2-8 m);
  on the LiDAR road + 1.2 cm, category crosswalk, provenance=photo_stripes. Existing small crosswalk squares inside the blob are deleted, outside untouched."""
import argparse,json,os,math
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
E_=lambda k,d:float(os.environ.get(k,d))
R=.1; NANG=int(E_("CZ_NANG",12)); BL=E_("CZ_BL",1.5); ATH=E_("CZ_ATH",.25); NMIN=E_("CZ_NMIN",4); PERS=np.arange(E_("CZ_PMIN",.7),E_("CZ_PMAX",1.4)+.01,.1); GAPMAX=E_("CZ_GAP",.2); RINGMAX=E_("CZ_RING",.2)
LMIN,LMAX=E_("CZ_LMIN",2.),E_("CZ_LMAX",5.); AMIN=E_("CZ_AMIN",3.); BMIN=E_("CZ_BMIN",1.5)
P0=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
def frac_map(B):
    hit=B["hit"].astype(np.float32); obs=B["obs"].astype(np.float32)
    seen=(obs>=3).astype(np.float32); f=np.where(obs>=3,hit/np.maximum(obs,1),0).astype(np.float32); return f,seen
def detect(f,seen):
    ys,xs=np.nonzero(seen)
    if len(ys)==0: return [],None
    y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; f=f[y0:y1,x0:x1]; seen=seen[y0:y1,x0:x1]; h,w=f.shape
    D=int(math.ceil(math.hypot(h,w)))+2; c=np.array([w/2,h/2]); best=None
    aa,bb=np.meshgrid(np.arange(D)-D/2,np.arange(D)-D/2)   # columns = a (lateral, period direction), rows = b (along the stripes)
    out=[]
    for ai in range(NANG):
        th=math.pi*ai/NANG; d=np.array([math.cos(th),math.sin(th)]); n=np.array([-math.sin(th),math.cos(th)])
        mx=(c[0]+aa*n[0]+bb*d[0]).astype(np.float32); my=(c[1]+aa*n[1]+bb*d[1]).astype(np.float32)
        F=cv2.remap(f,mx,my,cv2.INTER_LINEAR,borderValue=0); Sv=cv2.remap(seen,mx,my,cv2.INTER_NEAREST,borderValue=0)
        k=max(int(BL/R),1); F=cv2.blur(F,(1,k)); Sv=cv2.blur(Sv,(1,k))
        Abest=np.zeros_like(F); Pbest=np.zeros_like(F); Phb=np.zeros_like(F); Mb=np.zeros_like(F)
        for p in PERS:
            L=int(round(NMIN*p/R)); t=np.arange(L)-(L-1)/2; win=np.hanning(L).astype(np.float32); sw=win.sum()
            kc=(win*np.cos(2*np.pi*t*R/p)).astype(np.float32)[None]; ks=(win*np.sin(2*np.pi*t*R/p)).astype(np.float32)[None]
            Cr=cv2.filter2D(F,-1,kc,borderType=cv2.BORDER_CONSTANT); Ci=cv2.filter2D(F,-1,ks,borderType=cv2.BORDER_CONSTANT)
            A=2*np.sqrt(Cr**2+Ci**2)/sw; Mm=cv2.filter2D(F,-1,win[None]/sw,borderType=cv2.BORDER_CONSTANT); Sm=cv2.filter2D(Sv,-1,win[None]/sw,borderType=cv2.BORDER_CONSTANT)
            ok=(Sm>=.9)&(Mm>=.15)&(Mm<=.85); A=np.where(ok,A,0)
            u=A>Abest; Abest[u]=A[u]; Pbest[u]=p; Phb[u]=np.arctan2(Ci,Cr)[u]; Mb[u]=Mm[u]
        m=Abest>=ATH
        lab,nl=ndi.label(m)
        for li,sl in enumerate(ndi.find_objects(lab),1):
            if sl is None: continue
            cm=lab[sl]==li; area=cm.sum()*R*R
            if area<AMIN: continue
            bi,ai_=np.nonzero(cm); a_=ai_+sl[1].start-D/2; b_=bi+sl[0].start-D/2
            pp=float(np.median(Pbest[sl][cm])); duty=float(np.clip(np.median(Mb[sl][cm]),.3,.7))
            aspan=a_.max()-a_.min(); bspan=b_.max()-b_.min()
            # lateral (a) span: striped cells only cover the window center, the real stripe area = span + one window length
            awid=aspan*R+NMIN*pp*.5
            if awid/pp<NMIN or bspan*R<BMIN: continue
            # phase: stripe centers along a inside the blob (peaks of the raw white frequency averaged along b)
            prof=np.zeros(int(aspan)+int(NMIN*pp/R)+3); cnt=np.zeros_like(prof); a0=a_.min()-int(NMIN*pp/R/2)
            amin_,amax_=int(a0),int(a0)+len(prof)
            sub=F[int(b_.min()+D/2):int(b_.max()+D/2)+1, max(int(amin_+D/2),0):int(amax_+D/2)]
            pr=sub.mean(0) if sub.size else np.zeros(1)
            xs_=(np.arange(len(pr))+max(int(amin_+D/2),0)-D/2)*R
            phase=math.atan2((pr*np.sin(2*np.pi*xs_/pp)).sum(),(pr*np.cos(2*np.pi*xs_/pp)).sum())
            k0=math.ceil((xs_.min()+.2)/pp - phase/(2*np.pi)); k1=math.floor((xs_.max()-.2)/pp - phase/(2*np.pi))
            cen=[(k+phase/(2*np.pi))*pp for k in range(k0,k1+1)]
            # keep only stripes with high enough white frequency at the center (evidence checked stripe by stripe)
            # also add period positions between strong stripes (>= CZ_CEN) with white frequency >= CZ_CEN2 (row averaging lowers the middle of the blob; 4b64d6e9 kept only 5 of 10 stripes)
            # consecutive period positions (white frequency >= CZ_CEN2) form runs; take the run with the most strong stripes (>= CZ_CEN); no gaps inside a run
            v_=[float(np.interp(q,xs_,pr)) for q in cen]; runs=[];cur=[]
            # every period position needs visible evidence (that stripe's center column observed on >= 50% of rows inside the blob); occlusion / no projection cannot be filled as a stripe
            rows_=slice(int(b_.min()+D/2),int(b_.max()+D/2)+1)
            sv_=[float(Sv[rows_,min(max(int(q/R+D/2),0),D-1)].mean()) for q in cen]
            for q,vv,ss_ in zip(cen,v_,sv_):
                if vv>=E_("CZ_CEN2",.2) and ss_>=.5: cur.append((q,vv))
                else:
                    if cur: runs.append(cur)
                    cur=[]
            if cur: runs.append(cur)
            runs=[r for r in runs if sum(vv>=E_("CZ_CEN",.35) for _,vv in r)>0]
            cen=[q for q,_ in max(runs,key=lambda r:(sum(vv>=E_("CZ_CEN",.35) for _,vv in r),len(r)))] if runs else []
            if len(cen)<NMIN: continue
            # contrast (snow / all-white areas do not count): dark between stripes and dark beyond 2 m on both sides of the stripe area
            gap=np.median([np.interp(q+pp/2,xs_,pr) for q in cen[:-1]])
            if gap>GAPMAX: continue
            a_lo,a_hi=int(min(cen)/R+D/2),int(max(cen)/R+D/2); rows=slice(int(b_.min()+D/2),int(b_.max()+D/2)+1)
            ring=np.r_[F[rows,max(a_lo-int(4/R),0):max(a_lo-int(2/R),0)].ravel(),F[rows,a_hi+int(2/R):a_hi+int(4/R)].ravel()]
            rs_=np.r_[Sv[rows,max(a_lo-int(4/R),0):max(a_lo-int(2/R),0)].ravel(),Sv[rows,a_hi+int(2/R):a_hi+int(4/R)].ravel()]
            ring=ring[rs_>.5]
            if ring.size>20 and float(ring.mean())>RINGMAX: continue
            # stripes must have two ends (snow ruts and long solid lines continue along the road; not crosswalks): blob length along the stripes <= 12 m and dark at the stripe centers 1.5-4 m beyond both ends
            if bspan*R>E_("CZ_BMAX",12.): continue
            cols=[int(q/R+D/2) for q in cen]; ends=[]
            for r0,r1 in ((int(b_.min()+D/2-4/R),int(b_.min()+D/2-1.5/R)),(int(b_.max()+D/2+1.5/R),int(b_.max()+D/2+4/R))):
                r0,r1=max(r0,0),min(r1,D)
                if r1<=r0: continue
                vv=F[r0:r1][:,cols]; ss=Sv[r0:r1][:,cols]
                if (ss>.5).sum()>=5: ends.append(float(vv[ss>.5].mean()))
            if ends and max(ends)>E_("CZ_END",.3): continue
            bm=(b_.min()+b_.max())/2*R; L_=float(np.clip(bspan*R+BL,LMIN,LMAX))
            toW=lambda A_,B_:(c[0]+A_/R*n[0]+B_/R*d[0]+x0, c[1]+A_/R*n[1]+B_/R*d[1]+y0)   # -> cell coordinates
            out.append(dict(th=math.degrees(th),per=round(pp,2),duty=round(duty,2),A=round(float(Abest[sl][cm].mean()),3),n=len(cen),cen=cen,b0=bm-L_/2,b1=bm+L_/2,
                            n_=n.tolist(),d_=d.tolist(),c=c.tolist(),x0=int(x0),y0=int(y0),area=round(area,1)))
    return out
def nms(Z):
    """Same blob in different directions: dedup by coverage overlap, keep the one with larger amplitude x area"""
    from shapely.geometry import Polygon
    # overlap above 20% of the smaller blob: direction difference <= 5 deg and period difference <= 15% means the same blob (keep the stronger); otherwise a conflict, the weaker is not generated (no two stripe sets on top of each other)
    keep=[]
    for z in sorted(Z,key=lambda z:-z["A"]*z["area"]):
        ok=True
        for k in keep:
            if z["poly"].intersects(k["poly"]) and z["poly"].intersection(k["poly"]).area>=.2*min(z["poly"].area,k["poly"].area): ok=False;break
        if ok: keep.append(z)
    return keep
def main():
    a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--bev",required=True); a.add_argument("--out",required=True); a.add_argument("--detect-only",action="store_true"); x=a.parse_args()
    from shapely.geometry import Polygon
    S=json.load(open(x.i)); B=np.load(x.bev); lo=B["lo"].astype(float); f,seen=frac_map(B); os.makedirs(x.out,exist_ok=True)
    Z=detect(f,seen) if f.size>1 else []
    sw_=lambda z:float(np.clip(z["per"]*z["duty"],.3,.8))
    for z in Z:
        n=np.array(z["n_"]); d=np.array(z["d_"]); c=np.array(z["c"]); org=c+np.array([z["x0"],z["y0"]])
        g=lambda A_,B_:(org+(A_/R)*n+(B_/R)*d)*R+lo
        a0,a1=min(z["cen"])-sw_(z)/2,max(z["cen"])+sw_(z)/2
        z["poly_xy"]=[g(a0,z["b0"]).tolist(),g(a1,z["b0"]).tolist(),g(a1,z["b1"]).tolist(),g(a0,z["b1"]).tolist()]
        z["poly"]=Polygon(z["poly_xy"])
        z["stripes"]=[[g(q-sw_(z)/2,z["b0"]).tolist(),g(q+sw_(z)/2,z["b0"]).tolist(),g(q+sw_(z)/2,z["b1"]).tolist(),g(q-sw_(z)/2,z["b1"]).tolist()] for q in z["cen"]]
    # crosswalk stripes are parallel to the traffic direction: drop blobs whose stripe long axis is > 25 deg from the nearest trajectory direction (the 30 deg blob in 4b64d6e9 had wrongly oriented stripes)
    C2W=np.array([np.asarray(f["c2w"],float) for f in S["frames"]]); XT=C2W[:,:2,3]; HT=C2W[:,:2,2]; HT=HT/np.maximum(np.linalg.norm(HT,axis=1,keepdims=True),1e-6)
    Z2=[]
    for z in Z:
        cc=np.asarray(z["poly_xy"]).mean(0); i=int(np.argmin(np.linalg.norm(XT-cc,axis=1))); d=np.asarray(z["d_"])
        ang=math.degrees(math.acos(min(1.,abs(float(d@HT[i])))))
        if ang<=E_("CZ_DANG",25.): Z2.append(z)
        else: print("CZ_DROP_DIR",x.key,round(ang,1))
    Z=nms(Z2)
    json.dump([dict({k:v for k,v in z.items() if k not in("poly","poly_xy","stripes")},poly=z["poly_xy"],stripes=z["stripes"]) for z in Z],open(x.out+"/zones.json","w"))
    info=[(round(z["th"]),z["n"],z["per"],round(z["A"],2),z["area"]) for z in Z]
    if x.detect_only: print("CZ_DET",x.key,dict(zones=len(Z),info=info)); return
    MAT=f"{P0}/_staging/{x.key}/materials"; G=np.load(f"{MAT}/points_static_sem.npz"); G=G["xyz"][np.isin(G["sem"],(0,1))].astype(float)
    RV=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3])
    TL=cKDTree(G[:,:2]) if len(G)>=1000 else None; TR=cKDTree(RV[:,:2])
    def zat(q):
        q=np.asarray(q)
        d_,i_=TR.query(q,k=4); w=1/np.maximum(d_,.2); zp=(w*RV[i_,2]).sum(1)/w.sum(1)
        if TL is None: return zp
        d2,i2=TL.query(q,k=8,distance_upper_bound=1.5); ok=np.isfinite(d2).sum(1)>=3; i2=np.where(np.isfinite(d2),i2,0)
        zl=np.nanmedian(np.where(np.isfinite(d2),G[i2,2],np.nan),axis=1); return np.where(ok,np.maximum(zl,zp),zp)   # take the higher of LiDAR road and scene road so stripes are not covered by the road surface
    add=[];ZP=[];SKIP=[]
    from shapely.ops import unary_union as _uu
    _rp=[Polygon(np.asarray(o["poly"],float)[:,:2]).buffer(0) for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3]
    RU=_uu(_rp) if _rp else None
    for zi,z in enumerate(Z):
        ZP.append(z["poly"].buffer(.7))
        for k,q in enumerate(z["stripes"]):
            q=np.asarray(q); zz=zat(q)+.03
            if RU is not None and not RU.contains(Polygon(q[:,:2]).centroid): SKIP.append(f"{zi}:{k}:offroad"); continue   # stripes whose center is not inside a road polygon (on the sidewalk) are not generated
            if TL is not None:   # skip stripes where LiDAR road and scene road differ by > 0.2 m (so road reconstruction errors do not become floating markings)
                d2,i2=TL.query(q,k=8,distance_upper_bound=1.5); okk=np.isfinite(d2).sum(1)>=3; i2=np.where(np.isfinite(d2),i2,0)
                zl=np.nanmedian(np.where(np.isfinite(d2),G[i2,2],np.nan),axis=1); d_,i_=TR.query(q,k=4); w=1/np.maximum(d_,.2); zp=(w*RV[i_,2]).sum(1)/w.sum(1)
                if (okk&(np.abs(zl-zp)>.2)).any(): SKIP.append(f"{zi}:{k}"); continue
            add.append(dict(id=f"cw_ph_{zi:02d}_{k:02d}",category="crosswalk",kind="stuff",thickness=.01,poly=[[round(float(p[0]),3),round(float(p[1]),3),round(float(t),4)] for p,t in zip(q,zz)],
                            provenance=dict(module="cw_zebra_v13x",geometry="observed",source="photo_stripes+lidar_ground",zone=zi,per=z["per"],amp=z["A"])))
    from shapely.ops import unary_union
    U=unary_union(ZP) if ZP else Polygon(); drop=set()
    for o in S["objects"]:
        if str(o.get("category")).lower()=="crosswalk" and o.get("poly") and len(o["poly"])>=3:
            pc=Polygon(np.asarray(o["poly"],float)[:,:2]).buffer(0).representative_point()
            if U.contains(pc): drop.add(o.get("id"))
    S["objects"]=[o for o in S["objects"] if o.get("id") not in drop]+add
    json.dump(S,open(x.out+"/scene.json","w"))
    print("CZ",x.key,dict(zones=len(Z),stripes=len(add),drop_old=len(drop),skip_height=len(SKIP),info=info))
if __name__=="__main__": main()
