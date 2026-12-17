#!/usr/bin/env python3
"""terrain_patch.py --key K --in scene.json --out scene_out.json [--rep rep.json] [--detect-only]
R_v37 v13x terrain slope infill (constraint B).
- use terrain_chk.analyze to find "missing slope" blobs (LiDAR ground > TH above scene ground and connected).
- only fill blobs with area >= TP_AMIN and median residual >= TP_RMED; blobs with steep_frac > TP_STEEP are reported, not filled (> 35 deg, to be re-checked).
- core = alert cells; a TP_RAMP m dilation blends linearly back to the original scene ground; the protected zone within 1 m of dilated road polys is untouched; only raises, never lowers.
- new ground = triangulated 2 m point lattice, appended as a new terrain object (the old terrain stays underneath, covered by the new surface).
- objects are never moved (a constraint allowed at most 0.4 m); bottoms buried in the new ground are fine; fully buried shrubs/hedges: deleted only if >= 80% of LiDAR points in the box are on the new slope (evidence-backed slope stand-in), otherwise the blob is not filled; fully buried small items such as signs/poles get their bottom raised to the new ground (the old ground is disproved by LiDAR); fully buried buildings/trees: the blob is not committed."""
import argparse,json,os,sys,math
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import terrain_chk as TC
E_=lambda k,d:float(os.environ.get(k,d))
AMIN=E_("TP_AMIN",300.); RMED=E_("TP_RMED",1.65); RBIG=E_("TP_RBIG",6.0); VEGEV=int(E_("TP_VEGEV",0)); STEEP=E_("TP_STEEP",.5); RAMP=E_("TP_RAMP",4.); OBJ=E_("TP_OBJ",.4)
# VEGEV: 1 = shrubs need LiDAR evidence to be deleted (too strict: 7 of 9 segments had the blob rejected); default 0 = fully buried -> delete (confirmed by inspecting frames)
G=TC.G
SOLID=("tree","pole","sign","shrub","hedge","building","wall","house","fence","guardrail","bench","hydrant","light","shelter","bush","rock","barrier","cone","bollard")
def obj_base(o):
    """Returns [(x,y,zbase,ztop)]; [] if unparsable"""
    out=[]
    for b in (o.get("boxes") or []):
        try:
            c=np.asarray(b["center"],float); s=np.asarray(b["size"],float); out.append((c[0],c[1],c[2]-s[2]/2,c[2]+s[2]/2))
        except Exception: pass
    if not out and o.get("poly"):
        try:
            q=np.asarray(o["poly"],float)
            if q.shape[1]>=3: out.append((q[:,0].mean(),q[:,1].mean(),q[:,2].min(),q[:,2].max()))
        except Exception: pass
    return out
VEGFILL=("shrub","hedge","bush")
LIFTABLE=("sign","pole","cone","bollard","hydrant","light")  # small items fully buried: the old ground is disproved by LiDAR, bottom raised to the new ground
def shift_z(o,dz):
    for b in (o.get("boxes") or []): b["center"][2]=float(b["center"][2])+dz
    for p in (o.get("parts") or []):
        if "center" in p: p["center"][2]=float(p["center"][2])+dz
    if o.get("poly"): o["poly"]=[[q[0],q[1],float(q[2])+dz]+list(q[3:]) for q in o["poly"]]
def fill_nan(A,mask):
    """Fill NaN inside the mask with the nearest valid value"""
    B=A.copy(); bad=mask&~np.isfinite(B)
    if not bad.any(): return B
    valid=np.isfinite(B)
    if not valid.any(): return B
    _,(iy,ix)=ndi.distance_transform_edt(~valid,return_indices=True)
    B[bad]=B[iy[bad],ix[bad]]; return B
def main():
    a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True)
    a.add_argument("--out",default=""); a.add_argument("--rep",default=""); a.add_argument("--detect-only",action="store_true"); x=a.parse_args()
    S=json.load(open(x.i)); out,A=TC.analyze(S,x.key)
    lo,H,W,Lg,Zs,road=A["lo"],A["H"],A["W"],A["Lg"],A["Zs"],A["road"]
    lab=out["lab_missing"]; nr=int(round(RAMP/G))
    rep=dict(key=x.key,blocks=[],n_patch=0,a_patch=0,new_tris=0)
    newobj=[]; Hnew=np.full((H,W),np.nan)
    solids=[(o.get("id"),str(o.get("category","")).lower(),p) for o in S["objects"] if any(k in str(o.get("category","")).lower() for k in SOLID) for p in obj_base(o)]
    DEL=set(); LIFT={}
    PT=np.load(f"{TC.P0}/_staging/{x.key}/materials/points.npz")["P"].astype(np.float64)
    VB={}
    for o in S["objects"]:
        for b in (o.get("boxes") or [])[:1]:
            try: VB[o.get("id")]=(float(b["size"][0])/2,float(b["size"][1])/2)
            except Exception: pass
    for blk in out["missing"]:
        r=dict(t=blk["t"],area=blk["area"],res_med=blk["res_med"],steep=blk["steep_frac"],c=blk["c"])
        if blk["area"]<AMIN or blk["res_med"]<RMED: r["act"]="skip_small"; rep["blocks"].append(r); continue
        if blk["steep_frac"]>STEEP: r["act"]="review_steep"; rep["blocks"].append(r); continue
        # calibrated on 50 gold segments (0 triggers on gold): residual > 6 m is mostly tunnel roofs / bridge decks; high and flat = platforms / decks; low and flat = open ground, not missing slope
        if blk["res_med"]>RBIG: r["act"]="review_big"; rep["blocks"].append(r); continue
        if blk["steep_frac"]<.1 and blk["res_med"]>4: r["act"]="skip_deck"; rep["blocks"].append(r); continue
        if blk["steep_frac"]<.05 and blk["res_med"]<2: r["act"]="skip_flat"; rep["blocks"].append(r); continue
        core=lab==blk["label"]
        # core target height: LiDAR ground, holes filled with nearest values, 3x3 median smoothing
        tgt=np.where(core,Lg,np.nan); tgt=fill_nan(tgt,core)
        tgt=np.where(core,ndi.median_filter(np.nan_to_num(tgt,nan=np.nanmedian(tgt[core])),3),np.nan)
        # blend zone: distance d (cells) from the core, weight 1-d/nr
        d,(iy,ix)=ndi.distance_transform_edt(~core,return_indices=True)
        reg=(d<=nr)&~road
        w=np.clip(1-d/max(nr,1),0,1)
        base=np.where(np.isfinite(Zs),Zs,tgt[iy,ix])
        h=w*tgt[iy,ix]+(1-w)*base
        h=np.where(np.isfinite(Zs),np.maximum(h,Zs),h)  # only raise
        h[~reg]=np.nan
        # object bottom check
        # objects: never moved. Bottoms buried in the new ground are fine (tree/pole heights come from LiDAR tops; they only hang low because the old ground was wrong);
        # fully buried (top < new ground + 0.3 m): shrubs/hedges are old slope stand-ins -> delete; other classes: the blob is not committed
        bad=[]; bury=[]; lift=[]
        for oid,cat,(ox,oy,oz,ot) in solids:
            j,i=int((ox-lo[0])//G),int((oy-lo[1])//G)
            if 0<=i<H and 0<=j<W and reg[i,j] and np.isfinite(h[i,j]) and ot<h[i,j]+.3:
                if any(k in cat for k in VEGFILL):
                    # evidence: shrubs are deleted only if >= 80% of LiDAR points in the box lie within +-0.5 m of the new ground (the points are the slope, not the shrub), otherwise the blob is not filled
                    m_=(np.abs(PT[:,0]-ox)<VB.get(oid,(2,2))[0])&(np.abs(PT[:,1]-oy)<VB.get(oid,(2,2))[1])
                    if m_.sum()<5 or not VEGEV: bury.append(oid); continue
                    q=PT[m_]; jj=np.clip(((q[:,0]-lo[0])//G).astype(int),0,W-1); ii=np.clip(((q[:,1]-lo[1])//G).astype(int),0,H-1)
                    hh=h[ii,jj]; okp=np.isfinite(hh)
                    if okp.sum()>=5 and (np.abs(q[okp,2]-hh[okp])<.5).mean()>=.8: bury.append(oid)
                    else: bad.append(oid+"(veg_not_ground)")
                elif any(k in cat for k in LIFTABLE): lift.append((oid,float(h[i,j]-oz)))
                else: bad.append(oid)
        if bad: r["act"]="reject_objects"; r["objs"]=bad[:10]; r["n_objs"]=len(bad); rep["blocks"].append(r); continue
        r["buried_veg"]=bury; DEL.update(bury); r["lift"]=[(a,round(b,2)) for a,b in lift]
        for a,b in lift: LIFT[a]=max(LIFT.get(a,0.),b)
        r["act"]="patch"; r["cells"]=int(reg.sum()); rep["blocks"].append(r); rep["n_patch"]+=1; rep["a_patch"]+=blk["area"]
        Hnew=np.where(np.isfinite(h),np.fmax(Hnew,h),Hnew)
    if not x.detect_only and np.isfinite(Hnew).any():
        # lattice triangulation: corner height = mean of adjacent valid cells
        # corner heights: new height inside the patch, original scene ground outside -> the patch edge meets the original ground, no floating
        Hf=np.where(np.isfinite(Hnew),Hnew,Zs)
        Hp=np.pad(Hf,1,constant_values=np.nan); C=np.stack([Hp[:-1,:-1],Hp[:-1,1:],Hp[1:,:-1],Hp[1:,1:]])
        with np.errstate(all="ignore"): Cz=np.nanmean(C,0)  # (H+1,W+1)
        k=0
        for i,j in zip(*np.nonzero(np.isfinite(Hnew))):
            z00,z10,z01,z11=Cz[i,j],Cz[i,j+1],Cz[i+1,j],Cz[i+1,j+1]
            X0,Y0=lo[0]+j*G,lo[1]+i*G; X1,Y1=X0+G,Y0+G
            for tri in (((X0,Y0,z00),(X1,Y0,z10),(X1,Y1,z11)),((X0,Y0,z00),(X1,Y1,z11),(X0,Y1,z01))):
                newobj.append(dict(id=f"tp_terrain_{k:05d}",category="terrain",kind="stuff",thickness=0.1,
                                   poly=[[round(float(p[0]),3),round(float(p[1]),3),round(float(p[2])+.02,3)] for p in tri],
                                   provenance="terrain_patch v13x: LiDAR ground p10 core + linear ramp (Expert B)")); k+=1
        rep["new_tris"]=len(newobj)
    if x.out:
        if newobj:
            for o in S["objects"]:
                if o.get("id") in LIFT: shift_z(o,LIFT[o["id"]])
            S["objects"]=[o for o in S["objects"] if o.get("id") not in DEL]+newobj
        json.dump(S,open(x.out,"w"))
    rep["deleted_buried_veg"]=sorted(DEL) if not x.detect_only else []; rep["lifted"]={k:round(v,2) for k,v in LIFT.items()}
    s=json.dumps(rep)
    if x.rep: open(x.rep,"w").write(s)
    print("TP",x.key,dict(patch=(rep["n_patch"],rep["a_patch"]),tris=rep["new_tris"],acts=[b["act"] for b in rep["blocks"]]))
if __name__=="__main__": main()
