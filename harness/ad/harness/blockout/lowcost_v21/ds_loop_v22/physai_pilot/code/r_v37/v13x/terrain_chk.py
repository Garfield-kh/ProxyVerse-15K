#!/usr/bin/env python3
"""terrain_chk.py --key K --in scene.json [--out json] [--png p] (R_v37 v13x terrain slope check; read-only)
Evidence: GT LiDAR points.npz (moving objects removed). Per 2 m cell the 10th percentile of point heights is the "LiDAR ground" (reaches the ground at wall feet, under parked vehicles and shrubs); trusted only with >= 5 points in the cell.
Scene ground: height of terrain/ground/road/sidewalk/curb triangles at the cell center (highest of several layers in the same cell).
Not judged: within 1 m of the dilated road polys (protected zone, constraint B); > 60 m from the trajectory; cells without scene ground.
Reported: residual = LiDAR ground - scene ground.
  missing slope (missing): connected cells with residual > TH (1.0 m) covering >= 100 m^2;
  fake bump (bump): connected cells with residual < -TH covering >= 100 m^2 (scene above LiDAR ground; only judged where LiDAR has ground points).
  Cells with slope > 35 deg are marked steep (to be re-checked, not dropped directly as wall / vehicle)."""
import argparse,json,os,math
import numpy as np,cv2
from scipy import ndimage as ndi
E_=lambda k,d:float(os.environ.get(k,d))
G=2.0; TH=E_("TC_TH",1.0); AMIN=E_("TC_AMIN",100.); NPT=int(E_("TC_NPT",5)); RTJ=E_("TC_RTJ",60.)
P0=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
GND=("terrain","ground","road","sidewalk","curb","grass","dirt")
def scene_ground(S,lo,shape,res):
    Z=np.full(shape,np.nan,np.float32); H,W=shape
    yy,xx=np.mgrid[0:H,0:W]; cx=lo[0]+(xx+.5)*res; cy=lo[1]+(yy+.5)*res
    for o in S["objects"]:
        if str(o.get("category")).lower() not in GND or not o.get("poly") or len(o["poly"])<3: continue
        q=np.asarray(o["poly"],float)
        if q.shape[1]<3: continue
        for k in range(1,len(q)-1):
            t=q[[0,k,k+1]]; px=(t[:,:2]-lo)/res
            x0,x1=int(max(math.floor(px[:,0].min()),0)),int(min(math.ceil(px[:,0].max()),W-1)); y0,y1=int(max(math.floor(px[:,1].min()),0)),int(min(math.ceil(px[:,1].max()),H-1))
            if x1<x0 or y1<y0: continue
            X=cx[y0:y1+1,x0:x1+1]; Y=cy[y0:y1+1,x0:x1+1]
            (ax,ay,az),(bx,by,bz),(qx,qy,qz)=t; den=(by-qy)*(ax-qx)+(qx-bx)*(ay-qy)
            if abs(den)<1e-9: continue
            l1=((by-qy)*(X-qx)+(qx-bx)*(Y-qy))/den; l2=((qy-ay)*(X-qx)+(ax-qx)*(Y-qy))/den; l3=1-l1-l2
            ins=(l1>=-1e-6)&(l2>=-1e-6)&(l3>=-1e-6)
            if not ins.any(): continue
            z=l1*az+l2*bz+l3*qz; sub=Z[y0:y1+1,x0:x1+1]; m=ins&(np.isnan(sub)|(z>sub)); sub[m]=z[m]
    return Z
def analyze(S,key):
    MAT=f"{P0}/_staging/{key}/materials"; Pt=np.load(f"{MAT}/points.npz")["P"].astype(np.float64)
    tj=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])
    lo=np.minimum(tj[:,:2].min(0),Pt[:,:2].min(0))-2; hi=np.maximum(tj[:,:2].max(0),Pt[:,:2].max(0))+2
    W,H=int((hi[0]-lo[0])/G)+1,int((hi[1]-lo[1])/G)+1
    ij=np.floor((Pt[:,:2]-lo)/G).astype(np.int64); lin=ij[:,1]*W+ij[:,0]
    o=np.lexsort((Pt[:,2],lin)); lin_s=lin[o]; z_s=Pt[o,2]; st=np.r_[0,np.flatnonzero(np.diff(lin_s))+1]; cnt=np.diff(np.r_[st,len(lin_s)])
    p10=z_s[st+(cnt*.1).astype(int)]; Lg=np.full(H*W,np.nan); Ln=np.zeros(H*W,int); Lg[lin_s[st]]=p10; Ln[lin_s[st]]=cnt
    # trusted ground cells (constraint B): >= NPT points within p10+0.3 m; in-cell point height p50-p10 < 1.0 m (not cells hitting only crowns / vehicle roofs);
    # cells where photo semantic points (points_static_sem) are mostly building/wall/fence/pole/vehicle -> not trusted; nothing judged within 1 m of dilated scene building/wall footprints
    near_lo=np.zeros(H*W,int); p50=np.full(H*W,np.nan)
    p50[lin_s[st]]=z_s[st+(cnt*.5).astype(int)]
    zb=np.repeat(p10,cnt); np.add.at(near_lo,lin_s,(z_s<=zb+.3).astype(int))
    Lg=Lg.reshape(H,W); Ln=near_lo.reshape(H,W); spread=(p50.reshape(H,W)-Lg)
    trust=(Ln>=NPT)&(spread<1.0)
    sp_=f"{MAT}/points_static_sem.npz"
    if os.path.exists(sp_):
        B=np.load(sp_); q=np.floor((B["xyz"][:,:2]-lo)/G).astype(int); okq=(q[:,0]>=0)&(q[:,0]<W)&(q[:,1]>=0)&(q[:,1]<H); q=q[okq]; sm=B["sem"][okq]
        tot=np.zeros((H,W)); bad=np.zeros((H,W)); np.add.at(tot,(q[:,1],q[:,0]),1); np.add.at(bad,(q[:,1],q[:,0]),np.isin(sm,(2,3,4,5,6,7,13,14,15,16,17,18)).astype(float))
        trust&=~((tot>=3)&(bad>.5*tot))
    STR=("building","wall","house","garage","shed","shelter","canopy","station","store","bridge","deck","tunnel")
    bm=np.zeros((H*4,W*4),np.uint8)
    for ob in S["objects"]:
        c_=str(ob.get("category")).lower()
        if not any(k in c_ for k in STR): continue
        if ob.get("poly") and len(ob["poly"])>=3: cv2.fillPoly(bm,[np.round((np.asarray(ob["poly"],float)[:,:2]-lo)/(G/4)).astype(np.int32)],1)
        for b in (ob.get("boxes") or []):
            try:
                c=np.asarray(b["center"],float); sz=np.asarray(b["size"],float); R_=np.asarray(b["R"],float)[:2,:2] if "R" in b else np.array([[math.cos(float(b.get("yaw",0))),-math.sin(float(b.get("yaw",0)))],[math.sin(float(b.get("yaw",0))),math.cos(float(b.get("yaw",0)))]])
                cor=(R_@(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*sz[:2]/2).T).T+c[:2]; cv2.fillPoly(bm,[np.round((cor-lo)/(G/4)).astype(np.int32)],1)
            except Exception: pass
    bm=cv2.dilate(bm,np.ones((3,3),np.uint8)); bm=cv2.resize(bm,(W,H),interpolation=cv2.INTER_AREA)>0
    trust&=~bm; Lg[~trust]=np.nan
    Zs=scene_ground(S,lo,(H,W),G)
    # protected zone: road polys dilated by 1 m
    road=np.zeros((H*4,W*4),np.uint8)
    for ob in S["objects"]:
        if str(ob.get("category")).lower()=="road" and ob.get("poly") and len(ob["poly"])>=3:
            cv2.fillPoly(road,[np.round((np.asarray(ob["poly"],float)[:,:2]-lo)/(G/4)).astype(np.int32)],1)
    road=cv2.dilate(road,np.ones((3,3),np.uint8)); road=cv2.resize(road,(W,H),interpolation=cv2.INTER_AREA)>0
    tm=np.zeros((H,W),np.uint8)
    for p,q in zip(tj[:-1],tj[1:]): cv2.line(tm,tuple(np.floor((p[:2]-lo)/G).astype(int)),tuple(np.floor((q[:2]-lo)/G).astype(int)),1,1)
    near=cv2.dilate(tm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(2*RTJ/G)+1,)*2))>0
    res=Lg-Zs; ok=np.isfinite(res)&~road&near
    gy,gx=np.gradient(np.where(np.isfinite(Lg),Lg,np.nanmedian(Lg)),G); steep=np.degrees(np.arctan(np.hypot(gx,gy)))>35
    out=dict(key=key,cells=int(ok.sum()),missing=[],bump=[])
    for nm,m in (("missing",ok&(res>TH)),("bump",ok&(res<-TH))):
        lab,n=ndi.label(m,np.ones((3,3))); out["lab_"+nm]=lab
        for li in range(1,n+1):
            cm=lab==li; area=cm.sum()*G*G
            if area<AMIN: continue
            yy,xx=np.nonzero(cm); c=(np.c_[xx.mean(),yy.mean()]+.5)*G+lo
            d=np.linalg.norm(tj[:,:2]-c,axis=1); fi=int(d.argmin())
            out[nm].append(dict(label=li,area=round(area),res_med=round(float(np.median(res[cm])),2),res_max=round(float(np.abs(res[cm]).max()),2),
                                steep_frac=round(float(steep[cm].mean()),2),c=[round(float(c[0][0]),1),round(float(c[0][1]),1)],
                                dist=round(float(d.min()),1),near_frame=fi,t=round(float(S["frames"][fi].get("t",fi/10)),1)))
    out["n_missing"]=len(out["missing"]); out["a_missing"]=sum(r["area"] for r in out["missing"]); out["n_bump"]=len(out["bump"]); out["a_bump"]=sum(r["area"] for r in out["bump"])
    return out,dict(lo=lo,H=H,W=W,Lg=Lg,Zs=Zs,res=res,ok=ok,road=road,steep=steep,tm=tm)
def main():
    a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",default=""); a.add_argument("--png",default=""); x=a.parse_args()
    S=json.load(open(x.i)); out,A=analyze(S,x.key); lo,H,W,res,ok,road,tm=A["lo"],A["H"],A["W"],A["res"],A["ok"],A["road"],A["tm"]
    s=json.dumps({k:v for k,v in out.items() if not k.startswith("lab_")})
    if x.out: open(x.out,"w").write(s)
    print("TC",x.key,dict(cells=out["cells"],missing=(out["n_missing"],out["a_missing"]),bump=(out["n_bump"],out["a_bump"])))
    if x.png:
        v=np.zeros((H,W,3),np.uint8); r=np.nan_to_num(res)
        v[ok]=(80,80,80); v[ok&(r>TH)]=(0,0,255); v[ok&(r<-TH)]=(255,128,0); v[road]=(0,90,0); v[tm>0]=(255,255,255)
        cv2.imwrite(x.png,cv2.resize(v[::-1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
if __name__=="__main__": main()
