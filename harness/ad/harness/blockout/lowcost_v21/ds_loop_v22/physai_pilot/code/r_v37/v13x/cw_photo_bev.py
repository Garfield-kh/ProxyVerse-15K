#!/usr/bin/env python3
"""cw_photo_bev.py --key K --in scene.json --out bev.npz (R_v37 v13x crosswalks)
white stripe cells in photos -> top-down road "white frequency map" (same format lo/hit/obs as bev.py, 0.1 m cells), for grouped stripe detection in m_crosswalk.py.
Never reads gold scenes, does not use the segment name. Reads only: scene road polys (extent and height), frames_all photos, labels/seg (excluding vehicles / people / occluders).
Per frame: grayscale image; per image row band the 30th percentile of road pixels (seg=road/sidewalk) is the asphalt brightness bg; white = gray >= bg + max(TW, .25*bg).
Road cells (road polys dilated by 2 m, <= 30 m from the trajectory) projected into the camera (3-RMAX m, inside the image, pixel seg road/sidewalk): obs+1, hit+1 if white."""
import argparse,json,os,math
import numpy as np,cv2
from scipy.spatial import cKDTree
R=.1
E_=lambda k,d:float(os.environ.get(k,d))
RMIN,RMAX=E_("CWP_RMIN",3.),E_("CWP_RMAX",22.); TW=E_("CWP_TW",30.); STEP=int(E_("CWP_STEP",1)); TRAJ=E_("CWP_TRAJ",30.)
ROADSEG=(0,1)
def main():
    a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True)
    a.add_argument("--mat",default=""); x=a.parse_args()
    S=json.load(open(x.i)); W,H=S["width"],S["height"]
    P=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
    MAT=x.mat or f"{P}/_staging/{x.key}/materials"
    RV=[];polys=[]
    for o in S["objects"]:
        if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
            q=np.asarray(o["poly"],float); polys.append(q); RV.append(q[:,:3])
    if not RV: np.savez_compressed(x.out,lo=np.zeros(2),hit=np.zeros((1,1),np.uint16),obs=np.zeros((1,1),np.uint16)); print("CWP",x.key,"noroad"); return
    RV=np.vstack(RV); lo=RV[:,:2].min(0)-5; hi=RV[:,:2].max(0)+5
    Wg,Hg=int((hi[0]-lo[0])/R)+1,int((hi[1]-lo[1])/R)+1
    toi=lambda p:np.round((np.asarray(p,float)[:,:2]-lo)/R).astype(np.int32)
    rm=np.zeros((Hg,Wg),np.uint8)
    for q in polys: cv2.fillPoly(rm,[toi(q)],1)
    rm=cv2.dilate(rm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    tj=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])
    tm=np.zeros((Hg,Wg),np.uint8)
    for p,q in zip(tj[:-1],tj[1:]): cv2.line(tm,tuple(toi(p[None])[0]),tuple(toi(q[None])[0]),1,1)
    tm=cv2.dilate(tm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(2*TRAJ/R)+1,)*2)); rm&=tm
    ys,xs=np.nonzero(rm); XY=np.c_[xs,ys]*R+lo
    TK=cKDTree(RV[:,:2]); d,ii=TK.query(XY,k=4); w=1/np.maximum(d,.2); Z=(w*RV[ii,2]).sum(1)/w.sum(1); zsrc="poly"
    # v2: road height preferably from LiDAR road/sidewalk points (GT LiDAR, points_static_sem sem 0/1) used only within 1.5 m of the cell, else falls back to the road poly height
    sp_=f"{MAT}/points_static_sem.npz"
    if os.path.exists(sp_) and os.environ.get("CWP_ZPOLY")!="1":
        B=np.load(sp_); m=np.isin(B["sem"],(0,1)); G=B["xyz"][m].astype(float)
        if len(G)>=1000:
            GT=cKDTree(G[:,:2]); d2,i2=GT.query(XY,k=8,distance_upper_bound=1.5); ok2=np.isfinite(d2).sum(1)>=3
            i2c=np.where(np.isfinite(d2),i2,0); zz=np.where(np.isfinite(d2),G[i2c,2],np.nan); Zl=np.nanmedian(np.where(ok2[:,None],zz,0.),axis=1)
            Z=np.where(ok2,Zl,Z); zsrc=f"lidar{ok2.mean():.2f}"
    P3=np.c_[XY,Z]; hit=np.zeros((Hg,Wg),np.uint16); obs=np.zeros((Hg,Wg),np.uint16); CT=cKDTree(XY)
    nf=0
    for fi in range(0,len(S["frames"]),STEP):
        fr=S["frames"][fi]; img=cv2.imread(fr["image"],cv2.IMREAD_GRAYSCALE)
        fid=int(fr.get("frame",fi)); sp=f"{MAT}/labels/seg/{fid:05d}.png"
        if img is None or not os.path.exists(sp): continue
        sg=cv2.imread(sp,-1); h,w_=img.shape
        if sg.shape!=img.shape: sg=cv2.resize(sg,(w_,h),interpolation=cv2.INTER_NEAREST)
        K=np.asarray(fr["K"],float); sx,sy=w_/W,h/H
        c2w=np.asarray(fr["c2w"],float); C=c2w[:3,3]; Rm=c2w[:3,:3]
        sel=CT.query_ball_point(C[:2],RMAX)
        if not sel: continue
        sel=np.asarray(sel); pc=(P3[sel]-C)@Rm   # camera frame (opencv)
        ok=(pc[:,2]>RMIN*.5)&(np.linalg.norm(pc[:,[0,2]],axis=1)>=RMIN)
        sel,pc=sel[ok],pc[ok]
        u=(K[0,0]*pc[:,0]/pc[:,2]+K[0,2])*sx; v=(K[1,1]*pc[:,1]/pc[:,2]+K[1,2])*sy
        ui,vi=np.round(u).astype(int),np.round(v).astype(int); ok=(ui>=0)&(ui<w_)&(vi>=0)&(vi<h)
        sel,ui,vi=sel[ok],ui[ok],vi[ok]
        if len(sel)==0: continue
        rs=np.isin(sg,ROADSEG)
        # one band per 8 rows; 30th percentile of road pixels in the band = asphalt brightness
        bg=np.full(h,np.nan,np.float32)
        for r0 in range(0,h,8):
            px=img[r0:r0+8][rs[r0:r0+8]]
            if px.size>=40: bg[r0:r0+8]=np.percentile(px,30)
        good=~np.isnan(bg)
        if good.sum()<2: continue
        bg=np.interp(np.arange(h),np.flatnonzero(good),bg[good])
        sv=rs[vi,ui]; sel,ui,vi=sel[sv],ui[sv],vi[sv]
        g=img[vi,ui].astype(np.float32); b=bg[vi]; wt=g>=b+np.maximum(TW,.25*b)
        gy,gx=ys[sel],xs[sel]
        np.add.at(obs,(gy,gx),1); np.add.at(hit,(gy[wt],gx[wt]),1); nf+=1
    np.savez_compressed(x.out,lo=lo,hit=hit,obs=obs)
    print("CWP",x.key,dict(frames=nf,cells=int(rm.sum()),zsrc=zsrc,obs3=int((obs>=3).sum()),white=int(((obs>=3)&(hit>=.5*obs)).sum())))
if __name__=="__main__": main()
