#!/usr/bin/env python3
"""lane_mosaic4.py --key K --in scene.json --out DIR (D67, based on d64/lane_mosaic2.py, does not read gold).
Compared with mosaic2:
 1 Vehicle occlusion: pixels in labels/seg (Cityscapes trainId, 11-18 person and vehicle) after dilation are treated as unobserved and not included in the median.
 2 Fast vehicles no longer sample every 3 frames: at 3 frames = 12 m, a position has only 1-2 observations. Step is 1-3 frames by vehicle speed.
 3 Added single-frame patch images rid1/rgb1: each row uses only the frame where "it is at 9.5 m", no multi-frame median. Multi-frame registration error is larger than the gap of short dashed lines, and the median blurs dashed lines into solid lines; solid/dashed status and dashed-line positions are judged only from this image.
 4 road1: cells in the patch image where seg==road, used for "whether the line is on the road surface"."""
import argparse,json,os,numpy as np,cv2
from scipy.ndimage import gaussian_filter1d as GF,median_filter
from scipy.spatial import cKDTree
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
a=argparse.ArgumentParser(); a.add_argument("--key"); a.add_argument("--in",dest="i"); a.add_argument("--out"); x=a.parse_args(); K=x.key
NB=float(os.environ.get("LM_NB",10.5)); VD=int(os.environ.get("LM_VD",9))
S=json.load(open(x.i)); F=S["frames"]; C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in F])
P0=np.c_[GF(C[:,0],10,mode="nearest"),GF(C[:,1],10,mode="nearest")]; keep=np.r_[True,np.linalg.norm(np.diff(P0,axis=0),axis=1)>.05]
RV=np.vstack([np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3]); TV=cKDTree(RV[:,:2])
arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P0[keep],axis=0),axis=1))]; DS,DD,W=.12,.05,14.
s=np.arange(0,arc[-1]+23,DS); pts=P0[keep]; xy=np.c_[np.interp(s,arc,pts[:,0]),np.interp(s,arc,pts[:,1])]
t=(pts[-1]-pts[-8])/max(np.linalg.norm(pts[-1]-pts[-8]),1e-6); ex=s>arc[-1]; xy[ex]=pts[-1]+np.outer(s[ex]-arc[-1],t)
xy=np.c_[GF(xy[:,0],25,mode="nearest"),GF(xy[:,1],25,mode="nearest")]; D=np.gradient(xy,axis=0); D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9; N=np.c_[-D[:,1],D[:,0]]
d=np.arange(-W,W+1e-6,DD); ns,nd=len(s),len(d); KS=14; st=np.zeros((ns,nd,KS,3),np.uint8); cnt=np.zeros((ns,nd),np.uint8); sr=np.zeros((ns,nd,KS),np.uint8); KB=8; srb=[np.zeros((ns,nd,KB),np.uint8) for _ in (0,1)]; cb=[np.zeros((ns,nd),np.uint8) for _ in (0,1)]
Cam=json.load(open(f"{PP}/aspect169/{K}/cams169.json")); w,h=Cam["width"],Cam["height"]; camS=np.interp(cKDTree(xy).query(C[:,:2])[1],np.arange(ns),s)
ZG=np.zeros((ns,nd),np.float32); DG=np.zeros((ns,nd),np.float32)
for b0 in range(0,ns,256):
    Wb=xy[b0:b0+256][:,None,:]+N[b0:b0+256][:,None,:]*d[None,:,None]; q_,i_=TV.query(Wb.reshape(-1,2),k=4); w_=1/np.maximum(q_,.3)**2; ZG[b0:b0+256]=((RV[i_,2]*w_).sum(1)/w_.sum(1)).reshape(Wb.shape[:2]); DG[b0:b0+256]=q_.min(1).reshape(Wb.shape[:2])
v_=float(np.median(np.abs(np.diff(camS)))); STR=int(np.clip(round(3/max(v_,.1)),1,3))
rid1=np.zeros((ns,nd),np.float32); rgb1=np.zeros((ns,nd,3),np.uint8); seen1=np.zeros((ns,nd),bool); road1=np.zeros((ns,nd),bool); veh1=np.zeros(ns,np.float32); rid2=np.zeros_like(rid1); rgb2=np.zeros_like(rgb1); seen2=np.zeros_like(seen1); road2=np.zeros_like(road1)
MS=f"{PP}/_staging/{K}/materials"; nv=0; nall=0
def proj(r,f):
    Wp=xy[r][:,None,:]+N[r][:,None,:]*d[None,:,None]; z=ZG[r]; X=np.concatenate([Wp,z[...,None]],-1); M=np.asarray(F[f]["c2w"],float); pc=(X-M[:3,3])@M[:3,:3]; Kk=np.asarray(F[f]["K"],float); ok=pc[...,2]>2
    u=Kk[0,0]*pc[...,0]/np.maximum(pc[...,2],.1)+Kk[0,2]; v=Kk[1,1]*pc[...,1]/np.maximum(pc[...,2],.1)+Kk[1,2]; ok&=(u>=0)&(u<w-1)&(v>=0)&(v<h-1)&(DG[r]<6); return u,v,ok
def resid(rr,cc,val,shape):
    V=np.full(shape,np.nan,np.float32); V[rr,cc]=val; rm_=np.nanmedian(V,axis=1,keepdims=True); Vf=np.where(np.isfinite(V),V,np.nan_to_num(rm_)); return Vf-median_filter(Vf,size=(1,25))
import warnings; warnings.filterwarnings("ignore")
for f in range(len(F)):
    im=cv2.imread(f"{MS}/frames_all/{f:05d}.jpg")
    if im is None: im=cv2.imread(f"{PP}/aspect169/{K}/frames/{f:05d}.jpg")
    if im is None: continue
    im=cv2.resize(im,(w,h)); sg=cv2.imread(f"{MS}/labels/seg/{f:05d}.png",-1)
    if sg is not None:
        sg=cv2.resize(sg,(w,h),interpolation=cv2.INTER_NEAREST); veh=cv2.dilate((sg>=11).astype(np.uint8),np.ones((VD,VD),np.uint8))>0; rdm=sg==0
    else: veh=np.zeros((h,w),bool); rdm=np.ones((h,w),bool)
    # Patch: this frame covers [camS[f]+NB, camS[f+1]+NB)
    s0=camS[f]+NB; s1=(camS[f+1]+NB) if f+1<len(F) else camS[f]+NB+6
    r=np.where((s>=s0-DS)&(s<=s1+DS))[0]
    if len(r):
        u,v,ok=proj(r,f); rr,cc=np.where(ok); ui=u[rr,cc].astype(int); vi=v[rr,cc].astype(int); vh=veh[vi,ui]; g_=(im[vi,ui].min(1)<245)
        if len(rr):
            veh1[r[rr[vh]]]+=1./max(nd,1); m=~vh&g_; rd=resid(rr[m],cc[m],im[vi[m],ui[m],2],u.shape); R=r[rr[m]]; rid1[R,cc[m]]=rd[rr[m],cc[m]]; rgb1[R,cc[m]]=im[vi[m],ui[m]]; seen1[R,cc[m]]=True; road1[R,cc[m]]=rdm[vi[m],ui[m]]
    # Backup patch (teacher: use another frame when the main patch is occluded): same rule, 3 m farther
    r=np.where((s>=s0+3-DS)&(s<=s1+3+DS))[0]
    if len(r):
        u,v,ok=proj(r,f); rr,cc=np.where(ok); ui=u[rr,cc].astype(int); vi=v[rr,cc].astype(int); m=~veh[vi,ui]&(im[vi,ui].min(1)<245)
        if m.any(): rd=resid(rr[m],cc[m],im[vi[m],ui[m],2],u.shape); R=r[rr[m]]; rid2[R,cc[m]]=rd[rr[m],cc[m]]; rgb2[R,cc[m]]=im[vi[m],ui[m]]; seen2[R,cc[m]]=True; road2[R,cc[m]]=rdm[vi[m],ui[m]]
    if f%STR: continue
    r=np.where((s>=camS[f]+8)&(s<=camS[f]+23))[0]
    if not len(r): continue
    u,v,ok=proj(r,f); rr,cc=np.where(ok); ui=u[rr,cc].astype(int); vi=v[rr,cc].astype(int); nall+=len(rr); vh=veh[vi,ui]; nv+=int(vh.sum()); g_=(im[vi,ui].min(1)<232)&~vh; rr,cc,ui,vi=rr[g_],cc[g_],ui[g_],vi[g_]; R=r[rr]
    if not len(rr): continue
    sl=np.minimum(cnt[R,cc],KS-1); st[R,cc,sl]=im[vi,ui]
    rd=resid(rr,cc,im[vi,ui,2],u.shape); rv=np.clip(rd[rr,cc]+64,0,255).astype(np.uint8); sr[R,cc,sl]=rv; cnt[R,cc]=np.minimum(cnt[R,cc]+1,KS)
    far=(s[R]-camS[f])>14.5
    for b,m_ in ((0,~far),(1,far)):
        Rb,cb_=R[m_],cc[m_]; sb=np.minimum(cb[b][Rb,cb_],KB-1); srb[b][Rb,cb_,sb]=rv[m_]; cb[b][Rb,cb_]=np.minimum(cb[b][Rb,cb_]+1,KB)
m2=~seen1&seen2; rid1[m2]=rid2[m2]; rgb1[m2]=rgb2[m2]; road1[m2]=road2[m2]; seen1|=seen2
out=np.zeros((ns,nd,3),np.uint8); rid=np.zeros((ns,nd),np.float32)
for n in range(1,KS+1):
    m=cnt==n
    if m.any(): out[m]=np.median(st[m][:,:n],axis=1).astype(np.uint8); rid[m]=np.median(sr[m][:,:n],axis=1)-64
rb=[]
for b in (0,1):
    o_=np.zeros((ns,nd),np.float32)
    for n in range(1,KB+1):
        m=cb[b]==n
        if m.any(): o_[m]=np.median(srb[b][m][:,:n],axis=1)-64
    rb.append(o_)
os.makedirs(x.out,exist_ok=True); np.savez_compressed(x.out+"/mosaic.npz",rgb=out,rid=rid.astype(np.float16),ridN=rb[0].astype(np.float16),ridF=rb[1].astype(np.float16),cN=cb[0],cF=cb[1],cnt=cnt,s=s,d=d,xy=xy,N=N,rid1=rid1.astype(np.float16),rgb1=rgb1,seen1=seen1,road1=road1,camS=camS); cv2.imwrite(x.out+"/mosaic.png",out); cv2.imwrite(x.out+"/tile.png",rgb1)
print("MOSAIC4",K[7:13],out.shape,"seen",round(float((cnt>0).mean()),2),"seen1",round(float(seen1.mean()),2),"L",round(float(s[-1])),"stride",STR,"v",round(v_,2),"veh%",round(100*nv/max(nall,1),2))
