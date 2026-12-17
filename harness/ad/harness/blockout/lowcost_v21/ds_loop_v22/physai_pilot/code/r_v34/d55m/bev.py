#!/usr/bin/env python3
"""bev.py --key --scene --out OUT.npz (D55). Projects real images onto the road and accumulates two top-down evidence maps, using input data only (cameras, segmentation, LiDAR ground, own scene road surface); never reads gold scenes.
A 0.1 m fine map: white top-hat (local bright lines) hits / observations of road pixels per frame -> marking evidence.
B 0.5 m coarse map: segmentation votes road / other -> road extent evidence.
Height: LiDAR ground 1 m grid median + road vertices; slope tops rely on per-frame projection onto this height surface."""
import argparse,json,os,sys
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,gaussian_filter,median_filter
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); AD=(os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_adref')
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--scene",required=True); a.add_argument("--out",required=True); x=a.parse_args()
K=x.key; seq=K.split("_",1)[1]; L=f"{PP}/labels/_seqrun/physai/{seq}"
cj=json.load(open(L+"/cameras.json")); Kc=np.array([c["K"] for c in cj],float); C=np.array([c["c2w"] for c in cj],float); m=json.load(open(L+"/meta.json")); IW,IH=float(m["W"]),float(m["H"])
S=json.load(open(x.scene)); RV=[np.asarray(o["poly"],float)[:,:3] for o in S["objects"] if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3]; RV=np.vstack(RV)
G=np.load(f"{AD}/{K}/ground.npz")["G"].astype(np.float64); G=G[::max(1,len(G)//300000)]
P=np.vstack([G[:,:3],RV]); lo=np.minimum(P[:,:2].min(0),C[:,:2,3].min(0))-5; hi=np.maximum(P[:,:2].max(0),C[:,:2,3].max(0))+5
# 1 m height grid: road vertices first
nx,ny=(np.ceil((hi-lo)).astype(int)+1)
def cellmed(Q):
    ix=((Q[:,0]-lo[0])).astype(int); iy=((Q[:,1]-lo[1])).astype(int); k=iy*nx+ix; o=np.argsort(k); k=k[o]; z=Q[o,2]; u,s=np.unique(k,return_index=True); zz=np.array([np.median(v) for v in np.split(z,s[1:])]); return u,zz
Z=np.full(nx*ny,np.nan); u,zz=cellmed(G); Z[u]=zz; u,zz=cellmed(RV); Z[u]=zz; Z=Z.reshape(ny,nx)
ok=np.isfinite(Z); yy,xx=np.nonzero(ok); T=cKDTree(np.c_[xx,yy]); gy,gx=np.mgrid[0:ny,0:nx]; d,i=T.query(np.c_[gx.ravel(),gy.ravel()],k=1,workers=2); Z=Z[yy[i],xx[i]].reshape(ny,nx); Z=gaussian_filter(median_filter(Z,3),.7)
R1=.1; R2=.5; n1=(int((hi[0]-lo[0])/R1)+1,int((hi[1]-lo[1])/R1)+1); n2=(int((hi[0]-lo[0])/R2)+1,int((hi[1]-lo[1])/R2)+1)
hit=np.zeros(n1[0]*n1[1],np.uint16); obs=np.zeros_like(hit); rr=np.zeros(n2[0]*n2[1],np.uint16); ro=np.zeros_like(rr)
fx=np.arange(3,28,R1); fy=np.arange(-16,16,R1); AX,AY=np.meshgrid(fx,fy); AX=AX.ravel(); AY=AY.ravel(); gx2=np.arange(3,80,R2); gy2=np.arange(-40,40,R2); BX,BY=np.meshgrid(gx2,gy2); BX=BX.ravel(); BY=BY.ravel()
def proj(f,cx,cy):
    c=C[f]; p=c[:3,3]; fw=c[:3,2][:2]; fw=fw/np.linalg.norm(fw); lf=np.array([-fw[1],fw[0]]); wx=p[0]+cx*fw[0]+cy*lf[0]; wy=p[1]+cx*fw[1]+cy*lf[1]
    wz=map_coordinates(Z,[wy-lo[1],wx-lo[0]],order=1,mode="nearest"); w=np.linalg.inv(c); X=np.c_[wx,wy,wz]@w[:3,:3].T+w[:3,3]; q=X[:,2]>.5
    u=Kc[f][0,0]*X[:,0]/np.maximum(X[:,2],1e-3)+Kc[f][0,2]; v=Kc[f][1,1]*X[:,1]/np.maximum(X[:,2],1e-3)+Kc[f][1,2]; return wx,wy,u,v,q
nf=len(C)
for f in range(nf):
    im=cv2.imread(f"{L}/frames/{f:05d}.jpg") if os.path.exists(f"{L}/frames/{f:05d}.jpg") else cv2.imread(f"{L}/frames/{f:05d}.png")
    sg=cv2.imread(f"{L}/seg/{f:05d}.png",cv2.IMREAD_UNCHANGED)
    if im is None or sg is None: continue
    h,w=sg.shape[:2]; g=cv2.cvtColor(cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    rm=sg==0; base=float(np.median(g[rm])) if rm.sum()>500 else float(np.median(g))
    th=cv2.morphologyEx(g,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(25,25))).astype(np.float32); W=(th>np.maximum(14,.3*(base+12)))&(g<250)
    sx=w/IW; sy=h/IH
    wx,wy,u,v,q=proj(f,AX,AY); ui=(u*sx).astype(int); vi=(v*sy).astype(int); q&=(ui>=0)&(ui<w)&(vi>=0)&(vi<h); ui,vi=ui[q],vi[q]; c=sg[vi,ui]; ro_=(c==0)|(c==1)
    k=((wy[q]-lo[1])/R1).astype(int)*n1[0]+((wx[q]-lo[0])/R1).astype(int); ro_&=(wx[q]>=lo[0])&(wy[q]>=lo[1])&(wx[q]<lo[0]+(n1[0]-1)*R1)&(wy[q]<lo[1]+(n1[1]-1)*R1); ko=k[ro_]; np.add.at(obs,ko,1); np.add.at(hit,ko[W[vi,ui][ro_]],1)
    wx,wy,u,v,q=proj(f,BX,BY); ui=(u*sx).astype(int); vi=(v*sy).astype(int); q&=(ui>=0)&(ui<w)&(vi>=0)&(vi<h); ui,vi=ui[q],vi[q]; c=sg[vi,ui]; fixed=~((c>=11)&(c<=18))&(c!=10)
    k=((wy[q]-lo[1])/R2).astype(int)*n2[0]+((wx[q]-lo[0])/R2).astype(int); fixed&=(wx[q]>=lo[0])&(wy[q]>=lo[1])&(wx[q]<lo[0]+(n2[0]-1)*R2)&(wy[q]<lo[1]+(n2[1]-1)*R2); np.add.at(ro,k[fixed],1); np.add.at(rr,k[fixed&(c==0)],1)
os.makedirs(os.path.dirname(x.out),exist_ok=True)
np.savez_compressed(x.out,lo=lo,n1=n1,n2=n2,hit=hit.reshape(n1[1],n1[0]),obs=obs.reshape(n1[1],n1[0]),rr=rr.reshape(n2[1],n2[0]),ro=ro.reshape(n2[1],n2[0]))
print("BEV",K[7:13],"cells",n1,"obs>0",int((obs>0).sum()))
