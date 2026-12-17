
import sys,os,json,numpy as np,cv2
C=os.environ["V2B_PROJ"] + "/code/blockout_gold/indoor_v30/nymeria"; sys.path.insert(0,C)
from nymlib import *
seq,key,T0,T1,FPS,out=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),sys.argv[6]
W,H=640,480; os.makedirs(out+"/frames",exist_ok=True)
al=json.load(open(f"{WK}/raw/{seq}/align.json")); rot=al["rot"]; dt=al["dt"]; tt,TT=load_traj(seq); ct,cp,cT=load_calib(seq)
n=int(round((T1-T0)*FPS)); vidx=[int(round((T0+k/FPS)/dt)) for k in range(n)]
cap=cv2.VideoCapture(video_path(seq)); cap.set(cv2.CAP_PROP_POS_FRAMES,vidx[0]); cur=vidx[0]; fr=[]; maps=None; mp=None; prev=None; dup=0
for k,vi in enumerate(vidx):
    while cur<vi: cap.grab(); cur+=1
    ok,im=cap.read(); cur+=1
    if not ok: print("read fail",vi); break
    td=al["base"]+al["off"]+vi*dt; p,Tdc=calib_at(ct,cp,cT,td); pp=scaled_params(p)
    if maps is None or abs(td-mp)>5.: mx,my,K=pinhole_maps(pp,rot,W,H,90.); maps=(mx,my); mp=td
    u=cv2.remap(im,maps[0],maps[1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); cv2.imwrite(f"{out}/frames/{k:05d}.jpg",u,[cv2.IMWRITE_JPEG_QUALITY,93])
    g=cv2.resize(u,(160,120)).astype(np.int16)
    if prev is not None and np.abs(g-prev).mean()<.3: dup+=1
    prev=g; Twd=pose_at(tt,TT,td)[0]; c2w=cam_c2w(Twd,Tdc,rot)
    fr.append(dict(K=K,c2w=c2w.tolist(),t=round(vi*dt,4),src_index=vi,t_device_s=round(td,6),src_video_s=round(vi*dt,4)))
json.dump(dict(width=W,height=H,frames=fr,outdoor=False),open(out+"/cameras.json","w"))
c0=json.load(open(f"{WK}/segs/{key}/cameras.json"))["frames"]; e=[]
for f in c0:
    if T0<=f["t"]<T1:
        j=int(np.argmin([abs(x["t"]-f["t"]) for x in fr]))
        if abs(fr[j]["t"]-f["t"])<.01: e.append(np.abs(np.array(fr[j]["c2w"])-np.array(f["c2w"])).max())
print(key,len(fr),"frames dup",dup,"cam diff vs seg max",max(e) if e else None,"n",len(e),flush=True)
