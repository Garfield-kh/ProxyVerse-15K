

import os,sys,json,time,pickle,numpy as np,cv2,torch
P=os.environ["V2B_PROJ"]; GV=f"{P}/third_party/GVHMR/hmr4d/utils/body_model"
N,KEY=sys.argv[1:3]; sys.path.insert(0,os.getcwd())
from pipeline import Pipeline
from prompt_hmr.utils.rotation_conversions import matrix_to_axis_angle
pipe=Pipeline(static_cam=False); smplx=pipe.smplx
import types,pipeline.phmr_vid as _PV
from scipy.ndimage import median_filter as _mf
_PV.signal=types.SimpleNamespace(medfilt=lambda x,k:_mf(np.asarray(x,float),size=min(k,max(1,len(x)//2*2-1)) if len(x)<k else k,mode="nearest"))
from pipeline.detector.vitpose_estimator import load_vit_model,estimate_kp2ds_from_bbox_vitpose
from pipeline.kp_utils import convert_kps
s2s=torch.load(f"{GV}/smplx2smpl_sparse.pt"); Jreg=torch.load(f"{GV}/smpl_neutral_J_regressor.pt"); s2s_d=s2s.to_dense() if s2s.is_sparse else s2s
A_W=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
cj=json.load(open(N+"/cameras.json")); cams=cj["frames"]; n=len(cams); tj=json.load(open(N+"/tracks.json")); W,H=tj["W"],tj["H"]; fps=tj["fps"]
z=np.load(N+"/tracks.npz"); items=z["items"]; Mz=z["m"]
frames=[cv2.imread(f"{N}/frames/{i:05d}.jpg")[...,::-1].copy() for i in range(n)]
c2w=np.array([c["c2w"] for c in cams],float); Kd=np.array([c["K"] for c in cams],float)
tracks={}
for m in tj["tracks"]:
    q=m["id"]; sel=np.where(items[:,0]==q)[0]; have={int(items[j,1]):j for j in sel}; f0,f1=m["f0"],m["f1"]; ks=sorted(have); fr=[];bb=[];mm=[];det=[];src=[]
    boxes={}
    for f in ks:
        g=np.unpackbits(Mz[have[f]])[:H*W].reshape(H,W).astype(bool); ys,xs=np.nonzero(g); boxes[f]=(g,np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],float))
    bk=np.array([boxes[f][1] for f in ks])
    for f in range(f0,f1+1):
        if f in boxes: g,b=boxes[f]; s="key"
        else:
            b=np.array([np.interp(f,ks,bk[:,j]) for j in range(4)]); g=np.zeros((H,W),bool); bi=b.round().astype(int); g[max(bi[1],0):bi[3],max(bi[0],0):bi[2]]=True; s="interp"
        fr.append(f);bb.append(b);mm.append(g);det.append(s!="interp");src.append(s)
    tracks[int(q)+1]=dict(track_id=int(q)+1,bbox_format="x1y1x2y2",frames=np.array(fr),bboxes=np.array(bb,np.float32),masks=np.array(mm),detected=np.array(det),src=np.array(src))
t0=time.time()
if not tracks: pickle.dump(dict(tracks=[]),open(N+"/phmr.pkl","wb")); print("no tracks"); sys.exit()
fx=float(np.mean(Kd[:,0,0]+Kd[:,1,1])/2); cx,cy=float(Kd[:,0,2].mean()),float(Kd[:,1,2].mean())
pipe.images=np.stack(frames); pipe.cfg.fps=fps; pipe.cfg.smooth_cam=False; pipe.cfg.use_spec_calib=False; pipe.cfg.run_post_opt_cam=False; pipe.cfg.use_floor_rectify=False
Rw=np.einsum("ij,ljk->lik",A_W,c2w[:,:3,:3]); Tw=(A_W@c2w[:,:3,3].T).T
pipe.results=dict(camera=dict(img_focal=np.array(fx),img_center=np.array([cx,cy]),pred_cam_R=Rw.astype(np.float32),pred_cam_T=Tw.astype(np.float32)),people=tracks,timings={},masks=None,has_tracks=True,has_hps_cam=False,has_hps_world=False,has_slam=True,has_hands=False,has_2d_kpts=False,has_post_opt=False)
vm=load_vit_model(model_path='data/pretrain/vitpose-h-coco_25.pth')
for q,v in pipe.results['people'].items():
    k=estimate_kp2ds_from_bbox_vitpose(vm,pipe.images[np.asarray(v['frames'])],v['bboxes'],q,v['frames']); k=convert_kps(k,'vitpose25','openpose'); v['keypoints_2d']=k; v['vitpose']=convert_kps(k,'ophandface','cocoophf')
pipe.results['has_2d_kpts']=True; del vm; torch.cuda.empty_cache(); print("vitpose",round(time.time()-t0),flush=True)
pipe.hps_estimation(); print("hps",round(time.time()-t0),flush=True)
def body(aa,betas,trans):
    L=len(aa); bt=torch.as_tensor(betas).float().expand(L,-1).to(dev); aa=torch.as_tensor(aa).float().to(dev); tr=torch.as_tensor(trans).float().to(dev); zz=lambda k:torch.zeros(L,k,device=dev)
    o=smplx(global_orient=aa[:,:3],body_pose=aa[:,3:66],left_hand_pose=zz(45),right_hand_pose=zz(45),betas=bt,transl=tr,jaw_pose=zz(3),leye_pose=zz(3),reye_pose=zz(3),expression=zz(10))
    V=torch.einsum("sv,lvi->lsi",s2sd,o.vertices.detach()); J=torch.einsum("jv,lvi->lji",Jr,V); return V,J
dev=next(smplx.parameters()).device if len(list(smplx.parameters())) else torch.device("cuda"); dev=torch.device("cuda"); smplx=smplx.to(dev); s2sd=s2s_d.to(dev).float(); Jr=Jreg.to(dev).float()
out=[]
for q,v in pipe.results["people"].items():
    c=v["smplx_cam"]; rot=torch.as_tensor(c["rotmat"]).float(); be=torch.as_tensor(c["shape"]).float().mean(0,keepdim=True); aa=matrix_to_axis_angle(rot.reshape(-1,3,3)).reshape(len(rot),-1).cpu(); tr=torch.as_tensor(c["trans"]).float().cpu(); fr=np.asarray(v["frames"])
    Jc=[];sole=[]
    for a in range(0,len(fr),128):
        V,J=body(aa[a:a+128],be,tr[a:a+128]); Jc.append(J.cpu().numpy())
        Rc=torch.as_tensor(c2w[fr[a:a+128],:3,:3]).float().to(dev); Cc=torch.as_tensor(c2w[fr[a:a+128],:3,3]).float().to(dev); Vw=torch.einsum("lij,lvj->lvi",Rc,V)+Cc[:,None]; sole.append(Vw[...,2].min(1).values.cpu().numpy())
    Jc=np.concatenate(Jc); Jw=np.einsum("lij,lkj->lki",c2w[fr,:3,:3],Jc)+c2w[fr,None,:3,3]
    tp=smplx(betas=be.to(dev),global_orient=torch.zeros(1,3,device=dev),body_pose=torch.zeros(1,63,device=dev),transl=torch.zeros(1,3,device=dev)); vt=(s2sd@tp.vertices[0].detach()).cpu().numpy(); st=float(vt[:,1].max()-vt[:,1].min())
    out.append(dict(id=int(q),frames=fr,src=np.asarray(v["src"]),boxes=np.asarray(v["bboxes"]),Jw=Jw.astype(np.float32),Jc=Jc.astype(np.float32),sole=np.concatenate(sole),aa=aa.numpy(),betas=be.numpy(),stature=st,kp2d=np.asarray(v.get("keypoints_2d")),contact=np.asarray(c.get("contact")) if c.get("contact") is not None else None))
    print(q,len(fr),"stature",round(st,3),flush=True)
pickle.dump(dict(fps=fps,n=n,tracks=out,sec=time.time()-t0),open(N+"/phmr.pkl","wb")); print("DONE",round(time.time()-t0),flush=True)
