
from common import *
from optimize import getbox,static,effective_nodes
import collections
def render(x,K,T,hw,radius=1):
    inv=np.linalg.inv(T);p=x@inv[:3,:3].T+inv[:3,3];z=p[:,2]
    ok=(z>.1)&(z<120)
    p=p[ok];z=z[ok]
    u=np.rint(K[0,0]*p[:,0]/z+K[0,2]).astype(np.int32);v=np.rint(K[1,1]*p[:,1]/z+K[1,2]).astype(np.int32)
    ok=(u>=0)&(v>=0)&(u<hw[1])&(v<hw[0]);u,v,z=u[ok],v[ok],z[ok]
    D=np.full(hw[0]*hw[1],1e6,np.float32);np.minimum.at(D,v*hw[1]+u,z);D=D.reshape(hw)
    if radius:D=cv2.erode(D,np.ones((2*radius+1,2*radius+1),np.uint8))
    D[D>=1e5]=0;return D
class SpatialCloud:
    def __init__(self,path,tile=20):
        z=np.load(path);self.x=z['xyz'];self.tile=tile;self.index={}
        cells=np.floor(self.x[:,:2]/tile).astype(np.int32)
        uk,inv=np.unique(cells,axis=0,return_inverse=True);order=np.argsort(inv);cuts=np.r_[0,np.cumsum(np.bincount(inv))]
        for j,k in enumerate(uk):self.index[tuple(k)]=order[cuts[j]:cuts[j+1]]
    def near(self,camera,radius):
        cell=np.floor(np.asarray(camera[:2])/self.tile).astype(int);n=int(np.ceil(radius/self.tile));inds=[]
        for a in range(cell[0]-n,cell[0]+n+1):
            for b in range(cell[1]-n,cell[1]+n+1):
                if (a,b) in self.index:inds.append(self.index[(a,b)])
        return self.x[np.concatenate(inds)] if inds else self.x[:0]
def judge(d,ds,i,meta,cam,hw):

    if ds=='ca1m' and (d/'points'/f'{i:05d}.npz').exists():
        x=np.load(d/'points'/f'{i:05d}.npz')['xyz'];K=K_hw(cam['K'],(meta['H'],meta['W']),hw)
        return render(x,K,np.array(cam['c2w']),hw,0),'independent_iPad_LiDAR'
    for lay in ['depth_lidar','depth_laser','depth_mesh']:
        p=frame(d,lay,i)
        if p.exists():
            return resize(rd(p),hw).astype(np.float32)*meta['depth_scale'],lay
    return None,'missing_independent_judge'
def err(a,b,m):
    m=m&(a>0)&(b>0)
    if not m.any():return dict(n=0,absrel=None,within5=None)
    v=np.abs(a[m]-b[m])/b[m];return dict(n=int(len(v)),absrel=float(v.mean()),within5=float((v<.05).mean()))
def projected_bbox(box,K,T,hw):
    p=corners(box);iv=np.linalg.inv(T);p=p@iv[:3,:3].T+iv[:3,3]
    if (p[:,2]>.1).sum()<4:return None

    if (p[:,2]<=.1).any():return None
    uv=(p@K.T);uv=uv[:,:2]/uv[:,2:]
    lo=uv.min(0);hi=uv.max(0);area=np.maximum(hi-lo,0).prod()
    l=np.maximum(lo,0);h=np.minimum(hi,[hw[1]-1,hw[0]-1]);inside=np.maximum(h-l,0).prod()
    if area<4 or inside/area<.8:return None
    return np.r_[l,h]
def boxmetrics(ins,D,K,T,boxes):
    measures=[]
    for lid in np.unique(ins):
        if not lid or int(lid) not in boxes:continue
        b=boxes[int(lid)];m=ins==lid
        if m.sum()<20:continue
        bb=projected_bbox(b,K,T,ins.shape)
        if bb is None:continue
        y,x=np.nonzero(m);mb=np.array([x.min(),y.min(),x.max()+1,y.max()+1])
        inter=np.maximum(np.minimum(bb[2:],mb[2:])-np.maximum(bb[:2],mb[:2]),0).prod();area1=np.maximum(bb[2:]-bb[:2],0).prod();area2=np.maximum(mb[2:]-mb[:2],0).prod()
        iou=float(inter/max(area1+area2-inter,1))
        xx,_,_=backproject(D,K,T,mask=m,step=3)
        if len(xx):
            loc=(xx-np.array(b['center']))@np.array(b['R'])
            within=float((np.abs(loc)<=np.array(b['size'])/2+.05).all(1).mean())
        else:within=None
        measures.append(dict(id=int(lid),iou_bbox=iou,points_in_obb=within,n_mask_points=len(xx)))
    return measures
def edge_profile(d,indices,cams,rows,meta):
    bycam=collections.defaultdict(list)
    for r in rows:bycam[r['camera_id']].append(r['f'])
    pos={f:(cam,j) for cam,fs in bycam.items() for j,f in enumerate(fs)}
    values=collections.defaultdict(list)
    hw=(192,256)
    for i in indices:
        D=resize(rd(frame(d,'depth',i)),hw).astype(np.float32)*meta['depth_scale']
        log=np.log(np.maximum(D,.01));g=cv2.magnitude(cv2.Sobel(log,cv2.CV_32F,1,0),cv2.Sobel(log,cv2.CV_32F,0,1))
        edge=(g>.4)&(D>.2);edge &= cv2.erode((D>.2).astype(np.uint8),np.ones((3,3),np.uint8))>0
        if edge.sum()<20:continue
        cam,j=pos[i];fs=bycam[cam]
        for off in [-3,-2,-1,0,1,2,3]:
            if not 0<=j+off<len(fs):continue
            im=cv2.imread(str(rgbpath(d,fs[j+off])));im=cv2.resize(im,(hw[1],hw[0]));grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            e=cv2.Canny(grey,60,140);dist=cv2.distanceTransform((e==0).astype(np.uint8),cv2.DIST_L2,3)
            values[off].append(float((dist[edge]<=2).mean()))
    prof={str(k):float(np.mean(v)) for k,v in values.items()}
    best=max(prof,key=prof.get) if prof else None
    return dict(offset_profile=prof,best_offset_frames=int(best) if best is not None else None,score_at_0=prof.get('0'),
                pass_check=bool(prof and prof['0']>=.3 and prof['0']>=max(prof.values())-.03),n_sampled_frames=len(indices),
                rule='深度log梯度边缘距RGB Canny≤2px，256宽，零偏移与最佳差≤.03且得分≥.3')
def evaluate(ds,seq):
    d=folder(ds,seq)
    while not (d/'JOINT_DONE.json').exists():time.sleep(30)
    if (d/'qc.json').exists():return
    logevent(d,'evaluate_start')
    meta=load(d/'meta.json');rows=load(d/'frame_index.json');cams=load(d/'cameras.json');objects=load(d/'objects.json');obmap={o['id']:o for o in objects}
    dynids={o['id'] for o in objects if not static(o)}
    baseline=SpatialCloud(d/'points_clip_concat.npz');full=SpatialCloud(d/'points_static.npz')
    hw=(192,256);depthscale=meta['depth_scale'];held=[r['f'] for r in rows if r['holdout']];evalrows=[];sources=collections.Counter()
    for j,i in enumerate(held):
        K=K_hw(cams[i]['K'],(meta['H'],meta['W']),hw);T=np.array(cams[i]['c2w'])
        truth,source=judge(d,ds,i,meta,cams[i],hw);sources[source]+=1
        if truth is None:evalrows.append(dict(f=i,status='no_judge'));continue
        ins=resize(rd(frame(d,'inst',i)),hw);valid=(truth>.2)&(truth<(4 if ds in ['ca1m','scannetpp'] else 100))&~np.isin(ins,list(dynids))
        a=render(baseline.near(T[:3,3],60),K,T,hw);b=render(full.near(T[:3,3],60),K,T,hw)
        common=valid&(a>0)&(b>0);ea,eb=err(a,truth,common),err(b,truth,common)
        evalrows.append(dict(f=i,status='ok',camera=rows[i]['camera_id'],judge=source,judge_static_pixels=int(valid.sum()),common_pixels=ea['n'],
                             baseline=ea,joint=eb,baseline_coverage=float(((a>0)&valid).sum()/max(valid.sum(),1)),joint_coverage=float(((b>0)&valid).sum()/max(valid.sum(),1))))
        if j%100==0:print(ds,seq,'holdout',j,'/',len(held),flush=True)
    def aggregate(which):
        good=[r for r in evalrows if r.get('common_pixels',0)>0];n=sum(r['common_pixels'] for r in good)
        return dict(n_frames=len(good),n_pixels=n,absrel=sum(r[which]['absrel']*r['common_pixels'] for r in good)/n if n else None,
                    absrel_frame_stats=arrstats([r[which]['absrel'] for r in good]),coverage_mean=float(np.mean([r[which+'_coverage'] for r in good])) if good else None)
    hold=dict(rule=meta['holdout_rule'],all_holdout_frames=held,judge_sources=dict(sources),raster_hw=hw,
              baseline=aggregate('baseline'),joint=aggregate('joint'),per_frame=evalrows,comparison_mask='两套模型都能渲染且有独立裁判的同一静态像素；另报各自覆盖率',
              leakage_control=dict(fusion_uses_holdout_depth=False,fit_boxes_use_holdout_depth=False,preexisting_clip_priors_reused=True,
                    note='旧mask/轨迹身份/GT注释可能由上游全clip产生；本试点新建点云和拟合框不读取留出帧深度；不是端到端未见图像评估'))
    dump(d/'holdout.json',hold)

    selected=set(np.linspace(0,len(rows)-1,min(32,len(rows))).round().astype(int).tolist())
    for c in {r['source_clip'] for r in rows}:
        rr=[r['f'] for r in rows if r['source_clip']==c]
        selected.update([rr[0],rr[-1]])
    selected=sorted(selected);edge=edge_profile(d,selected,cams,rows,meta)
    nodes=effective_nodes(d);nodeby={(n['clip'],int(n['local_id'])):n for n in nodes}
    before=[];after=[];dep=[];judges=collections.Counter()
    for i in selected:
        r=rows[i];D=resize(rd(frame(d,'depth',i)),hw).astype(np.float32)*depthscale;K=K_hw(cams[i]['K'],(meta['H'],meta['W']),hw);T=np.array(cams[i]['c2w'])
        ins=resize(rd(frame(d,'inst',i)),hw);oldins=resize(rd(frame(d,'_inst_local',i)),hw)
        newbox={int(k):getbox(obmap[int(k)],i) for k in np.unique(ins) if int(k) in obmap}
        newbox={k:v for k,v in newbox.items() if v}
        oldbox={}
        for k in np.unique(oldins):
            n=nodeby.get((r['source_clip'],int(k)))
            if n:
                b=getbox(n['object'],r['source_frame'])
                if b:oldbox[int(k)]=b
        before += [dict(f=i,**m) for m in boxmetrics(oldins,D,K,T,oldbox)]
        after += [dict(f=i,**m) for m in boxmetrics(ins,D,K,T,newbox)]
        truth,source=judge(d,ds,i,meta,cams[i],hw);judges[source]+=1
        if truth is not None:
            m=(truth>.2)&(truth<(4 if ds in ['ca1m','scannetpp'] else 100))
            dep.append(dict(f=i,judge=source,**err(D,truth,m)))
    check2before=arrstats([r['iou_bbox'] for r in before]);check2after=arrstats([r['iou_bbox'] for r in after])
    check4before=arrstats([r['points_in_obb'] for r in before if r['points_in_obb'] is not None]);check4after=arrstats([r['points_in_obb'] for r in after if r['points_in_obb'] is not None])
    ndep=sum(r['n'] for r in dep);absrel=sum(r['absrel']*r['n'] for r in dep if r['absrel'] is not None)/ndep if ndep else None
    checks=dict(check1_depth_rgb_edge_align=dict(baseline=edge,joint=edge),
                check2_box_projection_vs_instance=dict(baseline=check2before,joint=check2after,rule='排除截断框后，投影OBB外接框与实例mask外接框IoU；不是GT几何准确率'),
                check3_depth_vs_sensor=dict(baseline_absrel=absrel,joint_absrel=absrel,n_pixels=ndep,sources=dict(judges),per_frame=dep,
                      note='逐帧深度原样复用，所以前后相同；全段融合泛化另看holdout。AD LiDAR也是锚点，非第二传感器'),
                check4_instance_points_in_own_box=dict(baseline=check4before,joint=check4after,margin_m=.05))
    gates=dict(check1=edge['pass_check'],check2=bool(check2after['n'] and check2after['p50']>=.3),check3=bool(absrel is not None and absrel<.10),
               check4=bool(check4after['n'] and check4after['p50']>=.6))
    skipped=[]
    if ds=='ca1m':skipped.append('CA-1M没有独立语义层：seg=255未知，不计算独立语义一致率')
    if ds in ['waymo','nuscenes']:skipped.append('没有第二传感器深度；逐帧LiDAR是原融合锚，只把全段留出视角作为外推检验')
    if ds=='oxspires':skipped.append('缺失帧未重新预测SMPL；人体检测和已有姿态直接引用，未覆盖姿态保留不可用')
    qc=dict(dataset=ds,sequence=seq,n_frames=len(rows),checks=checks,gates=gates,accepted=all(gates.values()),skipped=skipped,
            n_frames_sampled=len(selected),sampled_frames=selected,holdout_summary=dict(baseline=hold['baseline'],joint=hold['joint']),
            notes='试点结果如实保留失败项，不放宽闸门；拒绝不会删标签包',box_measurements=dict(baseline=before,joint=after))
    dump(d/'qc.json',qc);logevent(d,'evaluate_done',accepted=qc['accepted']);print('QC_DONE',ds,seq,gates,'holdout',hold['baseline']['absrel'],hold['joint']['absrel'],flush=True)
if __name__=='__main__':
    limits(12)
    for ds,seq in PICKS:
        if len(sys.argv)>1 and ds not in sys.argv[1:]:continue
        evaluate(ds,seq)
