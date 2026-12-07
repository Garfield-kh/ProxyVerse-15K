
import os,sys,json,time,hashlib,resource,socket
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np,cv2
P=Path((__import__("os").environ["V2B_PROJ"]))
CODE=P/'code/labelpack/full_roll'
for key,sub in [('MPLCONFIGDIR','matplotlib'),('TORCHINDUCTOR_CACHE_DIR','torchinductor'),('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda')]:
    os.environ.setdefault(key,str(CODE/'_cache'/sub))
OUT=Path(os.environ.get('FULL_ROLL_OUT',str(P/'labels/_full_v19')))
PICKS=[('ca1m','45261587'),('ca1m','45261179'),
('scannetpp','bde1e479ad'),('scannetpp','09c1414f1b'),
('oxspires','2024-03-13-observatory-quarter-02'),('oxspires','2024-03-14-blenheim-palace-01'),
('waymo','13186511704021307558_2000_000_2020_000'),('waymo','30779396576054160_1880_000_1900_000'),
('nuscenes','scene-0553'),('nuscenes','scene-0916')]
cv2.setNumThreads(1)
def limits(cores=12):
    ids=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,ids[:cores])
    budget=int(os.environ.get('FULL_ROLL_MEMORY_GB','20'))*1024**3;resource.setrlimit(resource.RLIMIT_AS,(budget,budget))
def folder(ds,seq):return OUT/ds/(seq+'_full')
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if load(p)==json.loads(json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else float(v))):return
        raise FileExistsError(p)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else float(v)))
    os.link(tmp,p);tmp.unlink()
def write(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:f.write(s)
def png(p,a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return
    tmp=p.with_name(p.stem+'.tmp.'+str(os.getpid())+p.suffix)
    assert cv2.imwrite(str(tmp),a)
    os.link(tmp,p);tmp.unlink()
def link(src,dst):
    src,dst=Path(src),Path(dst)
    if not src.is_file():return False
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        try:os.link(src,dst)
        except OSError:dst.symlink_to(os.path.relpath(src,dst.parent))
    return True
def rd(p):return cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
def frame(d,layer,i):return d/layer/f'{i:05d}.png'
def rgbpath(d,i):return d/'frames'/f'{i:05d}.jpg'
def resize(a,hw):return cv2.resize(a,(hw[1],hw[0]),interpolation=cv2.INTER_NEAREST)
def K_hw(K,rgb_hw,hw):
    k=np.array(K,float).copy();sy,sx=hw[0]/rgb_hw[0],hw[1]/rgb_hw[1]
    k[0,0]*=sx;k[1,1]*=sy;k[0,2]=(k[0,2]+.5)*sx-.5;k[1,2]=(k[1,2]+.5)*sy-.5
    return k
def backproject(D,K,T,mask=None,step=4):
    v,u=np.mgrid[0:D.shape[0]:step,0:D.shape[1]:step];z=D[::step,::step]
    ok=(z>.1)&np.isfinite(z)&(z<150)
    if mask is not None:ok &= mask[::step,::step]
    v,u,z=v[ok],u[ok],z[ok]
    pc=np.stack([(u-K[0,2])/K[0,0]*z,(v-K[1,2])/K[1,1]*z,z],1)
    return (pc@T[:3,:3].T+T[:3,3]).astype(np.float32),v,u
def voxel(x,vox,weights=None,rgb=None):
    if len(x)==0:return x,np.zeros(0,np.float32),np.empty((0,3),np.uint8)
    key=np.floor(x/vox).astype(np.int32);uk,inv=np.unique(key,axis=0,return_inverse=True)
    w=np.ones(len(x)) if weights is None else weights
    sw=np.bincount(inv,weights=w);out=np.stack([np.bincount(inv,weights=x[:,j]*w)/sw for j in range(3)],1).astype(np.float32)
    col=np.stack([np.bincount(inv,weights=rgb[:,j]*w)/sw for j in range(3)],1).clip(0,255).astype(np.uint8) if rgb is not None else np.zeros((len(out),3),np.uint8)
    return out,sw.astype(np.float32),col
CORNERS=np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]])
EDGES=[(a,b) for a in range(8) for b in range(a+1,8) if np.sum(CORNERS[a]!=CORNERS[b])==1]
def corners(box):return (CORNERS*np.array(box['size']))@np.array(box['R']).T+box['center']
def fitbox(x,ref=None):
    if len(x)<8:return None
    if ref is not None:R=np.array(ref['R'])
    else:
        cov=np.cov(x[:,:2].T);_,V=np.linalg.eigh(cov);a=V[:,-1];yaw=np.arctan2(a[1],a[0])
        R=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    a=x@R;lo,hi=np.percentile(a,[2,98],axis=0)
    return dict(f=-1,center=(R@((lo+hi)/2)).tolist(),size=np.maximum(hi-lo,.03).tolist(),R=R.tolist())
def obb_iou(a,b):

    pa=cv2.convexHull(corners(a)[:,:2].astype(np.float32)).reshape(-1,2)
    pb=cv2.convexHull(corners(b)[:,:2].astype(np.float32)).reshape(-1,2)
    area,_=cv2.intersectConvexConvex(pa,pb)
    za,zb=corners(a)[:,2],corners(b)[:,2]
    h=max(0,min(za.max(),zb.max())-max(za.min(),zb.min()))
    inter=area*h;va=cv2.contourArea(pa)*np.ptp(za);vb=cv2.contourArea(pb)*np.ptp(zb)
    return float(inter/max(va+vb-inter,1e-9))
def arrstats(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    return dict(n=int(len(v)),mean=float(v.mean()),p50=float(np.median(v)),p90=float(np.percentile(v,90))) if len(v) else dict(n=0,mean=None,p50=None,p90=None)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def logevent(d,stage,**kw):
    d.mkdir(parents=True,exist_ok=True)
    with (d/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),host=socket.gethostname(),pid=os.getpid(),stage=stage,**kw),ensure_ascii=False)+'\n')
def instlayer(c):
    m=c/'tc_v17_meta.json'
    return load(m).get('inst_layer','inst') if m.exists() else 'inst'
def objlayer(c):return c/('objects_tc_v17.json' if (c/'objects_tc_v17.json').exists() else 'objects.json')
def clips(ds,seq):return sorted(p for p in (P/'labels'/ds).glob(seq+'_c*') if (p/'meta.json').exists())
def holdout(row):

    return int(row['holdout_slot'])%10==0
def source_manifest(paths):
    return [dict(path=str(p),sha256=sha(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(set(paths))]
