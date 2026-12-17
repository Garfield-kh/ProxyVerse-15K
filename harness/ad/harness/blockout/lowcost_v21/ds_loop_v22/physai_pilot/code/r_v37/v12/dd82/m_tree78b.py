

import json,math,os,sys,copy
import numpy as np
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
op,fi,fo,W=sys.argv[1:5]
TW=float(os.environ.get('TF_W',9)); MINP=int(os.environ.get('TF_MINPTS',60)); CELL=float(os.environ.get('TF_CELL',5.5))
s=json.load(open(fi)); G=np.load(W+'/ad_ref/ground.npz')['G'].astype(float); GT=cKDTree(G[:,:2])
def gz(x,y,r=3.0):
    for rr in (r,6.0,10.0):
        i=GT.query_ball_point([x,y],rr)
        if len(i)>=5: return float(np.median(G[i,2]))
    return None
def parts(o,role): return [p for p in o.get('parts',[]) if p.get('role')==role]
def rebox(o):
    lo=[];hi=[]
    for p in o['parts']:
        c=np.array(p['center']);h=np.array(p['size'])/2; lo.append(c-h); hi.append(c+h)
    lo=np.min(lo,0);hi=np.max(hi,0)
    for b in o.get('boxes',[]):
        if b.get('frame')==-1: b['center']=((lo+hi)/2).tolist(); b['size']=(hi-lo).tolist()
def trunk_fix(o,cr,tr):
    cx,cy=cr['center'][:2]; f=gz(cx,cy)
    if f is None: return False
    cb=cr['center'][2]-cr['size'][2]/2
    if cb<f+0.6: return False
    top=cb+0.15*cr['size'][2]; h=top-f
    tr['center']=[cx,cy,f+h/2]; tr['size']=[tr['size'][0],tr['size'][1],h]; return True
log=[]; out=[]
if op=='split':
    P=np.load(W+'/points.npz')['P'].astype(float); PT=cKDTree(P[:,:2])
for o in s['objects']:
    if o.get('category')!='tree' or o.get('kind')!='static' or any(p.get('role') not in ('trunk','crown') for p in o.get('parts',[])):
        out.append(o); continue
    cr=parts(o,'crown'); tr=parts(o,'trunk')
    if op=='trunk':
        if len(cr)==1 and len(tr)==1 and cr[0].get('shape')=='ell' and tr[0].get('shape')=='cyl' and abs(np.array(tr[0].get('R',np.eye(3)))[2,2])>.999:
            t1=copy.deepcopy(tr[0])
            if trunk_fix(o,cr[0],t1) and (np.abs(np.array(t1['center'])-tr[0]['center']).max()>.05 or abs(t1['size'][2]-tr[0]['size'][2])>.05):
                tr[0].update(center=t1['center'],size=t1['size'])
                o.setdefault('provenance',{})['t78_trunk']='trunk under crown centre, foot on LiDAR ground'; rebox(o); log.append(o['id'])
        out.append(o); continue

    if len(cr)!=1 or cr[0].get('shape')!='ell' or max(cr[0]['size'][:2])<TW:
        out.append(o); continue
    c=np.array(cr[0]['center']);h=np.array(cr[0]['size'])/2
    i=PT.query_ball_point(c[:2],float(max(h[:2])))
    X=P[i] if i else np.zeros((0,3))
    if len(X):
        d=((X-c)/h); X=X[(d**2).sum(1)<=1.05]
    if len(X):
        f0=gz(c[0],c[1])
        X=X[X[:,2]>f0+1.0] if f0 is not None else X[:0]
    if len(X)<MINP:
        log.append(f"{o['id']}: skip, {len(X)} pts"); out.append(o); continue
    k=int(np.clip(round((2*h[0])*(2*h[1])/(CELL*CELL)),2,8))
    np.random.seed(0); cen,lab=kmeans2(X[:,:2],k,minit='++',seed=0)
    new=[]
    for j in range(k):
        Y=X[lab==j]
        if len(Y)<15: continue
        m=np.median(Y[:,:2],0); r=float(np.percentile(np.linalg.norm(Y[:,:2]-m,axis=1),90))+.3
        r=float(np.clip(r,.8,CELL*0.6)); zl,zt=np.percentile(Y[:,2],[10,97]); f=gz(*m)
        if f is None: continue
        u=(m-c[:2])/h[:2]; e=float(np.hypot(*u))
        if e>=1: continue
        r=min(r,float((1-e)*min(h[:2])))
        if r<.6: continue
        zl=max(zl,f+1.0,c[2]-h[2]); zt=min(zt,c[2]+h[2])
        if zt-zl<.8: continue
        q=copy.deepcopy(o); q['id']=f"{o['id']}_s{j}"
        crn=copy.deepcopy(cr[0]); crn['center']=[float(m[0]),float(m[1]),float((zl+zt)/2)]; crn['size']=[2*r,2*r,float(zt-zl)]
        trn=copy.deepcopy(tr[0]) if tr else dict(shape='cyl',rgb=[.32,.27,.22],role='trunk',axis=2,R=[[1,0,0],[0,1,0],[0,0,1]])
        trn['size']=[max(.15,min(.4,.08*r)),max(.15,min(.4,.08*r)),1.0]; q['parts']=[trn,crn]; trunk_fix(q,crn,trn)
        q.setdefault('provenance',{})['t78_split']=f"split from {o['id']} ({2*h[0]:.1f} m crown, {len(X)} LiDAR pts) into {k} clusters; this one {len(Y)} pts, r {r:.1f} m"
        rebox(q); new.append(q)
    if len(new)<2:
        log.append(f"{o['id']}: skip, {len(new)} usable clusters"); out.append(o); continue
    log.append(f"{o['id']}: {2*h[0]:.1f}x{2*h[1]:.1f}x{2*h[2]:.1f} m -> {len(new)} trees"); out+=new
s['objects']=out
json.dump(s,open(fo,'w'))
print(f"{op}: {len([l for l in log if 'skip' not in str(l)])} changed")
for l in log[:40]: print(' ',l)
