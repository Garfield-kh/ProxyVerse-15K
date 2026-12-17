

import argparse,json,os,sys
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.ndimage import label
PP=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')); import w2lib as W
a=argparse.ArgumentParser(); a.add_argument('--key',required=True); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
S=json.load(open(x.i)); K=x.key; O=S['objects']; d=np.load(f"{PP}/a6/pts/{K}.npz"); X=d['X'].astype(float); L=d['L']; C=W.cams_xy(S); Ld=W.Lidar(K); T=cKDTree(C[:,:2]); add=[]; log=[]; CONC=[.68,.68,.66]; RAIL=[.5,.52,.55]
def gz(xy,f):
    g=Ld.ground_z(xy) if Ld.ok else None
    return g if g is not None else float(C[f,2]-1.6)
def obj(i,cat,parts,c,s,R): return dict(id=i,category=cat,kind='static',parts=parts,boxes=[dict(frame=-1,center=c,size=s,R=R)],provenance=dict(r22_bridge3=1))
nb=0
for o in O:
    if not (str(o.get('id')).startswith('bridge_deck') or any(p.get('role')=='bridge_deck' for p in o.get('parts') or [])): continue
    for p in o.get('parts') or []:
        if 'size' not in p or p.get('shape')!='box': continue
        c=np.asarray(p['center'],float); s=np.asarray(p['size'],float); R=np.asarray(p.get('R',np.eye(3)),float); ex=R[:2,0]/np.linalg.norm(R[:2,0]); ey=R[:2,1]/np.linalg.norm(R[:2,1]); f=int(T.query(c[:2])[1]); t=C[min(f+2,len(C)-1),:2]-C[max(f-2,0),:2]; t=t/(np.linalg.norm(t)+1e-6)
        q0=(R.T@(C-c).T).T
        if s[2]>3 or min(s[:2])<8 or not (np.abs(q0[:,:2])<=s[:2]/2).all(1).any(): continue
        a1,a2,ln,wd=(ex,ey,s[0],s[1]) if abs(ey@t)>=abs(ex@t) else (ey,ex,s[1],s[0])
        zt=c[2]+s[2]/2; zb=c[2]-s[2]/2; nb+=1; Rr=np.array([[a1[0],-a1[1],0],[a1[1],a1[0],0],[0,0,1.]]).tolist(); rp=[]
        for sd in (-1,1):
            ctr=c[:2]+a2*sd*(wd/2-.1)
            for zr in (zt+1.05,zt+.55): rp.append(dict(shape='box',center=[ctr[0],ctr[1],zr],size=[float(ln),.07,.07],R=Rr,rgb=RAIL,role='rail'))
            for sv in np.arange(-ln/2,ln/2+.01,3.):
                q=ctr+a1*sv; rp.append(dict(shape='box',center=[q[0],q[1],zt+.55],size=[.08,.08,1.1],R=Rr,rgb=RAIL,role='post'))
        add.append(obj(f"br3_{nb}_rail",'fence',rp,[c[0],c[1],zt+.55],[float(ln),float(wd),1.2],Rr))
        dd=X[:,:2]-c[:2]; m=(np.abs(dd@a1)<=ln/2)&(np.abs(dd@a2)<=wd/2)&(X[:,2]<zb-.5)&(L!=8); Pm=X[m]; npz=0
        if len(Pm) and os.environ.get('BR3_PIER')=='1':
            cc=np.round(Pm[:,:2]).astype(int); cell,inv,cnt=np.unique(cc,axis=0,return_inverse=True,return_counts=True); colc=[]
            for ci,c0 in enumerate(cell):
                if cnt[ci]<12 or T.query(c0.astype(float))[0]<3.5: continue
                zr=Pm[inv==ci,2]; g0=gz(c0.astype(float),f)
                if np.percentile(zr,90)-np.percentile(zr,10)>=.6*(zb-g0): colc.append(c0)
            if colc:
                lo=np.min(colc,0)-1; A=np.array(colc)-lo; M=np.zeros(A.max(0)+2,np.uint8); M[A[:,0],A[:,1]]=1; lb,n2=label(M,structure=np.ones((3,3)))
                for c2 in range(1,n2+1):
                    pts=np.argwhere(lb==c2)+lo
                    if len(pts)<2: continue
                    (px,py),(pw,ph),pa=cv2.minAreaRect(pts.astype(np.float32).reshape(-1,1,2)); pw=max(pw+1,.8); ph=max(ph+1,.8); g0=gz(np.array([px,py]),f); tt=np.deg2rad(pa); Rp=np.array([[np.cos(tt),-np.sin(tt),0],[np.sin(tt),np.cos(tt),0],[0,0,1.]]).tolist(); npz+=1; pc=[float(px),float(py),(g0+zb)/2]
                    add.append(obj(f"br3_{nb}_pier{npz}",'bridge',[dict(shape='box',center=pc,size=[float(pw),float(ph),zb-g0],R=Rp,rgb=CONC,role='pier')],pc,[float(pw),float(ph),zb-g0],Rp))
        log.append(dict(part=nb,ln=round(float(ln),1),wd=round(float(wd),1),zt=round(float(zt),1),piers=npz))
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+'/bridge3_log.json','w'))
if add: S['objects']=O+add; json.dump(S,open(x.out+'/scene.json','w'))
print('BRIDGE3',len(add),log)
