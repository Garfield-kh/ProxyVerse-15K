

import argparse,json,math,os
import numpy as np
RISE=.6
a=argparse.ArgumentParser(); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
S=json.load(open(x.i)); log=[]
for o in S['objects']:
    ca=str(o.get('category')).lower()
    if 'traffic light' not in ca and 'lamp' not in ca: continue
    P=o.get('parts') or []; V=[q for q in P if 'size' in q and q.get('shape') in('cyl','box') and q['size'][2]>=max(q['size'][:2])*3 and abs(np.asarray(q.get('R',np.eye(3)),float)[2,2])>.95]
    if not V: continue
    pole=max(V,key=lambda q:q['size'][2]); pc=np.asarray(pole['center'],float)[:2]
    for q in P:
        if q is pole or 'size' not in q or 'center' not in q: continue
        s=q['size']; i=int(np.argmax(s)); oth=[s[j] for j in range(3) if j!=i]
        if s[i]<2 or max(oth)>.4: continue
        R=np.asarray(q.get('R',np.eye(3)),float); ax=R[:,i]/np.linalg.norm(R[:,i]); t=math.degrees(math.asin(min(1,abs(ax[2]))))
        if not 3<=t<=60: continue
        c=np.asarray(q['center'],float); e1=c+ax*s[i]/2; e2=c-ax*s[i]/2
        near,far=(e1,e2) if np.linalg.norm(e1[:2]-pc)<np.linalg.norm(e2[:2]-pc) else (e2,e1)
        d=far[:2]-near[:2]; L=float(np.linalg.norm(d))
        if L<1: continue
        if abs(float(far[2]-near[2]))<RISE: continue
        d=d/L; z=float(far[2]); u=np.array([d[0],d[1],0.]); up=np.array([0.,0.,1.]); w=np.cross(u,up)
        cols=[None]*3; cols[i]=u; cols[(i+1)%3]=w; cols[(i+2)%3]=np.cross(cols[i],cols[(i+1)%3])
        q['R']=np.stack(cols,1).tolist(); q['center']=[float((near[0]+far[0])/2),float((near[1]+far[1])/2),z]; q['size'][i]=L
        pz0=float(pole['center'][2])-pole['size'][2]/2; ptop=pz0+pole['size'][2]; ext=0.
        if z>ptop: ext=z+.1-ptop; pole['size'][2]=float(z+.1-pz0); pole['center'][2]=float(pz0+pole['size'][2]/2)
        log.append((o['id'],round(t,1),round(L,1),round(z-pz0,1),round(ext,1)))
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+'/arm_level_log.json','w'))
if log: json.dump(S,open(x.out+'/scene.json','w'))
print('ARM_LEVEL',len(log))
