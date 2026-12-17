

import argparse,json,os,sys
import numpy as np
PP=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0,f"{PP}/code/a8"); from m_shrubfill_v1 import inside_any
a=argparse.ArgumentParser(); a.add_argument('--key',required=True); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
S=json.load(open(x.i)); O=S['objects']; X=np.load(f"{PP}/a6/pts/{x.key}.npz")['X'].astype(float)
VEG=('tree','shrub','hedge','palm tree')
Sv=dict(S,objects=[o for o in O if str(o.get('category')).lower() in VEG]); drop=[]; log=[]; add=[]
tr=[];
for o in O:
    if str(o.get('category')).lower() not in ('tree','palm tree'): continue
    t=[p for p in o.get('parts') or [] if p.get('role')=='trunk']; c=[p for p in o.get('parts') or [] if p.get('role')=='crown' and p.get('rgb')]
    if t: tr.append((np.asarray(t[0]['center'],float)[:2],c[0]['rgb'] if c else [.34,.51,.29]))
TP=np.array([t[0] for t in tr]) if tr else np.zeros((0,2)); I3=np.eye(3).tolist()
def sub(q,n=6000): return q if len(q)<n else q[::len(q)//n+1]
for o in O:
    if not (str(o.get('id')).startswith('a9wf_') or 'a9_wall_fill' in (o.get('provenance') or {})): continue
    for p in o.get('parts') or []:
        s=p.get('size')
        if not s or p.get('shape')!='box': continue
        L=max(s[:2]); h=s[2]; R=np.asarray(p.get('R',np.eye(3)),float); ax=R[:2,0] if s[0]>=s[1] else R[:2,1]; ax=ax/np.linalg.norm(ax); nr=np.array([-ax[1],ax[0]]); c=np.asarray(p['center'],float); z0=c[2]-h/2
        d=X[:,:2]-c[:2]; al=d@ax; dn=d@nr; zz=X[:,2]-z0; m=(np.abs(al)<=L/2)&(zz>.3)
        Q=X[m&(np.abs(dn)<=.5)&(zz<h)]
        if len(Q)<30: log.append((o['id'],round(L,1),round(h,1),len(Q),None,0)); continue
        f=float(inside_any(sub(Q,4000),Sv).mean())
        if f<.7: log.append((o['id'],round(L,1),round(h,1),len(Q),round(f,2),0)); break
        drop.append(o['id'])
        B=sub(X[m&(np.abs(dn)<=1.5)&(zz<h+4)],40000); B=B[~inside_any(B,Sv)]; n0=len(add)
        ba=(B[:,:2]-c[:2])@ax; bn=(B[:,:2]-c[:2])@nr; nw=max(1,int(round(L/5.))); w=L/nw
        for k in range(nw):
            lo=-L/2+k*w; q=(ba>=lo)&(ba<lo+w)
            if q.sum()<40: continue
            P=B[q]; cu=float(np.median(ba[q])); cn=float(np.median(bn[q])); xy=c[:2]+ax*cu+nr*cn
            if len(TP) and np.min(np.linalg.norm(TP-xy,axis=1))<2.5: continue
            top=float(np.percentile(P[:,2],97)); bot=float(np.percentile(P[:,2],5))
            if top-z0<1.5: continue
            bot=max(bot,z0+.8); hc=max(1.5,top-bot); wa=float(np.clip(4*ba[q].std(),2.,w*1.2)); wn=float(np.clip(4*bn[q].std(),1.5,5.)); cz=(top+bot)/2
            rgb=tr[int(np.argmin(np.linalg.norm(TP-xy,axis=1)))][1] if len(TP) else [.34,.51,.29]
            Rc=np.array([[ax[0],-ax[1],0],[ax[1],ax[0],0],[0,0,1.]]).tolist(); th=cz-z0
            parts=[dict(shape='cyl',center=[xy[0],xy[1],z0+th/2],size=[.35,.35,th],R=I3,rgb=[.32,.27,.22],role='trunk',axis=2),dict(shape='ell',center=[xy[0],xy[1],cz],size=[wa,wn,hc],R=Rc,rgb=rgb,role='crown')]
            add.append(dict(id=f"wt2_{o['id'][5:]}_{k}",category='tree',kind='static',parts=parts,boxes=[dict(frame=-1,center=[xy[0],xy[1],(z0+top)/2],size=[wa,wn,top-z0],R=Rc)],provenance=dict(r22_wall_tree2=o['id'])))
        log.append((o['id'],round(L,1),round(h,1),len(Q),round(f,2),len(add)-n0)); break
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+'/wall_tree2_log.json','w')); D=set(drop); S['objects']=[o for o in O if o.get('id') not in D]+add
if D: json.dump(S,open(x.out+'/scene.json','w'))
print('WALL_TREE2 walls',len(D),'/',len(log),'trees',len(add))
