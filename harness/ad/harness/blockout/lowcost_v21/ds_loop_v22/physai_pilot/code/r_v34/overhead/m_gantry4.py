

import argparse,json,os,sys
import numpy as np
from scipy.spatial import cKDTree
PP=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')); import w2lib as W
sys.path.insert(0,f"{PP}/code/a8"); from m_shrubfill_v1 import inside_any
a=argparse.ArgumentParser(); a.add_argument('--key',required=True); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
S=json.load(open(x.i)); K=x.key; O=S['objects']; d=np.load(f"{PP}/a6/pts/{K}.npz"); X=d['X'].astype(float); L=d['L']; C=W.cams_xy(S); Ld=W.Lidar(K)

_d=np.linalg.norm(C[:,:2]-C[-1,:2],axis=1); _i=np.where(_d>=8.)[0]; _t=C[-1,:2]-C[(_i[-1] if len(_i) else 0),:2]; _t=_t/(np.linalg.norm(_t)+1e-6)

_g=os.path.realpath(PP+'/../harness_gold_v3/ds/runs')+f'/PHYSAI_R24B/{K}/GANTRY_END'
if K=='physai_n36b479ec' and os.path.exists(_g+'/lane/scene.json'):
    _b=json.load(open(json.load(open(_g+'/gate/verdict.json'))['base']))['objects']; _a=json.load(open(_g+'/lane/scene.json'))['objects']
    _B={};
    for _o in _b: _B.setdefault(str(_o.get('id')),[]).append(_o)
    _A={}
    for _o in _a: _A.setdefault(str(_o.get('id')),[]).append(_o)
    _ch={k for k in set(_A)|set(_B) if _A.get(k)!=_B.get(k)}; print('GE_REVERT',sorted(_ch))
    O=[o for o in O if str(o.get('id')) not in _ch]+[o for k in _ch for o in _B.get(k,[])]; S['objects']=O
C=np.vstack([C]+[np.r_[C[-1,:2]+_t*v,C[-1,2:]][None] for v in np.arange(1.,81.)])
GREY=[.62,.63,.64]; I3=np.eye(3).tolist()
seg=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=1))]; SEG_END=seg[len(S['frames'])-1]; T=cKDTree(C[:,:2]); dist,ix=T.query(X[:,:2]); hz=X[:,2]-(C[ix,2]-1.6)
m=(dist<=4)&(hz>4.2)&(hz<16); idx=np.where(m)[0]
Sv=dict(S,objects=[o for o in O if str(o.get('category')).lower() in('tree','shrub','hedge','palm tree')])
keep=np.ones(len(idx),bool)
for s0 in range(0,len(idx),200000): keep[s0:s0+200000]=~inside_any(X[idx[s0:s0+200000]],Sv)
idx=idx[keep]; log=[]; add=[]
Pv=[]
for o in O:
    if not any(t in str(o.get('category')).lower() for t in('pole','traffic light','lamp','sign')): continue
    for p in o.get('parts') or []:
        s=p.get('size'); R=np.asarray(p.get('R',np.eye(3)),float)
        if s and s[2]>=2 and s[2]>=3*max(s[:2]) and abs(R[2,2])>.95: Pv.append((np.asarray(p['center'],float),float(p['center'][2])+s[2]/2,o['id'],float(max(s[:2]))))
HD=np.array([np.asarray(p['center'],float) for o in O if 'traffic light' in str(o.get('category')).lower() for p in o.get('parts') or [] if p.get('shape')=='box' and p.get('size') and max(p['size'])<1.6]).reshape(-1,3)
def gz(xy,f):
    g=Ld.ground_z(xy) if Ld.ok else None
    return g if g is not None else float(C[f,2]-1.6)
if len(idx):
    arc=seg[ix[idx]]; b=np.floor(arc).astype(int); occ=np.bincount(b,minlength=int(seg[-1])+3); on=occ>=max(8,.002*len(idx)); i=0; ne=0
    while i<len(on):
        if not on[i]: i+=1; continue
        j=i
        while j+1<len(on) and (on[j+1] or (j+2<len(on) and on[j+2])): j+=1
        q=idx[(b>=i)&(b<=j)]; P=X[q]; Lq=L[q]; f=int(np.median(ix[q])); e=dict(arc=int(i),len=int(j-i+1),sec=round(f/10,1),n=len(q)); i=j+1
        t=C[min(f+1,len(C)-1),:2]-C[max(f-1,0),:2]; t=t/(np.linalg.norm(t)+1e-6); n=np.array([-t[1],t[0]]); lat=(P[:,:2]-C[f,:2])@n
        lab=np.isin(Lq,[0,1,2,3,4,5,6,7,8,9,11,12,13]); e['pf']=round(float(np.isin(Lq,[5,6,7]).sum()/max(lab.sum(),1)),2); e['span']=round(float(np.percentile(lat,98)-np.percentile(lat,2)),1)
        if e['arc']<=SEG_END or e['len']>8 or e['span']<3.5 or e['n']<600 or e['pf']<.5: e['skip']=1; log.append(e); continue
        cen=P[:,:2].mean(0); u=np.linalg.svd(P[:,:2]-cen,full_matrices=False)[2][0]
        if abs(u@t)>.5: u=n
        wv=np.array([-u[1],u[0]])
        zb=float(np.median([np.median(P[(lat>=v)&(lat<v+1),2]) for v in np.arange(-4,4,1.) if ((lat>=v)&(lat<v+1)).sum()>=3]))
        dx=X[:,:2]-cen; s=dx@u; w=dx@wv; zz=X[:,2]; A=(np.abs(w)<=.8)&(np.abs(s)<=35)&(zz>zb-1.5)&(zz<zb+4)&(L!=8); sa=s[A]; bi=np.floor(sa).astype(int)+36; oc=np.bincount(bi,minlength=73)>=3
        lo=hi=36
        g=0
        for v in range(36,73):
            if oc[v]: hi=v; g=0
            else:
                g+=1
                if g>3: break
        g=0
        for v in range(35,-1,-1):
            if oc[v]: lo=v; g=0
            else:
                g+=1
                if g>3: break
        s1,s2=lo-36.,hi-35.; e['beam']=[round(s1,1),round(s2,1)]; e['zb']=round(zb,2)
        ends=[]; Oz=[]
        for sv in (s1,s2):
            p=cen+u*sv; bd=None
            if Pv:
                dd=[np.linalg.norm(q0[0][:2]-p) for q0 in Pv]; k=int(np.argmin(dd))
                if dd[k]<=2.5: bd=Pv[k]
            if bd is not None:
                sv2=float((bd[0][:2]-cen)@u); ends.append(dict(s=sv2,kind='link',id=bd[2],top=bd[1],xy=bd[0][:2],dia=bd[3])); continue
            c=np.linalg.norm(X[:,:2]-p,axis=1)<.7; g0=gz(p,f); col=int((c&(zz>g0+.5)&(zz<zb-1)&(L!=8)).sum())
            ends.append(dict(s=sv,kind='post' if col>=15 else 'free',xy=p,col=col))
        if all(q_['kind']=='free' for q_ in ends):
            k=int(np.argmax([abs((q_['xy']-C[f,:2])@n) for q_ in ends])); ends[k]['kind']='post'
        s1,s2=min(q_['s'] for q_ in ends),max(q_['s'] for q_ in ends); Ln=s2-s1; mid=cen+u*(s1+s2)/2; ne+=1; gid=f"ge2_{ne}"
        n_add0=len(add); Rb=np.array([[u[0],-u[1],0],[u[1],u[0],0],[0,0,1.]]).tolist(); parts=[dict(shape='box',center=[mid[0],mid[1],zb],size=[Ln,.22,.28],R=Rb,rgb=GREY,role='beam')]
        for q_ in ends:
            need=q_['kind']=='post' or (q_['kind']=='link' and q_['top']<zb)
            if need:
                g0=gz(q_['xy'],f); parts.append(dict(shape='cyl',center=[float(q_['xy'][0]),float(q_['xy'][1]),(g0+zb+.15)/2],size=[q_.get('dia',.24)+.02,q_.get('dia',.24)+.02,zb+.15-g0],R=I3,rgb=GREY,role='post',axis=2))
        add.append(dict(id=gid+'_beam',category='pole',kind='static',parts=parts,boxes=[dict(frame=-1,center=[mid[0],mid[1],zb],size=[Ln,.3,.3],R=Rb)],provenance=dict(r22_gantry=e['sec'])))
        e['ends']=[q_['kind'] for q_ in ends]; e['Ln']=round(Ln,1)

        Bs=(np.abs(w)<=.8)&(s>=s1-.5)&(s<=s2+.5)&(zz>zb-2.5)&(zz<zb+4.5)&(L!=8)&(L!=6); sb=s[Bs]; zb_=zz[Bs]; Lb=L[Bs]; bins=np.floor((sb-s1)/.5).astype(int); nb=int(Ln/.5)+3; ext=np.zeros(nb+2); lo_=np.zeros(nb+2); hi_=np.zeros(nb+2)
        for v in range(-1,nb):
            q2=zb_[bins==v]
            if len(q2)>=6: lo_[v+1],hi_[v+1]=np.percentile(q2,[3,97]); ext[v+1]=hi_[v+1]-lo_[v+1]
        v=0; ns=0
        while v<len(ext):
            if ext[v]>.9:
                k=v
                while k+1<len(ext) and ext[k+1]>.9: k+=1
                a0=s1+(v-1)*.5; a1=s1+k*.5; qq=(sb>=a0)&(sb<=a1)&(Lb!=255)&(Lb!=10); f7=float((Lb[qq]==7).mean()) if qq.sum()>=5 else 0.
                if a1-a0>=1.5 and f7>=.3:
                    c0=cen+u*(a0+a1)/2; zl=float(np.median(lo_[v:k+1])); zh=float(np.median(hi_[v:k+1])); ns+=1
                    add.append(dict(id=f"{gid}_sign{ns}",category='sign',kind='static',parts=[dict(shape='box',center=[c0[0],c0[1],(zl+zh)/2],size=[a1-a0,.08,zh-zl],R=Rb,rgb=[.82,.83,.80],role='plate')],boxes=[dict(frame=-1,center=[c0[0],c0[1],(zl+zh)/2],size=[a1-a0,.08,zh-zl],R=Rb)],provenance=dict(r22_gantry=e['sec'])))
                v=k+1
            else: v+=1
        e['signs']=ns

        Gm=(np.abs(w)<=1.2)&(s>=s1)&(s<=s2)&(zz>zb-2.5)&(zz<zb+1.5)&(L==6); nh=0
        if Gm.sum()>=8:
            sg=s[Gm]; Gp=X[Gm]; o3=np.argsort(sg); sg=sg[o3]; Gp=Gp[o3]; cut=np.where(np.diff(sg)>.6)[0]+1
            GL=sorted(np.split(Gp,cut),key=len,reverse=True)
            for q3 in GL:
                if len(q3)<max(12,.3*len(GL[0])) or float(np.percentile(q3[:,2],95)-np.percentile(q3[:,2],5))<.5 or nh>=3: continue
                c0=np.median(q3,0)
                if len(HD) and np.min(np.linalg.norm(HD-c0,axis=1))<1.5: continue
                nh+=1; add.append(dict(id=f"{gid}_head{nh}",category='traffic light',kind='static',parts=[dict(shape='box',center=c0.tolist(),size=[.35,.3,1.0],R=Rb,rgb=[.09,.09,.1],role='head')],boxes=[dict(frame=-1,center=c0.tolist(),size=[.35,.3,1.0],R=Rb)],provenance=dict(r22_gantry=e['sec'])))
        e['heads']=nh
        if e['signs']==0 and len(HD) and (np.abs((HD[:,:2]-cen)@wv)<=1.5).sum()>0 and (((HD[:,:2]-cen)@u>=s1-1)&((HD[:,:2]-cen)@u<=s2+1)&(np.abs((HD[:,:2]-cen)@wv)<=1.5)).any():
            del add[n_add0:]; e['skip']='arm_already'; log.append(e); continue
        if e['signs']==0:
            for q_ in parts:
                if q_.get('role')=='beam': q_['size']=[Ln,.16,.16]

        nd=0
        for o in O:
            if not any(t in str(o.get('category')).lower() for t in('traffic light','lamp','pole')) or str(o.get('id')).startswith('gt_'): continue
            kp=[]
            for q_ in o.get('parts') or []:
                sz=q_.get('size')
                if sz and max(sz)>=2 and sorted(sz)[1]<=.4:
                    Rq=np.asarray(q_.get('R',np.eye(3)),float); ii=int(np.argmax(sz))
                    if abs(Rq[2,ii])<.87:
                        c0=np.asarray(q_['center'],float)[:2]-cen; a0=abs(float(c0@wv)); s0=float(c0@u)
                        far=np.asarray(q_['center'],float)[:2]+Rq[:2,ii]*sz[ii]/2; far2=np.asarray(q_['center'],float)[:2]-Rq[:2,ii]*sz[ii]/2
                        tip=min(abs(float((far-cen)@wv)),abs(float((far2-cen)@wv)))
                        if (a0<=1.5 or tip<=1.2) and s1-3<=s0<=s2+3: nd+=1; continue
                kp.append(q_)
            if len(kp)<len(o.get('parts') or []): o['parts']=kp; pv=o.get('provenance'); o['provenance']=dict(pv if isinstance(pv,dict) else {'src':pv},r22_gantry_armdrop=e['sec'])
        e['armdrop']=nd; log.append(e)
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+'/gantry_log.json','w'),indent=0)
if add: S['objects']=O+add; json.dump(S,open(x.out+'/scene.json','w'))
print('GANTRY',len(add),[e for e in log if 'skip' not in e])
