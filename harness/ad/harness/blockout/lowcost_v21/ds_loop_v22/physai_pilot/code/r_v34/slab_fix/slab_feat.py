

import json,os,sys,numpy as np
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0,PP+"/code/road45"); import r45_common as RC
sys.path.insert(0,PP+"/code/a6"); import m_reclass_a6_v7 as M
DMAX=float(os.environ.get('DMAX',70))
CATS=('wall','fence','building','other','barrier','sign','billboard','bridge','structure','noise barrier')
SEM={0:'gnd',1:'gnd',9:'gnd',2:'bld',3:'wall',4:'wall',5:'pole',6:'pole',7:'pole',8:'veg',10:'sky'}
def rects(o):
    R=[]
    for p in (o.get('parts') or []):
        if 'center' in p and 'size' in p: R.append((np.array(p['center'],float),np.abs(np.array(p['size'],float)),np.array(p.get('R',np.eye(3)),float)))
    if not R and len(o.get('poly') or [])>=3:
        q=np.array(o['poly'],float); h=float(o.get('height') or 0)
        c=np.array([(q[:,0].min()+q[:,0].max())/2,(q[:,1].min()+q[:,1].max())/2,q[:,2].min()+h/2]); R.append((c,np.array([np.ptp(q[:,0]),np.ptp(q[:,1]),h]),np.eye(3)))
    return R
def feat(c,s,Rm,X,L,F,C,G):

    zax=np.argmax(np.abs(Rm[2,:])); hor=[i for i in range(3) if i!=zax]; a=hor[0] if s[hor[0]]>=s[hor[1]] else hor[1]; t=hor[1] if a==hor[0] else hor[0]
    La,Lt,Lv=s[a],s[t],s[zax]; ua,ut,uv=Rm[:,a],Rm[:,t],Rm[:,zax]
    r=dict(L=round(float(La),1),T=round(float(Lt),2),H=round(float(Lv),1),xyz=np.round(c,1).tolist())
    g0=float(G(c[None,:2])[0]) if G is not None else 0.; r['lift']=round(float(c[2]-Lv/2-g0),1)
    Q=X-c; qa,qt,qv=Q@ua,Q@ut,Q@uv
    rough=(np.abs(qa)<La/2+.5)&(np.abs(qv)<Lv/2+.5)
    pad=0.4
    on=rough&(np.abs(qt)<Lt/2+pad)&(np.abs(qa)<=La/2+.4)&(np.abs(qv)<=Lv/2+.4)
    n=int(on.sum()); r['n']=n
    lab=L[on]; lm=lab!=255; r['nlab']=int(lm.sum())
    sem={}
    if lm.sum():
        u,cn=np.unique([SEM.get(int(x),'oth') for x in lab[lm]],return_counts=True); sem={k:round(float(v/lm.sum()),2) for k,v in zip(u,cn)}
    r['sem']=sem
    na=max(int(round(La)),1)
    if n>=5:
        ia=np.clip(((qa[on]+La/2)/La*na).astype(int),0,na-1)
        hist=np.bincount(ia,minlength=na); r['cov_L']=round(float((hist>0).mean()),3); r['top2']=round(float(np.sort(hist)[-2:].sum()/n),3)
        zag=X[on,2]-G(X[on,:2]) if G is not None else X[on,2]
        lowm=(zag>0.3)&(zag<2.0); h2=np.bincount(ia[lowm],minlength=na) if lowm.any() else np.zeros(na); r['cov_low']=round(float((h2>0).mean()),3)
        midm=(zag>=2.0)&(zag<4.0); h3=np.bincount(ia[midm],minlength=na) if midm.any() else np.zeros(na); r['cov_mid']=round(float((h3>0).mean()),3)
        nv=max(int(Lv/.5),1);nb=max(int(La/.5),1); ib=np.clip(((qa[on]+La/2)/La*nb).astype(int),0,nb-1); iv=np.clip(((qv[on]+Lv/2)/Lv*nv).astype(int),0,nv-1); Gd=np.zeros((nb,nv),bool); Gd[ib,iv]=True; r['fill']=round(float(Gd.mean()),3)
        P=np.c_[qa[on],qv[on]]; w=np.linalg.eigvalsh(np.cov(P.T)+1e-9*np.eye(2))[::-1]; r['lin2']=round(float(1-np.sqrt(w[1]/max(w[0],1e-9))),3)
    else:
        r.update(cov_L=0.,top2=0.,cov_low=0.,cov_mid=0.,fill=0.,lin2=0.)

    SUB=4; Q=Q[::SUB]; o=C[F[::SUB]][:,:3,3]; qo=o-c; to,tx=qo@ut,Q@ut
    cross=(np.sign(to)!=np.sign(tx))&(np.abs(tx)>Lt/2+.8)&(np.abs(to)>Lt/2)
    tt=to[cross]/(to[cross]-tx[cross]); hit=qo[cross]+tt[:,None]*(Q[cross]-qo[cross]); ha,hv=hit@ua,hit@uv
    ins=(np.abs(ha)<La/2)&(np.abs(hv)<Lv/2); npen=int(ins.sum())*SUB
    r['npen']=npen; d=npen+n; r['pen']=round(npen/d,3) if d else 0.
    if npen:
        hz=(hit[ins]+c)[:,2]; bot=c[2]-Lv/2; lowp=int((hz<bot+3).sum())*SUB
    else: lowp=0
    if n>=5 and G is not None: nl=int(((X[on,2]-G(X[on,:2]))<3).sum())
    else: nl=0
    r['pen_low']=round(lowp/(lowp+nl),3) if lowp+nl else 0.
    return r
def main(k,sp,out):
    S=json.load(open(sp)); z=np.load(f'{PP}/a6/pts/{k}.npz'); X=z['X'].astype(np.float64); L=z['L']; F=z['F'].astype(int)
    seq=RC.seq_of(k); _,C=RC.cams(seq); C=np.array(C); F=np.clip(F,0,len(C)-1)
    G=M.AdrefGround(k); ego=C[:,:3,3]
    with open(out,'a') as f:
        for o in S['objects']:
            if o.get('kind')=='dynamic': continue
            cat=str(o.get('category'))
            if cat not in CATS: continue
            for pi,(c,s,Rm) in enumerate(rects(o)):
                ss=np.sort(s)
                if ss[-1]*ss[-2]<20 or ss[-1]<3: continue
                if np.linalg.norm(ego[:,:2]-c[:2],axis=1).min()>DMAX: continue
                r=feat(c,s,Rm,X,L,F,C,G); r.update(key=k,id=o['id'],cat=cat,pi=pi,prov=(list(o['provenance'].keys())[0] if isinstance(o.get('provenance'),dict) and o['provenance'] else str(o.get('provenance') or '')[:30]),dcam=round(float(np.linalg.norm(ego[:,:2]-c[:2],axis=1).min()),1)); f.write(json.dumps(r)+'\n')
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3])
