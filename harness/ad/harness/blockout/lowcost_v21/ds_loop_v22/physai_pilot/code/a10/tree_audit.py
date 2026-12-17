
import json,os,re,sys,csv,collections,multiprocessing as mp,numpy as np
PP=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); H=PP+'/../harness_gold_v3/ds/runs'
def crowns(S):
    R=[]
    for o in S['objects']:
        if o.get('category') not in ('tree','palm tree','palm'): continue
        for p in o.get('parts') or []:
            if p.get('role')=='crown' or p.get('shape') in ('ell','sphere','cone'):
                c=np.array(p['center'],float); s=np.abs(np.array(p['size'],float)); R.append(dict(id=str(o.get('id')),c=c,s=s,R=np.array(p.get('R',np.eye(3)),float))); break
    return R
def stat(S,V):
    C=crowns(S); n=len(C)
    if n==0: return dict(n=0,chain=0,inchain=0,maxchain=0,noev=0,noev_chain=0,prefix={},rows=[])
    ev=[]
    for c in C:
        d=(V-c['c']); near=(np.abs(d[:,0])<c['s'][:2].max()/2+.5)&(np.abs(d[:,1])<c['s'][:2].max()/2+.5)&(np.abs(d[:,2])<c['s'][2]/2)
        Q=d[near];
        if len(Q): l=Q@c['R']; e=(l[:,0]/(c['s'][0]/2+.5))**2+(l[:,1]/(c['s'][1]/2+.5))**2; ev.append(int((e<=1).sum()))
        else: ev.append(0)
    ev=np.array(ev); xy=np.array([c['c'][:2] for c in C]); rad=np.array([c['s'][:2].mean()/2 for c in C]); D=np.linalg.norm(xy[:,None]-xy[None],axis=2); A=(D<(rad[:,None]+rad[None])*1.0)&(D>0)
    lab=-np.ones(n,int); k=0
    for i in range(n):
        if lab[i]>=0: continue
        st=[i]; lab[i]=k
        while st:
            u=st.pop()
            for v in np.where(A[u])[0]:
                if lab[v]<0: lab[v]=k; st.append(v)
        k+=1
    sz=np.bincount(lab); ch=[j for j in range(k) if sz[j]>=4]; inch=np.isin(lab,ch)
    pre=collections.Counter(re.sub(r'[_-]?\d.*$','',c['id'])[:14] for c in C); preC=collections.Counter(re.sub(r'[_-]?\d.*$','',C[i]['id'])[:14] for i in np.where(inch)[0])
    return dict(n=n,chain=len(ch),inchain=int(inch.sum()),maxchain=int(sz.max()),noev=int((ev<30).sum()),noev_chain=int(((ev<30)&inch).sum()),prefix=dict(pre),prefix_chain=dict(preC),sp=[round(float(np.median(rad)),1)],ev_med=int(np.median(ev)))
def job(t):
    run,k=t; d=f'{H}/{run}/{k}'; s=open(d+'/cur.txt').read().strip(); S=json.load(open(s)); z=np.load(f'{PP}/a6/pts/{k}.npz'); V=z['X'][z['L']==8].astype(np.float64)
    r=stat(S,V); g=f'{PP}/gold/hfinal/{k}/scene.json'
    r.update(run=run,key=k);
    if os.path.exists(g): r['gold']={x:y for x,y in stat(json.load(open(g)),V).items() if x in('n','chain','inchain','maxchain','noev')}
    return r
if __name__=='__main__':
    T=[(r['run'],r['key']) for r in csv.DictReader(open(PP+'/code/a9/cmp_a9b.tsv'),delimiter='\t')]
    with mp.Pool(12) as p: R=p.map(job,T,1)
    json.dump(R,open('tree_audit.json','w'))
    R.sort(key=lambda r:-r['inchain'])
    print('tot trees',sum(r['n'] for r in R),'inchain',sum(r['inchain'] for r in R),'segs chain>=1',sum(r['chain']>0 for r in R),'noev',sum(r['noev'] for r in R))
    for r in R[:26]: print(r['key'][7:],'n',r['n'],'chains',r['chain'],'inchain',r['inchain'],'max',r['maxchain'],'noev',r['noev'],'noev_in',r['noev_chain'],'evmed',r.get('ev_med'),r.get('prefix_chain'),'G',r.get('gold'))
