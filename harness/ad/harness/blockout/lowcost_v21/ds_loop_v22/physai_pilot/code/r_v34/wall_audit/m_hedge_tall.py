

import argparse,copy,json,math,os
import numpy as np
a=argparse.ArgumentParser(); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
S=json.load(open(x.i)); log=[]
for o in S['objects']:
    if str(o.get('category')).lower()!='hedge': continue
    P=o.get('parts') or []; new=[]; ch=False
    for q in P:
        s=q.get('size')
        if q.get('shape')!='box' or not s or s[2]<=2.5: new.append(q); continue
        R=np.asarray(q.get('R',np.eye(3)),float); i=0 if s[0]>=s[1] else 1; L=s[i]; t=s[1-i]; h=s[2]; ax=R[:,i]; n=max(1,math.ceil(L/min(h,6.))); l=L/n; c=np.asarray(q['center'],float); ch=True
        for k in range(n):
            e=copy.deepcopy(q); e['shape']='ell'; sz=[0,0,h]; sz[i]=l; sz[1-i]=max(t,.7*l); e['size']=sz; e['center']=(c+ax*((k+.5)*l-L/2)).tolist(); new.append(e)
        log.append((o['id'],[round(v,1) for v in s],n))
    if ch: o['parts']=new; o['category']='shrub'; o['provenance']=dict(o.get('provenance') or {},r21_hedge_tall='tall hedge box -> ellipsoid row')
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+'/hedge_tall_log.json','w'))
if log: json.dump(S,open(x.out+'/scene.json','w'))
print('HEDGE_TALL',len(log))
