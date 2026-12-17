

import argparse,json,math,os
a=argparse.ArgumentParser(); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
S=json.load(open(x.i)); log=[]
for o in S['objects']:
    if str(o.get('category')).lower()!='tree': continue
    P=o.get('parts') or []; E=[q for q in P if q.get('shape')=='ell' and 'size' in q]; C=[q for q in P if q.get('shape')=='cyl' and 'size' in q]
    if not E: continue
    q=max(E,key=lambda q:q['size'][0]*q['size'][1]*q['size'][2]); s=list(q['size']); s0=list(s); t=max([c['size'][2] for c in C],default=0); fl=[]
    L=max(s[:2]); Sh=max(min(s[:2]),.01)
    if L>=14: f=13./L; s[0]*=f; s[1]*=f; fl.append('HUGE')
    L=max(s[:2]); Sh=max(min(s[:2]),.01)
    if L/Sh>=2.5 and L>=6:
        nl=L/1.25; ns=nl/2.
        if s[0]>=s[1]: s[0],s[1]=nl,max(s[1],ns)
        else: s[1],s[0]=nl,max(s[0],ns)
        fl.append('BLADE')
    L=max(s[:2])
    if s[2]/L<.4 and L>=4: s[2]=L*.5; fl.append('DISC')
    if t>=2*s[2] and t>=6:
        nh=min(t*.6,8.); s[2]=max(s[2],min(nh,max(s[:2]))); fl.append('LOLLI')
    if not fl: continue
    v0=math.pi/6*s0[0]*s0[1]*s0[2]; v1=math.pi/6*s[0]*s[1]*s[2]; cap=max(v0,55.)
    if v1>cap: f=(cap/v1)**(1/3.); s=[v*f for v in s]; fl.append('VCAP')
    z0=q['center'][2]-s0[2]/2; q['size']=s; q['center'][2]=z0+s[2]/2; log.append((o['id'],fl,[round(v,1) for v in s0],[round(v,1) for v in s]))
os.makedirs(x.out,exist_ok=True); json.dump(S,open(x.out+'/scene.json','w')); json.dump(log,open(x.out+'/tree_shape_log.json','w')); print('TREE_SHAPE',len(log))
