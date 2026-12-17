#!/usr/bin/env python3
"""m_pole_lamp.py --key --in --out: change poles whose top flash labels "street lamp" to street lamp; add a road-facing arm and lamp head at the pole top. Read r_v34/r22/pole/<KEY>.json (pole_ask.py).
v2: lamp arms need LiDAR evidence (>=10 points within .6-2.2 m toward the road at pole top +/-.6 m); otherwise only put a lamp cap on the pole top. Rerunnable: first strip v1 arms and lamp heads.
Calibration (gold labels): 13 of 29 street lamps answer A, 4 of 23 poles answer A: precision 76%, misses half, prefer missing to false positives. Do not move or delete poles; only add arms and lamp heads. Write pole_lamp_log.json."""
import argparse,json,os
import numpy as np
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
a=argparse.ArgumentParser(); a.add_argument('--key',required=True); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
os.makedirs(x.out,exist_ok=True); S=json.load(open(x.i)); f=os.environ.get("ASKROOT",PP+"/r_v34/r26/ask")+f"/pole/{x.key}.json"; R=json.load(open(f)) if os.path.exists(f) else {}; log=[]
C=np.array([np.asarray(q['c2w'],float)[:3,3] for q in S['frames']]); G=[.55,.56,.58]; X=np.load(f"{PP}/a6/pts/{x.key}.npz")['X'].astype(float)
for o in S['objects']:
    pv0=o.get('provenance'); was=isinstance(pv0,dict) and 'r22_pole_lamp' in pv0
    if was: o['parts']=[p for p in o.get('parts') or [] if p.get('role') not in('arm','head')]
    elif str(o.get('category')).lower()!='pole' or R.get(o.get('id'))!='A': continue
    P=[p for p in o.get('parts') or [] if p.get('size') and p['size'][2]>=2]
    if not P: continue
    p=max(P,key=lambda q:q['size'][2]); c=np.asarray(p['center'],float); top=c[2]+p['size'][2]/2; d=C[np.argmin(np.linalg.norm(C[:,:2]-c[:2],axis=1)),:2]-c[:2]; n=np.linalg.norm(d)
    if n<.5: continue
    d=d/n; rel=X[:,:2]-c[:2]; al=rel@d; lt=np.abs(rel@np.array([-d[1],d[0]])); ev=int(((al>.6)&(al<2.2)&(lt<.5)&(np.abs(X[:,2]-top)<.6)).sum())
    if ev>=10:
        ln=float(np.clip(.3*n,.8,1.8)); e=c[:2]+d*ln; Rr=np.array([[d[0],-d[1],0],[d[1],d[0],0],[0,0,1.]]).tolist()
        o['parts']=(o.get('parts') or [])+[dict(shape='box',center=[(c[0]+e[0])/2,(c[1]+e[1])/2,top-.05],size=[ln,.08,.08],R=Rr,rgb=G,role='arm'),dict(shape='box',center=[e[0],e[1],top-.12],size=[.55,.2,.12],R=Rr,rgb=[.8,.8,.72],role='head')]
    else: o['parts']=(o.get('parts') or [])+[dict(shape='ell',center=[c[0],c[1],top+.12],size=[.34,.34,.34],R=np.eye(3).tolist(),rgb=[.8,.8,.72],role='head')]
    o['category']='street lamp'; pv=o.get('provenance'); o['provenance']=dict(pv if isinstance(pv,dict) else {'src':pv},r22_pole_lamp=1); log.append(o['id'])
json.dump(log,open(x.out+'/pole_lamp_log.json','w'))
if log: json.dump(S,open(x.out+'/scene.json','w'))
print('POLE_LAMP',len(log))
