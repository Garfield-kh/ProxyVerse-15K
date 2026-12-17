#!/usr/bin/env python3
"""m_bare_tree.py --key --in --out: replace trees labeled bare by DeepSeek flash with a trunk + 3-8 branches, no solid crown (shape specified).
Read r_v34/r22/bare/<KEY>.json (bare_ask.py): replace near trees where flash answers B; if within a segment B is >=60% of near A+B answers, also replace unqueried (far) trees by the segment-level season; trees answered A/C stay unchanged.
Branches are determined by the original crown: sample points on the crown ellipsoid surface, branch points on the upper half of the trunk, branch radius follows the trunk. Trunk radius cap .5 m. For bare trees at the same location (trunk distance <1.5 m), keep only the one with the largest crown (n29b overlap). Write bare_tree_log.json."""
import argparse,json,math,os,zlib
import numpy as np
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
a=argparse.ArgumentParser(); a.add_argument('--key',required=True); a.add_argument('--in',dest='i',required=True); a.add_argument('--out',required=True); x=a.parse_args()
os.makedirs(x.out,exist_ok=True); S=json.load(open(x.i)); f=os.environ.get("ASKROOT",PP+"/r_v34/r26/ask")+f"/bare/{x.key}.json"; R=json.load(open(f)) if os.path.exists(f) else {}
nA=sum(v=='A' for v in R.values()); nB=sum(v=='B' for v in R.values()); season=(nA+nB)>=5 and nB/(nA+nB)>=.6 and os.environ.get('BT_SEASON','1')=='1'; BR=[.30,.26,.22]; I3=np.eye(3).tolist(); log=dict(nA=nA,nB=nB,season=bool(season),done=[])
def cylR(d):
    d=d/np.linalg.norm(d); t=np.array([1.,0,0]) if abs(d[0])<.9 else np.array([0,1.,0]); u=np.cross(t,d); u/=np.linalg.norm(u); return np.stack([u,np.cross(d,u),d],1).tolist()
def cyl(p,q,w):
    p=np.asarray(p,float); q=np.asarray(q,float); return dict(shape='cyl',center=((p+q)/2).tolist(),size=[w,w,float(np.linalg.norm(q-p))],R=cylR(q-p),rgb=BR,role='branch',axis=2)
KB=[k for k,v in R.items() if v=='B']; MX=int(os.environ.get('BT_MAX','0')) or len(KB); KB=set(KB[:MX])  # R is sorted by crop width; BT_MAX keeps only the largest N trees (used when err_c exceeds tolerance)
B=[]
for o in S['objects']:
    if str(o.get('category')).lower()!='tree': continue
    cr=[p for p in o.get('parts') or [] if p.get('role')=='crown']; tk=[p for p in o.get('parts') or [] if p.get('role')=='trunk']
    if not cr: continue
    c=np.asarray(cr[0]['center'],float); k=f"{round(c[0])}_{round(c[1])}"; v=R.get(k)
    if (v=='B' and k in KB) or (season and v is None): B.append((o,cr,tk,c))
B.sort(key=lambda t:-max(t[1][0]['size'])); seen=[]; drop=set()
for o,cr,tk,c in B:
    xy=np.asarray(tk[0]['center'],float)[:2] if tk else c[:2]
    if any(np.linalg.norm(xy-q)<1.5 for q in seen): drop.add(o['id']); continue
    seen.append(xy); s=cr[0]['size']; hx,hy,hz=s[0]/2,s[1]/2,s[2]/2; top=c[2]+hz
    z0=float(tk[0]['center'][2])-tk[0]['size'][2]/2 if tk else c[2]-hz-1.; H=top-z0; w=min(.5,float(tk[0]['size'][0]) if tk else .3); w=max(w,.14)
    rng=np.random.default_rng(zlib.crc32(o['id'].encode())); n=int(np.clip(3+H//3,3,7)); zt=z0+.72*H; base=np.array([xy[0],xy[1],z0])
    tip=np.array([xy[0],xy[1],zt]); parts=[dict(shape='cyl',center=((base+tip)/2).tolist(),size=[w,w,zt-z0],R=I3,rgb=BR,role='trunk',axis=2)]
    a0=rng.uniform(0,2*math.pi); bw=float(np.clip(w*.4,.07,.2))
    for j in range(n):
        az=a0+2*math.pi*j/n+rng.uniform(-.3,.3); el=rng.uniform(.5,1.15); fz=z0+H*rng.uniform(.42,.68); e=np.array([c[0]+.92*hx*math.cos(az)*math.cos(el),c[1]+.92*hy*math.sin(az)*math.cos(el),c[2]+.92*hz*math.sin(el)]); parts.append(cyl([xy[0],xy[1],fz],e,bw))
    parts.append(cyl(tip,[c[0],c[1],top-.05*H],bw))
    o['parts']=parts; o['category']='bare tree'; pv=o.get('provenance'); o['provenance']=dict(pv if isinstance(pv,dict) else {'src':pv},r22_bare=R.get(f"{round(c[0])}_{round(c[1])}",'season')); log['done'].append(o['id'])
S['objects']=[o for o in S['objects'] if o.get('id') not in drop]; log['drop']=sorted(drop); json.dump(log,open(x.out+'/bare_tree_log.json','w'))
if log['done']: json.dump(S,open(x.out+'/scene.json','w'))
print('BARE_TREE',len(log['done']),'drop',len(drop),'season',season,nA,nB)
