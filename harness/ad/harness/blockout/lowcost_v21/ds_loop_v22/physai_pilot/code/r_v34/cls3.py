

import json,os,sys,re,copy,numpy as np
from scipy.spatial import cKDTree
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot"); H=os.path.realpath(PP+"/../harness_gold_v3/ds/runs")
A_LIFT,A_HMIN,A_RATIO,A_AREA,A_D=3.5,.5,.6,60.,60.; B_L,B_H,B_N,B_NS,B_S=8.,3.,30,.5,.3; UNDER_N=30
WALLCAT=('wall','fence','barrier','guard rail','guardrail','structure')
GR=dict(bld=(2,),wall=(3,4),veg=(8,),pole=(5,6,7),gnd=(0,1,9),sky=(10,))
def corners(p):
    c=np.array(p['center'],float); e=np.abs(np.array(p['size'],float))/2; R=np.array(p.get('R',np.eye(3)),float); return np.array([[a,b,g] for a in(-1,1) for b in(-1,1) for g in(-1,1)])*e@R.T+c
class Ctx:
    def __init__(s,key,S):
        z=np.load(f'{PP}/a6/pts/{key}.npz'); s.X,s.L=z['X'].astype(np.float64),z['L']; s.G=s.X[np.isin(s.L,(0,1,9))]; s.T=cKDTree(s.G[:,:2]) if len(s.G) else None; s.N=s.X[~np.isin(s.L,(0,1,9,10))]
        s.cam=np.array([np.array(f['c2w'],float)[:3,3] for f in S['frames']])
    def gz(s,xy):
        if s.T is not None:
            d,i=s.T.query(xy,k=30,distance_upper_bound=8.); i=i[np.isfinite(d)]
            if len(i)>=8: return float(np.median(s.G[i,2]))
        j=int(np.argmin(((s.cam[:,:2]-xy)**2).sum(1))); return float(s.cam[j,2]-1.6)
    def dc(s,xy): return float(np.sqrt(((s.cam[:,:2]-xy)**2).sum(1)).min())
def members(o):
    pv=o.get('provenance'); return [str(m) for m in ((pv.get('members') if isinstance(pv,dict) else None) or [])]
def det_A(c,S):
    R=[]
    for o in S['objects']:
        if str(o.get('category')) not in('building','house'): continue
        if len(o.get('poly') or [])>=3:
            q=np.array(o['poly'],float); x,y=q[:,0],q[:,1]; a=.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1))); z0=float(q[:,2].min()); h=float(o.get('height') or 0); AT=[(None,a,z0,h,q[:,:2].mean(0))]
        else:
            AT=[]
            for i,p in enumerate(o.get('parts') or o.get('boxes') or []):
                if 'center' not in p or 'size' not in p or p.get('shape','box')!='box': continue
                C=corners(p); Rm=np.array(p.get('R',np.eye(3)),float); up=int(np.argmax(np.abs(Rm[2]))); sz=np.abs(np.array(p['size'],float)); hh=[j for j in range(3) if j!=up]
                AT.append((i,float(sz[hh[0]]*sz[hh[1]]),float(C[:,2].min()),float(C[:,2].max()-C[:,2].min()),np.array(p['center'][:2],float)))
        for i,a,z0,h,xy in AT:
            if a<A_AREA: continue
            d=c.dc(xy)
            if d>A_D: continue
            g=c.gz(xy); lf=z0-g
            if lf>=A_LIFT and h>A_HMIN and lf/h>=A_RATIO:
                r=np.sqrt(a/np.pi); m=(np.linalg.norm(c.N[:,:2]-xy,axis=1)<=r)&(c.N[:,2]>g+.5)&(c.N[:,2]<z0-.2)
                R.append(dict(id=str(o['id']),part=i,area=round(a,1),lift=round(lf,2),h=round(h,2),d=round(d,1),g=round(g,2),z0=round(z0,2),under=int(m.sum()),mem=members(o)[:3]))
    return R
def det_B(c,S):
    R=[]
    for o in S['objects']:
        cat=str(o.get('category'))
        if not(cat in WALLCAT or str(o['id']).startswith('a9wf')) or o.get('kind')=='dynamic': continue
        for i,b in enumerate(o.get('parts') or o.get('boxes') or []):
            if 'center' not in b or 'size' not in b or b.get('shape','box')!='box': continue
            Rm=np.array(b.get('R',np.eye(3)),float); up=int(np.argmax(np.abs(Rm[2]))); H_=abs(b['size'][up]); hs=sorted(abs(b['size'][j]) for j in range(3) if j!=up)
            if hs[1]<B_L or H_<B_H: continue
            e=np.abs(np.array(b['size'],float))/2+.5; m=np.all(np.abs((c.X-np.array(b['center'],float))@Rm)<=e,axis=1); lab=c.L[m]; lab=lab[lab!=255]
            if len(lab)<B_N: continue
            fr={g:float(np.isin(lab,v).mean()) for g,v in GR.items()}; ng=max(1-fr['gnd']-fr['sky'],1e-3); ns,su=(fr['veg']+fr['pole'])/ng,(fr['bld']+fr['wall'])/ng
            if ns>=B_NS and su<B_S: R.append(dict(id=str(o['id']),part=i,L=round(hs[1],1),H=round(H_,1),nlab=len(lab),ns=round(ns,3),su=round(su,3),veg=round(fr['veg'],3),pole=round(fr['pole'],3),d=round(c.dc(np.array(b['center'][:2])),1)))
    return R
def det_C(carve_dir):
    try: return [i['id'] for i in json.load(open(carve_dir+'/carve.json'))['items'] if i['act']=='gantry']
    except Exception: return []
def bridge_log(k):
    for r in('PHYSAI_R_v34_A9','PHYSAI_R_v34_B2','PHYSAI_R_v34_B3'):
        p=f'{H}/{r}/{k}/BRIDGE_GATE/lane/m_bridge_gate_log.json'
        if os.path.exists(p): return json.load(open(p))
    return dict(removed=[],kept=[])
def fix(arm,k,sp,od,cd=None):
    S=json.load(open(sp)); c=Ctx(k,S); rep=dict(key=k,arm=arm,A=[],B=[],C=[]); byid={str(o['id']):o for o in S['objects']}; drop=set(); gid=[]
    if 'C' in arm and cd:
        gid=det_C(cd)
        if gid:
            N={str(o['id']):o for o in json.load(open(cd+'/s.json'))['objects']}
            for i in gid:
                if i in byid and i in N: byid[i].clear(); byid[i].update(N[i]); rep['C'].append(i)
    if 'A' in arm:
        bl=bridge_log(k); rm={str(x['id']) for x in bl.get('removed',[])}; kp={str(x['id']) for x in bl.get('kept',[])}
        for a in det_A(c,S):
            o=byid[a['id']]; md=[m for m in a['mem'] if m.startswith('bridge_deck')] or ([a['id']] if a['id'].startswith('bridge_deck') else [])
            if md:
                if any(m in rm for m in md): drop.add(a['id']); a['act']='del_deck'
                elif any(m in kp for m in md): a['act']='keep_bridge'
                else: a['act']='keep_deck_nolog'
            elif a['under']>=UNDER_N:
                a['act']='extend'
                if a['part'] is None:
                    q=[[x,y,a['g']] for x,y,*_ in o['poly']]; o['poly']=q; o['height']=float(o.get('height') or 0)+a['z0']-a['g']
                else:
                    p=(o.get('parts') or o['boxes'])[a['part']]; top=np.array(p['center'][2])+a['h']/2; p['center'][2]=float((top+a['g'])/2); Rm=np.array(p.get('R',np.eye(3)),float); up=int(np.argmax(np.abs(Rm[2]))); p['size'][up]=float(top-a['g'])
            else: drop.add(a['id']) if a['part'] is None or len(o.get('parts') or [])<=1 else (o['parts'].__setitem__(a['part'],None)); a['act']='del_float'
            rep['A'].append(a)
        for o in S['objects']:
            if o.get('parts') and None in o['parts']: o['parts']=[p for p in o['parts'] if p is not None]
    if 'B' in arm:
        hit={}
        for b in det_B(c,S):
            if b['id'] in gid: continue
            hit.setdefault(b['id'],[]).append(b); rep['B'].append(b)
        for i,bs in hit.items():
            o=byid[i]; n=len(o.get('parts') or o.get('boxes') or [])
            if o.get('parts') and len(bs)<n: idx={b['part'] for b in bs}; o['parts']=[p for j,p in enumerate(o['parts']) if j not in idx]
            else: drop.add(i)
    S['objects']=[o for o in S['objects'] if str(o['id']) not in drop]; rep['dropped']=sorted(drop); os.makedirs(od,exist_ok=True)
    changed=bool(drop) or bool(rep['C']) or any(a.get('act')=='extend' for a in rep['A']) or bool(rep['B'])
    if changed: json.dump(S,open(od+'/scene.json','w'))
    json.dump(rep,open(od+'/cls3.json','w'),indent=0); print(json.dumps(dict(key=k,arm=arm,changed=changed,A=[(a['id'],a.get('act')) for a in rep['A']],nB=len(rep['B']),C=rep['C'])),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='det':
        k,sp=sys.argv[2:4]; S=json.load(open(sp)); c=Ctx(k,S); print(json.dumps(dict(key=k,A=det_A(c,S),B=det_B(c,S))))
    else: fix(sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6] if len(sys.argv)>6 else None)
