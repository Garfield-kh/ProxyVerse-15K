"""census.py WHO KEY SCENE: ray and point distribution features of every solid part (wall/building/bridge classes, largest face >= 6 m^2, <= 120 m from the camera), one json line. Read-only."""
import os
import sys,json,numpy as np,shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/slab_fix'))
from slab_core import *; sys.path.insert(0,PP+'/code/r_v34'); import cls3
who,k,sp=sys.argv[1:4]; S=json.load(open(sp)); c=cls3.Ctx(k,S); O,D=rays(k); cam=c.cam
try: road=unary_union([Polygon(np.array(o["poly"])[:,:2]).buffer(0) for o in S["objects"] if o.get("category")=="road" and len(o.get("poly") or [])>=3]).buffer(0)
except Exception: road=None
for o in S['objects']:
    cat=str(o.get('category'))
    if o.get('kind')=='dynamic' or not SOLIDCAT.search(cat) or cat=='ceiling' or len(o.get('poly') or [])>=3 and not o.get('height'): continue
    for i,ce,sz,Rm in box_list(o):
        if abs(abs(np.linalg.det(Rm))-1)>.2: continue
        up=int(np.argmax(np.abs(Rm[2]))); hs=sorted(sz[j] for j in range(3) if j!=up); Hg=float(sz[up]); face=max(hs[1]*Hg,hs[1]*hs[0])
        if face<6: continue
        d0=c.dc(ce[:2])
        if d0>120: continue
        P,Hh,g=grid(ce,sz,Rm,O,D); d,F,Sd=feats(P,Hh); gz=c.gz(ce[:2]); bot=ce[2]-.5*Hg
        e=sz/2+.4; q=(c.X-ce)@Rm; m=np.all(np.abs(q)<=e,axis=1); lab=c.L[m]; qq=q[m]; keep=lab!=255; lab=lab[keep]; qq=qq[keep]
        fr={a:round(float(np.isin(lab,v).mean()),3) for a,v in GR.items()} if len(lab) else {}
        # horizontal plane occupancy + horizontal linearity
        hor=[j for j in range(3) if j!=up]; bev=0.;lin=0.;vfrac=0.
        if len(qq)>=10:
            a,b=hor; ia=((qq[:,a]+e[a])).astype(int); ib=((qq[:,b]+e[b])).astype(int); bev=len(set(zip(ia.tolist(),ib.tolist())))/max(1,int(np.ceil(2*e[a]))*int(np.ceil(2*e[b])))
            w=np.linalg.eigvalsh(np.cov(qq[:,hor].T)+1e-9*np.eye(2))[::-1]; lin=1-np.sqrt(w[1]/w[0])
        # road surface and ego vehicle
        u=np.array(Rm[:2,g['iu']]); u=u/max(np.linalg.norm(u),1e-6); w=np.array(Rm[:2,g['iw']]); w=w/max(np.linalg.norm(w),1e-6); rf=0.;
        T=np.array([ce[:2]+a_*u*sz[g['iu']]/2+b_*w*sz[g['iw']]/2 for a_ in np.linspace(-1,1,9) for b_ in np.linspace(-1,1,3)])
        if road is not None: rf=float(shapely.contains_xy(road,T[:,0],T[:,1]).mean())
        dpath=float(np.sqrt(((cam[:,:2][:,None]-T[None])**2).sum(2)).min())
        # whether the path passes through: camera trajectory projected on u falls inside the slab and w changes sign
        qc=(cam[:,:2]-ce[:2]); cu=qc@u; cw=qc@w; ins=np.abs(cu)<=sz[g['iu']]/2+.5; cross=bool(ins.any() and cw[ins].min()<0<cw[ins].max())
        pv=o.get('provenance'); print(json.dumps(dict(who=who,key=k,id=str(o['id']),cat=cat,part=i,kind=o.get('kind'),L=round(hs[1],2),T=round(hs[0],2),H=round(Hg,2),lift=round(bot-gz,2),d=round(d0,1),rf=round(rf,2),dpath=round(dpath,1),cross=cross,n=len(lab),fr=fr,bev=round(bev,3),lin=round(float(lin),3),prov=str(pv)[:60],**{a:d[a] for a in('pf','ff','sf','seen')},nP=d['P'],nH=d['H'],g=ascii(F,Sd).split('\n') if d['cells']<=900 else None)),flush=True)
print(json.dumps(dict(done=k)),flush=True)
