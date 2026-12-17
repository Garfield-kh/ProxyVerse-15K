

import sys,json,os,copy,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from slab_core import *
sys.path.insert(0,PP+'/code/r_v34'); import cls3,skel
sys.path.insert(0,PP+'/code/gate9b'); import scene_metrics as SM
from shapely.ops import unary_union
TH=dict(RG_DPATH=2.,RG_D=60.,RG_RF=.5,RG_FF=.3,RG_PEN=.5,RG_LIFT=2.5,FACE=6.,SEEN=.3,NMIN=30,FF=.5,FENCE_H=4.,PLATE_LIFT=2.5,PLATE_BEV=.35,PLATE_EXPL=.5,PLATE_HLEN=5.,MASS_EXPL=.8,MASS_BEV=.35,MASS_POLE=.4,BEAM_LIFT=3.5,POST_R=2.5,DMAX=120.,THIN_T=1.5,LINE_POLE=.25,THIN_VEG=.4,FF_VEG=.3,VEG=.4,VEG_SU=.3,SEE_H=3.,PLATE_POLE=.25,SHORT_L=5.,SHORT_POLE=.25,BW=.3,PEN=.5,COVLOW=.5,GANTRY_HLEN=5.)
R3_PREFIX='a9wf'
RAILCAT=('fence','guardrail','railing','barrier'); KEEPCAT=('bridge',)
import slab_feat as SFT
_PF={}
def pfeat(k,ce,sz,Rm):

    if _PF.get('k')!=k:
        z=np.load(f"{PP}/a6/pts/{k}.npz"); C=np.array(SFT.RC.cams(SFT.RC.seq_of(k))[1]); _PF.update(k=k,X=z['X'].astype(np.float64),L=z['L'],F=np.clip(z['F'].astype(int),0,len(C)-1),C=C,G=SFT.M.AdrefGround(k))
    f=SFT.feat(ce,sz,Rm,_PF['X'],_PF['L'],_PF['F'],_PF['C'],_PF['G']); s=f.get('sem') or {}; ng=max(1-s.get('gnd',0)-s.get('sky',0),1e-3); f['bw']=round((s.get('bld',0)+s.get('wall',0))/ng,3); return f
def part_points(c,ce,sz,Rm,pad=.4):
    e=sz/2+pad; q=(c.X-ce)@Rm; m=np.all(np.abs(q)<=e,axis=1); return c.X[m],c.L[m]
BLOCK_EXCL=('bridge','fence','guardrail','railing','barrier','canopy')
def on_path(c,cat,ce,sz,Rm,g,d):

    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    if not hasattr(c,'_road'):
        try: c._road=unary_union([Polygon(np.array(o['poly'])[:,:2]).buffer(0) for o in c.S['objects'] if o.get('category')=='road' and len(o.get('poly') or [])>=3]).buffer(0)
        except Exception: c._road=None
    u=np.array(Rm[:2,g['iu']]); u=u/max(np.linalg.norm(u),1e-6); w=np.array(Rm[:2,g['iw']]); w=w/max(np.linalg.norm(w),1e-6)
    T=np.array([ce[:2]+a_*u*sz[g['iu']]/2+b_*w*sz[g['iw']]/2 for a_ in np.linspace(-1,1,9) for b_ in np.linspace(-1,1,3)])
    rf=float(shapely.contains_xy(c._road,T[:,0],T[:,1]).mean()) if c._road is not None else 0.
    cam=c.cam; dpath=float(np.sqrt(((cam[:,:2][:,None]-T[None])**2).sum(2)).min()); qc=cam[:,:2]-ce[:2]; cu=qc@u; cw=qc@w; ins=np.abs(cu)<=sz[g['iu']]/2+.5; cross=bool(ins.any() and cw[ins].min()<0<cw[ins].max())
    return dict(rf=round(rf,2),dpath=round(dpath,1),cross=cross,d=round(float(c.dc(ce[:2])),1))
def judge(c,o,i,ce,sz,Rm,O,D):

    cat=str(o.get('category')); up=int(np.argmax(np.abs(Rm[2]))); hs=sorted(sz[j] for j in range(3) if j!=up); Hg=float(sz[up]); face=max(hs[1]*Hg,hs[1]*hs[0])
    if cat in KEEPCAT or face<TH['FACE'] or c.dc(ce[:2])>TH['DMAX']: return None
    if cat in RAILCAT and Hg<TH['FENCE_H']: return None
    gz=c.gz(ce[:2]); bot=ce[2]-.5*Hg; lift=bot-gz; X,L=part_points(c,ce,sz,Rm); keep=L!=255; X,L=X[keep],L[keep]
    P,Hh,g=grid(ce,sz,Rm,O,D); d,F,Sd=feats(P,Hh); r=dict(L=round(hs[1],2),T=round(hs[0],2),H=round(Hg,2),lift=round(lift,2),ff=d['ff'],pf=d['pf'],seen=d['seen'],n=len(L))
    fr={a:float(np.isin(L,v).mean()) for a,v in GR.items()} if len(L) else {a:0. for a in GR}; r['pole']=round(fr['pole'],3); r['bld']=round(fr['bld'],3); r['veg']=round(fr['veg'],3)

    thinp=hs[0]<TH['THIN_T'] and Hg>=TH['SEE_H']; f3=pfeat(c.key if hasattr(c,'key') else o.get('_k'),ce,sz,Rm) if thinp else None
    if f3: r.update(pen=f3['pen'],cl=f3['cov_low'],bw=f3['bw'])
    see=str(o.get('id')).startswith(R3_PREFIX) and bool(f3) and f3['pen']>=TH['PEN'] and f3['bw']<TH['BW'] and (hs[1]>=TH['SHORT_L'] or fr['pole']>=TH['SHORT_POLE']); gt=bool(f3) and f3['cov_low']<TH['COVLOW'] and f3['bw']<TH['BW'] and fr['pole']>=TH['LINE_POLE'] and hs[1]>=TH['SHORT_L']; pl=lift>=TH['PLATE_LIFT'] and fr['pole']>=TH['PLATE_POLE']

    rg=False
    if thinp and lift<TH['RG_LIFT'] and cat not in BLOCK_EXCL and d['ff']>=TH['RG_FF'] and f3['pen']>=TH['RG_PEN'] and f3['cov_low']<TH['COVLOW']:
        pp=on_path(c,cat,ce,sz,Rm,g,d); r.update(pp); rg=pp['d']<=TH['RG_D'] and pp['rf']>=TH['RG_RF'] and pp['dpath']<=TH['RG_DPATH'] and pp['cross']
    if not(see or gt or pl or rg): return None
    nongr=(~np.isin(L,(0,1,9,10)))&(X[:,2]>gz+.4); Q=X[nongr]; Lq=L[nongr]
    if len(Q)>4000: ii=np.random.default_rng(0).choice(len(Q),4000,replace=False); Q,Lq=Q[ii],Lq[ii]
    s=skel.fit(Q,lab=Lq) if len(Q)>=skel.MIN_N else dict(lines=[],explained=0.,n=len(Q),rest=Q)
    hlen=max([np.linalg.norm(np.array(l['a'])-np.array(l['b'])) for l in s['lines'] if l['kind']=='h'] or [0.]); r['expl']=round(s['explained'],3); r['hlen']=round(float(hlen),1)
    a,b=[j for j in range(3) if j!=up]; bev=0.
    if len(Q)>=10:
        q=(Q-ce)@Rm; e=sz/2+.4; ia=(q[:,a]+e[a]).astype(int); ib=(q[:,b]+e[b]).astype(int); bev=len(set(zip(ia.tolist(),ib.tolist())))/max(1,int(np.ceil(2*e[a]))*int(np.ceil(2*e[b])))
    r['bev']=round(bev,3)
    why=None
    if see: why='r3'
    elif gt and s['explained']>=TH['PLATE_EXPL'] and hlen>=TH['GANTRY_HLEN']: why='gantry'
    elif rg: why='road_gantry'
    elif pl and bev<=TH['PLATE_BEV'] and s['explained']>=TH['PLATE_EXPL'] and hlen>=TH['PLATE_HLEN']: why='plate_lines'
    if not why: return None
    r['why']=why; r['s']=s; return r
def rot_from(d):
    d=np.array(d,float); d/=np.linalg.norm(d); n=np.cross([0,0,1.],d); n/=max(np.linalg.norm(n),1e-6); z=np.cross(d,n); return np.c_[d,n,z]
def bbox(parts):
    C=[]
    for p in parts:
        Rp=np.array(p.get('R',np.eye(3)),float); C.append(np.array([[a,b,g] for a in(-.5,.5) for b in(-.5,.5) for g in(-.5,.5)])*np.array(p['size'])@Rp.T+np.array(p['center']))
    C=np.concatenate(C); lo,hi=C.min(0),C.max(0); return dict(frame=-1,center=((lo+hi)/2).tolist(),size=(hi-lo).tolist(),R=np.eye(3).tolist())
def merge_h(H):

    H=sorted(H,key=lambda l:-np.linalg.norm(np.array(l['a'])-np.array(l['b']))); G=[]
    for l in H:
        a,b=np.array(l['a']),np.array(l['b']); done=False
        for g in G:
            d=g['d']; p0=g['p']; t=lambda x:float((x-p0)[:2]@d[:2]); perp=lambda x:float(abs((x-p0)[0]*d[1]-(x-p0)[1]*d[0])/max(np.linalg.norm(d[:2]),1e-6))
            dd=(b-a)/max(np.linalg.norm(b-a),1e-6)
            if abs(dd[:2]@d[:2])/max(np.linalg.norm(dd[:2])*np.linalg.norm(d[:2]),1e-6)>=.97 and max(perp(a),perp(b))<=1.2:
                ta,tb=sorted((t(a),t(b))); gap=max(ta-g['t1'],g['t0']-tb)
                if gap<=8.:
                    g['rows'].append((ta,tb,float((a[2]+b[2])/2))); g['t0'],g['t1']=min(g['t0'],ta),max(g['t1'],tb); done=True; break
        if not done:
            d=(b-a)/max(np.linalg.norm(b-a),1e-6); ta,tb=0.,float((b-a)[:2]@d[:2]); ta,tb=sorted((ta,tb)); G.append(dict(p=a,d=d,t0=ta,t1=tb,rows=[(ta,tb,float((a[2]+b[2])/2))]))
    return G
def build(c,lines,S,tag):

    new=[]; Vs=[l for l in lines if l['kind']=='v']; Hs=[l for l in lines if l['kind']=='h']; path=c.cam[:,:2]; posts=[]
    def add_post(xy,top,src):
        xy=np.array(xy,float);
        if np.sqrt(((path-xy)**2).sum(1)).min()<1.5: return None
        for p in posts:
            if np.linalg.norm(p['xy']-xy)<=1.2: p['top']=max(p['top'],top); return p
        p=dict(xy=xy,top=float(top),src=src); posts.append(p); return p

    for v in sorted(Vs,key=lambda l:-l['n']):
        xy=np.array(v['xy']); gz=c.gz(xy)
        if v['z1']-gz<2.5: continue
        if v['z0']-gz>2.:
            m=(np.hypot(*(c.N[:,:2]-xy).T)<=.5)&(c.N[:,2]<v['z0'])&(c.N[:,2]>gz+.3)
            if m.sum()<15: continue
        add_post(xy,v['z1'],'lidar')
    beams=[]; panels=[]
    for g in merge_h(Hs):
        d=g['d']; p0=g['p']; a=p0+g['t0']*d/max(np.linalg.norm(d[:2]),1e-6)*1.; b=p0+g['t1']*d/max(np.linalg.norm(d[:2]),1e-6)
        gz=c.gz(((a+b)/2)[:2]); zr=np.array([r[2] for r in g['rows']]); L=g['t1']-g['t0']
        if zr.min()-gz<TH['BEAM_LIFT'] or L<2.: continue

        main=max(g['rows'],key=lambda r:r[1]-r[0]); zb=main[2]; a[2]=b[2]=zb
        lo=[r for r in g['rows'] if r is not main and abs(r[2]-zb)<=1.5]
        if lo:
            z0=min(r[2] for r in lo+[main]); z1=max(r[2] for r in lo+[main]); t0=max(max(r[0] for r in lo),main[0]) if False else min(r[0] for r in lo); t1=max(r[1] for r in lo)
            if z1-z0>=.3 and 1.<=t1-t0<=7.:
                mid=p0+((t0+t1)/2)*d/max(np.linalg.norm(d[:2]),1e-6); mid[2]=(z0+z1)/2; panels.append(dict(center=mid.tolist(),size=[float(t1-t0),.12,float(z1-z0+.3)],R=rot_from(d).tolist()))
        beams.append((a,b,gz,L))

    for bm in beams:
        a,b,gz,L=bm; d=(b-a)/max(np.linalg.norm(b-a),1e-6); rel=c.N-a; t=rel@d; perp=np.linalg.norm(rel-t[:,None]*d,axis=1); tube=t[(perp<=.7)]
        if len(tube):
            occ=set(np.floor(tube).astype(int).tolist()); t1=int(np.ceil(np.linalg.norm(b-a))); hi=t1; lo=0; cur=t1; gap=0
            while gap<=3 and cur<t1+60:
                cur+=1; gap=0 if cur in occ else gap+1
                if gap==0: hi=cur
            cur=0; gap=0
            while gap<=3 and cur>-60:
                cur-=1; gap=0 if cur in occ else gap+1
                if gap==0: lo=cur
            a0=a.copy(); a[:]=a0+d*lo; b[:]=a0+d*(hi+1)
    i0=0
    for a,b,gz,L in beams:
        for e_,o_ in((a,b),(b,a)):
            near=[p for p in posts if np.linalg.norm(p['xy']-e_[:2])<=TH['POST_R']]
            if near: e_[:2]=near[0]['xy']; near[0]['top']=max(near[0]['top'],e_[2]); continue

            m=np.hypot(*(c.N[:,:2]-e_[:2]).T)<=TH['POST_R']; Q=c.N[m]; Q=Q[Q[:,2]<e_[2]+.5]; Q=Q[Q[:,2]>gz+.4]
            if len(Q)>=skel.MIN_N:
                r=skel.line_ransac(Q,np.random.default_rng(1),mode='v')
                if r is not None and r[0].sum()>=skel.MIN_N and np.ptp(Q[r[0],2])>=2.:
                    xy=np.median(Q[r[0],:2],axis=0); e_[:2]=xy; add_post(xy,e_[2],'lidar_end')

    B2=[]
    for a,b,gz,L in beams:
        has=[e_ for e_ in(a,b) if any(np.linalg.norm(p['xy']-e_[:2])<=.6 for p in posts)]
        if not has:
            da,db=[float(np.sqrt(((path-e_[:2])**2).sum(1)).min()) for e_ in(a,b)]; e_=a if da>=db else b
            if max(da,db)<3.: continue
            add_post(e_[:2],e_[2],'added')
        B2.append((a,b))
    obj=[];
    for p in posts:
        gz=c.gz(p['xy']); h=max(p['top']-gz,2.); parts=[dict(shape='cyl',center=[float(p['xy'][0]),float(p['xy'][1]),float(gz+h/2)],size=[.25,.25,float(h)],R=np.eye(3).tolist(),role='post')]
        obj.append(parts)
    if obj:
        pass
    allp=[q for x in obj for q in x]
    for a,b in B2:
        d=b-a; L=np.linalg.norm(d);
        if L<1.: continue
        allp.append(dict(shape='box',center=((a+b)/2).tolist(),size=[float(L),.25,.25],R=rot_from(d).tolist(),role='beam'))
    out=[]
    if allp: out.append(dict(id=f'slab_{tag}_pole',category='pole',kind='static',parts=allp,boxes=[bbox(allp)],provenance=dict(module='slab_fix',note='lidar thin structure replacing a solid slab')))
    if panels:
        for q in panels: q['shape']='box'; q['role']='face'
        out.append(dict(id=f'slab_{tag}_sign',category='sign',kind='static',parts=panels,boxes=[bbox(panels)],provenance=dict(module='slab_fix')))
    return out,dict(posts=len(posts),beams=len(B2),panels=len(panels))
def scan(k,sp,S=None):
    S=S or json.load(open(sp)); c=cls3.Ctx(k,S); c.key=k; c.S=S; O,D=rays(k); hit=[]
    for oi,o in enumerate(S['objects']):
        cat=str(o.get('category'))
        if o.get('kind')=='dynamic' or not SOLIDCAT.search(cat) or cat=='ceiling': continue
        if len(o.get('poly') or [])>=3 and not o.get('height'): continue
        for i,ce,sz,Rm in box_list(o):
            if abs(abs(np.linalg.det(Rm))-1)>.2: continue
            r=judge(c,o,i,ce,sz,Rm,O,D)
            if r: r.update(oi=oi,id=str(o['id']),cat=cat,part=i,c=np.round(ce,1).tolist()); hit.append(r)
    return S,c,hit
def _nblk(ps,o):
    fp=SM._obj_fp(dict(o,parts=ps)) if ps else []
    if not fp: return 0
    u=unary_union(fp); return len(u.geoms) if hasattr(u,'geoms') else 1
def _splits_bld(o,i):

    cur=[p for p in o['parts'] if p is not None]; aft=[p for j,p in enumerate(o['parts']) if p is not None and j!=i]
    return bool(aft) and _nblk(aft,o)>_nblk(cur,o)
def fix(k,sp,od):
    S,c,hit=scan(k,sp); lines=[]; byo={}; rep=[]
    for h in hit:
        s=h.pop('s'); byo.setdefault(h['oi'],[]).append(h); ls=[l for l in s['lines'] if l['ps']>=TH['LINE_POLE']]
        h['nl']=len(ls); h['act']='thin' if ls and s['explained']>=.5 and h['veg']<TH['THIN_VEG'] and (h.get('cl',0.)<TH['COVLOW'] or h['why']=='road_gantry') else 'del'
        if h['act']=='del' and h['why'] not in('r3','road_gantry'):
            h['act']='keep'; byo[h['oi']].remove(h); rep.append(h); continue
        if h['act']=='thin': lines+=ls
        rep.append(h)
    drop=set()
    for oi,hs in byo.items():
        if not hs: continue
        o=S['objects'][oi]; idx={h['part'] for h in hs}
        if None in idx or -1 in idx or not o.get('parts'): drop.add(oi); continue
        o['parts']=[p for j,p in enumerate(o['parts']) if j not in idx]
        if not o['parts']: drop.add(oi)
        else: o['boxes']=[bbox(o['parts'])]
    new,info=build(c,lines,S,'x') if lines else ([],dict(posts=0,beams=0,panels=0))

    B=[p for o in new for p in o['parts'] if p.get('role')=='beam']; nabs=0; nskip=0
    if B:
        for oi,o in enumerate(S['objects']):
            if oi in drop or o.get('kind')=='dynamic' or not SOLIDCAT.search(str(o.get('category'))) or str(o.get('category')) in KEEPCAT: continue
            for i,ce,sz,Rm in box_list(o):
                if i is None or i==-1 or abs(abs(np.linalg.det(Rm))-1)>.2 or max(sz)>6: continue
                up=int(np.argmax(np.abs(Rm[2]))); lift=ce[2]-.5*sz[up]-c.gz(ce[:2])
                if lift<3.: continue
                for bm in B:
                    Rb=np.array(bm['R']); q=np.abs((ce-np.array(bm['center']))@Rb)
                    if q[0]<=bm['size'][0]/2+1. and q[1]<=1.8 and q[2]<=2.5:
                        if str(o.get('category')) in SM.BLD and _splits_bld(o,i): nskip+=1; break
                        p=o['parts'][i]; o['parts'][i]=None; nabs+=1; sz2=np.array(p['size'],float); j=int(np.argmin([sz2[k] if k!=up else 1e9 for k in range(3)])); sz2[j]=.12
                        new.append(dict(id=f"slab_abs_{nabs}",category='sign',kind='static',parts=[dict(p,size=sz2.tolist(),role='face')],boxes=[bbox([dict(p,size=sz2.tolist())])],provenance=dict(module='slab_fix',src=str(o['id']))))
                        break
            if o.get('parts') and None in o['parts']:
                o['parts']=[p for p in o['parts'] if p is not None]
                if o['parts']: o['boxes']=[bbox(o['parts'])]
                else: drop.add(oi)
    info['absorbed']=nabs
    info['absorb_skip_split']=nskip
    S['objects']=[o for j,o in enumerate(S['objects']) if j not in drop]+new
    os.makedirs(od,exist_ok=True)
    if any(h['act']!='keep' for h in rep): json.dump(S,open(od+'/scene.json','w'))
    json.dump(dict(key=k,hit=rep,info=info,dropped=len(drop),th=TH),open(od+'/slab.json','w'),indent=0); print(json.dumps(dict(key=k,n=len(rep),thin=sum(h['act']=='thin' for h in rep),dele=sum(h['act']=='del' for h in rep),keep=sum(h['act']=='keep' for h in rep),**info)),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='det':
        k,sp=sys.argv[2:4]; S,c,hit=scan(k,sp)
        for h in hit: h.pop('s',None)
        print(json.dumps(dict(key=k,hit=hit)),flush=True)
    else: fix(*sys.argv[2:5])
