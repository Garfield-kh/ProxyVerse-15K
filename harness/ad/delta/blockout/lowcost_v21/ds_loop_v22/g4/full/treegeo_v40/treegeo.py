#!/usr/bin/env python3
"""treegeo.py IN.json OUT.json KEY [--ops offset,float,bury] [--log LOG.json] (treegeo_v40, driving tree geometry repair; writes only OUT, does not read gold, no LLM)
 offset  crown-trunk offset (main cause of "floating crown, trunk not visible"): horizontal distance d from trunk axis to crown center > max(0.8 m, 0.8*r) (r = crown horizontal radius in that direction) ->
         move trunk to within 0.35*r of crown center; if new trunk position falls on road surface / inside a building / <1.5 m from trajectory, or Waymo LiDAR lidar_seg=16 (trunk) supports original trunk position,
         instead move crown horizontally toward trunk (trunk stays in place). If d > 8 m do nothing (likely two trees merged). Trunk base sits on scene ground (if no ground, keep original base height); trunk top extends into the crown to 30% of crown height above crown bottom.
 clear   crown overhangs the driving corridor (main cause of camera entering crown): fraction of crown sample points with horizontal distance to trajectory <1.8 m and below camera height at that point +1.5 m is >1% ->
         cut crown bottom upward to camera height +1.5 m (crown top unchanged, remaining crown height >=40% of original); if cannot cut, move horizontally <=2 m away from trajectory; if neither works, do nothing. The vehicle actually drives through there, so no solid can exist there.
 float   trunk base floating >0.3 m (when scene ground sz is reliable) -> snap trunk base to ground; if no ground, do nothing. No trunk under crown (crown without trunk) and crown bottom height above ground >1.5 m -> add trunk.
 bury    crown inside building: fraction of crown sample points inside building/wall solids >=0.10 -> move crown <=2 m along "building -> crown" direction and scale crown >=0.7, find minimal change that makes fraction <0.05; if impossible, do nothing (log it).
         If crown-inside-building fraction >=0.6 (most of crown inside building), do nothing: likely the building or the tree is fake, leave it to building/fake-tree pipelines.
All changes: move trunk with crown / crown with trunk together, do not change height or volume (except crown scaling in bury), recompute boxes(frame=-1)."""
import json,os,sys,math,copy
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon
R8=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37')
sys.path.insert(0,R8); import det_v37 as D; import m_v37 as M
ST=(os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
TAG='treegeo_v40_r4'   # tag includes version
RATIO=float(os.environ.get('TG_RATIO',.8))   # crown-trunk offset threshold: v6 compared 16.8% trees vs gold 2.9% (26% vs 9.4% at 0.6)
def ell_r(cr,u):
    R=D.R_(cr);s=np.asarray(cr['size'],float)/2;L=R.T@np.array([u[0],u[1],0.]);q=np.sqrt(((L/np.maximum(s,1e-3))**2).sum())
    return 1/q if q>0 else float(s[:2].max())
def big_crown(o):
    CR=D.crowns(o);return max(CR,key=lambda p:np.prod(p['size'])) if CR else None
class Env:
    def __init__(s,c,key):
        s.c=c;rd=[]
        for o in c.S['objects']:
            if o.get('poly') and D.cat(o)=='road' and len(o['poly'])>=3:
                pg=Polygon(np.asarray(o['poly'],float)[:,:2]).buffer(0)
                if pg.area>0.05: rd.append(pg)
        s.road=shapely.STRtree(rd) if rd else None;s.rd=rd
        sol=c.solids();s.ST=[it for it in sol if any(k in D.cat(it[0]) for k in D.STRUCT)]
        s.trk=None
        p=ST+key+'/materials/points.npz'
        if key.startswith('waymo') and os.path.exists(p):
            z=np.load(p)
            if 'lidar_seg' in z.files:
                P=z['P'][z['lidar_seg']==16].astype(float)
                if len(P): s.trk=cKDTree(P[:,:2])
    def on_road(s,x,y,pad=0.):
        if s.road is None: return False
        P=shapely.points(x,y).buffer(pad) if pad>0 else shapely.points(x,y)
        return len(s.road.query(P,predicate='intersects'))>0
    def in_bld(s,x,y,z0,z1,rad=0.):
        zz=np.linspace(z0,z1,8);X=np.vstack([np.c_[np.full(8,x+dx),np.full(8,y+dy),zz] for dx,dy in ((0,0),(rad,0),(-rad,0),(0,rad),(0,-rad))])
        for it in s.ST:
            o,p,k=it
            if k=='prism':
                if D.in_solid(X,it).any(): return True
            elif D.inside(X,p,.3 if min(p['size'])<.3 else 0.).any(): return True
        return False
    def trunk_support(s,x,y,r=.6):
        if s.trk is None: return 0
        return len(s.trk.query_ball_point([x,y],r))
    def bury_frac(s,o,cr,cn,sz,tc):
        p=dict(cr,center=list(cn),size=list(sz));X=D.crown_pts(p);m=np.zeros(len(X),bool);who={}
        for it in s.ST:
            o2,p2,k2=it
            if o2 is o: continue
            if k2=='prism': h=D.in_solid(X,it)
            elif min(p2['size'])<.3: h=D.thin_behind(X,p2,tc) if D.ext(p2)[2]*2>=2.5 and 'wall' not in D.cat(o2) else D.inside(X,p2,.3)
            else: h=D.inside(X,p2)
            if h.any(): m|=h;who[o2['id']]=who.get(o2['id'],0)+int(h.sum())
        return float(m.mean()),who,X,m
def trunk_reset(c,tr,x,y,foot_z,top_z):
    if not (top_z-foot_z>=.5): raise ValueError('trunk length <0.5 m')   #
    # radial size taken along old axis; only used for trunks already near vertical (<14 deg)
    L=top_z-foot_z;ax=int(tr.get('axis',2));rd=[tr['size'][i] for i in range(3) if i!=ax]
    tr.update(center=[x,y,(foot_z+top_z)/2],size=[rd[0],rd[1],L],R=M.I3,axis=2)
def shift_obj_except(o,keep,dx,dy):
    for p in o['parts']:
        if p is keep: continue
        p['center']=[p['center'][0]+dx,p['center'][1]+dy,p['center'][2]]
def op_offset(E,o,log):
    c=E.c;tr=D.main_trunk(o);cr=big_crown(o)
    if tr is None or cr is None or abs(D.axis_of(tr)[2])<.97: return False
    # only handle trees with a single trunk, <=2 crowns, and main crown >=60% of crown volume (clear crown-trunk ownership)
    CR=D.crowns(o);vol=[np.prod(p['size']) for p in CR]
    if len(D.cyls(o))!=1 or len(CR)>2 or max(vol)<.6*sum(vol): return False
    a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
    cc=np.asarray(cr['center'],float);dv=f[:2]-cc[:2];d=float(np.hypot(*dv))
    if d<.8: return False
    u=dv/d;r=ell_r(cr,u)
    if d<=RATIO*r: return False
    ent=dict(id=o['id'],op='offset',d=round(d,2),r=round(r,2))
    if d>8: ent.update(act='skip',why='d>8m');log.append(ent);return False
    ez=D.ext(cr)[2];cb=cc[2]-ez;ch=2*ez
    T=cc[:2]+u*min(d,.35*r)
    why=[]
    rad=float(max(tr['size'][i] for i in range(3) if i!=int(tr.get('axis',2))))/2
    if E.on_road(T[0],T[1],rad+.3): why.append('new trunk on/near road')
    if E.in_bld(T[0],T[1],f[2]-.5,cb+.3*ch,rad):
        why.append('new trunk in building')
    if np.hypot(*(T-f[:2]))>3: why.append('trunk move >3 m')   # r3
    g=c.sz(T[0],T[1])
    if g is None or abs(g-f[2])>1.0: why.append('ground at new trunk unknown or jumps >1 m')   # r3
    if c.dtraj(np.r_[T,0])<1.5: why.append('new trunk <1.5m from ego path')
    sup_old=E.trunk_support(f[0],f[1]);sup_new=E.trunk_support(T[0],T[1])
    if sup_old>=5 and sup_old>2*sup_new: why.append(f'lidar trunk pts at old {sup_old} vs new {sup_new}')
    if not why:
        fz=g
        top=max(t[2],cb+.3*ch);top=min(top,cc[2]+.5*ez)
        if top-fz<.5: ent.update(act='skip',why='trunk too short');log.append(ent);return False
        trunk_reset(c,tr,T[0],T[1],fz,top)
        ent.update(act='move_trunk',dx=round(T[0]-f[0],2),dy=round(T[1]-f[1],2),foot=round(fz,2),top=round(top,2))
    else:
        # move crown toward trunk: distance from trunk to crown center becomes 0.35r
        mv=(d-.35*r)*u;cn=cc.copy();cn[:2]+=mv
        if E.ST:
            tc=c.X[c.TK.query(cc[:2])[1]];f0,_,_,_=E.bury_frac(o,cr,cc,cr['size'],tc);f1,_,_,_=E.bury_frac(o,cr,cn,cr['size'],tc)
            if f1>max(f0,.01)+1e-3: ent.update(act='skip',why=why+['crown move would bury in building']);log.append(ent);return False
        if np.hypot(*mv)>4: ent.update(act='skip',why=why+['crown move >4 m']);log.append(ent);return False
        for p in D.crowns(o): p['center']=[p['center'][0]+mv[0],p['center'][1]+mv[1],p['center'][2]]
        top=max(t[2],cb+.3*ch);top=min(top,cc[2]+.5*ez)
        trunk_reset(c,tr,f[0],f[1],f[2],max(top,f[2]+.5))
        ent.update(act='move_crown',why=why,dx=round(mv[0],2),dy=round(mv[1],2))
    log.append(ent);return True
def op_float(E,o,log):
    c=E.c;tr=D.main_trunk(o);cr=big_crown(o)
    if tr is not None and abs(D.axis_of(tr)[2])>.97:
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
        g=c.sz(f[0],f[1])
        if g is None: return False
        h=f[2]-g
        if h>.3:
            if h>6: log.append(dict(id=o['id'],op='float',act='skip',why=f'foot {h:.1f} m above ground (ground suspect)'));return False
            trunk_reset(c,tr,f[0],f[1],g,t[2]);log.append(dict(id=o['id'],op='float',act='land',h=round(h,2)));return True
        return False
    if tr is None and cr is not None and os.environ.get('TG_ADD_TRUNK')=='1':   # add-trunk disabled by default
        cc=np.asarray(cr['center'],float);ez=D.ext(cr)[2];cb=cc[2]-ez;g=c.sz(cc[0],cc[1])
        if g is None or cb-g<1.5: return False
        if cb-g>20: log.append(dict(id=o['id'],op='float',act='skip',why='crown >20 m up'));return False
        o['parts'].append(M.cylp([cc[0],cc[1],g],[cc[0],cc[1],cb+.3*2*ez],float(np.clip(.04*(cb-g)+.15,.15,.4)),'trunk'))
        log.append(dict(id=o['id'],op='float',act='add_trunk',h=round(cb-g,2)));return True
    return False
def op_bury(E,o,log):
    c=E.c;cr=big_crown(o)
    if cr is None or not E.ST: return False
    cc=np.asarray(cr['center'],float);s0=np.asarray(cr['size'],float)
    if c.dtraj(cc)>60: return False
    tc=c.X[c.TK.query(cc[:2])[1]]
    f0,who,X,m=E.bury_frac(o,cr,cc,s0,tc)
    if f0<.10: return False
    ent=dict(id=o['id'],op='bury',frac0=round(f0,2),bld=max(who,key=who.get))
    if f0>=.6: ent.update(act='skip',why='crown mostly inside building: tree or building is wrong (other lanes)');log.append(ent);return False
    # direction: centroid of in-building sample points -> crown center
    v=cc[:2]-X[m][:,:2].mean(0);nv=np.linalg.norm(v)
    dirs=[v/nv] if nv>1e-3 else []
    dirs+= [np.array([math.cos(a),math.sin(a)]) for a in np.radians(np.arange(0,360,45))]
    best=None;ez0=s0[2]/2
    for sc in (1.,.9,.8,.7):
        for dd in (0,.5,1.,1.5,2.):
            if dd==0 and sc==1.: continue
            for u in (dirs if dd>0 else [np.zeros(2)]):
                cn=cc.copy();cn[:2]+=u*dd;sz=s0*sc;cn[2]=cc[2]-ez0+sz[2]/2   # score using final written geometry (crown bottom preserved)
                f1=E.bury_frac(o,cr,cn,sz,tc)[0]
                cost=dd/2+(1-sc)*3
                if f1<.05 and (best is None or cost<best[0]): best=(cost,cn,sz,dd,sc,f1)   # global minimum cost, no early exit
    if best is None: ent.update(act='skip',why='no move<=2m/scale>=0.7 gets frac<0.05');log.append(ent);return False
    _,cn,sz,dd,sc,f1=best;dx,dy=cn[0]-cc[0],cn[1]-cc[1]
    for p in D.crowns(o):
        if p is cr: p.update(center=cn.tolist(),size=sz.tolist())
        else: p['center']=[p['center'][0]+dx,p['center'][1]+dy,p['center'][2]]
    tr=D.main_trunk(o)
    if tr is not None and abs(D.axis_of(tr)[2])>.97:
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
        g=c.sz(f[0]+dx,f[1]+dy);fz=g if g is not None else f[2]
        rad=float(max(tr['size'][i] for i in range(3) if i!=int(tr.get('axis',2))))/2
        if E.on_road(f[0]+dx,f[1]+dy,rad+.3) or c.dtraj(np.r_[f[0]+dx,f[1]+dy,0])<1.5 or g is None or abs(g-f[2])>1.0:   # r4
            ent.update(trunk='kept (new pos on road)')
            trunk_reset(c,tr,f[0],f[1],f[2],t[2])
        else: trunk_reset(c,tr,f[0]+dx,f[1]+dy,fz,min(t[2],cn[2]+sz[2]/4) if t[2]>cn[2] else t[2])
    ent.update(act='fix',move=dd,scale=sc,frac1=round(f1,2));log.append(ent);return True

def clear_frac(c,cr,lat=1.8,up=1.5,down=3.0):
    # only count body + overhead band: camera height at nearest trajectory point -3 m to +1.5 m (under bridge/another layer excluded)
    X=D.crown_pts(cr);d,i=c.TK.query(X[:,:2]);z=c.X[i,2];m=(d<lat)&(X[:,2]<z+up)&(X[:,2]>z-down);return float(m.mean()),X,m,i
def op_clear(E,o,log):
    c=E.c;hit=False
    for cr in D.crowns(o):
        cc=np.asarray(cr['center'],float);e=D.ext(cr)
        if c.dtraj(cc)>max(e[:2])+2.8: continue
        f0,X,m,i=clear_frac(c,cr)
        if f0<=.01: continue
        ent=dict(id=o['id'],op='clear',frac0=round(f0,3))
        zc=float(np.percentile(c.X[i[m],2],90))+1.5   # camera height at violating points uses 90th percentile (robust to single-point outliers) +1.5
        top=cc[2]+e[2];bot=cc[2]-e[2];nb=max(bot,zc)
        ok=False
        if (top-nb)>=.4*(top-bot) and abs(D.R_(cr)[2,2])>.99:
            s0=list(cr['size']);cr.update(center=[cc[0],cc[1],(top+nb)/2],size=[s0[0],s0[1],top-nb])
            f1=clear_frac(c,cr)[0]
            if f1<=.01: ok=True;ent.update(act='trim_bottom',bot=round(bot,2),new_bot=round(nb,2),frac1=round(f1,3))
            else: cr.update(center=list(cc),size=s0)
        if not ok:
            v=cc[:2]-c.X[c.TK.query(cc[:2])[1],:2];nv=np.linalg.norm(v)
            if nv>1e-3:
                for dd in (.5,1.,1.5,2.):
                    cr['center']=[cc[0]+v[0]/nv*dd,cc[1]+v[1]/nv*dd,cc[2]]
                    f1=clear_frac(c,cr)[0]
                    if f1<=.01: ok=True;ent.update(act='shift_out',move=dd,frac1=round(f1,3));break
            if not ok: cr['center']=list(cc);ent.update(act='skip',why='trim<=60% and shift<=2 m not enough')
        log.append(ent)
        if ok:
            hit=True;tr=D.main_trunk(o);cn=np.asarray(cr['center'],float);ez=cr['size'][2]/2
            if tr is not None and abs(D.axis_of(tr)[2])>.97:
                a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
                trunk_reset(c,tr,f[0],f[1],f[2],max(t[2],cn[2]-ez+.3*2*ez))
    return hit
OPS=dict(offset=op_offset,float=op_float,bury=op_bury,clear=op_clear)
def metrics(E,o):
    """Acceptance metrics for one tree: crown-trunk offset ratio, all-crown building-intersection ratio, all-crown over-driving-path ratio, trunk in building, trunk distance to trajectory, trunk length, finite values"""
    c=E.c;r=dict()
    tr=D.main_trunk(o);cr=big_crown(o)
    r['finite']=all(np.all(np.isfinite(np.asarray(p[k],float))) for p in o['parts'] for k in ('center','size','R') if p.get(k) is not None) and all(min(p['size'])>0 for p in o['parts'])   #
    if not r['finite']: return r
    if tr is not None and cr is not None:
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
        cc=np.asarray(cr['center'],float);dv=f[:2]-cc[:2];d=float(np.hypot(*dv))
        r['ratio']=d/max(ell_r(cr,dv/d) if d>1e-3 else 1.,.1);r['tlen']=float(t[2]-f[2])
        rad=float(max(tr['size'][i] for i in range(3) if i!=int(tr.get('axis',2))))/2
        r['tbld']=E.in_bld(f[0],f[1],f[2]+.3,t[2],rad) if E.ST else False
        r['tdist']=c.dtraj(f)
        r['tonroad']=E.on_road(f[0],f[1],rad)
        r['tconn']=bool(D.inside((t-np.array([0,0,.05]))[None],cr)[0]) or bool(D.near_crown((t-np.array([0,0,.05]))[None],cr)[0]<=.3)   # trunk top enters crown
    tc=c.X[c.TK.query(np.asarray((cr or o['parts'][0])['center'],float)[:2])[1]]
    CR=D.crowns(o)
    r['buryL']=[E.bury_frac(o,p,np.asarray(p['center'],float),np.asarray(p['size'],float),tc)[0] for p in CR] if E.ST else [0.]*len(CR)
    r['clearL']=[clear_frac(c,p)[0] for p in CR]
    r['vol']=float(sum(np.prod(p['size']) for p in CR))
    r['bury']=max(r['buryL'] or [0]);r['clear']=max(r['clearL'] or [0])
    return r
def accept(m0,m1):
    """Unified acceptance after all changes to one tree; if any metric gets worse, roll back the whole tree"""
    bad=[]
    if not m1.get('finite',False): return ['non-finite']
    if 'ratio' in m1 and m1['ratio']>max(m0.get('ratio',9),.8)+1e-3: bad.append('crown-trunk offset worse')
    # compare per crown; no crown may get worse (tolerance 0.01 to absorb sampling jitter)
    for a,b in zip(m0['buryL'],m1['buryL']):
        if b>a+.01: bad.append('a crown-building worse');break
    for a,b in zip(m0['clearL'],m1['clearL']):
        if b>a+.005: bad.append('a crown over ego path worse');break
    if m0['vol']>0 and m1['vol']<.5*m0['vol']: bad.append('crown volume <50% of input')   # cumulative deformation budget
    if m1.get('tonroad') and not m0.get('tonroad'): bad.append('trunk now on road')
    if m0.get('tconn') and not m1.get('tconn'): bad.append('trunk top no longer in crown')
    if m1.get('tbld') and not m0.get('tbld'): bad.append('trunk now in building')
    if 'tdist' in m1 and m1['tdist']<1.5 and m1['tdist']<m0.get('tdist',99)-1e-3: bad.append('trunk closer to ego path (<1.5 m)')
    if 'tlen' in m1 and m1['tlen']<.5: bad.append('trunk too short')
    return bad
def main(sin,sout,key,ops,lg):
    raw=open(sin).read();S=json.loads(raw);c=D.Ctx(sin,key);c.S=S;E=Env(c,key);log=[];nch=0;ch=set()
    for idx,o in enumerate(S['objects']):
        if not D.is_tree(o): continue
        if TAG in (o.get('provenance_ops') or []): continue   # do not re-fix already fixed objects
        q=copy.deepcopy(o);done=False;n0=len(log)
        try: m0=metrics(E,q)
        except Exception as ex: log.append(dict(id=o['id'],op='metrics',act='skip',why=str(ex)[:80]));continue
        if not m0.get('finite',False): continue
        try:
            for op in ops:
                if OPS[op](E,o,log): done=True
            bad=accept(m0,metrics(E,o)) if done else []
        except Exception as ex:   # on exception, roll back the whole tree
            done=True;bad=['exception: '+str(ex)[:60]]
        if done:
            if bad:
                S['objects'][idx]=q
                for e in log[n0:]:
                    if e.get('act')!='skip': e['rolled_back']=bad
                log.append(dict(id=o['id'],op='final',act='rollback',why=bad));continue
            M.rebox(o);o.setdefault('provenance_ops',[]).append(TAG);ch.add(o['id'])
    st=dict(key=key,changed=len(ch),by_op={k:sum(1 for e in log if e.get('op')==k and e.get('act') not in ('skip',) and not e.get('rolled_back')) for k in ops},rollback=sum(1 for e in log if e.get('op')=='final'),skipped=sum(1 for e in log if e.get('act')=='skip'))
    if lg: os.makedirs(os.path.dirname(os.path.abspath(lg)),exist_ok=True);json.dump(dict(stat=st,log=log),open(lg+'.new','w'),indent=1,default=float);os.replace(lg+'.new',lg)
    os.makedirs(os.path.dirname(os.path.abspath(sout)),exist_ok=True)
    # keep segments that originally contain NaN (present in v6) unchanged
    json.dump(S,open(sout+'.new','w'),allow_nan=('NaN' in raw));os.replace(sout+'.new',sout)
    print(json.dumps(st))
if __name__=='__main__':
    a=sys.argv[1:];ops=['float','offset','clear','bury'];lg=None
    if '--ops' in a: i=a.index('--ops');ops=a[i+1].split(',');del a[i:i+2]
    if '--log' in a: i=a.index('--log');lg=a[i+1];del a[i:i+2]
    # explicit path guard (no assert): output/log/temp files must not be input or written into input directory
    P=os.path.realpath;indir=os.path.dirname(P(a[0]))
    for x in (a[1],lg):
        if x and (P(x)==P(a[0]) or P(x+'.new')==P(a[0]) or os.path.dirname(P(x))==indir):
            sys.exit(f'refuse: {x} collides with input {a[0]}')
    main(a[0],a[1],a[2],ops,lg)
