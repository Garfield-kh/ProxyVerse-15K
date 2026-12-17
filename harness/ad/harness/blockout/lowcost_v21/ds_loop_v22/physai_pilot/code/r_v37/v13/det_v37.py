#!/usr/bin/env python3
"""det_v37.py SCENE KEY [--only a,b,c,d,e] [--full] (R_v37): five new rule checks, read-only.
 a tree   floating / detached trees: crown-base to trunk-top gap, crown without trunk, trunk foot above local ground (LiDAR ground ad_ref/ground.npz, else road/terrain surface height)
 b bury   tree crown inside building/wall solids: fraction of crown sample points inside buildings (thin facade panels count as solid 8 m on the side facing away from the trajectory)
 c ego    ego sweep-volume intrusion: sweep the ego body along the real trajectory (width 1.9+2x0.25, 1.6 below to 0.1 above the camera), static solids entering it
 d cam    camera inside a solid: camera center inside a solid, or most rays within 1.5 m ahead blocked, for >= 5 consecutive frames
 e spike  terrain spikes: thin spikes / sharp corners / steep small spiky faces near the trajectory and visible
Output: one JSON line {a:{n,items}, b:..., ...}, items sorted by severity (id, value, distance from the trajectory). Never reads gold scenes, uses nothing beyond the segment name."""
import json,os,sys,math,argparse
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
import shapely
P=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
PK=P+'/code/r_v34/ds_trial/ds/packs/runs/src-a'
VEH=("car","truck","bus","van","vehicle","trailer","motorcycle","pickup","suv","bicycle","person","pedestrian","rider")
GROUND=("road","sidewalk","ground","terrain","grass","curb","crosswalk","dirt","snow","marking","lane","water","parking","gravel","sand","median","island","driveway","path")
STRUCT=("build","wall","house","garage","shed","barn","canopy","tunnel","station","shelter","kiosk","store","church","tower")
TH=dict(a_gap=.8,a_foot=.4,a_bury=.8,a_float=1.5,a_dist=40,b_frac=.25,b_full=.8,b_dist=60,c_thin=.1,c_frac=.03,c_nf=2,d_ray=.5,d_nf=5,e_dist=30,e_area=1.5,e_ratio=40,e_ang=10,e_len=1.0,e_dz=1.0,e_slope=1.2,e_dev=1.0,e_amin=.5,e_res=1.5)
for k in list(TH):
    v=os.environ.get('D8_'+k.upper())
    if v: TH[k]=float(v)
def R_(p): return np.asarray(p.get('R') if p.get('R') is not None else np.eye(3),float)
def ext(p):
    R=R_(p);return np.abs(R)@(np.asarray(p['size'],float)/2)
def axis_of(p):
    R=R_(p);return R[:,int(p.get('axis',2))] if p.get('shape')=='cyl' else R[:,2]
def inside(X,p,thick=0.):
    """Point inside the part's true shape. thick > 0: thin plates (some dimension < thick) are treated as having thickness thick."""
    c=np.asarray(p['center'],float);s=np.maximum(np.asarray(p['size'],float)/2,1e-3);R=R_(p);L=(X-c)@R;sh=p.get('shape','box')
    if thick>0: s=np.maximum(s,thick/2)
    if sh=='ell': return ((L/s)**2).sum(1)<=1
    if sh=='cyl':
        ax=int(p.get('axis',2));o=[i for i in range(3) if i!=ax];return (((L[:,o]/s[o])**2).sum(1)<=1)&(np.abs(L[:,ax])<=s[ax])
    if sh=='cone':
        k=np.clip((s[2]-L[:,2])/(2*s[2]),0,1);return (((L[:,:2]/s[:2])**2).sum(1)<=k*k)&(np.abs(L[:,2])<=s[2])
    return (np.abs(L)<=s).all(1)
def cat(o): return str(o.get('category','')).lower()
import re
TREE_RE=re.compile(r'(^|[^a-z])(tree|palm|conifer|pine|fir|spruce)')
def is_tree(o): c=cat(o);return o.get('kind')=='static' and bool(TREE_RE.search(c)) and 'lamp' not in c and bool(o.get('parts'))
def crowns(o): return [p for p in o.get('parts',[]) if p.get('shape') in('ell','cone') and 'ivy' not in str(p.get('role')) and 'head' not in str(p.get('role'))]
def cyls(o): return [p for p in o.get('parts',[]) if p.get('shape')=='cyl']
def main_trunk(o):
    C=cyls(o)
    if not C: return None
    t=[p for p in C if p.get('role')=='trunk']
    if t: return t[0]
    v=[p for p in C if abs(axis_of(p)[2])>.97]
    return max(v or C,key=lambda p:min(p['size'][:2]) if abs(axis_of(p)[2])>.97 else 0)
def seg_ends(p):
    c=np.asarray(p['center'],float);a=axis_of(p);h=p['size'][int(p.get('axis',2))]/2 if p.get('shape')=='cyl' else p['size'][2]/2
    return c-a*h,c+a*h
class Ctx:
    def __init__(s,path,key):
        s.S=json.load(open(path));s.key=key
        F=s.S['frames'];s.C2W=np.array([np.asarray(f['c2w'],float) for f in F]);s.X=s.C2W[:,:3,3];s.K=[np.asarray(f['K'],float) for f in F]
        s.W=int(s.S.get('width',1024));s.H=int(s.S.get('height',964));s.TK=cKDTree(s.X[:,:2])
        g=f'{PK}/{key}/work/ad_ref/ground.npz'
        s.G=np.load(g)['G'].astype(float) if os.path.exists(g) else np.zeros((0,3));s.GT=cKDTree(s.G[:,:2]) if len(s.G) else None
        gp=[np.asarray(o['poly'],float) for o in s.S['objects'] if o.get('poly') and any(k in cat(o) for k in('road','terrain','ground','sidewalk','grass')) and len(o['poly'])>=3]
        V=np.vstack([q for q in gp if q.shape[1]>=3]) if gp else np.zeros((0,3));s.PV=V;s.PT=cKDTree(V[:,:2]) if len(V) else None
        s._sol=None
        GP=[];GZ=[];s.GID=[]
        for o in s.S['objects']:
            if o.get('poly') and any(g in cat(o) for g in GROUND) and 'marking' not in cat(o) and 'lane' not in cat(o):
                q=np.asarray(o['poly'],float)
                if len(q)>=3 and q.shape[1]>=3:
                    pg=Polygon(q[:,:2])
                    if not pg.is_valid: pg=pg.buffer(0)
                    if pg.area>1e-3: GP.append(pg);GZ.append(q);s.GID.append(o.get('id'))
        s.GP=GP;s.GZ=GZ;s.GTR=shapely.STRtree(GP) if GP else None
        s.GV=np.vstack(GZ) if GZ else np.zeros((0,3));s.GVo=np.concatenate([np.full(len(q),i) for i,q in enumerate(GZ)]) if GZ else np.zeros(0,int);s.GVT=cKDTree(s.GV[:,:2]) if len(s.GV) else None
    def sz(s,x,y):
        """Highest scene ground surface (road/sidewalk/terrain poly) height at (x,y); None if none"""
        if s.GTR is None: return None
        best=None
        for i in s.GTR.query(shapely.points(x,y),predicate='intersects'):
            q=s.GZ[i];A=np.c_[q[:,:2],np.ones(len(q))]
            try: co=np.linalg.lstsq(A,q[:,2],rcond=None)[0];z=float(co[0]*x+co[1]*y+co[2])
            except Exception: z=float(q[:,2].mean())
            z=min(max(z,q[:,2].min()),q[:,2].max())
            best=z if best is None else max(best,z)
        return best
    def gz(s,x,y):
        if s.GT is not None:
            for r in (3.,6.):
                i=s.GT.query_ball_point([x,y],r)
                if len(i)>=5: return float(np.median(s.G[i,2])),'lidar'
        if s.PT is not None:
            d,i=s.PT.query([x,y],k=min(6,len(s.PV)))
            d=np.atleast_1d(d);i=np.atleast_1d(i)
            if d[0]<8: return float(np.median(s.PV[i,2])),'poly'
        return None,None
    def dtraj(s,xy): return float(s.TK.query(xy[:2])[0])
    def visible(s,X,dmax=60):
        """Points (N,3) inside any frame's photo with depth 1-dmax"""
        X=np.atleast_2d(X);ok=np.zeros(len(X),bool)
        for i in range(0,len(s.X),5):
            w2c=np.linalg.inv(s.C2W[i]);Y=X@w2c[:3,:3].T+w2c[:3,3];z=Y[:,2];m=(z>1)&(z<dmax)
            if not m.any(): continue
            u=s.K[i][0,0]*Y[:,0]/np.maximum(z,1e-3)+s.K[i][0,2];v=s.K[i][1,1]*Y[:,1]/np.maximum(z,1e-3)+s.K[i][1,2]
            ok|=m&(u>=0)&(u<s.W)&(v>=0)&(v<s.H)
            if ok.all(): break
        return ok
    def solids(s):
        """Static solid part table: (obj, part, kind), kind=prism (extruded building poly)/part. Excludes ground polys, dynamic objects and vehicles."""
        if s._sol is not None: return s._sol
        L=[]
        for o in s.S['objects']:
            c=cat(o)
            if o.get('kind') in('dynamic','human') or any(v in c for v in VEH): continue
            if o.get('poly'):
                if (o.get('height') or 0)+(o.get('thickness') or 0)>0.3 and not any(g in c for g in GROUND):
                    q=np.asarray(o['poly'],float)
                    if len(q)>=3:
                        pg=Polygon(q[:,:2]).buffer(0)
                        if pg.area>0.05: L.append((o,dict(poly=pg,z0=float(q[:,2].min())-float(o.get('thickness') or 0),z1=float(q[:,2].max())+float(o.get('height') or 0)),'prism'))
                continue
            Pp=o.get('parts') or ([b for b in (o.get('boxes') or []) if b.get('frame',-1)<0][:1])
            for p in Pp:
                if 'center' in p and 'size' in p and len(p['size'])>=3: L.append((o,p,'part'))
        s._sol=L;return L
    def solid_index(s):
        sol=s.solids();cen=[];rad=[]
        for o,p,k in sol:
            if k=='prism':
                b=p['poly'].bounds;cen.append([(b[0]+b[2])/2,(b[1]+b[3])/2]);rad.append(math.hypot(b[2]-b[0],b[3]-b[1])/2)
            else:
                e=ext(p);cen.append(p['center'][:2]);rad.append(float(np.hypot(e[0],e[1])))
        return cKDTree(np.array(cen) if cen else np.zeros((0,2))),np.array(rad)
def in_solid(X,item,thick=.3):
    o,p,k=item
    if k=='prism':
        m=(X[:,2]>=p['z0'])&(X[:,2]<=p['z1'])
        if m.any(): m[m]=shapely.contains_xy(p['poly'],X[m,0],X[m,1])
        return m
    return inside(X,p,thick)
# ---------- a floating trees ----------
def near_crown(X,cr,pad=.3):
    """Approximate distance from cyl sample points to the crown (m, <= 0 means inside or touching)"""
    c=np.asarray(cr['center'],float);sz=np.maximum(np.asarray(cr['size'],float)/2,.05);R=R_(cr);L=(X-c)@R
    if cr.get('shape')=='cone':
        k=np.clip((sz[2]-L[:,2])/(2*sz[2]),0.05,1);r=np.sqrt(((L[:,:2]/(sz[:2]*k[:,None]))**2).sum(1));r=np.where(np.abs(L[:,2])>sz[2],np.maximum(r,np.abs(L[:,2])/sz[2]),r)
    else: r=np.sqrt(((L/sz)**2).sum(1))
    return (r-1)*sz.min()
def det_a(c):
    out=[]
    for o in c.S['objects']:
        if not is_tree(o): continue
        CR=crowns(o);CY=cyls(o);tr=main_trunk(o)
        cen=np.asarray((CR[0] if CR else (tr or o['parts'][0]))['center'],float);dt=c.dtraj(cen)
        if dt>TH['a_dist']: continue
        if tr is not None:
            a,b=seg_ends(tr);foot=a if a[2]<b[2] else b;g=c.sz(foot[0],foot[1]);src='scene'
            if g is None: g,src=c.gz(foot[0],foot[1])
            if g is not None:
                d=foot[2]-g
                if d>TH['a_foot']: out.append(dict(id=o['id'],kind='trunk_float',v=round(d,2),dist=round(dt,1),src=src,hi=src=='scene'))
                elif d<-TH['a_bury']: out.append(dict(id=o['id'],kind='trunk_buried',v=round(-d,2),dist=round(dt,1),src=src,hi=False))  # buried, not visible: only recorded
        for cr in CR:
            cc=np.asarray(cr['center'],float);e=ext(cr);cb=cc[2]-e[2]
            if CY:
                S_=[];
                for p in CY:
                    a,b=seg_ends(p);S_.append(a+np.linspace(0,1,13)[:,None]*(b-a))
                dmin=float(near_crown(np.vstack(S_),cr).min())
                if dmin>TH['a_gap']: out.append(dict(id=o['id'],kind='crown_detached',v=round(dmin,2),dist=round(dt,1),hi=True))
                elif dmin>TH.get('a_gap2',.1): out.append(dict(id=o['id'],kind='crown_gap',v=round(dmin,2),dist=round(dt,1),hi=False))   # v12 (n9249a592): a gap > 0.1 m between crown bottom and trunk also counts as floating (separate count crown_gap, the tree definition is unchanged)
            else:
                g=c.sz(cc[0],cc[1])
                if g is None: g,_=c.gz(cc[0],cc[1])
                h=cb-(g if g is not None else cb)
                if h>TH['a_float']: out.append(dict(id=o['id'],kind='crown_no_trunk',v=round(h,2),dist=round(dt,1),hi=True))
    # round 6: floating branches (cyl branch segments not connected to the trunk), duplicate bare tree + crowned tree at the same position
    bt=[];lt=[]
    for o in c.S['objects']:
        if not is_tree(o): continue
        tr=main_trunk(o)
        if tr is None: continue
        a,b=seg_ends(tr);f=a if a[2]<b[2] else b;dt=c.dtraj(f)
        if dt>TH['a_dist']: continue
        fl=float_branches(o,c)
        if fl: out.append(dict(id=o['id'],kind='branch_float',v=len(fl),dist=round(dt,1),hi=True,at=np.round(fl[0],1).tolist()))
        (lt if crowns(o) else bt).append((o['id'],f[:2],dt))
    if bt and lt:
        T=cKDTree(np.array([x for _,x,_ in lt]))
        for i,x,dt in bt:
            d,j=T.query(x)
            if d<2.0: out.append(dict(id=i,kind='bare_leafy_dup',v=round(float(d),2),other=lt[j][0],dist=round(dt,1),hi=False))  # hint only
    out.sort(key=lambda r:(not r['hi'],r['dist']>20,-r['v']))
    return dict(n=len({r['id'] for r in out if r['hi']}),n_all=len({r['id'] for r in out}),n_gap=len({r['id'] for r in out if r['kind'] in('crown_gap','crown_detached')}),items=out[:300])
def segseg(p1,q1,p2,q2):
    """Exact minimum distance between two line segments"""
    d1=q1-p1;d2=q2-p2;r=p1-p2;a=d1@d1;e=d2@d2;f=d2@r
    if a<1e-9 and e<1e-9: return float(np.linalg.norm(r))
    if a<1e-9: s=0.;t=np.clip(f/e,0,1)
    else:
        c_=d1@r
        if e<1e-9: t=0.;s=np.clip(-c_/a,0,1)
        else:
            b=d1@d2;den=a*e-b*b;s=np.clip((b*f-c_*e)/den,0,1) if den>1e-12 else 0.;t=(b*s+f)/e
            if t<0: t=0.;s=np.clip(-c_/a,0,1)
            elif t>1: t=1.;s=np.clip((b-c_)/a,0,1)
    return float(np.linalg.norm(p1+d1*s-(p2+d2*t)))
def float_branches(o,c=None):
    """Midpoints of cyl branch segments not connected to the trunk (connected: segment distance < sum of radii + 0.15 m)"""
    C=cyls(o);tr=main_trunk(o)
    if len(C)<2 or tr is None: return []
    E=[seg_ends(p) for p in C];r=[float(p['size'][0])/2 for p in C];n=len(C)
    root=next((i for i,p in enumerate(C) if p is tr),0);seen={root};st=[root]
    while st:
        k=st.pop()
        for j in range(n):
            if j not in seen and segseg(E[k][0],E[k][1],E[j][0],E[j][1])<r[k]+r[j]+.05: seen.add(j);st.append(j)
    fl=[i for i in range(n) if i not in seen]
    if c is None or not fl: return [(E[i][0]+E[i][1])/2 for i in fl]
    # only those really floating: segment lowest point > 0.5 m above ground and midpoint not inside this tree's crown (a second trunk standing on the ground or a branch hidden in the crown does not count)
    CR=crowns(o);out=[]
    for i in fl:
        a,b=E[i];lo=a if a[2]<b[2] else b;g=c.sz(lo[0],lo[1])
        if g is None: g,_=c.gz(lo[0],lo[1])
        if g is not None and lo[2]-g<=.5: continue
        mid=(a+b)/2
        if any(inside(mid[None],cr)[0] for cr in CR): continue
        out.append(mid)
    return out
# ---------- b crown inside building ----------
rng=np.random.default_rng(0);UB=rng.uniform(-1,1,(4000,3));UB=UB[(UB**2).sum(1)<=1][:600]
def crown_pts(cr):
    s=np.asarray(cr['size'],float)/2;R=R_(cr);c=np.asarray(cr['center'],float);L=UB*s
    if cr.get('shape')=='cone':
        k=np.clip((s[2]-L[:,2])/(2*s[2]),0,1);L=L[((L[:,:2]/s[:2])**2).sum(1)<=k*k] if True else L
        L=np.vstack([L,UB[:200]*s*[.5,.5,1]]) if len(L)<100 else L
    return c+L@R.T
def thin_behind(X,p,traj_c):
    """Thin facade panel (thinnest dimension < .3 m, vertical): in-plane extent, 0-8 m on the side facing away from the trajectory counts as solid"""
    s=np.asarray(p['size'],float)/2;R=R_(p);c=np.asarray(p['center'],float);i=int(np.argmin(s))
    n=R[:,i]
    if abs(n[2])>.5: return np.zeros(len(X),bool)
    if np.dot(traj_c-c,n)>0: n=-n
    L=(X-c)@R;o=[j for j in range(3) if j!=i];inpl=(np.abs(L[:,o])<=s[o]).all(1);dep=(X-c)@n
    return inpl&(dep>0)&(dep<8)
def det_b(c):
    sol=c.solids();ST=[it for it in sol if any(k in cat(it[0]) for k in STRUCT)]
    if not ST: return dict(n=0,items=[])
    cen=[];rad=[]
    for o,p,k in ST:
        if k=='prism': b=p['poly'].bounds;cen.append([(b[0]+b[2])/2,(b[1]+b[3])/2]);rad.append(math.hypot(b[2]-b[0],b[3]-b[1])/2)
        else: e=ext(p);cen.append(p['center'][:2]);rad.append(float(np.hypot(e[0],e[1]))+8)
    T=cKDTree(np.array(cen));rad=np.array(rad);rm=rad.max();out=[]
    for o in c.S['objects']:
        cc=cat(o)
        if not is_tree(o): continue
        fr_best=None
        CRS=crowns(o)
        if not CRS and cyls(o):
            # bare trees (branches): sample along each branch as the "crown"; branches inside buildings count too
            X=np.vstack([seg_ends(p)[0]+np.linspace(0,1,15)[:,None]*(seg_ends(p)[1]-seg_ends(p)[0]) for p in cyls(o)])
            CRS=[dict(_pts=X,center=X.mean(0).tolist(),size=(np.ptp(X,0)+.1).tolist(),shape='ell')]
        for cr in CRS:
            ce=np.asarray(cr['center'],float);dt=c.dtraj(ce)
            if dt>TH['b_dist']: continue
            r=float(np.hypot(*ext(cr)[:2]));cand=[j for j in T.query_ball_point(ce[:2],r+rm) if np.hypot(*(np.array(cen[j])-ce[:2]))<=r+rad[j]]
            if not cand: continue
            X=cr['_pts'] if '_pts' in cr else crown_pts(cr);m=np.zeros(len(X),bool);who={}
            tc=c.X[c.TK.query(ce[:2])[1]]
            for j in cand:
                o2,p2,k2=ST[j]
                if o2 is o: continue
                if k2=='prism': h=in_solid(X,ST[j])
                elif min(p2['size'])<.3: h=thin_behind(X,p2,tc) if ext(p2)[2]*2>=2.5 and 'wall' not in cat(o2) else inside(X,p2,.3)
                else: h=inside(X,p2)
                if h.any(): who[o2['id']]=who.get(o2['id'],0)+int(h.sum());m|=h
            f=m.mean()
            if f>=TH['b_frac']:
                w=max(who,key=who.get);out.append(dict(id=o['id'],bld=w,frac=round(float(f),2),full=bool(f>=TH['b_full']),dist=round(dt,1),cat=cc))
    out.sort(key=lambda r:(-r['frac']*(1 if r['dist']<25 else .5)))
    return dict(n=len({r['id'] for r in out}),n_full=len({r['id'] for r in out if r['full']}),items=out[:300])
# ---------- c ego sweep ----------
gx,gy,gz_=np.meshgrid(np.linspace(-.5,.5,11),np.linspace(-.5,.5,6),np.linspace(-.5,.5,5),indexing='ij');GR=np.c_[gx.ravel(),gy.ravel(),gz_.ravel()]
def heading(X,i):
    j=min(i+3,len(X)-1);k=max(j-6,0);d=X[j,:2]-X[k,:2]
    return None if np.linalg.norm(d)<.2 else math.atan2(d[1],d[0])
EGO=dict(L=4.6,W=1.9+.5,lo=1.6,hi=.1,back=1.2)
def det_c(c):
    sol=c.solids();T,rad=c.solid_index();rm=rad.max() if len(rad) else 0;hits={}
    for i in range(len(c.X)):
        a=heading(c.X,i)
        if a is None: continue
        R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1.]]);sz=np.array([EGO['L'],EGO['W'],EGO['lo']+EGO['hi']])
        ce=c.X[i]+R[:,0]*(EGO['L']/2-EGO['back'])+[0,0,(EGO['hi']-EGO['lo'])/2];zlo=ce[2]-sz[2]/2;zhi=ce[2]+sz[2]/2
        pts=ce+(GR*sz)@R.T
        for j in T.query_ball_point(ce[:2],rm+3.):
            if j>=len(sol) or np.hypot(*(T.data[j]-ce[:2]))>rad[j]+3: continue
            o,p,k=sol[j];cc=cat(o)
            if any(b in cc for b in('bridge','overpass','gantry')) :
                lo=p['z0'] if k=='prism' else p['center'][2]-ext(p)[2]
                if lo>zhi-.05 or lo<zlo+.3: continue
            if k=='part':
                e=ext(p);lo,hi=p['center'][2]-e[2],p['center'][2]+e[2]
                if hi<zlo+.15 or lo>zhi: continue
                if is_tree(o) and p.get('role')!='trunk' and lo>=zlo+float(os.environ.get('ROOF_CUT','2.5')): continue   # v13f: branches / crowns above the vehicle roof do not count as swept by the vehicle
                thin=max(p['size'][0],p['size'][1])<.6 and p.get('shape','box') in('cyl','box') and abs(axis_of(p)[2])>.9
                if thin:
                    L=(np.asarray(p['center'],float)-ce)@R;r=max(p['size'][0],p['size'][1])/2;dep=min(sz[0]/2-abs(L[0]),sz[1]/2-abs(L[1]))+r
                    if dep<TH['c_thin']: continue
                    val=dep
                else:
                    h=inside(pts,p,.3);n=int(h.sum())
                    if n<3: continue
                    val=n/len(pts)
                    if val<TH['c_frac'] and n<6: continue
            else:
                h=in_solid(pts,sol[j]);n=int(h.sum())
                if n<3: continue
                val=n/len(pts)
            r=hits.setdefault(o['id'],dict(id=o['id'],cat=cc,f=[],m=0.))
            r['f'].append(i);r['m']=max(r['m'],round(float(val),3))
    out=[]
    for r in hits.values():
        f=sorted(set(r['f']))
        if len(f)<TH['c_nf']: continue
        out.append(dict(id=r['id'],cat=r['cat'],f0=f[0],f1=f[-1],nf=len(f),m=r['m']))
    out.sort(key=lambda r:-r['nf']*r['m'])
    return dict(n=len(out),items=out[:300])
# ---------- d camera inside solid ----------
def ray_dirs():
    D=[]
    for az in np.radians(np.linspace(-30,30,7)):
        for el in np.radians(np.linspace(-15,15,5)): D.append([math.sin(az)*math.cos(el),-math.sin(el),math.cos(az)*math.cos(el)])
    return np.array(D)
RD=ray_dirs();RS=np.array([.3,.6,.9,1.2,1.5])
def det_d(c):
    sol=c.solids();T,rad=c.solid_index();rm=rad.max() if len(rad) else 0;fin=[];fr=[];who={}
    for i in range(len(c.X)):
        x=c.X[i];Rw=c.C2W[i][:3,:3];dirs=RD@Rw.T;S=(x[None,None,:]+dirs[:,None,:]*RS[None,:,None]).reshape(-1,3)
        hit=np.zeros(len(S),bool);inn=False
        for j in T.query_ball_point(x[:2],rm+2.):
            if np.hypot(*(T.data[j]-x[:2]))>rad[j]+2: continue
            o,p,k=sol[j]
            if k=='part' and (p.get('shape') in('ell','cone') and o.get('kind')=='static' and 'tree' in cat(o)) : thick=0
            else: thick=.1
            if in_solid(x[None],sol[j],thick)[0]: inn=True;who[o['id']]=who.get(o['id'],0)+1
            h=in_solid(S,sol[j],thick)
            if h.any(): hit|=h;who[o['id']]=who.get(o['id'],0)+1
        rays=hit.reshape(len(RD),len(RS)).any(1).mean();fin.append(inn);fr.append(rays)
    fr=np.array(fr);fin=np.array(fin);bad=fin|(fr>TH['d_ray'])
    runs=[];s=None
    for i,b in enumerate(list(bad)+[False]):
        if b and s is None: s=i
        if not b and s is not None:
            if i-s>=TH['d_nf'] or fin[s:i].any(): runs.append([s,i-1,round(float(fr[s:i].mean()),2),int(fin[s:i].sum())])
            s=None
    top=sorted(who.items(),key=lambda x:-x[1])[:6]
    return dict(n=int(sum(r[1]-r[0]+1 for r in runs)),inside=int(fin.sum()),runs=runs[:10],ids=[t[0] for t in top] if runs else [])
# ---------- e terrain spikes ----------
GCAT=("terrain","ground","grass","sidewalk","dirt","snow","gravel","sand")
def surf_raster(c,res=.5,pad=32.):
    """Height grid of ground top faces near the trajectory (each piece fitted by its own plane, highest taken), nan where no ground"""
    import cv2
    x0,y0=c.X[:,:2].min(0)-pad;x1,y1=c.X[:,:2].max(0)+pad;W=int((x1-x0)/res)+1;H=int((y1-y0)/res)+1
    Z=np.full((H,W),np.nan,np.float32)
    near=lambda pg:c.dtraj(np.array([pg.centroid.x,pg.centroid.y]))<pad+math.sqrt(pg.area)
    for pg,q in zip(c.GP,c.GZ):
        b=pg.bounds
        if b[2]<x0 or b[0]>x1 or b[3]<y0 or b[1]>y1 or not near(pg): continue
        i0_,j0_=max(int((b[1]-y0)/res),0),max(int((b[0]-x0)/res),0);i1_,j1_=min(int((b[3]-y0)/res)+2,H),min(int((b[2]-x0)/res)+2,W)
        if i1_<=i0_ or j1_<=j0_: continue
        m=np.zeros((i1_-i0_,j1_-j0_),np.uint8);pp=np.round((q[:,:2]-[x0+j0_*res,y0+i0_*res])/res).astype(np.int32);cv2.fillPoly(m,[pp],1)
        if not m.any(): continue
        A=np.c_[q[:,:2],np.ones(len(q))]
        try: co=np.linalg.lstsq(A,q[:,2],rcond=None)[0]
        except Exception: continue
        yy,xx=np.nonzero(m);zx=co[0]*(x0+(xx+j0_)*res)+co[1]*(y0+(yy+i0_)*res)+co[2];zx=np.clip(zx,q[:,2].min(),q[:,2].max())
        cur=Z[yy+i0_,xx+j0_];Z[yy+i0_,xx+j0_]=np.where(np.isnan(cur),zx,np.fmax(cur,zx))
    return Z,(x0,y0,res)
def det_e(c):
    """Isolated small blobs (< e_area*4 m2) where the ground top grid (0.5 m) minus its 5x5 median (2.5 m) exceeds e_dev = spikes;
    small holes (< 4 m2) fully enclosed by ground = holes. Only counted near the trajectory (< e_dist) and visible, deduplicated in fixed 10 m windows."""
    import cv2
    from scipy.ndimage import median_filter,label
    if not c.GP: return dict(n=0,items=[])
    Z,(x0,y0,res)=surf_raster(c);H,W=Z.shape;has=~np.isnan(Z);Zf=np.where(has,Z,np.nan)
    Zm=median_filter(np.where(has,Z,-1e4),size=5);cnt=median_filter(has.astype(np.uint8),size=5)
    Zm=np.where((Zm<-1e3)|(cnt==0),np.nan,Zm);R=np.where(has,Z-Zm,0);sp=(np.abs(np.nan_to_num(R))>TH['e_dev'])&has
    yy,xx=np.mgrid[0:H,0:W];P2=np.c_[x0+(xx.ravel()+.5)*res,y0+(yy.ravel()+.5)*res];dd=c.TK.query(P2)[0].reshape(H,W);nearm=dd<TH['e_dist']
    out=[]
    L,n=label(sp&nearm,structure=[[0,1,0],[1,1,1],[0,1,0]])
    for k in range(1,n+1):
        m=L==k;a=m.sum()*res*res
        if a>TH['e_area']*4 or a<TH['e_amin']: continue
        if float(np.nanmax(np.abs(R[m])))<TH['e_res']: continue
        i,j=np.argwhere(m).mean(0);x=x0+(j+.5)*res;y=y0+(i+.5)*res;z=float(np.nanmax(np.abs(R[m])))
        out.append(dict(kind='spike',at=[round(x,1),round(y,1)],res=round(z,2),area=round(float(a),2),dist=round(float(dd[int(i),int(j)]),1),z=float(np.nanmedian(Z[m]))))
    hole=(~has)&nearm;L2,n2=label(hole,structure=[[0,1,0],[1,1,1],[0,1,0]])
    for k in range(1,n2+1):
        m=L2==k;a=m.sum()*res*res
        if a>4 or a<TH['e_amin']: continue
        ii,jj=np.nonzero(m)
        if ii.min()==0 or jj.min()==0 or ii.max()==H-1 or jj.max()==W-1: continue
        i,j=ii.mean(),jj.mean();x=x0+(j+.5)*res;y=y0+(i+.5)*res;nb=Z[max(int(i)-3,0):int(i)+4,max(int(j)-3,0):int(j)+4]
        out.append(dict(kind='hole',at=[round(x,1),round(y,1)],res=0.,area=round(float(a),2),dist=round(float(dd[int(i),int(j)]),1),z=float(np.nanmedian(nb)) if np.isfinite(nb).any() else 0.))
    if out:
        V=c.visible(np.array([[r['at'][0],r['at'][1],r['z']] for r in out]),dmax=45);out=[r for r,v in zip(out,V) if v]
    for r in out: r.pop('z',None)
    out.sort(key=lambda r:r['dist'])
    w=set((math.floor(r['at'][0]/10),math.floor(r['at'][1]/10)) for r in out)
    return dict(n=len(w),n_spike=sum(r['kind']=='spike' for r in out),n_hole=sum(r['kind']=='hole' for r in out),items=out[:40])
def det_f(c):
    """Number of frames (sampled every 10 frames) where the photo says tunnel/canopy (rec/vlm_frames.json, stored by the harness) but there is no solid 2-20 m directly above the camera"""
    rec=os.environ.get('DD82_REC','');f=rec+'/vlm_frames.json'
    if not rec or not os.path.exists(f): return dict(n=None,note='no photo answers')
    T=json.load(open(f)).get('tunnel',{});sol=c.solids();Ti,rad=c.solid_index();rm=rad.max() if len(rad) else 0;bad=[]
    OV=[]   # any polygon surface (including thin canopies / arches / decks, any category) within 2-20 m overhead counts as a roof
    for o in c.S['objects']:
        if o.get('poly') and len(o['poly'])>=3:
            q=np.asarray(o['poly'],float)
            if q.shape[1]>=3: OV.append((Polygon(q[:,:2]).buffer(0),float(q[:,2].min())-float(o.get('thickness') or 0),float(q[:,2].max())+float(o.get('height') or 0)))
    for i,a in T.items():
        i=int(i)
        if a!='yes' or i>=len(c.X): continue
        x=c.X[i];col=x+np.c_[np.zeros((19,2)),np.linspace(2,20,19)];hit=False
        for j in Ti.query_ball_point(x[:2],rm+1.):
            if is_tree(sol[j][0]) or any(v in cat(sol[j][0]) for v in ('shrub','hedge','bush','veget')+tuple(VEH)): continue  # v11: trees / shrubs / vehicles do not count as a roof
            if in_solid(col,sol[j],.2).any(): hit=True;break
        if not hit:
            for pg,z0,z1 in OV:
                if z1>=x[2]+2 and z0<=x[2]+20 and pg.contains(shapely.points(x[0],x[1])): hit=True;break
        if not hit: bad.append(i)
    return dict(n=len(bad),frames=bad,asked=len(T),yes=sum(a=='yes' for a in T.values()))
def det_g(c):
    """Floating shrubs / green balls without trunk: shrub/hedge/bush crown bottom > 1.0 m above the scene ground (< 40 m from the trajectory)"""
    out=[];sol=c.solids();Ti,rad=c.solid_index();rm=rad.max() if len(rad) else 0
    def supported(o,x,y,zb):
        col=np.c_[np.full(8,x),np.full(8,y),np.linspace(zb-1.2,zb-.05,8)]
        for j in Ti.query_ball_point([x,y],rm+1.):
            if sol[j][0] is o: continue
            if in_solid(col,sol[j],.2).any(): return True
        return False
    for o in c.S['objects']:
        cc=cat(o)
        if o.get('kind')!='static' or not any(k in cc for k in('shrub','hedge','bush','veget')) or not o.get('parts'): continue
        if any(p.get('shape')=='cyl' for p in o['parts']): continue
        for p in o['parts']:
            ce=np.asarray(p['center'],float);dt=c.dtraj(ce)
            if dt>40: continue
            g=c.sz(ce[0],ce[1])
            if g is None: continue
            h=ce[2]-ext(p)[2]-g
            if h>1.0 and not supported(o,ce[0],ce[1],ce[2]-ext(p)[2]): out.append(dict(id=o['id'],v=round(h,2),dist=round(dt,1)));break
    out.sort(key=lambda r:r['dist'])
    return dict(n=len(out),items=out[:30])
def det_h(c,frames=None):
    """Tree-like objects on walls / in tunnels (patterns on tunnel walls mistaken for trees): tree/shrub crown dilated by 0.6 m touches a building/wall/tunnel solid; or the crown is within a frame range the photo judged as tunnel, < 15 m from the camera.
    Candidates only; decided by the narrow photo question "tree or pattern on a wall"."""
    sol=c.solids();ST=[it for it in sol if any(k in cat(it[0]) for k in STRUCT) or 'tun' in str(it[0].get('id'))]
    rec=os.environ.get('DD82_REC','');ty=[]
    if frames is None and rec and os.path.exists(rec+'/vlm_frames.json'):
        T=json.load(open(rec+'/vlm_frames.json')).get('tunnel',{});ys=sorted(int(i) for i,a in T.items() if a=='yes')
        for i in ys: ty+=list(range(i,min(i+10,len(c.X))))
    TT=cKDTree(c.X[ty,:2]) if ty else None
    cen=[];rad=[]
    for o,p,k in ST:
        if k=='prism': b=p['poly'].bounds;cen.append([(b[0]+b[2])/2,(b[1]+b[3])/2]);rad.append(math.hypot(b[2]-b[0],b[3]-b[1])/2)
        else: e=ext(p);cen.append(p['center'][:2]);rad.append(float(np.hypot(e[0],e[1])))
    Ti=cKDTree(np.array(cen)) if cen else None;rad=np.array(rad);rm=rad.max() if len(rad) else 0;out=[]
    for o in c.S['objects']:
        cc=cat(o)
        if o.get('kind')!='static' or not any(k in cc for k in('tree','shrub','hedge','bush','palm','veget')) or 'lamp' in cc: continue
        for cr in crowns(o):
            ce=np.asarray(cr['center'],float);dt=c.dtraj(ce)
            if dt>40: continue
            why=None
            if TT is not None and TT.query(ce[:2])[0]<15: why='in_tunnel'
            elif Ti is not None:
                big=dict(cr,size=(np.asarray(cr['size'],float)+1.2).tolist());X=crown_pts(big);m=np.zeros(len(X),bool)
                for j in Ti.query_ball_point(ce[:2],float(np.hypot(*ext(big)[:2]))+rm):
                    if ST[j][0] is o: continue
                    m|=in_solid(X,ST[j],.3)
                    if m.mean()>.05: why='touches_wall';break
            if why: out.append(dict(id=o['id'],why=why,dist=round(dt,1),cat=cc));break
    out.sort(key=lambda r:r['dist'])
    return dict(n=len(out),items=out[:200])
SKY=10; HOR_OK=(8,9)   # Cityscapes: 8 vegetation 9 terrain 10 sky
def skyline(c,i,step=8):
    """Every step columns of frame i: columns whose topmost non-sky pixel is vegetation/terrain (not building, pole, sign, vehicle) -> (u,v) (original image pixels)"""
    import cv2
    f=f'{PK}/{c.key}/work/newlabels/labels/seg/{i:05d}.png'
    sg=cv2.imread(f,-1) if os.path.exists(f) else None
    if sg is None: return []
    h,w=sg.shape;out=[]
    fd=f'{PK}/{c.key}/work/newlabels/labels/depth/{i:05d}.png';dp=cv2.imread(fd,-1) if os.path.exists(fd) else None
    if dp is not None and dp.shape!=sg.shape: dp=cv2.resize(dp,(w,h),interpolation=cv2.INTER_NEAREST)
    for u in range(0,w,step):
        col=sg[:,u];ns=np.nonzero(col!=SKY)[0]
        if not len(ns) or ns[0]<2: continue
        v=int(ns[0])
        if col[v] not in HOR_OK or (col[min(v+3,h-1)] not in HOR_OK): continue
        if dp is not None:
            z=dp[min(v+2,h-1):min(v+8,h),u].astype(float)*.004;z=z[z>0]
            if len(z) and np.median(z)<180: continue        # near objects at the skyline (treetops, nearby slopes), not distant mountains
        out.append((u*c.W/w,(v+1.5)*c.H/h))
    return out
def ray(c,i,u,v):
    K=c.K[i];d=np.array([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],1.]);d=c.C2W[i][:3,:3]@d;return d/np.linalg.norm(d)
def far_raster(c,res=5.,R=1600.):
    """Scene ground top height grid at 5 m (highest per cell, covering trajectory center +-R)"""
    import cv2
    ce=c.X[:,:2].mean(0);x0,y0=ce-R;n=int(2*R/res);Z=np.full((n,n),np.nan,np.float32)
    for pg,q in zip(c.GP,c.GZ):
        b=pg.bounds;i0=int((b[1]-y0)/res);j0=int((b[0]-x0)/res);i1=int((b[3]-y0)/res)+1;j1=int((b[2]-x0)/res)+1
        if i1<0 or j1<0 or i0>=n or j0>=n: continue
        zt=float(q[:,2].max());i0,j0=max(i0,0),max(j0,0);i1,j1=min(i1,n),min(j1,n)
        Z[i0:i1,j0:j1]=np.fmax(Z[i0:i1,j0:j1],zt)
    return Z,(x0,y0,res)
def det_i(c):
    """Missing far-field terrain: frames where the narrow photo question answered "mountains in the distance" (rec/vlm_frames.json mountain); for skyline columns (segmentation: topmost non-sky is vegetation/terrain) with elevation > 1 deg,
    cast rays (lowered by 0.3 deg) outward 1500 m against the scene ground grid; if the fraction of columns with no hit is > 30% the frame is missing. Count = number of missing frames."""
    rec=os.environ.get('DD82_REC','');f=rec+'/vlm_frames.json'
    if not rec or not os.path.exists(f): return dict(n=None,note='no photo answers')
    M=json.load(open(f)).get('mountain') or {}
    ys=[int(i) for i,a in M.items() if a=='yes']
    if not ys: return dict(n=0,asked=len(M),yes=0)
    Z,(x0,y0,res)=far_raster(c);n=Z.shape[0];bad=[];fr={}
    ts=np.arange(30,1500,10.)
    for i in ys:
        cols=skyline(c,i);miss=0;tot=0
        for u,v in cols:
            d=ray(c,i,u,v);el=math.degrees(math.asin(np.clip(d[2],-1,1)))
            if el<1: continue
            th=math.radians(el-.3);h=np.hypot(d[0],d[1]);dd=np.array([d[0]/h,d[1]/h,math.tan(th)])
            P_=c.X[i]+ts[:,None]*dd;jj=((P_[:,0]-x0)/res).astype(int);ii=((P_[:,1]-y0)/res).astype(int);ok=(ii>=0)&(jj>=0)&(ii<n)&(jj<n)
            zz=np.full(len(ts),np.nan);zz[ok]=Z[ii[ok],jj[ok]];tot+=1
            if not np.any(zz>=P_[:,2]): miss+=1
        fr[i]=[miss,tot]
        if tot>=5 and miss/tot>.3: bad.append(i)
    return dict(n=len(bad),frames=bad,cols=fr,yes=len(ys),asked=len(M))
def det_j(c):
    """Trees whose photo answer is not applied yet (should count 0): conifer_pending = photo answered conifer but still an ellipsoid crown; winter_green = in all-winter segments, trees answered bare/unclear that still have an ellipsoid crown;
    pine_pending = photo answered tall_pine but crown base < 0.5H. Only trees < 40 m from the trajectory. Reads rec/vlm.jsonl, vlm_frames.json (stored by the harness)."""
    rec=os.environ.get('DD82_REC','')
    if not rec or not os.path.exists(rec+'/vlm.jsonl'): return dict(n=None)
    A={};[A.__setitem__(json.loads(l)['id'],json.loads(l)['ans']) for l in open(rec+'/vlm.jsonl')]
    fq=rec+'/vlm_frames.json';season=json.load(open(fq)).get('season') if os.path.exists(fq) else None
    cp=[];wg=[];pp=[]
    for o in c.S['objects']:
        if not is_tree(o) or o.get('id') not in A: continue
        sh={p.get('shape') for p in o.get('parts',[])};a=A[o['id']];CR=crowns(o)
        if not CR or c.dtraj(np.asarray(CR[0]['center'],float))>40: continue
        if a=='conifer' and 'cone' not in sh and 'ell' in sh: cp.append(o['id'])
        if (a in('bare','bare_narrow') or (season=='all_bare' and a=='unclear')) and 'ell' in sh: wg.append(o['id'])
        if a in('tall_pine','palm'):
            tr=main_trunk(o)
            if tr is not None:
                a0,b0=seg_ends(tr);f=min(a0[2],b0[2]);e=ext(CR[0]);top=CR[0]['center'][2]+e[2];cb=CR[0]['center'][2]-e[2]
                if top-f>3 and (cb-f)/(top-f)<.5: pp.append(o['id'])
    return dict(n=len(cp)+len(wg)+len(pp),conifer_pending=cp[:60],winter_green=wg[:80],pine_pending=pp[:60])
def det_k(c):
    """Structure candidates (for narrow photo questions, not counted in the gate): roof = buildings < 60 m from the trajectory (flat-top box / extrusion); struct = solid blocks < 30 m from the trajectory with horizontal side > 1.5 m (building/wall/shed/other box);
    road = static non-tree objects whose center is on the road surface, < 15 m from the trajectory (excluding the road surface itself and markings)."""
    from shapely.ops import unary_union
    rd=[Polygon(np.asarray(o['poly'],float)[:,:2]).buffer(0) for o in c.S['objects'] if o.get('poly') and cat(o)=='road' and len(o['poly'])>=3]
    U=unary_union(rd) if rd else None;roof=[];struct=[];road=[]
    for o in c.S['objects']:
        cc=cat(o)
        if o.get('kind') in('dynamic','human') or any(v in cc for v in VEH) or is_tree(o) or any(k in cc for k in('shrub','hedge','marking','lane')): continue
        if o.get('poly'):
            if 'build' in cc and (o.get('height') or 0)>2:
                q=np.asarray(o['poly'],float);dt=c.dtraj(q.mean(0))
                if dt<60: roof.append(o['id'])
            continue
        P=o.get('parts') or [b for b in o.get('boxes',[]) if b.get('frame',-1)<0][:1]
        if not P: continue
        X=np.array([p['center'] for p in P]);ce=X.mean(0);dt=c.dtraj(ce);e=np.max([ext(p) for p in P],0)
        if any(k in cc for k in('build','house','barn','shed','garage')) and dt<60 and all(p.get('shape','box')=='box' for p in P): roof.append(o['id'])
        if dt<30 and max(max(float(p['size'][0]),float(p['size'][1])) for p in P)>=1.5 and all(p.get('shape','box')=='box' for p in P): struct.append(o['id'])   # v13h (3 billboard segments flagged): one cross-section side >= 1.5 m is enough; thin panels also become candidates
        if U is not None and dt<15 and U.contains(shapely.points(ce[0],ce[1])): road.append(o['id'])
    return dict(n=None,roof=roof[:60],struct=struct[:60],road=road[:60])
def det_n(c):
    """Round 7 (ndeea03e0: crown lifted onto the roof to avoid the building): crown top > 2 m above the highest LiDAR point there (98th percentile of points within the crown's horizontal radius) -> tree taller than measured (lifted / stretched).
    Only trees within 40 m of the trajectory with >= 30 LiDAR points inside the crown."""
    pf=f'{PK}/{c.key}/work/points.npz'
    if not os.path.exists(pf): return dict(n=None,items=[])
    P=np.load(pf)['P'];d,_=c.TK.query(P[:,:2]);P=P[d<45].astype(float);T=cKDTree(P[:,:2]);out=[]
    for o in c.S['objects']:
        if not is_tree(o): continue
        CR=crowns(o)
        if not CR: continue
        cr=CR[0];cc=np.asarray(cr['center'],float);e=ext(cr);dt=c.dtraj(cc)
        if dt>TH['a_dist']: continue
        ii=T.query_ball_point(cc[:2],max(1.5,.6*float(min(e[0],e[1]))))
        if len(ii)<30: continue
        top=cc[2]+e[2];p98=float(np.percentile(P[ii,2],98))
        if top-p98>2.: out.append(dict(id=o['id'],crown_top=round(top,1),lidar_top=round(p98,1),dz=round(top-p98,1),dist=round(dt,1)))
    out.sort(key=lambda r:-r['dz'])
    return dict(n=len(out),items=out[:100])
VEG_RE=re.compile(r'tree|shrub|hedge|bush|veget|palm|plant')
def det_r(c):
    """v12 (n17908402 10.1 s: street lamp turned into a green block in the middle of the road): vegetation blocks on the road. Non-trunk parts of vegetation objects with bottom < road + 2.5 m,
    block edge <= 3 m from the trajectory, center inside a road poly (category contains road, not side/median/island/marking/lane), < 30 m from the trajectory -> reported. Crowns above the vehicle roof reaching over the road do not count."""
    RP=[]
    for o in c.S['objects']:
        k=cat(o)
        if o.get('poly') and 'road' in k and not any(t in k for t in ('side','median','island','marking','lane')) and len(o['poly'])>=3:
            pg=Polygon(np.asarray(o['poly'],float)[:,:2])
            if not pg.is_valid: pg=pg.buffer(0)
            if pg.area>1: RP.append(pg)
    if not RP: return dict(n=0,items=[])
    T=shapely.STRtree(RP);out=[]
    for o in c.S['objects']:
        if o.get('poly') or o.get('kind')!='static' or not VEG_RE.search(cat(o)) or 'lamp' in cat(o): continue
        for p in o.get('parts') or []:
            if p.get('role')=='trunk' or p.get('shape')=='cyl' or 'center' not in p or 'size' not in p: continue
            cc=np.asarray(p['center'],float);e=ext(p);g=c.sz(cc[0],cc[1])
            if g is None or cc[2]-e[2]>g+2.5 or 2*max(e[0],e[1])<.3: continue   # v13e2: .6 -> .3 (n17908402 lamp pole fitted as a 0.4 m wide thin shrub)
            if float(c.TK.query(cc[:2])[0])-max(e[0],e[1])>TH.get('r_lat',20.0): continue   # v13e: 3 -> 20 m (green blob in n17908402 is in the opposite lane / median, 11-18 m from the trajectory)   # block edge > 3 m from the trajectory (not in the vehicle's driving band) not reported
            if len(T.query(shapely.points(cc[0],cc[1]),predicate='intersects')):
                out.append(dict(id=o['id'],cat=cat(o),xyz=[round(float(v),2) for v in cc],w=round(float(2*max(e[0],e[1])),2),dist=round(c.dtraj(cc),1)));break
    return dict(n=len(out),items=out)
def det_m(c):
    import hillwall
    return hillwall.run(c.S,key=c.key)
def det_t(c):
    """v13 (n6fd9acba: trunks are always vertical; crown-trunk connection moves the crown, no slanted trunks):
    tilt  cyl axis of role=trunk deviates > 3 deg from vertical (world z);
    leafy_branch  slanted role=branch segments on trees with an ell/cone crown that are not bare-tree templates (category without bare) (slanted branches added by the old tree_connect)."""
    out=[]
    for o in c.S['objects']:
        if not is_tree(o): continue
        for i,p in enumerate(o.get('parts') or []):
            if p.get('shape')!='cyl': continue
            a=math.degrees(math.acos(min(1.,abs(float(axis_of(p)[2])))))
            if p.get('role')=='trunk' and a>TH.get('t_tilt',3.):
                out.append(dict(id=o['id'],kind='tilt',part=i,deg=round(a,1),dist=round(c.dtraj(np.asarray(p['center'],float)),1)))
            elif p.get('role')=='branch' and a>TH.get('t_tilt',3.) and crowns(o) and 'bare' not in cat(o):
                out.append(dict(id=o['id'],kind='leafy_branch',part=i,deg=round(a,1),dist=round(c.dtraj(np.asarray(p['center'],float)),1)))
    out.sort(key=lambda r:r['dist'])
    return dict(n=len({r['id'] for r in out}),n_tilt=sum(r['kind']=='tilt' for r in out),items=out[:300])
DET=dict(t=det_t,r=det_r,n=det_n,m=det_m,k=det_k,a=det_a,b=det_b,c=det_c,d=det_d,e=det_e,f=det_f,g=det_g,h=det_h,i=det_i,j=det_j)
def run(path,key,only='abcdefghijmrt'):
    c=Ctx(path,key);r={}
    for k in only:
        try: r[k]=DET[k](c)
        except Exception as e: r[k]=dict(err=f'{type(e).__name__}: {e}')
    return r
def counts(r):
    """Counts used by the gate"""
    g=lambda k,f='n':(r.get(k) or {}).get(f) if isinstance(r.get(k),dict) else None
    return dict(tree=g('a'),bury=g('b'),bury_full=g('b','n_full'),ego=g('c'),cam=g('d'),spike=g('e'),roof=g('f'),shrub_float=g('g'),wall_tree=g('h'),far_missing=g('i'),photo_pending=g('j'),hill_wall=g('m'),tree_tall=g('n'),road_veg=g('r'),crown_gap=g('a','n_gap'),trunk_tilt=g('t'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('scene');ap.add_argument('key');ap.add_argument('--only',default='abcdefghijmrt');A=ap.parse_args()
    r=run(A.scene,A.key,A.only.replace(',',''));r['counts']=counts(r);print(json.dumps(r,default=str))
