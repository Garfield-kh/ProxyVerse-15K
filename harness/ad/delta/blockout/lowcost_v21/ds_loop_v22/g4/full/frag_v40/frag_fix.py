#!/usr/bin/env python3
"""frag_fix.py IN.json OUT.json KEY [--log L.json] (frag_v40, generic fix for the driving "fragment" class; writes only OUT, does not read gold)
F1 skin_extrude: building-class poly buildings whose minimum rotated rectangle has short side < SKIN_W (1.0 m), length >= 2 m, height >= 2 m = a facade-only "thin wall skin"
   (source: structure.json semi-GT facades / LiDAR facade lines, SOURCES says "facade only, no depth"); in the top / orbit views it is an isolated upright thin wall sheet.
   Fix: extrude along the facade normal, away from the vehicle trajectory, into a building box of depth d (d is the largest of 10/8/6/4/3 m that passes the gates):
   (1) does not cover road / crosswalk (new footprint intersects road/crosswalk by <= 0.5 m^2);
   (2) see-through check: labelled points (Waymo real LiDAR lidar_seg>=0; nuScenes pseudo-depth semantic points) inside the new volume (> 0.8 m from the facade, > 0.4 m from both ends,
      height ground+0.8 ... min(top-0.5, ground+3)) that are not building/wall class: the depth of the 10th one minus 0.5 m is the depth cap (trees / ground in a yard = no house there);
      when >= 20 labelled points lie within +-1 m of the facade itself and the building fraction is < 0.5, this "facade" is really a hedge / something else; left unchanged;
   (3) footprint overlap with other building/wall entities <= 40% of the added area (mostly inside an existing building = facade skin of that building; left unchanged).
   (4) camera see-through: rays of the real-LiDAR per-frame depth map sensor_depth (every 3rd frame) that travel >= 0.5 m inside the new volume (shrunk by 0.3 m) before hitting something
      > max(20, 10%) -> that depth is rejected; without any evidence (rays < 20 and no labelled points) extrude at most 6 m; accepted new boxes are added to occupancy immediately so later candidates avoid them.
   d < 3 m does not pass -> unchanged (most likely a real wall / fence, not changed here). Height and bottom height follow the original facade.
F2 thin_panels: building/wall box parts whose thinnest dimension is < 0.3 m and that are vertical (v03 replay str_building/far/scene facade fragments):
   grouped by plane within an object (normal < 20 deg, offset < 1.5 m, gap along the line < 2 m) -> each group merged into one panel: extent along the line = union of panels, top = area-weighted 75th percentile (ridge sawtooth does not become a tall wall),
   bottom dropped to the ground (far buildings out of local ground reach use the median height of the nearest 20 terrain vertices, only lowered, never deleted; groups with local ground and panel bottom > 4 m above it = floating fragments, deleted; debris shorter than 1 m or lower than 1 m, deleted); building with height >= 2 and length >= 2 -> extruded into a building box with the F1 gates,
   otherwise kept as a 0.3 m thick panel (wall). Objects whose parts are all deleted are deleted. boxes recomputed as part AABBs.
Output provenance.frag_v40 / object field frag_v40 records the operations and evidence."""
import os
import json,sys,math,argparse,copy
import numpy as np
from shapely.geometry import Polygon,LineString,Point,MultiPoint
from shapely.ops import unary_union
import shapely
from scipy.spatial import cKDTree
ST=(os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
TH=dict(RAY_N=20,RAY_F=0.1,D_UNKNOWN=6,FAR_R=150.,FAR_DROP=15.,TOP_Q=0.75,THIN=0.3,FLOAT_MAX=4.0,SKIN_W=1.0,SKIN_L=2.0,SKIN_H=2.0,DEPTHS=(10,8,6,4,3),ROAD_AREA=0.5,FREE_N=10,OVL=0.4,MIN_D=3.0)
def mrect(pg):
    xs=np.array(pg.minimum_rotated_rectangle.exterior.coords)[:4]
    e=[xs[(i+1)%4]-xs[i] for i in range(4)]; L=[np.linalg.norm(v) for v in e]
    i=int(np.argmax(L[:2])); u=e[i]/max(L[i],1e-9); n=np.array([-u[1],u[0]])
    c=xs.mean(0); hl=max(L[i],L[(i+1)%4])/2; hw=min(L[i],L[(i+1)%4])/2
    return c,u,n,hl,hw
def foot_of(o):
    """Ground footprint of an entity (poly or box parts), for the overlap check"""
    out=[]
    if o.get('poly'):
        try:
            q=Polygon([p[:2] for p in o['poly']]).buffer(0)
            if q.area>0.05: out.append(q)
        except Exception: pass
        return out
    Pp=o.get('parts') or [b for b in (o.get('boxes') or []) if b.get('frame',-1)<0][:1]
    for p in Pp:
        if 'center' not in p or 'size' not in p: continue
        R=np.asarray(p.get('R') or np.eye(3),float); s=np.asarray(p['size'],float)/2; c=np.asarray(p['center'],float)
        cs=[(c+R@(np.array([a,b,e])*s))[:2] for a in(-1,1) for b in(-1,1) for e in(-1,1)]
        q=MultiPoint(cs).convex_hull
        if q.area>0.05: out.append(q)
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('inp');ap.add_argument('out');ap.add_argument('key');ap.add_argument('--log',default='')
    a=ap.parse_args()
    import os
    rin=os.path.realpath(a.inp)
    for w in (a.out,a.out+'.tmp',a.log):
        if w and (os.path.realpath(w)==rin or (os.path.exists(w) and os.path.samefile(w,a.inp))): sys.exit('refuse: output/log/tmp path is the input')
    S=json.load(open(a.inp)); O=S['objects']
    X=np.array([np.asarray(f['c2w'],float)[:3,3] for f in S['frames']]); TK=cKDTree(X[:,:2])
    road=[Polygon([p[:2] for p in o['poly']]).buffer(0) for o in O if o.get('poly') and o.get('category') in('road','crosswalk') and len(o['poly'])>=3]
    road=[r for r in road if r.area>0.01]; RT=shapely.STRtree(road) if road else None
    SOL=[];SID=[]
    for o in O:
        c=str(o.get('category',''))
        if o.get('kind') in('dynamic','human') or not any(k in c for k in('building','wall','house','shelter','kiosk','canopy','structure')): continue
        for q in foot_of(o): SOL.append(q);SID.append(o.get('id'))
    STT=shapely.STRtree(SOL) if SOL else None
    # labelled points: Waymo real-LiDAR points with lidar_seg (14=building); nuScenes uses pseudo-depth semantic points (cityscapes 2 building 3 wall 4 fence)
    pz=np.load(f'{ST}/{a.key}/materials/points.npz'); seg=pz['lidar_seg'] if 'lidar_seg' in pz.files else None
    if seg is not None and (seg>=0).sum()>1000:
        m=seg>=0; P=pz['P'][m].astype(float); BLD=(seg[m]==14); src='lidar_seg'
    else:
        sp=np.load(f'{ST}/{a.key}/materials/points_static_sem.npz'); P=sp['xyz'].astype(float); BLD=np.isin(sp['sem'],(2,3,4)); src='pseudo_sem'
    PT=cKDTree(P[:,:2])
    # camera see-through: real-LiDAR per-frame depth map sensor_depth (half resolution, uint16 mm), one frame in every 3;
    # rays that travel >= 0.5 m inside the volume (each face shrunk by 0.3 m) before hitting something = that space is empty
    import cv2
    SD=f'{ST}/{a.key}/materials/sensor_depth'; FR=[]
    for fi,f in enumerate(S['frames']):
        if fi%3: continue
        pth=f'{SD}/{int(f.get("frame",fi)):05d}.png'
        if not os.path.exists(pth): continue
        FR.append((pth,np.asarray(f['c2w'],float),np.asarray(f['K'],float)))
    DCACHE={}
    def dimg(pth):
        if pth not in DCACHE: DCACHE[pth]=cv2.imread(pth,-1)
        return DCACHE[pth]
    W0=float(S.get('width',1024))
    def raygate(front,u,n2,hl,zb,zt,d):
        """Returns (rays passing through, rays hitting inside the volume / on its surface)"""
        Rl=np.c_[np.r_[u,0],np.r_[n2,0],[0,0,1]]; o=np.r_[front,zb]
        lo=np.array([-hl+0.3,0.3,0.3]);hi=np.array([hl-0.3,d-0.3,(zt-zb)-0.3])
        if (hi<=lo).any(): return 0,0
        C=np.array([o+Rl@np.array([x,y,z]) for x in(-hl,hl) for y in(0,d) for z in(0,zt-zb)])
        ncr=nhit=0
        for pth,c2w,K in FR:
            w2c=np.linalg.inv(c2w); Y=C@w2c[:3,:3].T+w2c[:3,3]
            if (Y[:,2]<0.5).all(): continue
            im=dimg(pth)
            if im is None: continue
            sc=im.shape[1]/W0; Ks=K.copy(); Ks[:2]*=sc
            Yv=Y[Y[:,2]>0.5]; uu=Ks[0,0]*Yv[:,0]/Yv[:,2]+Ks[0,2]; vv=Ks[1,1]*Yv[:,1]/Yv[:,2]+Ks[1,2]
            if (Y[:,2]<=0.5).any(): continue      # the volume crosses the camera plane; not judged
            x0,x1=int(max(0,uu.min())),int(min(im.shape[1]-1,uu.max())); y0,y1=int(max(0,vv.min())),int(min(im.shape[0]-1,vv.max()))
            if x1<=x0 or y1<=y0: continue
            sub=im[y0:y1+1,x0:x1+1]; yy,xx=np.nonzero((sub>0)&(sub<65000))
            if len(yy)==0: continue
            if len(yy)>4000: k=np.random.default_rng(0).choice(len(yy),4000,replace=False); yy,xx=yy[k],xx[k]
            dep=sub[yy,xx].astype(float)/1000.
            px=np.c_[(xx+x0-Ks[0,2])/Ks[0,0],(yy+y0-Ks[1,2])/Ks[1,1],np.ones(len(xx))]
            dw=px@c2w[:3,:3].T; dw/=np.linalg.norm(dw,axis=1,keepdims=True)
            dep=dep*np.linalg.norm(px,axis=1)     # the depth map is z-depth -> distance along the ray
            cam=c2w[:3,3]; ol=(cam-o)@Rl; dl=dw@Rl
            with np.errstate(divide='ignore',invalid='ignore'):
                t1=(lo-ol)/dl; t2=(hi-ol)/dl
            tn=np.nanmax(np.minimum(t1,t2),axis=1); tf=np.nanmin(np.maximum(t1,t2),axis=1)
            m=(tf>tn)&(tf>0)
            tn=np.maximum(tn,0)
            ncr+=int((m&(dep>tn+0.5)).sum()); nhit+=int((m&(dep<=tn+0.5)&(dep>tn-1.0)).sum())
        return ncr,nhit
    OCC=[None]
    def add_occ(pg,oid):
        SOL.append(pg);SID.append(oid);OCC[0]=1
    def gate(front,u,n2,hl,z0,h,selfpg,oid):
        """Returns (chosen=(d,rect,road_m2,ovl_m2)|None, why, dfree, facade_bld_frac)"""
        rr=hl+12; idx=PT.query_ball_point(front,rr); Q=P[idx] if idx else np.zeros((0,3)); Bq=BLD[idx] if idx else np.zeros(0,bool)
        dfree=99.;fb=None
        if len(Q):
            rel=Q[:,:2]-front; along=rel@u; dep=rel@n2
            zb=(Q[:,2]>z0+0.8)&(Q[:,2]<min(z0+h-0.5,z0+3.0))&(np.abs(along)<hl-0.4)
            fm=zb&(np.abs(dep)<1.0)
            if fm.sum()>=20: fb=float(Bq[fm].mean())
            ds=np.sort(dep[zb&(dep>0.8)&(dep<12)&~Bq])
            if len(ds)>=TH['FREE_N']: dfree=float(ds[TH['FREE_N']-1])-0.5
        if fb is not None and fb<0.5: return None,'facade_not_building_pts',dfree,round(fb,2)
        if fb is not None: fb=round(fb,2)
        why=''
        for d in TH['DEPTHS']:
            if d>dfree: why='free';continue
            A=front+u*hl;B=front-u*hl
            rect=Polygon([A,B,B+n2*d,A+n2*d])
            new=rect.difference(selfpg) if selfpg is not None else rect
            ra=0.
            if RT is not None:
                for i in RT.query(new,predicate='intersects'): ra+=new.intersection(road[i]).area
            if ra>TH['ROAD_AREA']: why='road';continue
            ov=0.
            nonlocal_STT=shapely.STRtree(SOL) if SOL else None
            if nonlocal_STT is not None:
                ii=[i for i in nonlocal_STT.query(new,predicate='intersects') if SID[i]!=oid]
                if ii: ov=unary_union([SOL[i] for i in ii]).intersection(new).area
            if ov>TH['OVL']*new.area: why='overlap';continue
            ncr,nhit=raygate(front,u,n2,hl,z0,z0+h,d)
            if ncr>max(TH['RAY_N'],TH['RAY_F']*(ncr+nhit)): why='ray';continue
            if ncr+nhit<TH['RAY_N'] and fb is None and d>TH['D_UNKNOWN']: why='unknown';continue   # no evidence at all: extrude at most 6 m
            return (d,rect,ra,ov,ncr,nhit),'',dfree,fb
        return None,why,dfree,fb
    sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37'))
    import det_v37 as D8
    CX=D8.Ctx(a.inp,a.key)
    def gnd(xy):
        z=CX.sz(float(xy[0]),float(xy[1]))
        if z is None: z,_=CX.gz(float(xy[0]),float(xy[1]))
        return z
    def gfar(xy):
        if CX.GVT is None or len(CX.GV)<20: return None
        d,i=CX.GVT.query([float(xy[0]),float(xy[1])],k=20)
        if float(np.max(d))>TH['FAR_R']: return None
        return float(np.median(CX.GV[i,2]))
    log=[];st=dict(cand=0,extruded=0,kept_road=0,kept_free=0,kept_overlap=0,kept_side=0)
    for o in O:
        if o.get('category')!='building' or not o.get('poly') or len(o['poly'])<3: continue
        q=np.asarray(o['poly'],float)
        if q.shape[1]<3: continue
        pg=Polygon(q[:,:2]).buffer(0)
        if pg.area<1e-3: continue
        c,u,n,hl,hw=mrect(pg); h=float(o.get('height') or 0)
        if 2*hw>=TH['SKIN_W'] or 2*hl<TH['SKIN_L'] or h<TH['SKIN_H']: continue
        st['cand']+=1
        dd,j=TK.query(c); v=c-X[j,:2]; s=float(np.dot(v,n))
        if abs(s)<0.5: st['kept_side']+=1; log.append(dict(id=o['id'],act='keep',why='side_ambiguous'));continue
        n2=n*np.sign(s); z0=float(q[:,2].min()); front=c-n2*hw
        chosen,why,dfree,fb=gate(front,u,n2,hl,z0,h,pg,o['id'])
        if why=='facade_not_building_pts':
            st['kept_notbld']=st.get('kept_notbld',0)+1; log.append(dict(id=o['id'],act='keep',why=why,fb=fb));continue
        if chosen is None:
            st['kept_'+(why or 'free')]=st.get('kept_'+(why or 'free'),0)+1; log.append(dict(id=o['id'],act='keep',why=why,dfree=round(dfree,1)));continue
        d,rect,ra,ov,ncr,nhit=chosen; add_occ(rect,o['id'])
        cs=np.array(rect.exterior.coords)[:4]
        # each corner z takes the z of the nearest original facade vertex (bottom height kept)
        zz=[float(q[np.argmin(np.linalg.norm(q[:,:2]-p,axis=1)),2]) for p in cs]
        o['poly']=[[float(p[0]),float(p[1]),z] for p,z in zip(cs,zz)]
        pv=o.get('provenance'); o['provenance']=pv if isinstance(pv,dict) else {'orig':pv}
        o['provenance']['frag_v40']=dict(op='skin_extrude',depth=d,ray_cross=ncr,ray_hit=nhit,pts=src,facade_bld_frac=fb,facade_w=round(2*hw,2),dfree=round(dfree,1),road_m2=round(ra,2),ovl_m2=round(ov,2),
            geometry='inferred: facade skin extruded away from the drive; depth capped by LiDAR see-through / road / other buildings')
        st['extruded']+=1; log.append(dict(id=o['id'],act='extrude',d=d,dfree=round(dfree,1),fb=fb,L=round(2*hl,1),h=round(h,1)))
    # ---------- F2 thin panel parts: building/wall box parts whose thinnest dimension is < 0.3 m (facade fragments from v03 replay str_building / far / scene) ----------
    st2=dict(obj=0,panels=0,groups=0,merged_thick=0,merged_slab=0,dropped_groups=0,dropped_float=0,obj_removed=0)
    keep_objs=[];REMOVED=[]
    for o in O:
        c_=str(o.get('category',''))
        if c_ not in ('building','wall') or o.get('poly') or o.get('kind') in ('dynamic','human'): keep_objs.append(o);continue
        parts=o.get('parts') or []
        usebox=False
        if not parts:
            parts=[b for b in (o.get('boxes') or []) if b.get('frame',-1)<0][:1]; usebox=True
        thin=[];rest=[]
        for p in parts:
            if 'size' not in p or 'center' not in p or p.get('shape','box')!='box': rest.append(p);continue
            sz=np.asarray(p['size'],float);R=np.asarray(p.get('R') or np.eye(3),float);k=int(np.argmin(sz))
            nn=R[:,k]; oth=[i for i in range(3) if i!=k]; v=max(oth,key=lambda i:abs(R[2,i])); al=[i for i in oth if i!=v][0]
            if sz[k]<TH['THIN'] and abs(nn[2])<0.26 and abs(R[2,v])>0.9 and max(sz[v],sz[al])>=1.0:
                c=np.asarray(p['center'],float); ez=float(np.abs(R[2,:])@(sz/2))
                n2d=nn[:2]/max(np.linalg.norm(nn[:2]),1e-9)
                thin.append(dict(p=p,c=c,n=n2d,a=float(sz[al])/2,bot=c[2]-ez,top=c[2]+ez,area=float(sz[al]*sz[v])))
            else: rest.append(p)
        if not thin: keep_objs.append(o);continue
        st2['obj']+=1; st2['panels']+=len(thin)
        # coplanar grouping: normal angle < 20 deg, plane offset < 1.5 m, touching along the line (gap < 2 m)
        groups=[]
        if thin:
            n0_=thin[0]['n']; u0_=np.array([-n0_[1],n0_[0]]); thin.sort(key=lambda t:(round(math.degrees(math.atan2(t['n'][1],t['n'][0]))%180/20),float(np.dot(t['c'][:2],u0_))))
        for t in thin:
            for g in groups:
                n0=g[0]['n']
                if abs(float(np.dot(n0,t['n'])))<0.94: continue
                if abs(float(np.dot(t['c'][:2]-g[0]['c'][:2],n0)))>1.5: continue
                u0=np.array([-n0[1],n0[0]]); s0=[float(np.dot(x['c'][:2],u0)) for x in g]
                lo=min(s-x['a'] for s,x in zip(s0,g)); hi=max(s+x['a'] for s,x in zip(s0,g)); st_=float(np.dot(t['c'][:2],u0))
                if st_-t['a']>hi+2 or st_+t['a']<lo-2: continue
                g.append(t);break
            else: groups.append([t])
        newparts=list(rest); acts=[]
        for g in groups:
            st2['groups']+=1
            n0=g[0]['n']; u0=np.array([-n0[1],n0[0]])
            ss=np.array([float(np.dot(x['c'][:2],u0)) for x in g]); aa=np.array([x['a'] for x in g])
            lo=float((ss-aa).min()); hi=float((ss+aa).max()); off=float(np.median([np.dot(x['c'][:2],n0) for x in g]))
            L=hi-lo; mid=(lo+hi)/2; ctr2=u0*mid+n0*off
            tops=np.array([x['top'] for x in g]); w=np.array([x['area'] for x in g]); oi=np.argsort(tops); cw=np.cumsum(w[oi])/w.sum()
            top=float(tops[oi][min(len(oi)-1,np.searchsorted(cw,TH["TOP_Q"]))]); bot0=float(min(x['bot'] for x in g))
            gz=gnd(ctr2); far=False
            if gz is None:   # far field (out of ground patch reach): the median height of the nearest 20 terrain vertices is the ground; only lowered, never deleted as floating
                far=True; gz=gfar(ctr2)
                if gz is None or gz>bot0 or bot0-gz>TH['FAR_DROP']: gz=bot0
            if (not far and bot0-gz>TH['FLOAT_MAX']) or L<1.0 or top-min(bot0,gz)<1.0:
                st2['dropped_groups']+=1; st2['dropped_float']+=int((not far) and bot0-gz>TH['FLOAT_MAX'])
                acts.append(dict(act='drop',xy=[round(float(ctr2[0]),1),round(float(ctr2[1]),1)],z=round(bot0,1),n=len(g),L=round(L,1),bot_above_gnd=round(bot0-gz,1),top=round(top-gz,1)));continue
            bot=min(bot0,gz); H=top-bot
            dd,j=TK.query(ctr2); sgn=float(np.dot(ctr2-X[j,:2],n0)); n2=n0*(np.sign(sgn) if abs(sgn)>0.5 else 1.0)
            front=ctr2-n2*0.05; slab=Polygon([front+u0*L/2,front-u0*L/2,front-u0*L/2+n2*0.3,front+u0*L/2+n2*0.3])
            orig=unary_union([MultiPoint([(x['c'][:2]+np.array([-x['n'][1],x['n'][0]])*sgn_*x['a']) for sgn_ in(-1,1)]).buffer(0.2) for x in g])
            sra=0.
            if RT is not None:
                for i in RT.query(slab,predicate='intersects'): sra+=slab.difference(orig).intersection(road[i]).area
            if sra>TH['ROAD_AREA']:
                st2['kept_road']=st2.get('kept_road',0)+1; newparts+=[x['p'] for x in g]; acts.append(dict(act='keep',why='slab_on_road',n=len(g)));continue
            d=0.3;why='wall';gi=None
            if c_=='building' and H>=2 and L>=2 and abs(sgn)>0.5:
                ch,why,dfree,fb=gate(front,u0,n2,L/2,bot,H,slab,o['id'])
                if ch is not None: d=float(ch[0]); add_occ(ch[1],o['id']); gi=dict(dfree=round(dfree,1),fb=fb,road_m2=round(ch[2],2),ovl_m2=round(ch[3],2),ray_cross=ch[4],ray_hit=ch[5])
            if d>0.3: st2['merged_thick']+=1
            else: st2['merged_slab']+=1
            cc=front+n2*d/2
            R=np.c_[np.r_[u0,0],np.r_[n2,0],[0,0,1]]
            np_=dict(shape='box',center=[float(cc[0]),float(cc[1]),(bot+top)/2],size=[float(L),float(d),float(H)],R=R.tolist(),role='frag_merge')
            rgb=g[0]['p'].get('rgb')
            if rgb is not None: np_['rgb']=rgb
            newparts.append(np_); acts.append(dict(act='merge',gate=gi,xy=[round(float(ctr2[0]),1),round(float(ctr2[1]),1)],far=far,n=len(g),L=round(L,1),H=round(H,1),d=d,why=why,bot_moved=round(bot0-bot,2)))
        if not newparts:
            st2['obj_removed']+=1; log.append(dict(id=o['id'],act='remove_object',groups=acts)); REMOVED.append(dict(id=o['id'],category=c_,groups=acts));continue
        # box: world AABB of all parts (static frame -1)
        C=[]
        for p in newparts:
            if 'size' not in p: continue
            R=np.asarray(p.get('R') or np.eye(3),float);e=np.abs(R)@(np.asarray(p['size'],float)/2);c=np.asarray(p['center'],float);C+=[c-e,c+e]
        C=np.array(C);bc=(C.min(0)+C.max(0))/2;bs=C.max(0)-C.min(0)
        o['parts']=newparts
        o['boxes']=[dict(frame=-1,center=bc.tolist(),size=bs.tolist(),R=np.eye(3).tolist())]
        o.setdefault('frag_v40',{})['thin_panels']=dict(n_panels=len(thin),groups=acts,note='thin facade panels merged per plane into one grounded box (depth by the same see-through/road/overlap gate), floating/tiny shards dropped')
        keep_objs.append(o); log.append(dict(id=o['id'],act='panels',groups=acts))
    S['objects']=keep_objs; st.update({'F2_'+k:v for k,v in st2.items()})
    S['frag_v40']=dict(tool='frag_fix.py',stat=st,removed_objects=REMOVED,TH={k:v for k,v in TH.items()})
    json.dump(S,open(a.out+'.tmp','w')); import os; os.replace(a.out+'.tmp',a.out)
    if a.log: json.dump(dict(key=a.key,stat=st,log=log,TH={k:v for k,v in TH.items()}),open(a.log,'w'),indent=1)
    print(a.key,json.dumps(st))
if __name__=='__main__': main()
