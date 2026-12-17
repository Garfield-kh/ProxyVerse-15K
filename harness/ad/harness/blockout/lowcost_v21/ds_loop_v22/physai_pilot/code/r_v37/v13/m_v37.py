#!/usr/bin/env python3
"""m_v37.py OP in.json out.json KEY [ids=a,b] [vlm=answers.jsonl] (R_v37 new repair tools, called by DeepSeek; only writes out, never changes in; never reads gold scenes).
 tree_bare     ids: bare tree -> bare-tree template (upright trunk + 4 slanted main branches + 4 secondary branches, no crown; height / envelope from the original tree). Only ids the VLM answered bare.
 tree_conifer  ids: conifer -> thin cyl trunk + cone crown (crown width kept, tip at the original crown top). Only ids the VLM answered conifer.
 tree_reattach [ids]: high-confidence items of detection a (trunk foot floating / crown detached from trunk / crown without trunk): trunk foot onto the scene ground, trunk moved under the crown with its top at the crown bottom, missing trunks added. Trunk length > 25 m refused.
 crown_unbury  [ids]: crown inside a building (detection b): small adjustments only (move <= 0.5 m, volume shrink <= 25%); if frac < 0.1 cannot be reached nothing changes and it is reported for the caller to decide. Never deletes automatically.
 far_terrain   [R=600]: in directions where photos show far mountains and the current terrain does not cover the skyline, add a ring of far mountain triangles (inferred) at R m from the segmented skyline.
 tree_wall_delete ids: delete trees / shrubs whose narrow photo question answered "pattern on a wall" (tunnel / wall patterns taken for trees).
 tree_pine     ids: trees answered tall_pine (tall-trunk pine, crown only at the top): crown moved up and narrowed.
 tree_to_sign  ids: "trees" answered not_tree become a pole + square sign (mostly road signs drawn as lollipop trees).
 ego_clear     [ids]: poles / trunks / thin objects standing where the ego vehicle drove (detection c): moved if a vertical LiDAR point column exists outside the sweep volume within 1.5 m, otherwise deleted (the vehicle actually drove there, so nothing solid can stand at the original position).
 tree_connect [ids]: close gaps > 0.1 m between crown and trunk (v12; v13 adds no slanted branches, crown moves <= 0.5 m).
 tree_upright [ids]: straighten slanted trunks (restore the vertical trunk from the entry if present, otherwise straighten about the trunk foot), delete connecting slanted branches on crowned trees, then connect the crown (v13).
 road_veg_clear ids: road vegetation blocks answered pole/nothing in the photo are deleted or replaced by a pole (v12).
 dup_resolve ids: stacked bare tree + green crown: keep one according to the green crown's photo answer (v12).
 wall_trim ids: trim the top of walls / buildings, only by the plan computed at start (wall_trim_plan.json: Qwen topvis low in two views + consistent wall top across views); refused if the parts changed (v13g).
 struct_phantom_clear ids: delete solid blocks for which the narrow structure question answered vehicle in both views and a dynamic vehicle's per-frame boxes pass through (a vehicle ahead turned into a static panel, v13e).
 terrain_spike [at=x,y;x,y]: ground spikes / small holes (detection e): vertices of the ground pieces at spikes move to the local LiDAR ground plane (if too few LiDAR points, the neighboring ground piece plane); small holes get a ground patch; only alert windows are touched."""
import json,os,sys,math,copy,hashlib
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,Point
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import det_v37 as D
I3=[[1,0,0],[0,1,0],[0,0,1]]
def rot_to(d):
    d=np.asarray(d,float);d/=np.linalg.norm(d);a=np.array([1.,0,0]) if abs(d[0])<.9 else np.array([0,1.,0]);x=np.cross(a,d);x/=np.linalg.norm(x);y=np.cross(d,x)
    return np.c_[x,y,d].tolist()
def cylp(a,b,dia,role):
    a=np.asarray(a,float);b=np.asarray(b,float);L=float(np.linalg.norm(b-a))
    vert=abs((b-a)[2])/max(L,1e-6)>.999
    return dict(shape='cyl',axis=2,center=((a+b)/2).tolist(),size=[dia,dia,L],R=I3 if vert else rot_to(b-a),role=role,rgb=[.32,.27,.22])
def rebox(o):
    lo=[];hi=[]
    for p in o['parts']:
        c=np.asarray(p['center'],float);e=D.ext(p);lo.append(c-e);hi.append(c+e)
    lo=np.min(lo,0);hi=np.max(hi,0);bx=[b for b in o.get('boxes',[]) if b.get('frame',-1)==-1]
    if bx: bx[0].update(center=((lo+hi)/2).tolist(),size=(hi-lo).tolist(),R=I3)
    else: o['boxes']=[dict(frame=-1,center=((lo+hi)/2).tolist(),size=(hi-lo).tolist(),R=I3)]
def tree_geom(c,o):
    """Foot point, total height, crown center/radius of the original tree"""
    CR=D.crowns(o);tr=D.main_trunk(o)
    if CR: cc=np.asarray(CR[0]['center'],float);e=D.ext(CR[0]);top=cc[2]+e[2];rad=float(max(D.ext(CR[0])[:2]));cb=cc[2]-e[2]
    else:
        X=np.array([q for p in o['parts'] for q in D.seg_ends(p)]) if o.get('parts') else None
        cc=X.mean(0);top=X[:,2].max();rad=float(np.ptp(X[:,:2],0).max()/2) if X is not None else 1.;cb=None
    fx,fy=(cc[0],cc[1])
    if tr is not None:
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;fx,fy=f[0],f[1]
    g=c.sz(fx,fy)
    if g is None: g,_=c.gz(fx,fy)
    if g is None and tr is not None: g=float(min(D.seg_ends(tr)[0][2],D.seg_ends(tr)[1][2]))
    return np.array([fx,fy,g if g is not None else cc[2]-3]),float(top),cc,max(rad,.6),cb
def bare(c,o,narrow=False,rmin=None):
    """Bare-tree template v3 (round 6: up close it looked like scaffolding / utility poles): trunk forks only at 0.55-0.6H; 4 main branches from 0.5-0.6H rise outward to 0.78-0.95H,
    horizontal radius 0.35-0.5H; 2-3 secondary branches per main branch; a thin leader continues the trunk to 0.92H; thickness decreases level by level, thinnest 0.09 m.
    Narrow tall poplar variant: trunk to 0.9H, 8 short steep branches staggered along 0.3-0.88H (25 deg from vertical), horizontal radius <= 0.15H."""
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<2 or H>40: return None,f'height {H:.1f} m out of range'
    ph=int(hashlib.md5(o['id'].encode()).hexdigest()[:4],16)%90
    dt=float(np.clip(.035*H+.1,.2,.45));d1=float(np.clip(.4*dt,.08,.15));d2=float(np.clip(.25*dt,.05,.09))   # v13f: narrower branches
    if narrow:
        rad=float(np.clip(rad,.1*H,.15*H));P=[cylp(foot,foot+[0,0,.9*H],float(np.clip(.03*H+.08,.18,.35)),'trunk')]
        for k in range(8):
            az=math.radians(ph+137.5*k);z=(.3+.08*k)*H;L=min(rad/math.sin(math.radians(25)),.35*H)
            s_=foot+[0,0,z];tip=s_+np.array([math.cos(az)*L*math.sin(math.radians(25)),math.sin(az)*L*math.sin(math.radians(25)),L*math.cos(math.radians(25))])
            tip[2]=min(tip[2],foot[2]+H);P.append(cylp(s_,tip,d2 if k>3 else d1,'branch'))
    else:
        # v4 (round 8, following the near tree in gold n22202c4f: trunk forks at about 0.3H, main branches about half the trunk thickness, about 30 branches, tips 0.07-0.1 m)
        rad=float(np.clip(rad,.25*H,max(.5*H,min(rad,.8*H))))
        if rmin: rad=float(min(max(rad,rmin),1.0*H))
        zf=(.32+.04*((ph%3)/2))*H;fork=foot+[0,0,zf];d1=float(np.clip(.35*dt,.08,.15));d2=float(np.clip(.22*dt,.05,.09));d3=.05   # v13f: narrower branches
        P=[cylp(foot,fork,dt,'trunk'),cylp(fork-[0,0,.05],foot+[0,0,.9*H],d1,'branch')]
        for k in range(4):
            az=math.radians(ph+90*k+(15 if k%2 else -10));r=rad*(1.0 if k%2==0 else .82)
            s_=fork-[0,0,.04*H*(k%2)];tip=np.array([foot[0]+r*math.cos(az),foot[1]+r*math.sin(az),foot[2]+(.93-.06*(k%3))*H])
            P.append(cylp(s_,tip,d1,'branch'))
            for t,da,up,ln in ((.35,50,.12,.45),(.6,-45,.1,.42),(.82,25,.07,.32)):
                m=s_+(tip-s_)*t;a2=az+math.radians(da);t2=m+[r*ln*math.cos(a2),r*ln*math.sin(a2),up*H]
                t2[2]=min(t2[2],foot[2]+H);P.append(cylp(m,t2,d2,'branch'))
                a3=a2+math.radians(-35 if da>0 else 35);t3=t2+[r*.18*math.cos(a3),r*.18*math.sin(a3),.05*H];t3[2]=min(t3[2],foot[2]+H)
                P.append(cylp(t2-(t2-m)*.02,t3,d3,'branch'))
    q=copy.deepcopy(o);q['parts']=P;q['category']='bare tree';rebox(q);q['provenance']={'m_v37':('narrow pointed ' if narrow else '')+'bare-tree branch template v4 (photo check: bare), height/foot kept','old':str(o.get('provenance',''))[:200]};return q,'ok'
def struct_mask(c,X,st,oid):
    """Points X inside structure solids such as buildings / walls (same definition as det_b)"""
    m=np.zeros(len(X),bool);tc=c.X[c.TK.query(X.mean(0)[:2])[1]]
    for it in st:
        o2,p2,k2=it
        if o2.get('id')==oid: continue
        if k2=='prism': m|=D.in_solid(X,it)
        elif min(p2['size'])<.3: m|=(D.thin_behind(X,p2,tc) if D.ext(p2)[2]*2>=2.5 and 'wall' not in D.cat(o2) else D.inside(X,p2,.3))
        else: m|=D.inside(X,p2)
    return m
def drop_float(q,c=None):
    """Delete branch segments not connected to the trunk; returns the number of deleted segments"""
    tr=D.main_trunk(q)
    if tr is None: return 0
    fl=D.float_branches(q,c)
    if not fl: return 0
    C=[p for p in q['parts'] if p.get('shape')=='cyl'];E=[D.seg_ends(p) for p in C];bad=set()
    for x in fl:
        for i,(a,b) in enumerate(E):
            if np.allclose((a+b)/2,x): bad.add(id(C[i]))
    n0=len(q['parts']);q['parts']=[p for p in q['parts'] if id(p) not in bad];return n0-len(q['parts'])
def clip_branches(c,q,st):
    """Round 6: bare-tree branch segments inside buildings are clipped to the outside; whole branches starting inside a building are deleted; segments disconnected afterwards are deleted too. Returns (clipped, deleted)"""
    if not st: return 0,0
    ce=np.asarray(q['parts'][0]['center'],float)
    near=[it for it in st if (it[2]=='prism' and it[1]['poly'].distance(shapely.Point(ce[0],ce[1]))<25) or (it[2]!='prism' and np.hypot(*(np.asarray(it[1]['center'][:2])-ce[:2]))<25+float(np.hypot(*D.ext(it[1])[:2]))+8)]
    if not near: return 0,0
    nc=nd=0;keep=[]
    for p in q['parts']:
        if p.get('role')!='branch': keep.append(p);continue
        a,b=D.seg_ends(p);
        if a[2]>b[2]: a,b=b,a
        X=a+np.linspace(0,1,15)[:,None]*(b-a);m=struct_mask(c,X,near,q.get('id'))
        if not m.any(): keep.append(p);continue
        k=int(np.argmax(m))
        if k<=1: nd+=1;continue
        p2=cylp(a,X[k-1],float(p['size'][0]),'branch');keep.append(p2);nc+=1
    q['parts']=keep;nd+=drop_float(q,c);return nc,nd
def conifer(c,o):
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<2 or H>45: return None,f'height {H:.1f} m out of range'
    base=foot[2]+max(.08*H,min(cb-foot[2] if cb else .15*H,.2*H));w=min(2*rad,.45*H,(top-base)/2.5)
    cone=dict(shape='cone',center=[cc[0],cc[1],(base+top)/2],size=[w,w,top-base],R=I3,role='crown',rgb=[.25,.42,.25])
    P=[cylp(foot,[foot[0],foot[1],base+.3],float(np.clip(.025*H+.1,.15,.35)),'trunk'),cone]
    P[0]['center'][0]=cc[0];P[0]['center'][1]=cc[1]
    q=copy.deepcopy(o);q['parts']=P;q['category']='tree';rebox(q);q['provenance']={'m_v37':'conifer cone template (VLM: conifer)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def pine(c,o):
    """Tall-trunk pine (photo answered tall_pine): straight trunk to the top, ellipsoid crown only on the upper part (crown base >= 0.62H, crown width <= 0.3H and not wider than the original crown)"""
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<5 or H>45: return None,f'height {H:.1f} m out of range for a tall pine'
    w=min(2*rad,.3*H);z0=foot[2]+.62*H
    cr=dict(shape='ell',center=[cc[0],cc[1],(z0+top)/2],size=[w,w,top-z0],R=I3,role='crown',rgb=[.27,.42,.25])
    P=[cylp(foot,[foot[0],foot[1],z0+.2*(top-z0)],float(np.clip(.02*H+.12,.2,.45)),'trunk'),cr]
    q=copy.deepcopy(o);q['parts']=P;rebox(q);q['provenance']={'m_v37':'tall pine: crown only at the top (photo check: tall_pine)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def palm(c,o):
    """Palm (photo answered palm): thin tall trunk to the top, a small flat crown on top (width <= min(0.35H, 5 m), height 0.18H)"""
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<3 or H>35: return None,f'height {H:.1f} m out of range for a palm'
    w=min(2*rad,.35*H,5.);hc=.18*H;z0=top-hc
    cr=dict(shape='ell',center=[cc[0],cc[1],top-hc/2],size=[w,w,hc],R=I3,role='crown',rgb=[.27,.45,.25])
    P=[cylp(foot,[cc[0],cc[1],z0+.3*hc],float(np.clip(.02*H+.15,.22,.4)),'trunk'),cr]
    q=copy.deepcopy(o);q['parts']=P;q['category']='palm tree';rebox(q);q['provenance']={'m_v37':'palm template (photo check: palm)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def gable(o):
    """Gable roof: add two sloped slabs on top of the building envelope (boxes[0] or minimum bounding rectangle of the poly), ridge along the long side, roof height 0.35 x short side (<= 4 m)"""
    if o.get('poly'):
        from shapely.geometry import Polygon as PG
        q=np.asarray(o['poly'],float);r=np.array(PG(q[:,:2]).minimum_rotated_rectangle.exterior.coords)[:4];top=float(q[:,2].max())+float(o.get('height') or 0)
        ctr=r.mean(0);e1=r[1]-r[0];e2=r[2]-r[1]
    else:
        b=[x for x in o.get('boxes',[]) if x.get('frame',-1)<0]
        if not b: return None
        b=b[0];R=np.asarray(b.get('R') or I3,float);s=np.asarray(b['size'],float);ctr=np.asarray(b['center'],float)[:2];top=b['center'][2]+s[2]/2;e1=R[:2,0]*s[0];e2=R[:2,1]*s[1]
    if np.linalg.norm(e1)<np.linalg.norm(e2): e1,e2=e2,e1
    L=float(np.linalg.norm(e1));W=float(np.linalg.norm(e2))
    if W<3 or L<3: return None
    u=e1/L;v=e2/W;hr=min(.35*W,4.);a=math.atan2(hr,W/2);sl=(W/2)/math.cos(a);P=[]
    for sg in (1,-1):
        n_=np.array([sg*v[0]*math.sin(a),sg*v[1]*math.sin(a),math.cos(a)])  # slope normal: outward and upward (ridge in the middle, lower toward both sides)
        x=np.array([u[0],u[1],0.]);y=np.cross(n_,x);y/=np.linalg.norm(y)
        cen=np.array([ctr[0]+sg*v[0]*W/4,ctr[1]+sg*v[1]*W/4,top+hr/2])
        P.append(dict(shape='box',center=cen.tolist(),size=[L+.4,sl+.3,.18],R=np.c_[x,y,n_/np.linalg.norm(n_)].tolist(),role='roof',rgb=[.55,.35,.3]))
    return dict(id=o['id']+'_m_v37roof',category='roof',kind='static',parts=P,boxes=[dict(frame=-1,center=[float(ctr[0]),float(ctr[1]),top+hr/2],size=[L+.4,W+.4,hr+.2],R=I3)],provenance='m_v37 gable roof (photo check: gable); roof height 0.35 x width assumed')
def billboard(c,o):
    P=o.get('parts') or [b for b in o.get('boxes',[]) if b.get('frame',-1)<0][:1]
    lo=np.min([np.asarray(p['center'])-D.ext(p) for p in P],0);hi=np.max([np.asarray(p['center'])+D.ext(p) for p in P],0)
    ce=(lo+hi)/2;s=hi-lo;H=s[2]
    if H<2: return None,'too low for a billboard'
    g=c.sz(ce[0],ce[1]);g=lo[2] if g is None else g
    wide=0 if s[0]>=s[1] else 1;bh=min(max(.4*(hi[2]-g),2.),5.);zb=hi[2]-bh
    sz=[s[0],.3,bh] if wide==0 else [.3,s[1],bh];off=np.array([s[0]*.35,0,0]) if wide==0 else np.array([0,s[1]*.35,0])
    Q=[dict(shape='box',center=[ce[0],ce[1],zb+bh/2],size=sz,R=I3,role='board',rgb=[.85,.85,.85])]
    for sg in (1,-1):
        f=np.array([ce[0],ce[1],g])+sg*off;Q.append(cylp(f,[f[0],f[1],zb+.2],.3,'post'))
    q=copy.deepcopy(o);q['parts']=Q;q['category']='billboard';q['kind']='static';rebox(q);q['provenance']={'m_v37':'solid block -> billboard on two posts (photo check: billboard)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def to_sign(c,o):
    """'Trees' the photo says are not trees (mostly road signs): pole + 0.9 m square sign, sign height at the original crown center, facing the nearest camera"""
    foot,top,cc,rad,cb=tree_geom(c,o);H=cc[2]-foot[2]
    if H<.8 or H>8: return None,f'board height {H:.1f} m above ground out of range for a sign'
    i=c.TK.query(cc[:2])[1];v=c.X[i,:2]-cc[:2];a=math.atan2(v[1],v[0]);R=[[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]]
    P=[cylp(foot,[foot[0],foot[1],cc[2]+.45],.08,'pole'),dict(shape='box',center=[foot[0]+.06*math.cos(a),foot[1]+.06*math.sin(a),cc[2]],size=[.05,.9,.9],R=R,role='board',rgb=[.85,.85,.85])]
    q=copy.deepcopy(o);q['parts']=P;q['category']='sign';rebox(q);q['provenance']={'m_v37':'tree->sign (photo check: not a tree)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def reattach(c,o,items):
    q=copy.deepcopy(o);CR=D.crowns(q);tr=D.main_trunk(q);msg=[]
    if not CR:
        if tr is None: return None,'no crown, no trunk'
    kinds={i['kind'] for i in items}
    cr=CR[0] if CR else None
    if cr is not None:
        cc=np.asarray(cr['center'],float);e=D.ext(cr);cb=cc[2]-e[2]
    if tr is None and cr is not None:
        g=c.sz(cc[0],cc[1])
        if g is None: return None,'no scene ground under crown'
        if cb-g>25 or cb-g<.3: return None,f'trunk length {cb-g:.1f} m refused'
        q['parts'].append(cylp([cc[0],cc[1],g],[cc[0],cc[1],cb+.15*cr['size'][2]],float(np.clip(.04*(cb-g)+.15,.15,.4)),'trunk'));msg.append('trunk added')
    elif tr is not None:
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
        vert=abs(D.axis_of(tr)[2])>.97
        if 'crown_detached' in kinds and cr is not None and vert:
            g=c.sz(cc[0],cc[1])
            if g is None: g=f[2]
            top=cb+.15*cr['size'][2];L=top-g
            if L>25 or L<.3: return None,f'trunk length {L:.1f} m refused'
            if np.hypot(*(cc[:2]-f[:2]))>3: return None,'crown more than 3 m from its trunk: not a simple reattach'
            tr.update(center=[cc[0],cc[1],(g+top)/2],size=[tr['size'][0],tr['size'][1],L],R=I3,axis=2);msg.append('trunk under crown, top at crown base, foot on ground')
        elif 'trunk_float' in kinds:
            g=c.sz(f[0],f[1])
            if g is None: return None,'no scene ground under foot'
            if vert:
                L=t[2]-g
                if L>25 or L<.3: return None,f'trunk length {L:.1f} refused'
                tr.update(center=[f[0],f[1],(g+t[2])/2],size=[tr['size'][0],tr['size'][1],L]);msg.append('trunk foot on ground')
            else:
                q['parts'].append(cylp([f[0],f[1],g],f,tr['size'][0],'trunk'));msg.append('stem added under leaning trunk')
        else: return None,'nothing to do'
    rebox(q);q.setdefault('m_v37',[]).append('reattach');return q,'; '.join(msg)
def unbury(c,o,item,st):
    """st: list of structure solids (same ST definition as det_b). Grid search: move 0/.25/.5 m x 8 directions, scale 1/.95/.91 (volume >= 75%)"""
    import itertools
    q=copy.deepcopy(o);CR=D.crowns(q)
    if not CR: return None,'no crown'
    cr=CR[0];c0=np.asarray(cr['center'],float);s0=np.asarray(cr['size'],float);tc=c.X[c.TK.query(c0[:2])[1]]
    def frac(cn,sz):
        p=dict(cr,center=cn.tolist(),size=sz.tolist());X=D.crown_pts(p);m=np.zeros(len(X),bool)
        for it in st:
            o2,p2,k2=it
            if o2['id']==o['id']: continue
            if k2=='prism': m|=D.in_solid(X,it)
            elif min(p2['size'])<.3: m|=(D.thin_behind(X,p2,tc) if D.ext(p2)[2]*2>=2.5 and 'wall' not in D.cat(o2) else D.inside(X,p2,.3))
            else: m|=D.inside(X,p2)
        return m.mean()
    f0=frac(c0,s0);best=(f0,0,1.,c0,s0)
    for d,k,sc in itertools.product((0,.25,.5),range(8),(1.,.95,.91)):
        if d==0 and k>0: continue
        a=math.radians(45*k);cn=c0+[d*math.cos(a),d*math.sin(a),0];sz=s0*[sc,sc,sc]
        f=frac(cn,sz)
        if f<best[0]-1e-3 or (abs(f-best[0])<1e-3 and d+abs(1-sc)<best[1]+abs(1-best[2])): best=(f,d,sc,cn,sz)
    if best[0]>=.1: return None,f'frac {f0:.2f} -> best {best[0]:.2f} with move<=0.5 m / shrink<=25%: not enough, left unchanged (decide yourself: maybe the building is wrong, or the tree)'
    dc=best[3]-c0;bot=c0[2]-D.ext(cr)[2]
    for p in q['parts']:
        if p is cr: p.update(center=best[3].tolist(),size=best[4].tolist())
        else: p['center']=(np.asarray(p['center'],float)+[dc[0],dc[1],0]).tolist()
    tr=D.main_trunk(q)
    if tr is not None and abs(D.axis_of(tr)[2])>.97:
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;nb=best[3][2]-D.ext(cr)[2];top=nb+.15*cr['size'][2];tr.update(center=[f[0],f[1],(f[2]+top)/2],size=[tr['size'][0],tr['size'][1],max(top-f[2],.3)])
    rebox(q);return q,f'frac {f0:.2f} -> {best[0]:.2f} (moved {best[1]} m, scale {best[2]})'
def ego_clear(c,o,item,P,PT):
    """Vertical thin objects: if a vertical LiDAR point column (.5-3 m above ground, >= 15 points, radius .35) exists outside the sweep volume within 1.5 m, move there, otherwise delete"""
    pp=[p for p in (o.get('parts') or [b for b in o.get('boxes',[]) if b.get('frame',-1)<0]) if 'center' in p]
    if not pp: return 'del',None,'no geometry: deleted'
    X=np.array([p['center'] for p in pp]);cx,cy=X[:,0].mean(),X[:,1].mean();g=c.sz(cx,cy)
    if g is None: g=float(min(np.asarray(p['center'])[2]-D.ext(p)[2] for p in pp))
    i=c.TK.query([cx,cy])[1];j=min(i+3,len(c.X)-1);k=max(j-6,0);hd=c.X[j,:2]-c.X[k,:2];hd=hd/max(np.linalg.norm(hd),1e-6);nrm=np.array([-hd[1],hd[0]])
    side=np.sign(np.dot([cx-c.X[i,0],cy-c.X[i,1]],nrm)) or 1.;best=None
    for off in np.arange(.2,1.55,.1):
        for sg in (side,-side):
            tx,ty=np.array([cx,cy])+sg*nrm*off
            if c.dtraj(np.array([tx,ty]))<1.2+.35: continue
            J=PT.query_ball_point([tx,ty],.35)
            if len(J)<15: continue
            z=P[J,2];n=int(((z>g+.5)&(z<g+3)).sum())
            if n>=15 and (best is None or n>best[0]): best=(n,tx,ty,off)
        if best: break
    if best is None: return 'del',None,'no LiDAR column outside the driven corridor within 1.5 m: deleted (the car drove through this spot)'
    q=copy.deepcopy(o);dx,dy=best[1]-cx,best[2]-cy
    for p in q.get('parts') or []: p['center']=(np.asarray(p['center'],float)+[dx,dy,0]).tolist()
    for b in q.get('boxes') or []:
        if b.get('frame',-1)<0: b['center']=(np.asarray(b['center'],float)+[dx,dy,0]).tolist()
    return 'move',q,f'moved {best[3]:.1f} m sideways onto a LiDAR column ({best[0]} pts)'
def spike_fix(c,S,items):
    """Spikes: for ground pieces containing grid residual blobs, set vertex z to the local LiDAR ground plane (>= 12 points, radius 3 m) or the neighboring piece plane; small holes get a ground piece."""
    import cv2
    n=0;notes=[];add=[]
    idx={id(o):o for o in S['objects']}
    for it in items:
        x,y=it['at']
        if it['kind']=='spike':
            touched=0
            for gi,(pg,q) in enumerate(zip(c.GP,c.GZ)):
                if pg.distance(Point(x,y))>.6 or pg.area>40: continue
                o=next((o for o in S['objects'] if o.get('id')==c.GID[gi] and o.get('poly') and np.allclose(np.asarray(o['poly'],float)[:,:2],q[:,:2])),None)
                if o is None: continue
                Q=np.asarray(o['poly'],float);newz=[]
                for v in Q:
                    z=None
                    if c.GT is not None:
                        J=c.GT.query_ball_point(v[:2],3.)
                        if len(J)>=12:
                            G=c.G[J];A=np.c_[G[:,:2]-v[:2],np.ones(len(G))];co=np.linalg.lstsq(A,G[:,2],rcond=None)[0];z=float(co[2])
                    if z is None:
                        J=[j for j in c.GVT.query_ball_point(v[:2],4.) if c.GVo[j]!=gi]
                        if len(J)>=6: z=float(np.median(c.GV[J,2]))
                    newz.append(z if z is not None else v[2])
                Q[:,2]=newz
                if np.abs(Q[:,2]-np.asarray(o['poly'],float)[:,2]).max()>.05: o['poly']=Q.tolist();o.setdefault('m_v37','spike_flatten');touched+=1
            n+=touched;notes.append(f'spike at {x},{y}: {touched} surface pieces re-heighted')
        elif it['kind']=='hole':
            J=c.GVT.query_ball_point([x,y],3.)
            if len(J)<6: notes.append(f'hole at {x},{y}: no neighbours, skipped');continue
            z=float(np.median(c.GV[J,2]));r=max(math.sqrt(it.get('area',.5))*.75,.5)
            add.append(dict(id=f'm_v37_holefill_{int(x*10)}_{int(y*10)}',category='terrain',kind='stuff',poly=[[x-r,y-r,z],[x+r,y-r,z],[x+r,y+r,z],[x-r,y+r,z]],thickness=.3,provenance='m_v37 small hole fill'))
            n+=1;notes.append(f'hole at {x},{y}: patched')
    S['objects']+=add;return n,notes
def _box(x):
    P_=[p for p in (x.get('parts') or []) if 'center' in p and 'size' in p]
    if not P_: return None
    lo=[];hi=[]
    for p in P_:
        c_=np.asarray(p['center'],float);e=D.ext(p);lo.append(c_-e);hi.append(c_+e)
    return np.min(lo,0),np.max(hi,0)
def crown_gap(o):
    """v12: maximum over crowns of the minimum distance (m) from the crown to all cyl segments; None if no crown / no cyl"""
    CR=D.crowns(o);CY=D.cyls(o)
    if not CR or not CY: return None
    S_=np.vstack([(lambda a,b:a+np.linspace(0,1,13)[:,None]*(b-a))(*D.seg_ends(p)) for p in CY])
    return max(float(D.near_crown(S_,cr).min()) for cr in CR)
def connect(o,tol=.1):
    """v12 (n9249a592: crowns must connect to trunks): connect when the crown-bottom-to-trunk gap > tol. If the crown center is horizontally within the crown's horizontal radius of the trunk top -> extend the vertical trunk top to 0.15 x crown height above the crown bottom;
    otherwise add a slanted branch from the trunk top into the crown (toward the crown center, 0.3 x semi-axis inside the crown surface), diameter = trunk diameter x 0.7. Returns (changed or not, note)."""
    CR=D.crowns(o);tr=D.main_trunk(o)
    if not CR or tr is None: return False,'no crown or no trunk'
    msg=[]
    for cr in CR:
        g=crown_gap(dict(parts=[cr]+D.cyls(o)))
        if g is None or g<=tol: continue
        cc=np.asarray(cr['center'],float);e=D.ext(cr);cb=cc[2]-e[2]
        a,b=D.seg_ends(tr);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a
        vert=abs(D.axis_of(tr)[2])>.97;rh=float(max(e[0],e[1]))
        zs=np.linspace(cb-.5,cc[2]+e[2],80);Xv=np.c_[np.full(80,t[0]),np.full(80,t[1]),zs];inn=np.where(D.near_crown(Xv,cr,pad=0)<=0)[0]
        if vert and len(inn) and t[2]<zs[inn[0]]+.15*2*e[2]:
            top=float(zs[inn[0]])+min(.15*2*e[2],.5*(zs[inn[-1]]-zs[inn[0]]));L=top-f[2]
            if L<=0 or L>45: continue
            tr.update(center=[float(f[0]),float(f[1]),float((f[2]+top)/2)],size=[tr['size'][0],tr['size'][1],float(L)]);msg.append(f'trunk top raised into the crown ({g:.2f} m gap)')
        else:
            # v13: no slanted branches. Move the crown horizontally toward the trunk top (<= 0.5 m) so the trunk's vertical line enters the crown, then raise the trunk top; if impossible report not connected (trunk not moved)
            dxy=np.asarray(t[:2],float)-cc[:2];dn=float(np.hypot(*dxy))
            if vert and dn>1e-3:
                mv=min(.5,dn);cr2=dict(cr,center=[float(cc[0]+dxy[0]/dn*mv),float(cc[1]+dxy[1]/dn*mv),float(cc[2])])
                inn2=np.where(D.near_crown(Xv,cr2,pad=0)<=0)[0]
                if len(inn2):
                    cr['center']=cr2['center'];top=float(zs[inn2[0]])+min(.15*2*e[2],.5*(zs[inn2[-1]]-zs[inn2[0]]));L=top-f[2]
                    if 0<L<=45:
                        tr.update(center=[float(f[0]),float(f[1]),float((f[2]+top)/2)],size=[tr['size'][0],tr['size'][1],float(L)]);msg.append(f'crown moved {mv:.2f} m over the trunk and trunk top raised into it ({g:.2f} m gap)');continue
            msg.append(f'NOT joined: crown is {dn:.1f} m sideways from the trunk top (more than 0.5 m; trunks stay vertical, no slanted branch). Decide yourself (decide tool) or rebuild this tree')
            continue
            d=cc-t;n=np.linalg.norm(d)
            if n<1e-3: continue
            # intersection with the crown surface along t->cc, then 0.3 semi-axis further inside
            u=d/n;lo,hi=0.,n
            for _ in range(30):
                m=(lo+hi)/2;X=(t+u*m)[None]
                if D.near_crown(X,cr,pad=0)[0]>0: lo=m
                else: hi=m
            end=t+u*min(n,hi+.3*float(min(e)))
            o['parts'].append(cylp(t,end,float(max(.1,.7*tr['size'][0])),'branch'));msg.append(f'branch from trunk top into the crown ({g:.2f} m gap)')
    if msg: rebox(o)
    return bool(msg),'; '.join(msg) or 'already connected'
def _span(x):
    # same spread algorithm as the dd_agent gate (part bounding boxes, with rotation)
    lo=[];hi=[]
    for p in (x.get('parts') or []):
        if 'center' not in p or 'size' not in p: continue
        R_=np.asarray(p.get('R') if p.get('R') is not None else np.eye(3),float);e=np.abs(R_)@(np.asarray(p['size'],float)/2);c_=np.asarray(p['center'],float);lo.append(c_-e);hi.append(c_+e)
    if not lo: return 0.
    lo=np.min(lo,0);hi=np.max(hi,0);return float(max(hi[0]-lo[0],hi[1]-lo[1]))
def _narrow_bad(a_,b_): return a_>2 and b_<.5*a_ and a_-b_>1.5
def _ego_ids(c,objs):
    import copy as _cp
    c2=_cp.copy(c);c2.S=dict(c.S,objects=objs);c2._sol=None
    try: return {r['id'] for r in D.det_c(c2)['items']}
    except Exception: return set()
def main():
    op,fi,fo,key=sys.argv[1:5];kv=dict(a.split('=',1) for a in sys.argv[5:] if '=' in a)
    ids=[x for x in kv.get('ids','').split(',') if x];c=D.Ctx(fi,key);S=c.S;out=[];log=[]
    V={}
    SEASON=None
    if kv.get('vlm') and os.path.exists(kv['vlm']):
        for l in open(kv['vlm']):
            r=json.loads(l);V[r['id']]=r['ans']
        fq=os.path.join(os.path.dirname(kv['vlm']),'vlm_frames.json')
        if os.path.exists(fq): SEASON=json.load(open(fq)).get('season')
    byid={o.get('id'):o for o in S['objects']}
    if op in('tree_bare','tree_conifer','tree_to_sign','tree_pine','tree_palm'):
        want={'tree_bare':'bare','tree_conifer':'conifer','tree_to_sign':'not_tree','tree_pine':'tall_pine','tree_palm':'palm'}[op];fn={'bare':bare,'conifer':conifer,'not_tree':to_sign,'tall_pine':pine,'palm':palm}[want]
        if not ids: print('give ids=...');sys.exit(2)
        if len(ids)>40: print('at most 40 trees per call');sys.exit(2)
        ST=[it for it in c.solids() if any(k in D.cat(it[0]) for k in D.STRUCT)]
        if want=='bare' and SEASON=='leafy':
            # round 7 (n1b73557c: all three frames of the segment answered leafy, yet a single tree was judged bare; corrected): no bare-tree template when the whole segment is leafy
            print('tree_bare: refused, the whole-clip photo check says the trees are in leaf (3 frames); a single "bare" answer here is most likely wrong');json.dump(S,open(fo,'w'));sys.exit(0)
        for i in ids:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            if want=='bare' and V.get(i)=='bare_narrow':
                q,mm=bare(c,o,narrow=True)
                if q is None: log.append(f'{i}: skipped, {mm}');continue
                nb0=sum(1 for p in q['parts'] if p.get('role')=='branch');cl=clip_branches(c,q,ST);rebox(q)
                if cl[1]>nb0/2: log.append(f'{i}: left unchanged: the narrow template would lose {cl[1]}/{nb0} branches inside a building');continue
                s0=_span(o)
                if _narrow_bad(s0,_span(q)):
                    # v10: the narrow template would shrink the tree width below half (the tree-width gate always rejects) -> use the regular bare-tree template, keeping the original crown width
                    q2,_=bare(c,o,rmin=min(.3*s0,.6*float(tree_geom(c,o)[1]-tree_geom(c,o)[0][2])))  # v11: upright narrow tall type: branch spread <= 0.6H
                    if q2 is not None:
                        cl2=clip_branches(c,q2,ST);rebox(q2)
                        if cl2[1]<=sum(1 for p in q2['parts'] if p.get('role')=='branch')/2 and not _narrow_bad(s0,_span(q2)): q=q2;cl=cl2;log.append(f'{i}: photo says tall narrow, but the crown here is {s0:.1f} m wide: used the normal branch template to keep the width')
                    if _narrow_bad(s0,_span(q)): log.append(f'{i}: left unchanged: the branches would cover less than half the crown width (decide yourself)');continue
                if i in _ego_ids(c,[q]) and i not in _ego_ids(c,[o]): log.append(f'{i}: left unchanged: the branch template would reach into the space the car drives through (decide yourself)');continue
                S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> narrow pointed bare template'+(f' (branches into buildings: {cl[0]} cut, {cl[1]} removed)' if sum(cl) else ''));continue
            if V.get(i)!=want and not (want=='bare' and SEASON=='all_bare' and V.get(i) in (None,'unclear')): log.append(f'{i}: refused, the photo check says {V.get(i,"(not asked)")}, not {want}');continue
            q,m=fn(c,o)
            if q is None: log.append(f'{i}: skipped, {m}');continue
            nb0=sum(1 for p in q['parts'] if p.get('role')=='branch')
            cl=clip_branches(c,q,ST) if want=='bare' else (0,0)
            if cl[1]>nb0/2: log.append(f'{i}: left unchanged: the branch template would lose {cl[1]}/{nb0} branches inside a building (decide yourself: maybe the building or the tree position is wrong)');continue
            if sum(cl): rebox(q)
            if want=='bare':
                s0=_span(o)
                if _narrow_bad(s0,_span(q)):
                    q2,_=bare(c,o,rmin=.3*s0)
                    if q2 is not None:
                        cl=clip_branches(c,q2,ST);rebox(q2)
                        if cl[1]<=nb0/2: q=q2
                if _narrow_bad(s0,_span(q)): log.append(f'{i}: left unchanged: the branches would cover less than half the crown width ({_span(q):.1f} of {s0:.1f} m; the crown is much wider than the tree is tall). Decide yourself (decide tool, or a wider shape you write)');continue
                if i in _ego_ids(c,[q]) and i not in _ego_ids(c,[o]): log.append(f'{i}: left unchanged: the branch template would reach into the space the car drives through (decide yourself)');continue
            if want!='bare' and D.crowns(q):
                ok_,m_=connect(q)
                if ok_: log.append(f'{i}: crown joined to trunk: {m_}')
            S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> {want} template'+(f' (branches into buildings: {cl[0]} cut, {cl[1]} removed)' if sum(cl) else ''))
    elif op=='far_terrain':
        # far terrain (#74): in frames where the narrow photo question answered "mountains in the distance", every 8th column of the segmented skyline (topmost non-sky = vegetation/terrain) casts a ray, lowered by 0.3 deg,
        # intersected with a cylinder centered on the trajectory center with radius R (default 600 m, R=.. allowed) -> ridge points; highest per 1.5 deg azimuth bin; neighboring bins joined into a band,
        # bottom edge at 0.92R, height = median height of the farthest existing terrain; triangle terrain stuff, thickness .12, provenance inferred. Only added in directions the existing terrain does not reach.
        rec=os.path.dirname(kv.get('vlm',''));fq=rec+'/vlm_frames.json'
        M=json.load(open(fq)).get('mountain',{}) if os.path.exists(fq) else {}
        ys=[int(i) for i,a in M.items() if a=='yes']
        if not ys: print('far_terrain: the photo check found no distant hills; nothing to do');json.dump(S,open(fo,'w'));sys.exit(0)
        R=max(float(kv.get('R',600)),500.)  # gold far mountains at 570-660 m
        ce=c.X[:,:2].mean(0);Z,(x0,y0,res)=D.far_raster(c);n=Z.shape[0];BIN={}
        ts=np.arange(30,1500,10.)
        for i in ys:
            for u,v in D.skyline(c,i):
                d=D.ray(c,i,u,v);el=math.degrees(math.asin(np.clip(d[2],-1,1)))
                if el<.5 or el>20: continue
                th=math.radians(el-.3);h=np.hypot(d[0],d[1]);dd=np.array([d[0]/h,d[1]/h,math.tan(th)])
                P_=c.X[i]+ts[:,None]*dd;jj=((P_[:,0]-x0)/res).astype(int);ii=((P_[:,1]-y0)/res).astype(int);ok=(ii>=0)&(jj>=0)&(ii<n)&(jj<n)
                zz=np.full(len(ts),np.nan);zz[ok]=Z[ii[ok],jj[ok]]
                if np.any(zz>=P_[:,2]): continue          # existing terrain already blocks this line of sight
                o2=c.X[i,:2]-ce;b=2*np.dot(o2,dd[:2]);cc_=np.dot(o2,o2)-R*R;t=(-b+math.sqrt(max(b*b-4*cc_,0)))/2
                p=c.X[i]+t*dd;az=math.degrees(math.atan2(p[1]-ce[1],p[0]-ce[0]));k=int(math.floor(az/1.5))
                if k not in BIN or p[2]>BIN[k][2]: BIN[k]=p
        # project ridge points into all "mountain" frames; drop directions falling into trusted sky (segmentation sky, still sky 3 px inward)
        import cv2
        # round 6 (n32999289: far mountains at 10-20 s became tall, near walls): project into every 5th frame of the segment (not only "mountain" frames); drop when falling into trusted sky
        for i in sorted(set(ys)|set(range(0,len(c.X),5))):
            f=f'{D.PK}/{key}/work/newlabels/labels/seg/{i:05d}.png';sg=cv2.imread(f,-1) if os.path.exists(f) else None
            if sg is None: continue
            h,w=sg.shape;w2c=np.linalg.inv(c.C2W[i]);K_=c.K[i]
            for k in list(BIN):
                Y=w2c[:3,:3]@BIN[k]+w2c[:3,3]
                if Y[2]<1: continue
                u=K_[0,0]*Y[0]/Y[2]+K_[0,2];v=K_[1,1]*Y[1]/Y[2]+K_[1,2];us=int(u*w/c.W);vs=int(v*h/c.H)
                if 0<=us<w and 3<=vs<h-3 and sg[vs,us]==D.SKY and sg[vs+3,us]==D.SKY: BIN.pop(k)
        if not BIN: print('far_terrain: no sky-line column missing terrain; nothing to do');json.dump(S,open(fo,'w'));sys.exit(0)
        far=[q[:,2].max() for pg,q in zip(c.GP,c.GZ) if np.hypot(*(np.array(pg.centroid.coords[0])-ce))>.5*np.hypot(*(c.X[:,:2]-ce).max(0))+50]
        zb=float(np.median(far)) if far else float(np.median(c.X[:,2])-1.6)
        ks=sorted(BIN);add=[]
        for a_,b_ in zip(ks[:-1],ks[1:]):
            if b_-a_>2: continue
            pa,pb=BIN[a_],BIN[b_];fa=max(.5,1-(pa[2]-zb)/math.tan(math.radians(25))/R);fb=max(.5,1-(pb[2]-zb)/math.tan(math.radians(25))/R);ba=ce+(pa[:2]-ce)*fa;bb=ce+(pb[:2]-ce)*fb   # round 6: slope foot pulled inward at a 25 deg slope, no vertical walls
            for tri in ([[ba[0],ba[1],zb],[bb[0],bb[1],zb],pb.tolist()],[[ba[0],ba[1],zb],pb.tolist(),pa.tolist()]):
                add.append(dict(id=f'm_v37_far_{a_}_{len(add)}',category='terrain',kind='stuff',poly=[[float(x) for x in p] for p in tri],thickness=.12,surface_group='mountain',provenance=f'inferred: far ridge from photo sky-line (segmentation) at frames {sorted(ys)}, distance R={R:.0f} m assumed, not measured'))
        S['objects']+=add;log.append(f'{len(add)} far-ridge triangles in {len(BIN)} directions, R {R:.0f} m, base z {zb:.1f}, ridge z {min(p[2] for p in BIN.values()):.0f}..{max(p[2] for p in BIN.values()):.0f} m')
    elif op in('house_roof','road_clear','to_billboard'):
        fn_={'house_roof':'vlm_roof.jsonl','road_clear':'vlm_road.jsonl','to_billboard':'vlm_struct.jsonl'}[op];want={'house_roof':'gable','road_clear':'clear','to_billboard':'billboard'}[op]
        WA={};fw=os.path.join(os.path.dirname(kv.get('vlm','')),fn_)
        if os.path.exists(fw):
            for l in open(fw): r=json.loads(l);WA[r['id']]=r['ans']
        dele=set()
        for i in ids[:20]:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            if WA.get(i)!=want: log.append(f'{i}: refused, photo check says {WA.get(i,"(not asked)")}, not {want}');continue
            if op=='road_clear': dele.add(i);log.append(f'{i}: deleted (photos: nothing stands there)');continue
            if op=='house_roof':
                r=gable(o)
                if r is None: log.append(f'{i}: skipped (too small or no envelope)');continue
                if any(x.get('id')==r['id'] for x in S['objects']): log.append(f'{i}: already has a roof');continue
                S['objects'].append(r);log.append(f'{i}: gable roof added');continue
            q,msg=billboard(c,o)
            if q is None: log.append(f'{i}: skipped, {msg}');continue
            S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> billboard on posts')
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='tree_wall_delete':
        # #37: patterns on walls / tunnel walls taken for trees. Only delete those the narrow photo question answered wall_pattern
        WA={}
        fw=os.path.join(os.path.dirname(kv.get('vlm','')),'vlm_wall.jsonl')
        if os.path.exists(fw):
            for l in open(fw): r=json.loads(l);WA[r['id']]=r['ans']
        dele=set()
        for i in ids[:10]:
            if i not in byid: log.append(f'{i}: no such object');continue
            if WA.get(i) not in('wall_pattern','wall_plants'): log.append(f'{i}: refused, photo check says {WA.get(i,"(not asked)")}');continue
            dele.add(i);log.append(f'{i}: deleted (photos: pattern on a wall, not a tree)')
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='branch_clean':
        # round 6: delete floating branches (segments not connected to the trunk); for a bare tree + crowned tree at the same position keep one by the photo answer (unclear answer: report only)
        r=D.det_a(c);dele=set()
        for it in r['items']:
            if ids and it['id'] not in ids: continue
            o=byid.get(it['id'])
            if o is None: continue
            if it['kind']=='branch_float':
                n=drop_float(o,c)
                if n: rebox(o);log.append(f"{it['id']}: {n} floating branch pieces removed")
            elif it['kind']=='bare_leafy_dup':
                log.append(f"{it['id']}/{it['other']}: a bare and a leafy tree {it['v']} m apart (advisory, Expert: neighbours are common): look at the frames; delete one yourself only if the photos show a single tree there")
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='tree_reattach':
        r=D.det_a(c);its={}
        for it in r['items']:
            if it.get('hi') and (not ids or it['id'] in ids): its.setdefault(it['id'],[]).append(it)
        for i,L in list(its.items())[:20]:
            o=byid[i];q,m=reattach(c,o,L)
            if q is None: log.append(f'{i}: skipped, {m}');continue
            S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: {m}')
    elif op=='crown_unbury':
        r=D.det_b(c);sol=c.solids();st=[it for it in sol if any(k in D.cat(it[0]) for k in D.STRUCT)]
        for it in r['items'][:20]:
            if ids and it['id'] not in ids: continue
            o=byid[it['id']];q,m=unbury(c,o,it,st)
            if q is None: log.append(f"{it['id']}: {m}");continue
            S['objects'][S['objects'].index(o)]=q;log.append(f"{it['id']}: {m}")
    elif op=='ego_clear':
        r=D.det_c(c);W=os.path.dirname(os.path.abspath(fi));pf=kv.get('points',W+'/points.npz')
        P=np.load(pf)['P'].astype(float) if os.path.exists(pf) else np.zeros((0,3));PT=cKDTree(P[:,:2]) if len(P) else None;dele=set()
        for it in r['items'][:20]:
            if ids and it['id'] not in ids: continue
            o=byid[it['id']];PP=[p for p in (o.get('parts') or o.get('boxes',[])[:1]) if 'center' in p];zb=min(p['center'][2]-D.ext(p)[2] for p in PP) if PP else 0
            low=[p for p in PP if p['center'][2]-D.ext(p)[2]<zb+2.5];thin=bool(low) and all(max(D.ext(p)[:2])*2<.8 for p in low)
            if not thin or o.get('poly'): log.append(f"{it['id']}: not a thin object ({it['cat']}), left for you");continue
            if PT is None: log.append('no points.npz');break
            act,q,m=ego_clear(c,o,it,P,PT)
            if act=='del': dele.add(it['id'])
            else: S['objects'][S['objects'].index(o)]=q
            log.append(f"{it['id']}: {m}")
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='terrain_spike':
        r=D.det_e(c);its=r['items']
        if kv.get('at'):
            pts=[tuple(map(float,a.split(','))) for a in kv['at'].split(';')];its=[i for i in its if any(math.hypot(i['at'][0]-x,i['at'][1]-y)<5 for x,y in pts)]
        n,notes=spike_fix(c,S,its[:30]);log+=notes
    elif op=='tree_upright':
        # v13 (n6fd9acba): straighten slanted trunks. If the trunk with the same id in the entry (rec/scene_start.json) is vertical -> restore the entry trunk; otherwise straighten about the trunk foot (lower end):
        # vertical trunk from local ground to the original trunk top height. Delete connecting slanted branches on crowned trees. Then connect (crown may move <= 0.5 m only).
        r=D.det_t(c);its=[it['id'] for it in r['items'] if (not ids or it['id'] in ids)]
        st_={};fs=os.path.join(os.path.dirname(kv.get('vlm','')),'scene_start.json')
        if os.path.exists(fs):
            for x in json.load(open(fs))['objects']: st_[x['id']]=x
        for i in list(dict.fromkeys(its))[:200]:
            o=byid.get(i)
            if o is None: continue
            q=copy.deepcopy(o);how=[]
            q['parts']=[p for p in q['parts'] if not (p.get('role')=='branch' and D.crowns(q) and 'bare' not in D.cat(q))]
            if len(q['parts'])<len(o['parts']): how.append(f'{len(o["parts"])-len(q["parts"])} slanted branch(es) removed')
            for j,p in enumerate(q['parts']):
                if p.get('role')!='trunk' or p.get('shape')!='cyl' or abs(float(D.axis_of(p)[2]))>math.cos(math.radians(3)): continue
                old=st_.get(i);po=None
                if old:
                    T0=[x for x in old.get('parts') or [] if x.get('role')=='trunk' and x.get('shape')=='cyl' and abs(float(D.axis_of(x)[2]))>math.cos(math.radians(3))]
                    if T0: po=copy.deepcopy(T0[0])
                if po is not None: q['parts'][j]=po;how.append('trunk restored from the entry scene (vertical)')
                else:
                    a,b=D.seg_ends(p);f=a if a[2]<b[2] else b;t=b if a[2]<b[2] else a;g=c.sz(f[0],f[1]);g=f[2] if g is None else g
                    L=float(t[2]-g)
                    if L<.3: continue
                    q['parts'][j]=dict(p,center=[float(f[0]),float(f[1]),float(g+L/2)],size=[p['size'][0],p['size'][1],L],R=I3,axis=2);how.append('trunk stood upright at its foot')
            ok_,m_=connect(q)
            rebox(q);S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: '+'; '.join(how+[m_]))
    elif op=='tree_connect':
        # v12 (n9249a592): close gaps > 0.1 m between crown and trunk (new checks crown_gap / crown_detached)
        r=D.det_a(c);its=[it['id'] for it in r['items'] if it['kind'] in('crown_gap','crown_detached') and (not ids or it['id'] in ids)]
        for i in list(dict.fromkeys(its))[:40]:
            o=byid.get(i)
            if o is None: continue
            q=copy.deepcopy(o);ok_,m_=connect(q)
            if ok_: S['objects'][S['objects'].index(o)]=q
            log.append(f'{i}: {m_}')
    elif op=='road_veg_clear':
        # v12 (n17908402 10.1 s: street lamp turned into a green block in the middle of the road): road vegetation blocks (new check road_veg) answered pole/nothing in the photo:
        # nothing -> delete; pole and no lamp post / pole-class object within 1.5 m -> replace with one pole (diameter .25, foot on the ground, height = original block top, at least 4 m); existing pole -> delete
        WA={};fw=os.path.join(os.path.dirname(kv.get('vlm','')),'vlm_roadveg.jsonl')
        if os.path.exists(fw):
            for l in open(fw): r_=json.loads(l);WA[r_['id']]=r_['ans']
        POLE=('lamp','pole','post','light','sign','signal')
        PTS_=None;PTT_=None
        PL=[np.asarray(p['center'],float)[:2] for x in S['objects'] if not x.get('poly') and any(k in D.cat(x) for k in POLE) for p in (x.get('parts') or [])[:1] if 'center' in p]
        dele=set()
        for i in ids[:20]:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            a_=WA.get(i)
            if a_ not in('pole','nothing','sign'): log.append(f'{i}: refused, photo check says {a_ or "(not asked)"}, not pole/sign/nothing');continue
            if a_=='sign':
                q,msg=to_sign(c,o)
                if q is None: log.append(f'{i}: refused, {msg}');continue
                S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> sign on a pole (photos: a road sign/board stands there, not a plant)');continue
            P_=[p for p in o.get('parts') or [] if 'center' in p]
            cc=np.mean([p['center'] for p in P_],0) if P_ else None
            if a_=='pole' and cc is not None and not any(np.hypot(*(cc[:2]-q_))<1.5 for q_ in PL):
                top=max(p['center'][2]+D.ext(p)[2] for p in P_);g=c.sz(cc[0],cc[1])
                if g is None: g,_=c.gz(cc[0],cc[1])
                if g is None: log.append(f'{i}: refused, no ground under it');continue
                # v13e: pole height only from a vertical LiDAR point column; no column -> refused (no pole fabricated from the green blob height)
                if PTS_ is None and kv.get('points') and os.path.exists(kv['points']): PTS_=np.load(kv['points'])['P'].astype(float);PTT_=cKDTree(PTS_[:,:2])
                col_=PTS_[PTT_.query_ball_point(cc[:2],.4)] if PTS_ is not None else np.zeros((0,3))
                col_=col_[col_[:,2]>g+.3]
                if len(col_)<15 or float(np.percentile(col_[:,2],98))-g<2.: log.append(f'{i}: refused, photos say pole but no LiDAR pole column there ({len(col_)} points); left for you');continue
                top=float(np.percentile(col_[:,2],98))
                q={k:v for k,v in o.items() if k not in('parts','boxes')};q.update(category='pole',kind='static',parts=[cylp([cc[0],cc[1],g],[cc[0],cc[1],top],.25,None)])
                q['parts'][0]['rgb']=[.55,.55,.57];q['provenance']={'m_v37':'plant block on the road -> pole (photo check: pole)','old':str(o.get('provenance',''))[:200]};rebox(q)
                S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> pole {top-g:.1f} m from the LiDAR column (photos: a pole/lamp stands there, no pole modelled within 1.5 m)');continue
            dele.add(i);log.append(f'{i}: deleted (photos: {a_}{", the pole is already modelled" if a_=="pole" else ""})')
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='dup_resolve':
        # v12 (some places have it, some do not): where a bare tree and a green crown overlap, decide per tree from the photo: the green crown's own photo answer leafy/conifer -> delete the bare-tree object, keep the green crown;
        # answer bare/bare_narrow -> delete the green crown; unclear / not asked -> unchanged, reported
        dele=set()
        for i in ids[:20]:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            if D.crowns(o) or not any(p.get('role')=='branch' for p in o.get('parts') or []): log.append(f'{i}: not a branch-template tree');continue
            b0=_box(o)
            if b0 is None: continue
            sp=max(b0[1][0]-b0[0][0],b0[1][1]-b0[0][1])/2;cen=(b0[0]+b0[1])/2;hit=[]
            for x in S['objects']:
                if x is o or x.get('poly') or x.get('id') in dele or not D.is_tree(x): continue
                CR=D.crowns(x)
                if not CR: continue
                cc=np.asarray(CR[0]['center'],float)
                if np.hypot(*(cc[:2]-cen[:2]))>sp: continue
                b1=_box(x);lo=np.maximum(b0[0],b1[0]);hi=np.minimum(b0[1],b1[1]);iv=float(np.prod(np.clip(hi-lo,0,None)));v1=float(np.prod(b1[1]-b1[0]))
                if v1>0 and iv/v1>.5: hit.append(x)
            if not hit: log.append(f'{i}: no green crown overlaps it');continue
            for x in hit:
                a_=V.get(x.get('id'))
                if a_ in('leafy','conifer'): dele.add(i);log.append(f"{i}: branch tree deleted, the overlapping crown {x.get('id')} is {a_} in the photos (kept)");break
                if a_ in('bare','bare_narrow'): dele.add(x.get('id'));log.append(f"{x.get('id')}: green crown deleted, photos say {a_} there (branch tree {i} kept)");continue
                log.append(f"{i}/{x.get('id')}: crown photo answer {a_ or '(not asked)'}: left for you")
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='struct_phantom_clear':
        # v13e (nb9b0ad17 11.3 s: large white vertical panel in the middle of the road, the photo shows a vehicle ahead; returns must be attributable to a dynamic vehicle)
        WA={};fw=os.path.join(os.path.dirname(kv.get('vlm','')),'vlm_struct.jsonl')
        if kv.get('vlm') and os.path.exists(fw):
            for l in open(fw): r_=json.loads(l);WA[r_['id']]=r_['ans']
        VB_=[(np.asarray(b_['center'],float),np.asarray(b_['size'],float)/2) for x in S['objects'] if x.get('kind')=='dynamic' and any(v in D.cat(x) for v in D.VEH[:9]) for b_ in (x.get('boxes') or []) if b_.get('frame',-1)>=0 and 'center' in b_ and 'size' in b_]
        dele=set()
        for i in ids[:10]:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            if WA.get(i)!='vehicle': log.append(f'{i}: refused, photo check says {WA.get(i,"(not asked)")}, not vehicle in both views');continue
            if any(t in D.cat(o) for t in('bridge','canopy','deck','girder','beam','roof','tunnel','gantry')): log.append(f'{i}: refused, bridges/roofs/tunnels are not cleared by this tool');continue
            hit=False
            for p_ in o.get('parts') or []:
                if 'center' not in p_: continue
                c_=np.asarray(p_['center'],float);e_=D.ext(p_)
                if any(abs(c_[0]-vc[0])<=e_[0]+max(vs[0],vs[1])+.5 and abs(c_[1]-vc[1])<=e_[1]+max(vs[0],vs[1])+.5 and abs(c_[2]-vc[2])<=e_[2]+vs[2] for vc,vs in VB_): hit=True;break
            if not hit: log.append(f'{i}: refused, no moving-vehicle track passes through it (its LiDAR echoes are not from a car)');continue
            dele.add(i);log.append(f'{i}: deleted (photos in two views: a vehicle there, and a moving-vehicle track passes through it)')
        S['objects']=[o for o in S['objects'] if o.get('id') not in dele]
    elif op=='wall_trim':
        pl=os.path.join(os.path.dirname(kv.get('vlm','')),'wall_trim_plan.json')
        PLN=json.load(open(pl)) if kv.get('vlm') and os.path.exists(pl) else []
        for i in ids[:10]:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            its=[r for r in PLN if r['id']==i]
            if not its: log.append(f'{i}: refused, not in the wall-trim plan (photo check / multi-view wall top not confirmed)');continue
            keep=[];done=0
            for p in o.get('parts') or []:
                r=next((r for r in its if 'center' in p and np.allclose(np.asarray(p['center'],float),np.asarray(r['center'],float),atol=.05)),None)
                if r is None: keep.append(p);continue
                c0=np.asarray(p['center'],float);e=D.ext(p);top,bot=c0[2]+e[2],c0[2]-e[2];nt=float(r['new_top'])
                if r['act']=='drop_part' or bot>=nt: done+=1;continue
                if nt>=top: keep.append(p);continue
                q=copy.deepcopy(p);R_=D.R_(q);ax=int(np.argmax(np.abs(R_[2,:])));nh=nt-bot;q['size']=list(q['size']);q['size'][ax]=float(nh/abs(R_[2,ax]));c0[2]=bot+nh/2;q['center']=c0.tolist()
                keep.append(q);done+=1
            if not done: log.append(f'{i}: refused, its parts changed since the photo check');continue
            if not keep: log.append(f'{i}: refused, would remove every part');continue
            o['parts']=keep;rebox(o);log.append(f'{i}: top lowered at {done} part(s) to the wall height seen in the photos')
    else: print('unknown op');sys.exit(2)
    json.dump(S,open(fo,'w'));print(f'{op}: '+(f'{len(log)} items' if log else 'nothing changed'))
    for l in log[:40]: print(' ',l)
if __name__=='__main__': main()
