#!/usr/bin/env python3
"""m_v37.py OP in.json out.json KEY [ids=a,b] [vlm=answers.jsonl] (R_v37 repair tool; writes out only, does not modify in; does not read gold).
 tree_bare     ids: bare tree -> branch template (upright trunk + 4 diagonal main branches + 4 secondary branches, no crown; height/envelope kept from original tree). Only changes ids where the VLM answered bare.
 tree_conifer  ids: conifer -> thin cyl trunk + cone crown (crown width kept, tip at original crown top). Only changes ids where the VLM answered conifer.
 tree_reattach [ids]: high-confidence items from detector a (trunk foot floating / crown detached from trunk / crown with no trunk): put trunk foot on scene ground, move trunk under crown with top at crown base, add a trunk if missing. Refuse trunk length >25 m.
 crown_unbury  [ids]: crown inside building (detector b): only small adjustments (move <=0.5 m, volume shrink <=25%); if frac<0.1 cannot be reached, leave unchanged and report for your decision. Does not auto-delete.
 far_terrain   [R=600]: where photos say distant hills exist and existing terrain cannot block the skyline direction, add a ring of distant-hill triangles at R meters from the segmentation skyline (inferred).
 tree_wall_delete ids: delete trees/shrubs where the narrow photo question answered "pattern on a wall" (tunnel/wall patterns mistaken for trees).
 tree_pine     ids: trees where the photo answered tall_pine (tall-trunk pine, crown only at top): move crown to upper part and narrow it.
 tree_to_sign  ids: change "trees" where the photo answered not_tree into pole + square sign (usually road signs drawn as lollipop trees).
 ego_clear     [ids]: poles/trunks/thin objects standing where the ego vehicle drove through (detector c): if a vertical LiDAR point column exists within 1.5 m outside the swept volume, move it there; otherwise delete (the car actually drove through, so no solid can be at the original position).
 terrain_spike [at=x,y;x,y]: terrain spikes/small holes (detector e): set vertices of surface pieces at spikes to the local LiDAR ground plane (use neighbouring surface piece plane if too few LiDAR points), fill small holes with one surface piece; only touch alarm windows."""
import json,os,sys,math,copy,hashlib
import numpy as np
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
def bare(c,o,narrow=False):
    """Branch template (R_v37 v2): spread outward, not broom-shaped; trunk to 0.97H; 5 main branches from 0.3–0.5H, reaching max crown radius, height 0.72–0.92H; each main branch has 2 secondary branches."""
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<2 or H>40: return None,f'height {H:.1f} m out of range'
    rad=float(np.clip(rad,.38*H,.6*H)) if not narrow else float(np.clip(rad,.12*H,.2*H));ph=int(hashlib.md5(o['id'].encode()).hexdigest()[:4],16)%72
    P=[cylp(foot,foot+[0,0,.97*H],float(np.clip(.035*H+.1,.2,.45)),'trunk')]
    for k in range(5):
        az=math.radians(ph+72*k+(12 if k%2 else -8));j=.36+.045*k;s=foot+[0,0,j*H];r=rad*(1.0 if k%2==0 else .85)
        tip=np.array([foot[0]+r*math.cos(az),foot[1]+r*math.sin(az),foot[2]+((.84-.05*(k%3)) if not narrow else (.95-.06*(k%3)))*H])
        P.append(cylp(s,tip,float(np.clip(.012*H+.08,.13,.22)),'branch'))
        for t,da,up in ((.45,45,.12),(.7,-40,.1)):
            m=s+(tip-s)*t;a2=az+math.radians(da);t2=m+[r*.45*math.cos(a2),r*.45*math.sin(a2),up*H]
            P.append(cylp(m,t2,float(np.clip(.008*H+.06,.09,.14)),'branch'))   # too thin renders as dotted points and counts as fragments
    q=copy.deepcopy(o);q['parts']=P;q['category']='bare tree';rebox(q);q['provenance']={'m_v37':('narrow pointed ' if narrow else '')+'bare-tree branch template v2 (photo check: bare), height/foot kept','old':str(o.get('provenance',''))[:200]};return q,'ok'
def conifer(c,o):
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<2 or H>45: return None,f'height {H:.1f} m out of range'
    base=foot[2]+max(.08*H,min(cb-foot[2] if cb else .15*H,.2*H));w=min(2*rad,.45*H,(top-base)/2.5)
    cone=dict(shape='cone',center=[cc[0],cc[1],(base+top)/2],size=[w,w,top-base],R=I3,role='crown',rgb=[.25,.42,.25])
    P=[cylp(foot,[foot[0],foot[1],base+.3],float(np.clip(.025*H+.1,.15,.35)),'trunk'),cone]
    P[0]['center'][0]=cc[0];P[0]['center'][1]=cc[1]
    q=copy.deepcopy(o);q['parts']=P;q['category']='tree';rebox(q);q['provenance']={'m_v37':'conifer cone template (VLM: conifer)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def pine(c,o):
    """Tall pine (photo answer tall_pine): straight trunk to top, ellipsoid crown only in upper part (crown base >=0.62H, crown width <=0.3H and no more than original crown)"""
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<5 or H>45: return None,f'height {H:.1f} m out of range for a tall pine'
    w=min(2*rad,.3*H);z0=foot[2]+.62*H
    cr=dict(shape='ell',center=[cc[0],cc[1],(z0+top)/2],size=[w,w,top-z0],R=I3,role='crown',rgb=[.27,.42,.25])
    P=[cylp(foot,[foot[0],foot[1],z0+.2*(top-z0)],float(np.clip(.02*H+.12,.2,.45)),'trunk'),cr]
    q=copy.deepcopy(o);q['parts']=P;rebox(q);q['provenance']={'m_v37':'tall pine: crown only at the top (photo check: tall_pine)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def palm(c,o):
    """Palm (photo answer palm): thin tall trunk to top, a small flat crown at top (width <=min(0.35H,5 m), height 0.18H)"""
    foot,top,cc,rad,cb=tree_geom(c,o);H=top-foot[2]
    if H<3 or H>35: return None,f'height {H:.1f} m out of range for a palm'
    w=min(2*rad,.35*H,5.);hc=.18*H;z0=top-hc
    cr=dict(shape='ell',center=[cc[0],cc[1],top-hc/2],size=[w,w,hc],R=I3,role='crown',rgb=[.27,.45,.25])
    P=[cylp(foot,[cc[0],cc[1],z0+.3*hc],float(np.clip(.02*H+.15,.22,.4)),'trunk'),cr]
    q=copy.deepcopy(o);q['parts']=P;q['category']='palm tree';rebox(q);q['provenance']={'m_v37':'palm template (photo check: palm)','old':str(o.get('provenance',''))[:200]};return q,'ok'
def gable(o):
    """Gable roof: add two slope boards on top of the building envelope (boxes[0] or minimum rotated rectangle of poly), ridge along the long side, roof height 0.35 x short side (<=4 m)"""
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
        n_=np.array([sg*v[0]*math.sin(a),sg*v[1]*math.sin(a),math.cos(a)])  # slope normal: outward and upward (ridge in middle, lower to both sides)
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
    """A "tree" the photo says is not a tree (usually a road sign): pole + 0.9 m square sign, sign at original crown center height, facing the nearest camera"""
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
    """st: structural solid list (same definition as det_b ST). Grid search: move 0/.25/.5 m x 8 directions, scale 1/.95/.91 (volume >=75%)"""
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
    """Vertical thin object: if there is a vertical LiDAR point column within 1.5 m outside the swept volume (above ground .5–3 m, >=15 points, radius .35), move it there; otherwise delete"""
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
    """Spike: for the surface piece containing the grid residual block, set vertex z to local LiDAR ground plane (>=12 points, radius 3 m) or neighbouring piece plane; fill small holes with surface pieces."""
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
        for i in ids:
            o=byid.get(i)
            if o is None: log.append(f'{i}: no such object');continue
            if want=='bare' and V.get(i)=='bare_narrow':
                q,mm=bare(c,o,narrow=True)
                if q is None: log.append(f'{i}: skipped, {mm}');continue
                S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> narrow pointed bare template');continue
            if V.get(i)!=want and not (want=='bare' and SEASON=='all_bare' and V.get(i) in (None,'unclear')): log.append(f'{i}: refused, the photo check says {V.get(i,"(not asked)")}, not {want}');continue
            q,m=fn(c,o)
            if q is None: log.append(f'{i}: skipped, {m}');continue
            S['objects'][S['objects'].index(o)]=q;log.append(f'{i}: -> {want} template')
    elif op=='far_terrain':
        # Far terrain: for frames where the narrow photo question answered "distant hills", sample rays every 8 columns from the segmentation skyline (topmost non-sky = vegetation/terrain), lower by 0.3°,
        # intersect with a cylinder centered at trajectory center with radius R (default 600 m, can set R=..) -> ridge points; bin by azimuth 1.5° and take highest; connect adjacent bins into strips,
        # bottom edge at 0.92R, height = median height of current farthest terrain; terrain stuff triangles thickness .12, provenance inferred. Only add in directions existing terrain cannot reach.
        rec=os.path.dirname(kv.get('vlm',''));fq=rec+'/vlm_frames.json'
        M=json.load(open(fq)).get('mountain',{}) if os.path.exists(fq) else {}
        ys=[int(i) for i,a in M.items() if a=='yes']
        if not ys: print('far_terrain: the photo check found no distant hills; nothing to do');json.dump(S,open(fo,'w'));sys.exit(0)
        R=float(kv.get('R',600));ce=c.X[:,:2].mean(0);Z,(x0,y0,res)=D.far_raster(c);n=Z.shape[0];BIN={}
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
        # teacher: project ridge points into all "has hills" frames and drop directions falling into trusted sky (segmentation sky, still sky 3 px inward)
        import cv2
        for i in ys:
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
            pa,pb=BIN[a_],BIN[b_];ba=ce+(pa[:2]-ce)*.92;bb=ce+(pb[:2]-ce)*.92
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
        # patterns on walls/tunnel walls are mistaken for trees. Only delete those where the narrow photo question answered wall_pattern
        WA={}
        fw=os.path.join(os.path.dirname(kv.get('vlm','')),'vlm_wall.jsonl')
        if os.path.exists(fw):
            for l in open(fw): r=json.loads(l);WA[r['id']]=r['ans']
        dele=set()
        for i in ids[:10]:
            if i not in byid: log.append(f'{i}: no such object');continue
            if WA.get(i)!='wall_pattern': log.append(f'{i}: refused, photo check says {WA.get(i,"(not asked)")}');continue
            dele.add(i);log.append(f'{i}: deleted (photos: pattern on a wall, not a tree)')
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
    else: print('unknown op');sys.exit(2)
    json.dump(S,open(fo,'w'));print(f'{op}: '+(f'{len(log)} items' if log else 'nothing changed'))
    for l in log[:40]: print(' ',l)
if __name__=='__main__': main()
