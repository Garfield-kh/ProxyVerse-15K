"""slab_core (r_v34 slab_fix): LiDAR ray analysis of large slabs/walls (read-only). Per object part builds a 1 m in-plane grid:
P = sensor rays crossing the mid-plane and continuing > MARGIN; H = ray endpoints inside the slab. FREE/SOLID as in m_lidar_carve. Used to decide that "this slab is actually see-through"."""
import json,os,sys,re,numpy as np,cv2
cv2.setNumThreads(2)
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); H=os.path.realpath(PP+"/../harness_gold_v3/ds/runs")
MARGIN,CELL,FSTEP,PSTEP=1.5,1.0,2,2
SOLIDCAT=re.compile(r"wall|building|house|structure|bridge|canopy|ceiling|fence|barrier|box|other|unknown",re.I)
GR=dict(bld=(2,),wall=(3,4),veg=(8,),pole=(5,6,7),gnd=(0,1,9),sky=(10,))
def rays(key,sub=False):
    M=f"{PP}/_staging/{key}/materials"; C=json.load(open(f"{M}/cameras.json")); fr={f["frame"]:f for f in C["frames"]}; O,Dv=[],[]
    fs=sorted(int(x[:-4]) for x in os.listdir(f"{M}/sensor_depth") if x.endswith(".png"))[::FSTEP]
    for f in fs:
        d=cv2.imread(f"{M}/sensor_depth/{f:05d}.png",-1).astype(np.float32)*.001; h,w=d.shape; K=np.array(fr[f]["K"]); c2w=np.array(fr[f]["c2w"]); sx,sy=w/C["width"],h/C["height"]
        v,u=np.nonzero(d>.5); ii=np.arange(0,len(u),PSTEP); u,v=u[ii],v[ii]; z=d[v,u]; x=(u+.5-K[0,2]*sx)/(K[0,0]*sx)*z; y=(v+.5-K[1,2]*sy)/(K[1,1]*sy)*z
        Dv.append((np.c_[x,y,z]@c2w[:3,:3].T).astype(np.float32)); O.append(np.repeat(c2w[:3,3][None].astype(np.float32),len(z),0))
    return np.concatenate(O).astype(np.float64),np.concatenate(Dv).astype(np.float64)
def box_list(o):
    """(idx,center,size,R,is_poly)"""
    R=[]
    if len(o.get('poly') or [])>=3:
        q=np.array(o['poly'],float); h=float(o.get('height') or 0)
        rect=cv2.minAreaRect(q[:,:2].astype(np.float32)); (cx,cy),(a,b),ang=rect; t=np.deg2rad(ang); Rm=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1.]])
        R.append((None,np.array([cx,cy,q[:,2].min()+h/2]),np.array([a,b,max(h,.01)]),Rm))
    for i,p in enumerate(o.get('parts') or []):
        if 'center' in p and 'size' in p and p.get('shape','box')=='box': R.append((i,np.array(p['center'],float),np.abs(np.array(p['size'],float)),np.array(p.get('R',np.eye(3)),float)))
    if not o.get('parts') and not R:
        for b in (o.get('boxes') or [])[:1]:
            if b.get('frame',-1)==-1 and 'center' in b: R.append((-1,np.array(b['center'],float),np.abs(np.array(b['size'],float)),np.array(b.get('R',np.eye(3)),float)))
    return R
def grid(c,sz,Rm,O,Dv):
    e=np.maximum(sz/2,.01); up=int(np.argmax(np.abs(Rm[2]))); hor=[i for i in range(3) if i!=up]; iu,iw=(hor[0],hor[1]) if e[hor[0]]>=e[hor[1]] else (hor[1],hor[0])
    o2=(O-c)@Rm; d2=Dv@Rm; L=np.linalg.norm(Dv,axis=1); nu=max(1,int(np.ceil(2*e[iu]/CELL))); nv=max(1,int(np.ceil(2*e[up]/CELL))); P=np.zeros((nv,nu)); Hh=np.zeros((nv,nu)); sg=np.sign(Rm[2,up]) or 1.
    with np.errstate(divide='ignore',invalid='ignore'): tm=-o2[:,iw]/d2[:,iw]
    q=o2+tm[:,None]*d2; ok=(tm>0)&(tm<1)&(np.abs(q[:,iu])<=e[iu])&(np.abs(q[:,up])<=e[up])&((1-tm)*L>MARGIN+e[iw])
    cu=np.clip(((q[ok,iu]+e[iu])/(2*e[iu])*nu).astype(int),0,nu-1); cv=np.clip(((sg*q[ok,up]+e[up])/(2*e[up])*nv).astype(int),0,nv-1); np.add.at(P,(cv,cu),1)
    end=o2+d2; ok=(np.abs(end[:,iw])<=e[iw]+1.)&(np.abs(end[:,iu])<=e[iu])&(np.abs(end[:,up])<=e[up])
    cu=np.clip(((end[ok,iu]+e[iu])/(2*e[iu])*nu).astype(int),0,nu-1); cv=np.clip(((sg*end[ok,up]+e[up])/(2*e[up])*nv).astype(int),0,nv-1); np.add.at(Hh,(cv,cu),1)
    return P,Hh,dict(iu=iu,iw=iw,up=up,sg=sg,e=e)
def feats(P,Hh):
    F=(P>=3)&(P>2*Hh); S=(Hh>=2)&~F; nv,nu=P.shape; d=dict(cells=int(nv*nu),P=int(P.sum()),H=int(Hh.sum()),free=int(F.sum()),solid=int(S.sum()))
    d['pf']=round(d['P']/max(d['P']+d['H'],1),3); d['ff']=round(d['free']/max(d['free']+d['solid'],1),3); d['sf']=round(d['solid']/d['cells'],3); d['seen']=round((d['free']+d['solid'])/d['cells'],3)
    return d,F,S
def ascii(F,S):
    return '\n'.join(''.join('#' if S[r,c] else '.' if F[r,c] else ' ' for c in range(S.shape[1])) for r in range(S.shape[0]-1,-1,-1))
