"""Fake far mountain wall check (round 6: gold far mountains are 570-660 m from the trajectory and up to about 300 m high; the automated version made tall, near walls).
Terrain pieces: > 25 m above trajectory ground, and (slope > 65 deg, nearly a vertical wall, or elevation from the trajectory > 35 deg: gold far mountains about 300 m/570 m ~ 28 deg) -> reported."""
import os
import json,sys,math,numpy as np
from scipy.spatial import cKDTree
def run(S,H=25.,ANG=65.,EL=35.,key=None):
    PT=None
    if key:
        import os
        pf=f'{os.environ["V2B_PROJ"]}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/packs/runs/src-a/{key}/work/points.npz'
        if os.path.exists(pf): Pp=np.load(pf)['P'].astype(float);PT=(cKDTree(Pp[:,:2]),Pp)
    C=np.array([np.array(f['c2w'])[:3,3] for f in S['frames']]);T=cKDTree(C[:,:2]);z0=float(np.median(C[:,2])-1.6);out=[]
    for o in S['objects']:
        if not o.get('poly') or 'terrain' not in str(o.get('category','')).lower(): continue
        q=np.asarray(o['poly'],float)
        if len(q)<3 or q.shape[1]<3: continue
        h=q[:,2].max()-z0
        if h<H: continue
        d=float(T.query(q[:,:2])[0].min())
        n=np.cross(q[1]-q[0],q[2]-q[0]);nn=np.linalg.norm(n)
        ang=math.degrees(math.acos(min(1,abs(n[2])/nn))) if nn>1e-9 else 90.
        el=math.degrees(math.atan2(h,max(d,1.)))
        if (ang>ANG or el>EL) and PT is not None:
            # exempt real steep slopes with reliable LiDAR support (>= 20 LiDAR points within 3 m of the piece center and the highest point close to the piece top)
            ii=PT[0].query_ball_point(q[:,:2].mean(0),3.)
            if len(ii)>=20 and PT[1][ii,2].max()>=q[:,2].mean()-3: continue
        if ang>ANG or el>EL: out.append(dict(id=o.get('id'),el=round(el,1),h=round(float(h),1),slope=round(ang,1),dist=round(d)))
    out.sort(key=lambda r:-r['h'])
    return dict(n=len(out),items=out[:50])
if __name__=='__main__':
    print(json.dumps(run(json.load(open(sys.argv[1])))))
