"""ds_p2b.py IN OUT (r17): convert rectangular building/wall polys in DS samples to box parts, same format as the init start scene.
Reason: buildings in DS samples are 0.24 m thick facade polys; modules such as m_facade_solid_v1 line 53 skip objects with poly, so FACADE_SOLID, FACADE_MASS, FAR_CONSOLIDATE, TILT_V are mostly NOOP on DS. Geometry unchanged."""
import json,sys,numpy as np,cv2
from shapely.geometry import Polygon
CAT=('building','house','wall','fence','structure')
S=json.load(open(sys.argv[1])); n=0;skip=0
for o in S['objects']:
    c=str(o.get('category')).lower()
    if o.get('kind')=='dynamic' or not any(x in c for x in CAT) or len(o.get('poly') or [])<3 or not o.get('height'): continue
    q=np.array(o['poly'],float); (cx,cy),(a,b),ang=cv2.minAreaRect(q[:,:2].astype(np.float32)); A=Polygon(q[:,:2]).buffer(0).area
    if A<=0 or a*b<=0 or A/(a*b)<.85: skip+=1; continue
    t=np.deg2rad(ang); R=[[float(np.cos(t)),float(-np.sin(t)),0.],[float(np.sin(t)),float(np.cos(t)),0.],[0.,0.,1.]]; h=float(o['height']); z=float(q[:,2].min())
    B=dict(center=[float(cx),float(cy),z+h/2],size=[float(a),float(b),h],R=R)
    o['parts']=[dict(shape='box',**B)]; o['boxes']=[dict(frame=-1,**B)]
    for x in('poly','height','thickness'): o.pop(x,None)
    n+=1
json.dump(S,open(sys.argv[2],'w')); print('P2B',n,'skip',skip)
