

import json,sys
import numpy as np,cv2
from scipy.ndimage import label,find_objects
R=.25; PR={'terrain':1,'ground':1,'grass':1,'sidewalk':2,'curb':3,'road':4,'crosswalk':4}
def grid(S,box):
    x0,y0,x1,y1=box; W=int((x1-x0)/R)+1; H=int((y1-y0)/R)+1; g=np.zeros((H,W),np.uint8)
    O=[o for o in S['objects'] if o.get('poly') and str(o.get('category')) in PR]
    for o in sorted(O,key=lambda o:PR[str(o.get('category'))]):
        p=np.array(o['poly'],float)[:,:2]
        if p[:,0].max()<x0 or p[:,0].min()>x1 or p[:,1].max()<y0 or p[:,1].min()>y1: continue
        q=np.round((p-[x0,y0])/R).astype(np.int32); cv2.fillPoly(g,[q],PR[str(o.get('category'))])
    return g
def small(g,near,box):
    out=[]
    for v in (1,2,3,4):
        L,n=label(g==v,structure=[[0,1,0],[1,1,1],[0,1,0]])
        if n==0: continue
        area=np.bincount(L.ravel())*R*R
        for k,sl in enumerate(find_objects(L),1):
            if sl is None or area[k]>=4: continue
            h=(sl[0].stop-sl[0].start)*R; w=(sl[1].stop-sl[1].start)*R
            if min(h,w)<1 and max(h,w)>4: continue
            cy=(sl[0].start+sl[0].stop)/2; cx=(sl[1].start+sl[1].stop)/2
            if not near[int(cy),int(cx)]: continue
            out.append((v,round(box[0]+cx*R,1),round(box[1]+cy*R,1)))
    return out
def compare(a,b):
    A=json.load(open(a)); B=json.load(open(b)); C=np.array([np.asarray(f['c2w'],float)[:3,3] for f in A['frames']])[:,:2]
    box=(C[:,0].min()-30,C[:,1].min()-30,C[:,0].max()+30,C[:,1].max()+30)
    ga=grid(A,box); gb=grid(B,box); H,W=ga.shape
    from scipy.spatial import cKDTree
    yy,xx=np.mgrid[0:H:4,0:W:4]; d=cKDTree(C).query(np.c_[box[0]+xx.ravel()*R,box[1]+yy.ravel()*R])[0].reshape(yy.shape)
    near=np.kron(d<30,np.ones((4,4),bool))[:H,:W]
    sa=small(ga,near,box); sb=small(gb,near,box); A_=set((v,round(x),round(y)) for v,x,y in sa)
    nw=[(x,y) for v,x,y in sb if (v,round(x),round(y)) not in A_]
    return dict(na=len(sa),nb=len(sb),new=len(sb)-len(sa),where=nw[:6])
if __name__=='__main__': print(json.dumps(compare(sys.argv[1],sys.argv[2])))
