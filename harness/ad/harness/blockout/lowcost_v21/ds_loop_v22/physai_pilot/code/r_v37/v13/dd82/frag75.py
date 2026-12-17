

import json,sys
import numpy as np,cv2
R=.25; PR={'terrain':1,'ground':1,'grass':1,'sidewalk':2,'curb':3,'road':4,'crosswalk':4}
def grid(S,box):
    x0,y0,x1,y1=box; W=int((x1-x0)/R)+1; H=int((y1-y0)/R)+1; g=np.zeros((H,W),np.uint8)
    O=[o for o in S['objects'] if o.get('poly') and str(o.get('category')) in PR]
    for o in sorted(O,key=lambda o:PR[str(o.get('category'))]):
        p=np.array(o['poly'],float)[:,:2]
        if p[:,0].max()<x0 or p[:,0].min()>x1 or p[:,1].max()<y0 or p[:,1].min()>y1: continue
        q=np.round((p-[x0,y0])/R).astype(np.int32); cv2.fillPoly(g,[q],PR[str(o.get('category'))])
    return g
def dens(S,C,box):
    g=grid(S,box); e=np.zeros(g.shape,np.float32); e[:,1:]+=g[:,1:]!=g[:,:-1]; e[1:,:]+=g[1:,:]!=g[:-1,:]
    H,W=g.shape; n=int(10/R); yy,xx=(H//n),(W//n); B=e[:yy*n,:xx*n].reshape(yy,n,xx,n).sum((1,3))*R/100.0
    x0,y0=box[:2]; cx=x0+(np.arange(xx)+.5)*10; cy=y0+(np.arange(yy)+.5)*10
    return B,cx,cy
def compare(a,b,up=.25,ratio=1.5):
    A=json.load(open(a)); Bs=json.load(open(b)); C=np.array([np.asarray(f['c2w'],float)[:3,3] for f in A['frames']])[:,:2]
    box=(C[:,0].min()-30,C[:,1].min()-30,C[:,0].max()+30,C[:,1].max()+30)
    da,cx,cy=dens(A,C,box); db,_,_=dens(Bs,C,box); X,Y=np.meshgrid(cx,cy); near=np.min(np.hypot(X[...,None]-C[None,None,::5,0],Y[...,None]-C[None,None,::5,1]),axis=2)<30
    d=(db-da)[near]; bad=((db>=up)&(db>ratio*np.maximum(da,.05))&near); i=np.argwhere(bad)
    return dict(n=int(near.sum()),mean_a=round(float(da[near].mean()),4),mean_b=round(float(db[near].mean()),4),p95_b=round(float(np.percentile(db[near],95)),3),nbad=int(bad.sum()),where=[[round(float(cx[j])),round(float(cy[k]))] for k,j in i[:6]])
if __name__=='__main__': print(json.dumps(compare(sys.argv[1],sys.argv[2])))
