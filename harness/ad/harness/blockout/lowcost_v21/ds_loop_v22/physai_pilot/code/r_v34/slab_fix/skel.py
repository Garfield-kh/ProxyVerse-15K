
import numpy as np
LINE_TOL=.35; MIN_LEN=2.5; MIN_N=25
def line_ransac(Q,rng,it=400,mode='h'):

    n=len(Q); best=None;bn=0
    if mode=='v':
        for _ in range(it):
            p=Q[rng.integers(n)]; m=np.hypot(Q[:,0]-p[0],Q[:,1]-p[1])<=LINE_TOL; c=int(m.sum())
            if c>bn: bn=c;best=(m,np.array([0,0,1.]),p)
    else:
        for _ in range(it):
            i,j=rng.integers(n,size=2); d=Q[j]-Q[i]; L=np.linalg.norm(d)
            if L<1.5 or abs(d[2])/L>.15: continue
            d=d/L; r=Q-Q[i]; e=np.linalg.norm(r-(r@d)[:,None]*d,axis=1); m=e<=LINE_TOL; c=int(m.sum())
            if c>bn: bn=c;best=(m,d,Q[i])
    return best
def longest_run(t,gap=1.5):
    t=np.sort(t);
    if len(t)<2: return (0.,0.)
    cut=np.nonzero(np.diff(t)>gap)[0]; st=np.r_[0,cut+1]; en=np.r_[cut,len(t)-1]; k=int(np.argmax(t[en]-t[st])); return float(t[st[k]]),float(t[en[k]])
def fit(Q,seed=0,maxl=5,lab=None,polelab=(5,6,7)):

    rng=np.random.default_rng(seed); n0=len(Q); R=Q.copy(); lines=[]; LB=lab.copy() if lab is not None else np.full(len(Q),5)
    for _ in range(maxl):
        if len(R)<MIN_N: break
        c=[]
        for mode in('v','h'):
            b=line_ransac(R,rng,mode=mode)
            if b is None: continue
            m,d,p=b; t=(R[m]-p)@d; a0,a1=longest_run(t);
            sel=m&((R-p)@d>=a0-.01)&((R-p)@d<=a1+.01)
            if a1-a0>=MIN_LEN and sel.sum()>=MIN_N: c.append((int(sel.sum()),mode,sel,d,p,a0,a1))
        if not c: break
        c.sort(key=lambda x:-x[0]); nn,mode,sel,d,p,a0,a1=c[0]; pts=R[sel]; pc=pts.mean(0); ps=round(float(np.isin(LB[sel],polelab).mean()),3)
        if mode=='v': lines.append(dict(kind='v',xy=[float(np.median(pts[:,0])),float(np.median(pts[:,1]))],z0=float(pts[:,2].min()),z1=float(pts[:,2].max()),n=nn,ps=ps))
        else:
            u,s,vt=np.linalg.svd(pts-pc,full_matrices=False); dd=vt[0];
            if dd[0]<0 and abs(dd[0])>abs(dd[1]): dd=-dd
            tt=(pts-pc)@dd; lines.append(dict(kind='h',a=(pc+tt.min()*dd).tolist(),b=(pc+tt.max()*dd).tolist(),n=nn,ps=ps))
        R=R[~sel]; LB=LB[~sel]
    return dict(lines=lines,rest=R,explained=1-len(R)/max(n0,1),n=n0)
