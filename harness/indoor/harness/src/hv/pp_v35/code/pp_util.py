"""pp_util.py: shared helpers for the people-and-hands layer."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
def lam(sigma_frames):
    """Whittaker second-difference weight whose cut-off is about a gaussian of sigma frames."""
    return float((2.*sigma_frames)**4/16.+1.)
def whit(idx,y,w,n,l,robust=False,iters=4):
    """whole-run smoother: min sum w(x_i-y_i)^2 + l |D2 x|^2 over n frames; missing frames are filled by the same curve. robust: Huber reweighting."""
    idx=np.asarray(idx,int); y=np.asarray(y,float); w0=np.asarray(w,float).copy()
    if n<3: 
        return np.interp(np.arange(n),idx,y)
    D=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format="csc"); P=l*(D.T@D); z=None; wi=w0.copy()
    for it in range(iters if robust else 1):
        Wd=np.zeros(n); b=np.zeros(n); np.add.at(Wd,idx,wi); np.add.at(b,idx,wi*y)
        z=spsolve((sparse.diags(Wd+1e-9,format="csc")+P).tocsc(),b)
        if robust:
            r=np.abs(z[idx]-y); s=max(1.4826*np.median(r),1e-6)*1.5; wi=w0*np.where(r<=s,1.,s/np.maximum(r,1e-9))
    return z
