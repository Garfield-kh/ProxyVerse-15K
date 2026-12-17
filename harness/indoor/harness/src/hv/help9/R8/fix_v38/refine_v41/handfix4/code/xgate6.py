"""handfix4 xgate6.py: extra filter (b) on top of xgate.py v5 (xgate.py itself unchanged).
(b) edge(): a NEW hand frame whose drawn hand box reaches the 5 % image-edge band (hand centre or any of the 8 projected hand-box corners
    outside [EB*W,(1-EB)*W]x[EB*H,(1-EB)*H]) is dropped unless the photo shows skin or the wearer's sleeve there:
      skin  : YCrCb skin fraction in an r=SK_R disc around the projected hand centre (clamped into the image) >= SK_F and >= ring + SK_D
      sleeve: a SAM 'human arm' / 'hand' / 'gloved hand' mask (score>=AS) in frames j-1..j+1 whose box touches the image border
              (= the wearer's own arm entering the frame) covers >= MF of that disc
      colour: XSens suit -- dark (V <= min(DK_V, DK_R*median V of the frame)) fraction >= DK_F or red/orange (H<=12|H>=165, S>=120, V>=70)
              fraction >= RD_F in the disc
    SAM hand dets near the hand (the v5 'support' term) do NOT count here.
v1 colour-only sleeve test missed dark sleeves in dim rooms (Loc26 f169/f94) -> v2 adds SAM arm masks; dark = V<=min(70,.55 median), frac>=.40 (Loc26 f169 .60 keep, Loc33 f33 .10 drop).
(a) runs of NEW hand frames shorter than MINNEW=3 are dropped (done in xs_build_g6.py).
edge(j,K,c2w,hc,Rm,size,img,W,H,ARM) -> (drop, info); ARM = arm_index(sam_json, npz_path)"""
import numpy as np, cv2
from xgate import SK_R, SK_F, SK_D
EB=0.05; DK_V=70; DK_R=0.55; DK_F=0.40; RD_F=0.05; AS=0.3; MF=0.10; BT=8
def arm_index(sam,npz):
    A={}; W,H=sam.get("W",640),sam.get("H",480)
    for d in sam["dets"]:
        if d.get("prompt") in ("human arm","hand","gloved hand") and d["score"]>=AS and "row" in d:
            b=d["box"]
            if b[0]<=BT or b[1]<=BT or b[2]>=W-BT or b[3]>=H-BT: A.setdefault(int(d["j"]),[]).append(int(d["row"]))
    try: M=np.load(npz)["m"] if A else None
    except Exception: M=None
    return dict(A=A,M=M,W=W,H=H)
def corners(hc,Rm,size):
    h=np.array(size,float)/2; s=np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)],float)*h
    return hc[None,:]+s@np.asarray(Rm,float).T
def proj(K,c2w,X):
    p=(X-c2w[:3,3])@c2w[:3,:3]; z=np.maximum(p[:,2],1e-3)
    return np.stack([K[0,0]*p[:,0]/z+K[0,2],K[1,1]*p[:,1]/z+K[1,2]],1),p[:,2]
def colour(img,u,v,W,H):
    sx=img.shape[1]/W; sy=img.shape[0]/H; u=int(u*sx); v=int(v*sy); r=int(SK_R*sx); R2=int(2.5*r)
    x0,x1,y0,y1=max(0,u-R2),min(img.shape[1],u+R2+1),max(0,v-R2),min(img.shape[0],v+R2+1)
    P=img[y0:y1,x0:x1]; yy,xx=np.mgrid[y0:y1,x0:x1]; rr=(xx-u)**2+(yy-v)**2; m=rr<=r*r; ring=(rr>=(1.5*r)**2)&(rr<=R2*R2)
    Y=cv2.cvtColor(P,cv2.COLOR_BGR2YCrCb); s=(Y[...,1]>=133)&(Y[...,1]<=173)&(Y[...,2]>=77)&(Y[...,2]<=127)&(Y[...,0]>=40)
    mv=float(np.median(cv2.cvtColor(img,cv2.COLOR_BGR2HSV)[...,2]))
    Hs=cv2.cvtColor(P,cv2.COLOR_BGR2HSV); dk=Hs[...,2]<=min(DK_V,DK_R*mv); rd=((Hs[...,0]<=12)|(Hs[...,0]>=165))&(Hs[...,1]>=120)&(Hs[...,2]>=70)
    f=lambda a,mm: float(a[mm].mean()) if mm.any() else 0.
    return f(s,m),f(s,ring),f(dk,m),f(rd,m)
def armcov(ARM,j,u,v,Ws):
    if not ARM or ARM["M"] is None: return 0.
    W,H=ARM["W"],ARM["H"]; sx=W/Ws; r=SK_R*sx
    yy,xx=np.mgrid[0:H,0:W]; disc=(xx-u*sx)**2+(yy-v*sx)**2<=r*r; nd=disc.sum(); best=0.
    for jj in (j-1,j,j+1):
        for row in ARM["A"].get(jj,[]):
            m=np.unpackbits(ARM["M"][row])[:H*W].reshape(H,W).astype(bool); best=max(best,float((m&disc).sum())/max(nd,1))
    return best
def edge(j,K,c2w,hc,Rm,size,img,W,H,ARM=None):
    pts=np.vstack([hc[None,:],corners(hc,Rm,size)]); uv,z=proj(K,c2w,pts); uv=uv[z>0.02]
    inb=lambda q: EB*W<=q[0]<=(1-EB)*W and EB*H<=q[1]<=(1-EB)*H
    isedge=bool(len(uv)) and not all(inb(q) for q in uv)
    info=dict(edge=isedge)
    if not isedge: return False,info
    c,_=proj(K,c2w,hc[None,:]); c=np.array([np.clip(c[0][0],0,W-1),np.clip(c[0][1],0,H-1)])
    sk,skr,dk,rd=colour(img,c[0],c[1],W,H) if img is not None else (0.,0.,0.,0.)
    ac=armcov(ARM,j,c[0],c[1],W)
    sup=(sk>=SK_F and sk-skr>=SK_D) or dk>=DK_F or rd>=RD_F or ac>=MF
    info.update(uvc=c.round(1).tolist(),skin=round(sk,3),skin_ring=round(skr,3),dark=round(dk,3),red=round(rd,3),arm=round(ac,3),esup=bool(sup))
    return (not sup),info
