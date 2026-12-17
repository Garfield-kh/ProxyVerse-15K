#!/usr/bin/env python
"""place.py IN OUT KEY...: where each person stands comes from the house, not from monocular depth. One step: check -> local repair -> recheck. Writes pp10/WIN/OUT, log d17/place/KEY.json. GT bodies are never moved.
evidence : feet seen  : foot pixel ray hits the house floor (stairs tops too); stance = nearest hit; ray blocked by a solid or wall = foot not seen.
           seated     : thighs level + pelvis ray meets a seat top + 10 cm inside the seat.
           upper body : pelvis/neck/head pixel ray meets the plane at that joint height (floor + the pose height, person fixed size). Flat rays get a large sigma by themselves.
           none       : the old depth, corrected by the ratio found at the nearest frames with evidence; run > LOWN frames goes to low_conf.
height   : one bone chain per id, from head pixel over floor point on standing frames; the drawn size is that chain on every frame.
track    : per id, whole run across windows: sparse least squares on world XY (ray-aligned sigmas, Huber) + acceleration + total variation (a person standing still stays still). Speed cap VMAX.
collide  : standing root in a solid (grid of parts + walls, cells near the wearer path are free, he walked there) or photo line of sight through a wall -> strong pull to the nearest free spot, re-solve.
z        : standing: floor under the new XY + pose offset to the lowest foot. seated: seat top + 10 cm. lying: old z.
env PL_GTTEST=1 only measures evidence against GT bodies, writes nothing."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob,collections
import numpy as np,cv2
import scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.ndimage import gaussian_filter1d as G, median_filter as MF, distance_transform_edt as EDT, binary_dilation as BD
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11"))
import plink as L, pmatch as M
os.chdir((V2B_HV + "/help9")); sys.argv=["x","x"]
exec(open("d12/phys.py").read().split("for k in KEYS:")[0].replace("SC=sys.argv[1]; KEYS=sys.argv[2:];",""))
IN,OUT=A[1:3]; KEYS=A[3:]; FPS=15; FX=320.; CF=.5; VMAX=.2; SA=float(os.environ.get("PL_SA",.006)); KTV=float(os.environ.get("PL_TV",20)); HUB=1.5; LOWN=30; RES=.05; RAD=.12; GAP=8
GTTEST=os.environ.get("PL_GTTEST")=="1"; os.makedirs("d17/place",exist_ok=True)
FOOT=(((19,21),14,10,7),((22,24),11,11,8))   # toes+heel kp, ankle kp, smpl toe, smpl ankle: L, R
def upright(J): t=J[12]-J[0]; return t[2]>.6*np.linalg.norm(t)
def level(J): return abs(J[[1,2],2].mean()-J[[4,5],2].mean())<.22
def straight(J): return any(np.linalg.norm(J[h]-J[a])>=.9*(np.linalg.norm(J[h]-J[k_])+np.linalg.norm(J[k_]-J[a])) for h,k_,a in ((1,4,7),(2,5,8)))
class House:
    def __init__(s,sc,cams):
        s.F=floors(sc); s.S=[]; s.Wl=[]; s.ST=[]; s.SE=[]; n=collections.Counter()
        for o in sc["objects"]:
            c=str(o.get("category","")).split("__")[0]
            if o.get("kind") not in("static","stuff"): continue
            ps=[p for p in (o.get("parts") or []) if p.get("shape","box")=="box" and "size" in p] or ([b for b in o.get("boxes") or [] if "size" in b] if o.get("kind")=="stuff" or not o.get("parts") else [])
            for p in ps:
                b=(c,np.array(p["center"],float),np.array(p["size"],float)/2,np.array(p.get("R",np.eye(3)),float).reshape(3,3))
                if c=="wall":
                    if b[2][2]*2>=1.2: s.Wl.append(b); n["wall"]+=1
                    else: n["wall_slab"]+=1
                elif "stair" in c or c=="step": s.ST.append(b); n["stair"]+=1
                elif any(x in c for x in SEATS): s.SE.append(b); n["seat"]+=1
                elif not any(x in c for x in SOFT) and c not in("floor","ceiling"): s.S.append(b); n["solid"]+=1
            if c=="wall" and not ps: n["wall_noparts"]+=1
        s.n=n; s.cams=np.vstack(cams); s.occ={}
        A_=s.S+s.SE+s.Wl
        s.BC=np.array([b[1] for b in A_]); s.BH=np.array([b[2] for b in A_]); s.BR=np.array([b[3] for b in A_]); s.BW=np.array([b[0]=="wall" for b in A_])
    def surf(s,x,y,z):
        best=floorz(s.F,x,y,z,None) if s.F else None
        for c,ctr,h,Rp in s.ST:
            q=(np.array([x,y,ctr[2]])-ctr)@Rp; t=ctr[2]+h[2]
            if abs(q[0])<h[0] and abs(q[1])<h[1] and t<=z+.3 and (best is None or t>best): best=t
        return best
    def blocked(s,C,Q):
        """segment C->Q passes through a box before its last 15 cm"""
        d=Q-C; L_=np.linalg.norm(d); e=C+d*(1-.15/max(L_,.2)); o=np.einsum("nij,nj->ni",s.BR.transpose(0,2,1),C-s.BC); v=np.einsum("nij,nj->ni",s.BR.transpose(0,2,1),e-s.BC)-o
        with np.errstate(divide="ignore",invalid="ignore"):
            a=(-s.BH-o)/v; b=(s.BH-o)/v
        lo=np.nanmax(np.minimum(a,b),axis=1); hi=np.nanmin(np.maximum(a,b),axis=1); return bool(((lo<hi)&(hi>0)&(lo<1)&(s.BH.min(1)>.0)).any())
    def hit(s,C,d,lift):
        """ray C+t d down to the first floor or stair top + lift -> point, or None"""
        best=None
        for f in s.F:
            z=(f[2] if f[0]=="p" else f[3])+lift
            if d[2]>=-.02 or z>=C[2]-.3: continue
            t=(z-C[2])/d[2]; x,y=C[0]+t*d[0],C[1]+t*d[1]
            ins=cv2.pointPolygonTest(f[1],(float(x),float(y)),False)>=0 if f[0]=="p" else (abs(x-f[1][0])<=f[2][0] and abs(y-f[1][1])<=f[2][1])
            if ins and (best is None or t<best): best=t
        for c,ctr,h,Rp in s.ST:
            z=ctr[2]+h[2]+lift
            if d[2]>=-.02 or z>=C[2]-.3: continue
            t=(z-C[2])/d[2]; q=(C+t*d-ctr)@Rp
            if abs(q[0])<h[0] and abs(q[1])<h[1] and (best is None or t<best): best=t
        return None if best is None else C+best*d
    def grid(s,z):
        k=round(z,1)
        if k in s.occ: return s.occ[k]
        P=[f[1] for f in s.F if f[0]=="p"]+[s.cams[:,:2].astype(np.float32)]; a=np.vstack(P); lo=a.min(0)-1.5; hi=a.max(0)+1.5; W=int((hi[0]-lo[0])/RES)+1; H=int((hi[1]-lo[1])/RES)+1
        def ras(B):
            g=np.zeros((H,W),np.uint8)
            for c,ctr,h,Rp in B:
                if ctr[2]+h[2]<z+.25 or ctr[2]-h[2]>z+1.: continue
                q=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float)*h[:2]; w=(Rp[:2,:2]@q.T).T+ctr[:2]; cv2.fillPoly(g,[np.round((w-lo)/RES).astype(np.int32)],1)
            return g>0
        wl=ras(s.Wl); so=ras(s.S)|wl; se=ras(s.SE)
        fr=np.zeros((H,W),np.uint8)
        for p in s.cams[np.abs(s.cams[:,2]-z-1.5)<.8][::5,:2]: cv2.circle(fr,tuple(np.round((p-lo)/RES).astype(int).tolist()),int(.3/RES),1,-1)
        fr=fr>0; k_=np.ones((2*int(RAD/RES)+1,)*2,bool); o1=BD(so,k_)&~fr; o2=(BD(so|se,k_))&~fr
        i1=EDT(o1,return_distances=False,return_indices=True); i2=EDT(o2,return_distances=False,return_indices=True); s.occ[k]=(lo,o1,i1,o2,i2,wl&~fr); return s.occ[k]
    def free(s,x,z,sit):
        """-> nearest free XY, or None if already free"""
        lo,o1,i1,o2,i2,wl=s.grid(z); o,i=(o1,i1) if sit else (o2,i2); c=np.round((x-lo)/RES).astype(int)
        if not(0<=c[1]<o.shape[0] and 0<=c[0]<o.shape[1]) or not o[c[1],c[0]]: return None
        return lo+RES*np.array([i[1][c[1],c[0]],i[0][c[1],c[0]]],float)
    def sight(s,C,x,z):
        """horizontal distance at which the line from the camera to x first enters a wall, or None"""
        lo,_,_,_,_,wl=s.grid(z); d=x-C[:2]; r=np.linalg.norm(d); t=np.arange(.3,max(r-.1,.31),RES); p=np.round((C[:2]+np.outer(t/max(r,.01),d)-lo)/RES).astype(int); ok=(p[:,0]>=0)&(p[:,1]>=0)&(p[:,0]<wl.shape[1])&(p[:,1]<wl.shape[0]); p=p[ok]; t=t[ok]; h=wl[p[:,1],p[:,0]]
        return float(t[h][0]) if h.any() else None
PS=None
def isback(c,h):
    """seat part that is an upright slab (chair back, sofa back/arm): a pelvis cannot be in it (Loc31 pq11 72-86 s sat in the chair back; seatlift used to raise it instead)"""
    return any(x in c for x in SEATS) and h[2]*2>=.3 and min(h[0],h[1])*2<=.24 and max(h[0],h[1])*2>=.25
def pushout(J):
    """shortest horizontal move that takes the torso and leg joints out of solid parts; seats handled by lift, seat backs: pelvis only"""
    d=np.zeros(3)
    for c,ctr,h,Rp in PS:
        if isback(c,h):
            q=(J[0]-ctr)@Rp
            if abs(q[0])<h[0]+.05 and abs(q[1])<h[1]+.05 and abs(q[2])<h[2]:
                ax=0 if h[0]<h[1] else 1; sg=np.sign(q[ax]) or 1
                # out to the seat side: the flat seat part next to this back (Loc31 pq11: shortest way out put him behind the chair)
                fl=[(np.linalg.norm(c2[:2]-ctr[:2]),c2) for c3,c2,h2,R2 in PS if any(x in c3 for x in SEATS) and not isback(c3,h2) and h2[2]*2<.3 and min(h2[0],h2[1])*2>=.2 and abs(c2[2]-ctr[2])<.6]
                if fl and min(fl,key=lambda x:x[0])[0]<.8: sg=np.sign(((min(fl,key=lambda x:x[0])[1]-ctr)@Rp)[ax]) or sg
                need=sg*(h[ax]+.07)-q[ax]
                v=np.zeros(3); v[ax]=need; w=Rp@v
                if np.linalg.norm(w)>np.linalg.norm(d): d=w
            continue
        if any(x in c for x in SEATS): continue
        q=(J[JT]-ctr)@Rp; ins=(abs(q)<h-SHR).all(1)
        if not ins.any(): continue
        best=None
        for j in np.nonzero(ins)[0]:
            for ax in (0,1):
                need=(h[ax]-SHR+.02-abs(q[j,ax]))*(np.sign(q[j,ax]) or 1)
                if best is None or abs(need)<abs(best[0]): best=(need,ax)
        v=np.zeros(3); v[best[1]]=best[0]; w=Rp@v
        if np.linalg.norm(w)>np.linalg.norm(d): d=w
    d[2]=0; return d[:2]
def seatlift(J):
    """pelvis sunk into a seat -> height to raise it to the seat top + 10 cm"""
    u=0.
    for c,ctr,h,Rp in PS:
        if not any(x in c for x in SEATS) or isback(c,h): continue
        q=(J[0]-ctr)@Rp; top=ctr[2]+h[2]
        if abs(q[0])<h[0]+.05 and abs(q[1])<h[1]+.05 and abs(q[2])<h[2]+.05 and top+.1-J[0,2]>.08: u=max(u,top+.1-J[0,2])
    return u
def ray(w,f,u,v):
    T=w.T[f]; d=T[:3,:3]@np.array([(u-w.K[0,2])/w.K[0,0],(v-w.K[1,2])/w.K[1,1],1.]); return T[:3,3],d/np.linalg.norm(d)
def info(C,x,sr,spp):
    d=x-C[:2]; r=np.linalg.norm(d)
    if r<1e-3: return np.eye(2)/sr**2
    d=d/r; n=np.array([-d[1],d[0]]); return np.outer(d,d)/sr**2+np.outer(n,n)/spp**2
def sig(r,dh,px): return r*r/(max(abs(dh),.05)*FX)*px+.05
def inside(w,u,v): return 4<u<w.W-4 and 4<v<w.H-4
def footev(Hs,w,f,kp,J,O):
    """-> list of (root xy, sigma, range, floor z) one per foot"""
    out=[]
    for (tk,ak,st,sa) in FOOT:
        cs=[(kp[i,0],kp[i,1]) for i in tk if kp[i,2]>=CF and inside(w,kp[i,0],kp[i,1])]
        if cs: u,v=np.mean(cs,axis=0); lift=.03; ref=O[[st,sa]].mean(0)
        elif kp[ak,2]>=CF and inside(w,kp[ak,0],kp[ak,1]): u,v=kp[ak,:2]; lift=.08; ref=O[sa]
        else: continue
        C,d=ray(w,f,u,v); Q=Hs.hit(C,d,lift)
        if Q is None or Hs.blocked(C,Q): continue
        r=np.linalg.norm(Q[:2]-C[:2])
        if r>9 or r<.25: continue
        out.append((Q[:2]-ref[:2],sig(r,C[2]-Q[2],6),r,Q[2]-lift))
    return out
def seatev(Hs,w,f,kp,J,xc):
    """pelvis on a seat -> (root xy, sigma, seat top) nearest to xc"""
    u,v=(kp[8,:2] if kp is not None and kp[8,2]>=.4 else L.pix(w,J[:1],f)[:2]); u,v=float(np.ravel(u)[0]),float(np.ravel(v)[0]); C,d=ray(w,f,u,v); best=None
    for c,ctr,h,Rp in Hs.SE:
        top=ctr[2]+h[2]; z=top+.1
        if abs(d[2])<.03 or (z-C[2])/d[2]<=0: continue
        Q=C+d*((z-C[2])/d[2]); q=(Q-ctr)@Rp
        if abs(q[0])<h[0]+.12 and abs(q[1])<h[1]+.12:
            e=np.linalg.norm(Q[:2]-xc)
            if e<1.5 and (best is None or e<best[0]): r=np.linalg.norm(Q[:2]-C[:2]); best=(e,Q[:2],sig(r,C[2]-z,8),top)
    return best
def planeev(w,f,kp,O,fz,lowf):
    """upper body: pelvis, neck, head rays at the pose height over the floor -> list of (root xy, sigma, range)"""
    out=[]
    for ki,j in ((8,0),(1,12),(0,15)):
        if kp[ki,2]<.4 or not inside(w,kp[ki,0],kp[ki,1]): continue
        z=fz+O[j,2]-lowf; C,d=ray(w,f,kp[ki,0],kp[ki,1])
        if abs(d[2])<.02 or (z-C[2])/d[2]<=0: continue
        Q=C+d*((z-C[2])/d[2]); r=np.linalg.norm(Q[:2]-C[:2])
        if r>9: continue
        out.append((Q[:2]-O[j,:2],sig(r,C[2]-z,10)+.1,r))
    return out
def solve(n,Ms,fixed):
    """Ms: list of (t,m,I). fixed: dict t->(m) strong pull. -> X n x 2"""
    X=np.zeros((n,2)); 
    for t,m,I in Ms: X[t]=m
    ts=sorted({m[0] for m in Ms}); X=np.c_[np.interp(np.arange(n),ts,[np.mean([m[1][0] for m in Ms if m[0]==t]) for t in ts]),np.interp(np.arange(n),ts,[np.mean([m[1][1] for m in Ms if m[0]==t]) for t in ts])] if n<1 else None
    Hd=np.zeros((n,2,2)); bb=np.zeros((n,2)); first=True; wv=np.ones(max(n-1,1)); X=np.zeros((n,2)); cap=np.zeros(max(n-1,1))
    D1=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format="csr") if n>1 else None
    D2=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format="csr") if n>2 else None
    for it in range(9):
        Hd[:]=1e-6*np.eye(2); bb[:]=0
        for t,m,I in Ms:
            w_=1.
            if not first: r=m-X[t]; mh=np.sqrt(max(r@I@r,1e-12)); w_=min(1.,HUB/mh)
            Hd[t]+=w_*I; bb[t]+=w_*(I@m)
        for t,m in fixed.items(): Hd[t]+=np.eye(2)/.03**2; bb[t]+=m/.03**2
        rows=np.repeat(np.arange(2*n),2); cols=(np.arange(2*n)//2*2)[:,None]+np.array([0,1]); Bm=sp.csr_matrix((Hd.reshape(-1),(rows,cols.reshape(-1))),shape=(2*n,2*n)); S=sp.csr_matrix((n,n))
        if n>1: S=S+D1.T@sp.diags(wv+cap)@D1
        if n>2: S=S+(D2.T@D2)/SA**2
        Aa=(Bm+sp.kron(S,sp.eye(2),format="csr")).tocsc(); X=sl.spsolve(Aa,bb.reshape(-1)).reshape(n,2); first=False
        if n>1:
            v=np.linalg.norm(np.diff(X,axis=0),axis=1); wv=KTV/np.maximum(v,.01); cap=np.where(v>VMAX,cap*2+4000,cap)
    return X

PK=((8,0,0.),(1,12,0.),(0,15,.05),(2,17,0.),(5,16,0.),(9,2,0.),(12,1,0.),(14,7,.04),(11,8,.04))   # openpose kp, smpl joint, extra sigma
PPX=float(os.environ.get("PL_PPX",8)); PSXY=float(os.environ.get("PL_PSXY",.25)); PSZS=float(os.environ.get("PL_PSZS",.04)); PSZF=float(os.environ.get("PL_PSZF",.15)); PV=float(os.environ.get("PL_PV",.02)); PA=float(os.environ.get("PL_PA",.003))
def nearseat(Hs,x):
    for c,ctr,h,Rp in Hs.SE:
        q=(np.array([x[0],x[1],ctr[2]])-ctr)@Rp
        if np.linalg.norm(np.maximum(np.abs(q[:2])-h[:2],0))<.5: return True
    return False
def photo(n,b0,have,R0,Jh,kps,cams,szs):
    """whole-run smooth correction D(t) of the root in 3D: head, neck, pelvis, shoulders, hips, ankle rays of the photo pull it, R0 is the prior (range, floor), D is smooth so nothing new jumps. -> R0+D, rows, median move"""
    rows=[]
    for q,g in enumerate(have):
        kp=kps[q]
        if kp is None: continue
        w,f=cams[q]; t_=g-b0
        for ki,j,ex in PK:
            if kp[ki,2]<.4 or not inside(w,kp[ki,0],kp[ki,1]): continue
            C,d=ray(w,f,kp[ki,0],kp[ki,1]); dep=max(float((R0[q]+Jh[q][j]-C)@d),.2); s_=dep*PPX/FX+.02+ex; rows.append((t_,C-Jh[q][j],np.eye(3)-np.outer(d,d),1/s_**2,s_))
    if len(rows)<3: return R0,0,0.
    H0=np.zeros((n,3)); hv=np.array(have)-b0; P0=np.zeros((n,3))
    for q,g in enumerate(have): H0[g-b0]=[1/PSXY**2,1/PSXY**2,1/szs[q]**2]
    H0+=1e-6
    for a in range(3): P0[:,a]=np.interp(np.arange(n),hv,R0[:,a])
    D1=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format="csr") if n>1 else sp.csr_matrix((0,n)); D2=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format="csr") if n>2 else sp.csr_matrix((0,n))
    S=(D1.T@D1)/PV**2+(D2.T@D2)/PA**2; D=np.zeros((n,3))
    rw=np.repeat(np.arange(3*n),3); cl=((np.arange(3*n)//3*3)[:,None]+np.array([0,1,2])).reshape(-1)
    for it in range(6):
        Hd=np.zeros((n,3,3)); bb=np.zeros((n,3))
        for t_,c,Pp,wg,s_ in rows:
            r=Pp@(P0[t_]+D[t_]-c); m=np.linalg.norm(r)/s_; wh=wg*min(1.,1.5/max(m,1e-6)) if it else wg
            Hd[t_]+=wh*Pp; bb[t_]+=wh*(Pp@(c-P0[t_]))
        Hd[:,0,0]+=H0[:,0]; Hd[:,1,1]+=H0[:,1]; Hd[:,2,2]+=H0[:,2]
        Bm=sp.csr_matrix((Hd.reshape(-1),(rw,cl)),shape=(3*n,3*n))
        D=sl.spsolve((Bm+sp.kron(S,sp.eye(3),format="csr")).tocsc(),bb.reshape(-1)).reshape(n,3)
    return P0[hv]+D[hv],len(rows),float(np.median(np.linalg.norm(D[hv],axis=1)))
for k in KEYS:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; GTs=collections.defaultdict(dict)
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
    PS=parts(S[Ws[0].a]); Hs=House(S[Ws[0].a],[w.T[:,:3,3] for w in Ws]); log=dict(house=dict(Hs.n),ids=[],low=[],moved=[])
    # detections per body
    KP={}
    for w in Ws:
        s=S[w.a]; D,Tk=M.dets(w.N); Hm={str(o["id"]):o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")}
        for i,o in Hm.items():
            g_=isgt(o)
            for f,J in o["poses"].items():
                f=int(f)
                if f<w.n: (GTs if g_ else TR)[i][w.a*FPS+f]=np.array(J,float)
                if not g_: OB[(w.a,i)]=o
        for f in range(w.n):
            B={i:np.array(o["poses"][str(f)],float)[:24] for i,o in Hm.items() if str(f) in o["poses"]}
            for i,(d,e) in M.assign(w.K,w.T[f],B,D.get(f,[])).items(): KP[(i,w.a*FPS+f)]=d["kp"]
    if GTTEST:
        E=collections.defaultdict(list)
        for i,t in GTs.items():
            for g,J in t.items():
                if (i,g) not in KP: continue
                w,f=wf[g]; J=J[:24]; O=J-J[0]; kp=KP[(i,g)]; low=O[[7,8,10,11],2].min(); fe=footev(Hs,w,f,kp,J,O); C=w.T[f][:3,3]; ex=J[0,:2]
                if fe: e=min(fe,key=lambda q:q[2]); E["foot"].append((np.linalg.norm(e[0]-ex),e[2],e[1]))
                fz=Hs.surf(J[0,0],J[0,1],J[0,2])
                if fz is not None:
                    for q in planeev(w,f,kp,O,fz,low): E["plane"].append((np.linalg.norm(q[0]-ex),q[2],q[1]))
                E["net"].append((0,0,0))
        for a,b in E.items():
            b=np.array(b); print(k,a,len(b),"err m pct 25/50/75/90",np.round(np.percentile(b[:,0],[25,50,75,90]),2).tolist(),"range med",round(float(np.median(b[:,1])),2),"sigma med",round(float(np.median(b[:,2])),2),flush=True)
        continue
    chains={}
    for i,t in TR.items():
        gs=sorted(t); R=[]
        for g in gs:
            if R and g-R[-1][-1]<=GAP: R[-1].append(g)
            else: R.append([g])
        # fixed height
        ch=np.array([chain(t[g][:24]) for g in gs]); c0=float(np.median(ch)); hs=[]
        for g in gs:
            if (i,g) not in KP: continue
            w,f=wf[g]; J=t[g][:24]; kp=KP[(i,g)]
            if not(upright(J) and straight(J)) or kp[0,2]<.5 or not inside(w,kp[0,0],kp[0,1]): continue
            fe=footev(Hs,w,f,kp,J,J-J[0])
            if not fe: continue
            e=min(fe,key=lambda q:q[2]); C,d=ray(w,f,kp[0,0],kp[0,1]); hz=C[2]+e[2]*d[2]/max(np.linalg.norm(d[:2]),.05)-e[3]; O=J-J[0]; ph=O[15,2]-O[[7,8,10,11],2].min()
            if ph>.5: hs.append(chain(J)*hz/ph)
        Hc=float(np.median(hs)) if len(hs)>=20 else c0; Hc=float(np.clip(Hc,.82*c0,1.2*c0)); Hc=c0 if os.environ.get("KEEPH") else Hc; chains[i]=(c0,Hc,len(hs)); ent=dict(id=i,n=len(gs),chain0=round(c0,3),chain=round(Hc,3),nh=len(hs),ev=collections.Counter()); lowf=0
        for r in R:
            n=r[-1]-r[0]+1; b0=r[0]; Ms=[]; EV={}; ST={}; Xc={}; Jn={}
            for g in r:
                w,f=wf[g]; J=t[g]; J24=J[:24]; sc=Hc/max(chain(J24),.3); O=(J-J[0])*sc; O24=O[:24]; Jn[g]=O; Xc[g]=J[0,:2].copy()
            # two passes: second uses depth ratio learnt from evidence for frames without any, and the solved XY to look up seats/floors
            X=np.array([Xc[g] if g in Xc else [np.nan]*2 for g in range(b0,b0+n)]); ok=~np.isnan(X[:,0]); X[~ok]=np.c_[np.interp(np.nonzero(~ok)[0],np.nonzero(ok)[0],X[ok,0]),np.interp(np.nonzero(~ok)[0],np.nonzero(ok)[0],X[ok,1])]
            rho=np.ones(n); sit=np.zeros(n,bool); seatz={}; CZ=np.array([wf[min(max(b0+q,r[0]),r[-1])][0].T[wf[min(max(b0+q,r[0]),r[-1])][1]][2,3] if b0+q in wf else np.nan for q in range(n)]); CZ=np.where(np.isnan(CZ),np.nanmedian(CZ),CZ); ZQ=CZ-.6
            for ps in range(3):
                Ms=[]; hasev=np.zeros(n,bool); evn=collections.Counter(); seatz={}; hz={}
                for g in r:
                    w,f=wf[g]; t_=g-b0; J=t[g][:24]; O=Jn[g][:24]; kp=KP.get((i,g)); C=w.T[f][:3,3]; xc=X[t_]; lowo=O[[7,8,10,11],2].min(); pi=level(J) and upright(J); lie=not upright(J) and abs((J[12]-J[0])[2])<.35*np.linalg.norm(J[12]-J[0])
                    pr=C[:2]+rho[t_]*(Xc[g]-C[:2]); rr=np.linalg.norm(pr-C[:2]); e=False
                    if kp is not None and kp[8,2]>=.4:
                        Cr,d=ray(w,f,kp[8,0],kp[8,1]); dh=d[:2]/max(np.linalg.norm(d[:2]),1e-3); pr=C[:2]+dh*max(.2,(pr-C[:2])@dh)
                    Ms.append((t_,pr,info(C,pr,max(.2*rr,.3),.04+.012*rr))); fe=footev(Hs,w,f,kp,J,O) if kp is not None else []
                    se=seatev(Hs,w,f,kp,J,xc) if pi else None
                    if se is not None and (not straight(J)): 
                        seatz[t_]=se[3]; Ms.append((t_,se[1],info(C,se[1],se[2],.05+.012*rr))); e=True; evn["seat"]+=1
                    if fe:
                        q=min(fe,key=lambda q:q[2]); Ms.append((t_,q[0],info(C,q[0],q[1],.05+.012*q[2]))); e=True; evn["foot"]+=1; hz[t_]=q[3]
                    elif kp is not None and t_ not in seatz and not lie:
                        fz=Hs.surf(xc[0],xc[1],ZQ[t_])
                        if fz is not None:
                            pe=planeev(w,f,kp,O,fz,lowo)
                            for q in pe: Ms.append((t_,q[0],info(C,q[0],q[1],.08+.012*q[2])))
                            if pe and min(q[1] for q in pe)<.6: e=True; evn["plane"]+=1
                    hasev[t_]=e
                fixed={}
                for cc in range(3):
                    X=solve(n,Ms,fixed); sit=np.zeros(n,bool); idx=sorted(seatz); sit[idx]=True; sit=MF(sit.astype(np.uint8),size=15,mode="nearest")>0; nf=0
                    for g in r:
                        w,f=wf[g]; t_=g-b0; C=w.T[f][:3,3]; fz=Hs.surf(X[t_,0],X[t_,1],ZQ[t_])
                        if fz is None: continue
                        q=Hs.free(X[t_],fz,sit[t_] or (b0+t_ in t and not straight(t[b0+t_][:24]))); hd_=None
                        if (i,g) in KP and q is None:
                            hd=Hs.sight(C,X[t_],fz)
                            if hd is not None: hd_=hd; dd=X[t_]-C[:2]; q=C[:2]+dd/np.linalg.norm(dd)*max(.3,hd-.25)
                        if q is not None: fixed[t_]=q; nf+=1; ent["nsight"]=ent.get("nsight",0)+int(hd_ is not None)
                    if not nf: break
                if hz:
                    q_=sorted(hz); ZQ=np.interp(np.arange(n),q_,MF(np.array([hz[x] for x in q_]),size=min(15,len(q_)|1),mode="nearest"))+.1
                ee=np.nonzero(hasev)[0]
                if len(ee):
                    lr=[]
                    for t_ in ee:
                        g=b0+t_
                        if g not in Xc: lr.append(0); continue
                        C=wf[g][0].T[wf[g][1]][:3,3]; a=np.linalg.norm(X[t_]-C[:2]); b=np.linalg.norm(Xc[g]-C[:2]); lr.append(np.log(max(a,.2)/max(b,.2)))
                    lr=G(MF(np.array(lr),size=min(31,len(lr)|1),mode="nearest"),5,mode="nearest"); rho=np.exp(np.interp(np.arange(n),ee,lr))
            ent["ev"].update(evn); ent["fixed"]=ent.get("fixed",0)+len(fixed)
            # z and write
            B=np.full(n,np.nan); Of=np.zeros(n)
            for g in r:
                t_=g-b0; J=t[g][:24]; O=Jn[g][:24]; lie=not upright(J) and abs((J[12]-J[0])[2])<.35*np.linalg.norm(J[12]-J[0]); fz=Hs.surf(X[t_,0],X[t_,1],ZQ[t_]); lowo=O[[7,8,10,11],2].min()
                if sit[t_]:
                    Of[t_]=.1
                    if t_ in seatz: B[t_]=seatz[t_]
                elif lie or fz is None: B[t_]=J[0,2]; Of[t_]=0
                else: B[t_]=fz; Of[t_]=.02-lowo
            have=[b0+q for q in range(n) if b0+q in t]; hi=np.array(have)-b0; Bh=B[hi]; bad=np.isnan(Bh)
            if bad.all(): Bh=np.array([t[g][0,2] for g in have]); Of[hi]=0
            elif bad.any(): Bh[bad]=np.interp(np.nonzero(bad)[0],np.nonzero(~bad)[0],Bh[~bad])
            Oh=Of[hi]
            if len(Bh)>=5: zz=G(MF(Bh,size=min(31,len(Bh)|1),mode="nearest"),4,mode="nearest")+G(Oh,1.5,mode="nearest")
            else: zz=Bh+Oh
            Xh=X[hi].copy(); Jh=[Jn[g][:24] for g in have]
            for it_ in range(3):
                pu=np.array([pushout(Jh[q]+np.array([Xh[q,0],Xh[q,1],zz[q]])) for q in range(len(have))]); lf=np.array([seatlift(Jh[q]+np.array([Xh[q,0],Xh[q,1],zz[q]])) for q in range(len(have))])
                if not (np.abs(pu).sum() or lf.sum()): break
                ent["pushed"]=ent.get("pushed",0)+int((np.abs(pu).sum(1)>0).sum()); ent["lifted"]=ent.get("lifted",0)+int((lf>0).sum())
                m_=np.linalg.norm(pu,axis=1); pu=pu*np.minimum(1,.4/np.maximum(m_,1e-6))[:,None]
                if len(have)>=7: pu=np.c_[MF(pu[:,0],size=5,mode="nearest"),MF(pu[:,1],size=5,mode="nearest")]; pu=G(pu*1.2,2,axis=0,mode="nearest"); lf=G(MF(np.minimum(lf,.5),size=5,mode="nearest"),3,mode="nearest")
                Xh=Xh+pu; zz=zz+lf
            if os.environ.get("PL_PH","1")=="1":
                R0=np.c_[Xh,zz]; szs=np.array([PSZS if (g-b0) in hz and not sit[g-b0] else (PSZF if nearseat(Hs,R0[q,:2]) else PSZS) for q,g in enumerate(have)]); Rn,nr,md=photo(n,b0,have,R0,Jh,[KP.get((i,g)) for g in have],[wf[g] for g in have],szs); Xq=Xh.copy(); zq=zz.copy(); Xh=Rn[:,:2].copy(); zz=Rn[:,2].copy(); ent["ph"]=ent.get("ph",0)+nr; ent["phmove"]=max(ent.get("phmove",0),round(md,3))
                if os.environ.get("PL_DBG")==i:
                    gf=int(os.environ.get("PL_DBGF",48))
                    for q,g in enumerate(have):
                        if abs(g-gf)<=6 and g%3==0:
                            kq=KP.get((i,g)); print("DBG",g,"run",b0,n,"R0",np.round(np.r_[Xq[q],zq[q]],2),"Rn",np.round(Rn[q],2),"sz",szs[q],"sc",round(Hc/max(chain(t[g][:24]),.3),3),"kpn",None if kq is None else int((kq[[p_[0] for p_ in PK],2]>=.4).sum()),flush=True)
                for it_ in range(3):
                    pu=np.array([pushout(Jh[q]+np.array([Xh[q,0],Xh[q,1],zz[q]])) for q in range(len(have))])
                    if not np.abs(pu).sum(): break
                    ent["pushed2"]=ent.get("pushed2",0)+int((np.abs(pu).sum(1)>0).sum()); m_=np.linalg.norm(pu,axis=1); pu=pu*np.minimum(1,.4/np.maximum(m_,1e-6))[:,None]
                    if len(have)>=7: pu=np.c_[MF(pu[:,0],size=5,mode="nearest"),MF(pu[:,1],size=5,mode="nearest")]; pu=G(pu*1.2,2,axis=0,mode="nearest")
                    Xh=Xh+pu
                dz=np.zeros(len(have))
                for q,g in enumerate(have):
                    if sit[g-b0]: continue
                    w,f=wf[g]
                    if np.linalg.norm(Xh[q]-w.T[f][:2,3])<1.2: continue
                    fq=Hs.surf(Xh[q,0],Xh[q,1],ZQ[g-b0])
                    if fq is None: continue
                    gp=zz[q]+Jh[q][[7,8,10,11],2].min()-fq; dz[q]=.06-gp if gp>.06 else (-.04-gp if gp<-.04 else 0.)
                    if dz[q]<0 and np.abs(pushout(Jh[q]+np.array([Xh[q,0],Xh[q,1],zz[q]+dz[q]]))).sum()>0 and not np.abs(pushout(Jh[q]+np.array([Xh[q,0],Xh[q,1],zz[q]]))).sum(): dz[q]=0.
                if len(have)>=7: dz=G(MF(dz,size=7,mode="nearest"),3,mode="nearest")
                zz=zz+dz; ent["zfix"]=ent.get("zfix",0)+int((np.abs(dz)>.01).sum())
                for it_ in range(3):
                    pu=np.array([pushout(Jh[q]+np.array([Xh[q,0],Xh[q,1],zz[q]])) for q in range(len(have))])
                    if not np.abs(pu).sum(): break
                    m_=np.linalg.norm(pu,axis=1); pu=pu*np.minimum(1,.4/np.maximum(m_,1e-6))[:,None]
                    if len(have)>=7: pu=np.c_[MF(pu[:,0],size=5,mode="nearest"),MF(pu[:,1],size=5,mode="nearest")]; pu=G(pu*1.2,2,axis=0,mode="nearest")
                    Xh=Xh+pu
            X[hi]=Xh
            dm=[]
            for g,z_ in zip(have,zz):
                t_=g-b0; Jq=Jn[g]+np.array([X[t_,0],X[t_,1],z_]); w,f=wf[g]; dm.append(np.linalg.norm(X[t_]-t[g][0,:2])); o=OB[(w.a,i)]
                o["poses"][str(f)]=np.round(Jq,4).tolist(); zc=Jq[:24,2]
                for b in o["boxes"]:
                    if int(b["frame"])==f: b["center"]=[round(float(Jq[0,0]),4),round(float(Jq[0,1]),4),round(float((zc.min()+zc.max())/2),4)]; b["size"]=[.5,.5,round(float(np.ptp(zc)),4)]
            log["moved"].append((i,round(b0/FPS,2),round((b0+n)/FPS,2),round(float(np.median(dm)),2),round(float(np.max(dm)),2)))
            lo=[q for q in range(n) if not hasev[q] and b0+q in t]
            for q in np.split(np.array(lo),np.nonzero(np.diff(lo)>2)[0]+1) if len(lo) else []:
                if len(q)>=LOWN:
                    log["low"].append(dict(id=i,t0=round((b0+q[0])/FPS,2),t1=round((b0+q[-1])/FPS,2),n=len(q))); lowf+=len(q)
                    for w in Ws:
                        o=OB.get((w.a,i))
                        if o is not None and w.a<(b0+q[-1])/FPS and (b0+q[0])/FPS<w.b: o.setdefault("low_conf",[]); o["low_conf"]=(o["low_conf"] or [])+[[(b0+q[0])/FPS,(b0+q[-1])/FPS]]
        ent["low"]=lowf; ent["ev"]=dict(ent["ev"]); log["ids"].append(ent)
    # recheck against the photo: frames with no detection whose body, where it is in the picture, has no person mask under it, 4 frames or more in a row -> nothing is there, they go
    log["nomask"]=[]
    for i in TR:
        gs=[]
        for g in sorted(TR[i]):
            w,f=wf[g]; o=OB.get((w.a,i))
            if o is None or str(f) not in o["poses"] or (i,g) in KP or not L.sam(w,k): continue
            Jq=np.array(o["poses"][str(f)],float)[:24]; u,v,ok=L.pix(w,L.body(Jq),f)
            if ok.sum()<8: continue
            if float(L.mask(w,f)[v[ok].astype(int),u[ok].astype(int)].mean())<.25: gs.append(g)
        for q in (np.split(np.array(gs),np.nonzero(np.diff(gs)>1)[0]+1) if gs else []):
            if len(q)<4: continue
            if len(q)<=15 and any((i,q[0]-x) in KP for x in range(1,6)) and any((i,q[-1]+x) in KP for x in range(1,6)): continue
            for g in q:
                w,f=wf[g]; o=OB[(w.a,i)]; o["poses"].pop(str(f),None); o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]
            log["nomask"].append(dict(id=i,t0=round(q[0]/FPS,2),t1=round(q[-1]/FPS,2),n=len(q)))
    for w in Ws:
        s_=S[w.a]; s_["objects"]=[o for o in s_["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s_,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/place/{k}.json","w")); ev=collections.Counter()
    for e in log["ids"]: ev.update(e["ev"])
    print(k,"house",dict(Hs.n),"ids",len(log["ids"]),"ev",dict(ev),"frames",sum(e["n"] for e in log["ids"]),"low",sum(e["low"] for e in log["ids"]),"fixed",sum(e.get("fixed",0) for e in log["ids"]),"nomask",sum(x["n"] for x in log["nomask"]),"move med",round(float(np.median([m[3] for m in log["moved"]])),2) if log["moved"] else 0,flush=True)
