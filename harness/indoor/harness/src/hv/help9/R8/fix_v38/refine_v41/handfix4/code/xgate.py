"""handfix4 xgate.py: bad-case barrier for method A.
An A hand/forearm frame is dropped when BOTH
 (a) no support: no SAM 'hand'/'gloved hand' det (score>=SC) with box centre within R_SUP px of the projected hand centre in frames j-2..j+2,
     and skin-colour fraction (YCrCb 133-173 / 77-127) in an r=SK_R disc around it < SK_F;
 (b) plane: the camera ray through the projected hand centre first hits a scene surface (non-human boxes of that frame + floor/ceiling polys)
     whose face is horizontal (|n.z|>=0.8) and whose hit distance <= hand distance + D_MARG (the surface is at/in front of the hand,
     i.e. the arm would be drawn lying on / into a table, counter, shelf or floor), OR the first hit is a support-furniture category
     (SUPCAT: table/counter/shelf/fridge/cabinet/bed...) at/in front of the hand (hand drawn inside furniture).
 v5: a hand det whose box reaches the bottom image edge is always the wearer's candidate (never excluded as other-person; Loc24 glove).
 v4: other-person boxes grown by 10% width each side and 20% height downward (their hands reach just past the box: Loc10 f141).
 v3: skin support = skin fraction in the r=SK_R disc minus the fraction in the 1.5-2.5 SK_R ring >= SK_D (wood tables read as skin; Loc10 f141);
     sofa/chair/stool added to SUPCAT.
 v2: SAM hand dets / skin pixels inside an OTHER person's SAM 'person' box (score>=.5, box not touching the bottom image edge -- boxes on the
     bottom edge are the wearer's own arm) do not count as support (Loc10: the woman's hands across the table supported the wearer's arm).
gate(scene, j, K, c2w, hc_world, sam_by_frame, img) -> (drop, info)"""
import numpy as np, cv2
SUPCAT={"table","desk","counter","kitchen_island","shelf","refrigerator","appliance","cabinet","dresser","nightstand","floor","rug","mat","bed","crib","sink","stove","oven","tray","coffee_table","dining_table","bench","sofa","chair","stool","ottoman","couch"}
SC=0.25; R_SUP=80.; SK_R=40; SK_F=0.25; SK_D=0.15; D_MARG=0.25; HORIZ=0.8
def prep(s):
    st=[]; dy={}; polys=[]
    for o in s["objects"]:
        c=str(o.get("category","")); i=str(o.get("id",""))
        if o.get("kind")=="human" or c.startswith("human") or c=="person" or i.startswith("wearer_"): continue
        if "poly" in o:
            P=np.array(o["poly"],float)
            if np.ptp(P[:,2])<1e-3: polys.append((c,P,float(o.get("thickness",0))))
            continue
        for b in o.get("boxes",[]):
            t=(c,np.array(b["center"],float),np.array(b["size"],float)/2,np.array(b["R"],float))
            if b.get("frame",-1)==-1: st.append(t)
            else: dy.setdefault(b["frame"],[]).append(t)
    return dict(st=st,dy=dy,polys=polys)
def pip(x,y,P):
    n=len(P); ins=False; j=n-1
    for i in range(n):
        if (P[i,1]>y)!=(P[j,1]>y) and x<(P[j,0]-P[i,0])*(y-P[i,1])/(P[j,1]-P[i,1]+1e-12)+P[i,0]: ins=not ins
        j=i
    return ins
def raycast(G,j,o,d):
    best=(np.inf,None,None)
    for c,C,h,R in G["st"]+G["dy"].get(j,[]):
        lo=R.T@(o-C); ld=R.T@d; t0,t1=-np.inf,np.inf; ax=-1
        for k in range(3):
            if abs(ld[k])<1e-9:
                if abs(lo[k])>h[k]: t0=np.inf; break
                continue
            a=(-h[k]-lo[k])/ld[k]; b=(h[k]-lo[k])/ld[k]
            if a>b: a,b=b,a
            if a>t0: t0=a; ax=k
            t1=min(t1,b)
        if t0<=t1 and t0>0.05 and t0<best[0] and ax>=0: best=(t0,c,R[:,ax])
    for c,P,th in G["polys"]:
        z=P[0,2]
        if abs(d[2])<1e-9: continue
        t=(z-o[2])/d[2]
        if 0.05<t<best[0]:
            q=o+t*d
            if pip(q[0],q[1],P): best=(t,c,np.array([0,0,1.]))
    return best
def gate(G,j,K,c2w,hc,DET,img,W,H,PER=None):
    o=c2w[:3,3]; v=hc-o; dist=float(np.linalg.norm(v)); d=v/dist
    p=c2w[:3,:3].T@v; uv=np.array([K[0,0]*p[0]/p[2]+K[0,2],K[1,1]*p[1]/p[2]+K[1,2]])
    PER={jj:[[b[0]-.1*(b[2]-b[0]),b[1],b[2]+.1*(b[2]-b[0]),b[3]+.2*(b[3]-b[1]),b[3]] for b in L] for jj,L in (PER or {}).items()}
    oth=lambda jj,q:q[2]<H-8 and any(b[0]<=q[0]<=b[2] and b[1]<=q[1]<=b[3] for b in PER.get(jj,[]) if b[4]<H-8)
    sup=sum(1 for jj in range(j-2,j+3) for q in DET.get(jj,[]) if np.linalg.norm(q[:2]-uv)<R_SUP and not oth(jj,q))
    sk=0.; skr=0.
    if img is not None:
        sx=img.shape[1]/W; sy=img.shape[0]/H; u,v_=int(uv[0]*sx),int(uv[1]*sy); r=int(SK_R*sx); R2=int(2.5*r)
        x0,x1,y0,y1=max(0,u-R2),min(img.shape[1],u+R2+1),max(0,v_-R2),min(img.shape[0],v_+R2+1)
        if x1>x0 and y1>y0:
            Y=cv2.cvtColor(img[y0:y1,x0:x1],cv2.COLOR_BGR2YCrCb); yy,xx=np.mgrid[y0:y1,x0:x1]; rr=(xx-u)**2+(yy-v_)**2
            ok=np.ones(rr.shape,bool)
            for b in PER.get(j,[]):
                if b[4]<H-8: ok&=~((xx>=b[0]*sx)&(xx<=b[2]*sx)&(yy>=b[1]*sy)&(yy<=b[3]*sy))
            m=(rr<=r*r)&ok; ring=(rr>=(1.5*r)**2)&(rr<=R2*R2)&ok
            s=(Y[...,1]>=133)&(Y[...,1]<=173)&(Y[...,2]>=77)&(Y[...,2]<=127)&(Y[...,0]>=40)
            sk=float(s[m].mean()) if m.any() else 0.; skr=float(s[ring].mean()) if ring.any() else 0.
    t,c,n=raycast(G,j,o,d)
    plane= c is not None and t<=dist+D_MARG and (abs(float(n[2]))>=HORIZ or c in SUPCAT)
    support= sup>0 or (sk>=SK_F and sk-skr>=SK_D)
    return (plane and not support), dict(uv=uv.round(1).tolist(),dist=round(dist,3),sup=sup,skin=round(sk,3),skin_ring=round(skr,3),hit=c,hit_t=None if c is None else round(float(t),3),plane=bool(plane))
