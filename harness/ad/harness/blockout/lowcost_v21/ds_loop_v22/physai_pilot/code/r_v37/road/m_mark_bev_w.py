#!/usr/bin/env python3
"""m_mark_bev.py --key --in --bev BEV.npz --out (candidate). n34344 missing dashed line; n7d224 double solid line missing and white blocks; n29b5a arc too thick.
Evidence: bev.py accumulates real-camera projections onto the road surface into a 0.1 m bright-line map (hit rate >= MB_R, observations >= MB_OBS).
1 Infill: linear blobs on the road with evidence and outside existing markings by MB_NEAR, add 0.15 m wide markings along the measured centerline, +3 cm above the road surface.
2 Wide-marking correction: only touch markings with average width >= MB_WIDE. Delete large blobs that are clear (observation coverage >= .6) and have almost no evidence; replace ones whose evidence is clearly narrower with the evidence shape. Never delete thin lines (lesson from m_mark_keep2).
Does not read gold and does not use segment names. Do not infill snow-covered road surfaces (bright-line fraction too high).
R_v37 road copy (_w): determine snow from dataset labels - segments whose labels (weather/road_surface/snow_falling) do not contain snow must not be classified as snow; segments whose labels contain snow are still classified using the bright-line fraction."""
import argparse,json,os
import numpy as np,cv2
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--bev",required=True); a.add_argument("--out",required=True); x=a.parse_args()
E_=lambda k,d:float(os.environ.get(k,d)); RT=E_("MB_R",.5); OB=E_("MB_OBS",3); NEAR=E_("MB_NEAR",.35); WIDE=E_("MB_WIDE",.45); LIFT=.03; HW=.075; SNOW=E_("MB_SNOW",.12); LBF=os.environ.get("MB_LABELS") or os.environ.get("PV_PAI_LABELS") or (os.environ["V2B_PROJ"] + '/data/physicalai_av/_meta/labels_all.csv'); MINL=E_("MB_MINL",1.2); EDGE=E_("MB_EDGE",.3)
def _lab(key):
    k=key[7:]; k=k[1:] if k.startswith("n") else k
    try:
        for ln in open(LBF):
            if ln.startswith(k): c=ln.split(","); return ",".join([c[1],c[2],c[12]]).lower()
    except Exception: pass
    return None
LAB=_lab(x.key); SNOWLAB=(LAB is None) or ("snow" in LAB.split(",")[0]+LAB.split(",")[1]) or (LAB.split(",")[2]=="true")
S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); Kn=x.key[7:13]; B=np.load(x.bev); lo=B["lo"]; hit=B["hit"].astype(np.float32); obs=B["obs"].astype(np.float32); H,W=hit.shape; R=.1
def done(**k): print("MARK_BEV",Kn,k); json.dump(S,open(x.out+"/scene.json","w")); raise SystemExit
toi=lambda p:np.round((np.asarray(p,float)[:,:2]-lo)/R).astype(np.int32)
rm=np.zeros((H,W),np.uint8); RV=[]
for o in S["objects"]:
    if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
        q=np.asarray(o["poly"],float); cv2.fillPoly(rm,[toi(q)],1); RV.append(q[:,:3])
if not RV: done(why="noroad")
RV=np.vstack(RV); T=cKDTree(RV[:,:2]); rm=cv2.morphologyEx(rm,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
er=int(round(EDGE/R)); rin=cv2.erode(rm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*er+1,2*er+1)))
seen=(obs>=OB); M=(seen&(hit>=RT*obs)&(hit>=OB)).astype(np.uint8)
frac=float((M&rin).sum())/max(1,float((seen&(rin>0)).sum()))
if not SNOWLAB: SNOW=9.0
marks=[o for o in S["objects"] if o.get("category")=="marking" and o.get("poly") and len(o["poly"])>=3]
wide=[]; ex=np.zeros((H,W),np.uint8); keepobjs=[]
for o in marks:
    q=np.asarray(o["poly"],float); g=Polygon(q[:,:2]); g=g if g.is_valid else g.buffer(0); w=2*g.area/max(g.length,1e-6)
    if (g.area>=.8 and w>=WIDE) or (g.area>=.3 and w>=.2 and g.length<14): wide.append((o,q,g,w))
    cv2.fillPoly(ex,[toi(q)],1)
# 2 Wide markings
rem=rep=0; add=[]; dropid=set(); cz=lambda c:(lambda d,i:((1/np.maximum(d,.2))*RV[i,2]).sum(1)/(1/np.maximum(d,.2)).sum(1))(*T.query(c,k=4))
def polyobj(c,oid,src,base=None):
    z=cz(c)+LIFT; o=dict(base) if base else dict(category="marking",kind="stuff",thickness=.02)
    o.update(id=oid,poly=[[round(float(u),3),round(float(v),3),round(float(t),4)] for (u,v),t in zip(c,z)],provenance=dict(module="m_mark_bev",src=src)); return o
TJ=cKDTree(np.array([np.asarray(f["c2w"],float)[:2,3] for f in S["frames"]])); Md=cv2.dilate(M,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
if frac<=SNOW:
  for o,q,g,w in wide:
    pm=np.zeros((H,W),np.uint8); cv2.fillPoly(pm,[toi(q)],1); cells=pm>0; n=int(cells.sum()); s=int((cells&seen).sum())
    if n==0 or s/n<.6: continue
    e=float((cells&(M>0)).sum())/s; e2=float((cells&(Md>0)).sum())/s
    if e2<.03 and s/n>=.8 and frac>=.015 and float(TJ.query(q[:,:2])[0].min())<9: dropid.add(o.get("id")); rem+=1; ex[cells]=0; continue
    if e<.45 and w>=WIDE:
        ev=cv2.dilate(((M>0)&cells).astype(np.uint8),np.ones((3,3),np.uint8))&pm
        cs,_=cv2.findContours(ev,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); j=0
        for c in cs:
            if cv2.contourArea(c)<10: continue
            c=cv2.approxPolyDP(c,1.2,True)[:,0,:].astype(float)
            if len(c)<3: continue
            add.append(polyobj(c*R+lo,f'{o.get("id")}_b{j}',"wide",o)); j+=1
        dropid.add(o.get("id")); rep+=1
# 1 Infill
nadd=0;Ladd=0.
if frac<=SNOW:
    k=int(round(NEAR/R)); exd=cv2.dilate(ex,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)))
    C=M&rin&(1-exd); C=cv2.morphologyEx(C,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(C,connectivity=8)
    for i in range(1,n):
        if st[i,4]<10: continue
        x0,y0,w,h=st[i,:4]; yy,xx=np.nonzero(lab[y0:y0+h,x0:x0+w]==i); P=np.c_[xx+x0,yy+y0]*R+lo; c=P.mean(0); u,s,vt=np.linalg.svd(P-c,full_matrices=False); ax=vt[0]; t=(P-c)@ax; nrm=(P-c)@vt[1]; L=float(t.max()-t.min()); wid=float(st[i,4])*R*R/max(L,.1)
        if L<MINL or wid>.7 or L/max(wid,.1)<3: continue
        bins=np.arange(t.min(),t.max()+.75,.75); ct=[];cn=[]
        for b0,b1 in zip(bins[:-1],bins[1:]):
            m=(t>=b0)&(t<b1)
            if m.any(): ct.append((b0+b1)/2); cn.append(float(np.median(nrm[m])))
        if len(ct)<2: ct=[t.min(),t.max()]; cn=[0,0]
        ct[0]=float(t.min()); ct[-1]=float(t.max()); Cn=c+np.outer(ct,ax)+np.outer(cn,vt[1]); nv=np.array([-ax[1],ax[0]]); ring=np.vstack([Cn+nv*HW,(Cn-nv*HW)[::-1]])
        add.append(polyobj(ring,f"mb_add_{nadd:04d}","fill")); nadd+=1; Ladd+=L
S["objects"]=[o for o in S["objects"] if not(o.get("category")=="marking" and o.get("id") in dropid)]+add
done(frac=round(frac,3),snow=frac>SNOW,lab=LAB,wide=len(wide),rem=rem,rep=rep,add=nadd,Ladd=round(Ladd,1))
