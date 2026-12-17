#!/usr/bin/env python3
# r2/zf_detect.py SCENE [KEY] [--frame F] (read-only): find face pairs where two faces overlap on the same plane (z-fighting, flickers into noise/zebra stripes when rendered).
#  face sources: 6 faces of all box parts; vertical side faces of poly cylinders (building/canopy, etc.). Only same orientation (normal angle <2.5 deg), plane distance < TOL(0.03 m), in-plane overlap >= MINA(0.5 m^2).
#  --frame F: list only face pairs within 80 m in front of camera in frame F and in view. Output one json line: total pairs, counts by category pair, first 20 pairs.
import json, sys, math, numpy as np, collections
from shapely.geometry import Polygon, box as sbox
TOL=0.03; MINA=0.5
def faces_of(S):
    F=[]
    for oi,o in enumerate(S['objects']):
        cat=o.get('category')
        if cat in ('terrain','road','marking','crosswalk','sidewalk','curb'): continue
        for pi,p in enumerate(o.get('parts') or []):
            if p.get('shape')!='box' or p.get('center') is None: continue
            c=np.asarray(p['center'],float); s=np.asarray(p['size'],float)/2; R=np.asarray(p.get('R') or np.eye(3),float)
            for ax in range(3):
                for sg in (-1,1):
                    n=R[:,ax]*sg; u=R[:,(ax+1)%3]; v=R[:,(ax+2)%3]; F.append((oi,pi,cat,c+n*s[ax],n/np.linalg.norm(n),u,v,s[(ax+1)%3],s[(ax+2)%3]))
        if o.get('poly') and cat not in ('terrain',):
            P=np.asarray(o['poly'],float)
            if P.shape[1]<3: continue
            ztop=P[:,2].max(); th=o.get('thickness'); h=o.get('height')
            if cat=='building' and h: z0,z1=P[:,2].min(),P[:,2].min()+h
            elif th: z0,z1=ztop-th,ztop
            else: continue
            if z1-z0<0.3: continue
            ar=Polygon(P[:,:2]).exterior.is_ccw if len(P)>=3 else True
            for i in range(len(P)):
                a=P[i,:2]; b=P[(i+1)%len(P),:2]; L=np.linalg.norm(b-a)
                if L<0.5: continue
                t=np.r_[(b-a)/L,0]; n=np.array([t[1],-t[0],0]) * (1 if ar else -1)
                c=np.r_[(a+b)/2,(z0+z1)/2]; F.append((oi,-1-i,cat,c,n,t,np.array([0,0,1.]),L/2,(z1-z0)/2))
    return F
def pairs(F):
    N=np.array([f[4] for f in F]); C=np.array([f[3] for f in F]); out=[]
    ext=np.array([max(f[7],f[8]) for f in F])
    for i in range(len(F)):
        j=np.arange(i+1,len(F)); fi=F[i]
        m=(N[j]@N[i]>0.999)&(np.abs((C[j]-C[i])@N[i])<TOL)&(np.linalg.norm(C[j]-C[i],axis=1)<ext[j]+ext[i])
        for jj in j[m]:
            fj=F[jj]
            if fj[0]==fi[0] and fj[1]==fi[1]: continue
            u,v=fi[5],fi[6]
            A=sbox(-fi[7],-fi[8],fi[7],fi[8])
            corners=[fj[3]+a*fj[7]*fj[5]+b*fj[8]*fj[6] for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))]
            Q=Polygon([((q-fi[3])@u,(q-fi[3])@v) for q in corners]).buffer(0)
            ov=A.intersection(Q).area
            if ov>=MINA: out.append((i,int(jj),round(ov,2)))
    return out
if __name__=='__main__':
    S=json.load(open(sys.argv[1])); F=faces_of(S); fr=None
    if '--frame' in sys.argv: fr=int(sys.argv[sys.argv.index('--frame')+1])
    P=pairs(F)
    if fr is not None:
        Fr=S['frames'][fr]; w2c=np.linalg.inv(np.asarray(Fr['c2w'],float)); K=np.asarray(Fr['K'],float)
        def vis(f):
            y=w2c[:3,:3]@f[3]+w2c[:3,3]
            if y[2]<1 or y[2]>80: return False
            u=K[0,0]*y[0]/y[2]+K[0,2]; return -0.2*S['width']<u<1.2*S['width']
        P=[p for p in P if vis(F[p[0]])]
    cc=collections.Counter(tuple(sorted((F[a][2],F[b][2]))) for a,b,_ in P)
    top=sorted(P,key=lambda p:-p[2])[:20]
    print(json.dumps(dict(n=len(P),area=round(sum(p[2] for p in P),1),by=[[list(k),v] for k,v in cc.most_common(8)],top=[[S['objects'][F[a][0]]['id'],S['objects'][F[b][0]]['id'],F[a][2],F[b][2],ar] for a,b,ar in top]),ensure_ascii=False))
