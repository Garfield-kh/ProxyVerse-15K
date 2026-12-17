#!/usr/bin/env python3
"""m_person_tape2.py --key --in --out (following the accepted indoor sample pp_tape2: tape lies flat on the body, not a thick small plate).
People are rigid templates (lparts in the per-frame box local frame), so the tape is also written into lparts: chest tape on the front of the torso box, protruding 4 mm; face tape is a 9x3 patch on the head sphere surface, also protruding 4 mm. Size and colour as in the indoor sample.
Orientation rule as in m_person_tape.py: only from walking direction; people whose box orientation does not match or who do not move get no tape. Does not read gold or segment names."""
import argparse,json,os
import numpy as np
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
VMIN=.6; MINF=10; DMAX=45.; FR=.8; W=8; RGB=[.30,.40,.48]; TH=.004; CH=.22; EL=.14; NA,NE=9,3
S=json.load(open(x.i)); os.makedirs(x.out,exist_ok=True); n=ok=0; why={}; near=[]
C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])
def bad(o,w): why[w]=why.get(w,0)+1; o["tape"]=dict(on=False,why=w)
def tiles(hd,h):
    c=np.asarray(hd["center"],float); r=float(hd["size"][0])/2; wa=.06*h/r; we=.024*h/r; out=[]
    for i in range(NA):
        A=(i+.5)/NA*wa-wa/2
        for j in range(NE):
            e=EL+(j+.5)/NE*we-we/2; nn=np.array([np.cos(e)*np.cos(A),np.cos(e)*np.sin(A),np.sin(e)]); ty=np.cross([0,0,1.],nn); ty/=np.linalg.norm(ty); tz=np.cross(nn,ty); R=np.c_[nn,ty,tz]
            out.append(dict(shape="box",center=(c+nn*(r+TH/2)).tolist(),size=[TH,1.2*r*wa/NA,1.2*r*we/NE],R=R.tolist(),rgb=RGB,tag="front_tape"))
    return out
# tape only where it can be inferred, not everywhere. Walking people use their heading; standing people use walking people of the same segment: the box orientation is used only if its relation to heading is consistent (nus box x points backward), otherwise no tape
def walk(o):
    B=[b for b in (o.get("boxes") or []) if b.get("frame",-1)>=0]
    if len(B)<=W+2: return None
    c=np.array([b["center"] for b in B],float); R=np.array([b["R"] for b in B],float); fr=np.array([b["frame"] for b in B],float)
    v=c[W:,:2]-c[:-W,:2]; sp=np.linalg.norm(v,axis=1)/np.maximum((fr[W:]-fr[:-W])/10.,.1); m=sp>=.3
    if m.sum()<3: return None
    h_=np.arctan2(v[:,1],v[:,0]); i=W//2; yaw=np.arctan2(R[i:i+len(h_),1,0],R[i:i+len(h_),0,0]); return float(np.median(np.abs(np.degrees((yaw-h_+np.pi)%(2*np.pi)-np.pi)[m])))
PS=[o for o in S["objects"] if str(o.get("category")).lower()=="person"]; dv=[w for w in map(walk,PS) if w is not None]; fw=sum(w<=45 for w in dv); bk=sum(w>=135 for w in dv); SG=None
if len(dv)>=2 and max(fw,bk)>=.8*len(dv): SG=1. if fw>=bk else -1.
for o in PS:
    n+=1; B=[b for b in (o.get("boxes") or []) if b.get("frame",-1)>=0]; L=o.get("lparts") or []
    if not B: bad(o,"no_box"); continue
    w=walk(o); hum=o.get("kind")=="human"
    if w is not None: sgn=1. if w<=90 else -1.; src="walk_dir"
    elif hum: sgn=1.; src="pose"
    elif SG is not None: sgn=SG; src="box_yaw"
    else: bad(o,"cant_infer"); continue
    o["tape"]=dict(on=True,src=src); ok+=1; why[src]=why.get(src,0)+1
    if not L: continue
    hd=[p for p in L if p.get("shape")=="ell"]; bx=[p for p in L if p.get("shape")=="box"]
    if len(hd)!=1 or not bx: continue
    hd=hd[0]; tor=max(bx,key=lambda p:p["size"][1]*p["size"][2]); h=float(np.median([q["size"][2] for q in B])); Rt=np.asarray(tor.get("R",np.eye(3)),float); Rf=Rt@np.diag([sgn,sgn,1.])
    tc=np.asarray(tor["center"],float); ctr=tc+Rf@np.array([tor["size"][0]/2+TH/2,0,CH*tor["size"][2]]); L.append(dict(shape="box",center=ctr.tolist(),size=[TH,min(.115*h,.92*tor["size"][1]),.034*h],R=Rf.tolist(),rgb=RGB,tag="front_tape"))
    for t in tiles(hd,h):
        t["center"]=(np.asarray(hd["center"],float)+Rf@(np.asarray(t["center"],float)-np.asarray(hd["center"],float))).tolist(); t["R"]=(Rf@np.asarray(t["R"],float)).tolist(); L.append(t)
print("PERSON_TAPE2",x.key[7:13],dict(person=n,taped=ok,skip=why,SG=SG,movers=len(dv)))
json.dump(S,open(x.out+"/scene.json","w"))
