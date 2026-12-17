#!/usr/bin/env python
"""phone_fill_v3.py WIN IN OUT LOG   (fix3 after a second check of the results)
= phone_fill.py v2 (internal gap fill of the wearer_phone track from SAM phone dets) + per-filled-frame gates:
 G1 size cap : projected 8 corners of the filled box, longest image side <= 1.3 * SAM det long side + 8 px
               (v2 Loc41 m8d840m: only a phone corner visible in the photo -> a 0.24 m slab filled the lower screen)
 G2 depth    : camera depth 0.15-0.9 m
 G3 occlusion: the camera->phone-centre ray must not enter any static scene box/part before the phone (OBB slab test, poly skipped,
               humans and wearer_* skipped) (v2 Loc26 m2r6hss: phone behind a near grey slab, only a blue edge showed)
 G4 runs     : after G1-G3 only runs of >= 3 consecutive accepted frames are kept.
Rejected frames are logged with the gate name. Everything else identical to v2."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,numpy as np
WIN,IN,OUT,LOG=sys.argv[1:5]; SMIN=.4; JUMP=.12; GMAX=300; ZMIN,ZMAX=.15,.9; SZK,SZA=1.3,8.; RUNMIN=3
K=WIN.rsplit("_",2)[0]; P=(V2B_HV + "/help9/pp10/")+WIN
s=json.load(open(IN)); FR=s["frames"]; W,H=s["width"],s["height"]; n=len(FR); rep=dict(win=WIN,filled=0,gaps=[],rej={})
def done(msg):
    rep["note"]=msg; json.dump(s,open(OUT,"w")); json.dump(rep,open(LOG,"w"),indent=1); print(json.dumps(dict(win=WIN,filled=rep["filled"],rej=rep["rej"],note=msg))); sys.exit(0)
ph=[o for o in s["objects"] if o.get("id")=="wearer_phone"]
if not ph: done("no wearer_phone track")
try: sp=json.load(open(P+"/sam_phone/"+K+".json")); cams=json.load(open(P+"/cameras.json"))["frames"]
except Exception: done("no sam_phone / cameras")
if len(cams)!=n or any(abs(float(c["t"])-float(f["t"]))>1e-3 for c,f in zip(cams,FR)) or any(int(f["frame"])!=i for i,f in enumerate(FR)): done("frame mapping not verified")
if (sp.get("W"),sp.get("H"))!=(W,H): done("SAM image size differs")
o=ph[0]; bm={b["frame"]:b for b in o["boxes"] if 0<=b.get("frame",-1)<n}
dets={}
for d in sp["dets"]:
    if d["score"]<SMIN or not (0<=int(d["j"])<n): continue
    b=d["box"]; dets.setdefault(int(d["j"]),[]).append((np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]),max(b[2]-b[0],b[3]-b[1])))
def cam(j):
    M=np.array(FR[j]["c2w"],float); Kc=np.array(FR[j]["K"],float); return M[:3,3],M[:3,:3],Kc
def rel(j):
    c,Rc,Kc=cam(j); b=bm[j]; p=Rc.T@(np.array(b["center"])-c); R=Rc.T@np.array(b["R"])
    uv=np.array([Kc[0,0]*p[0]/p[2]+Kc[0,2],Kc[1,1]*p[1]/p[2]+Kc[1,2]]) if p[2]>.02 else None; return p,R,uv
lens=[]
for j in bm:
    if j in dets:
        p,R,uv=rel(j)
        if uv is None: continue
        best=min(dets[j],key=lambda x:np.linalg.norm(x[0]-uv))
        if np.linalg.norm(best[0]-uv)<JUMP*W: lens.append(best[1])
if len(lens)<3: done("track has < 3 frames matching a SAM det: no length prior")
Lmed=float(np.median(lens)); size=np.median(np.array([b["size"] for b in bm.values()]),0).tolist()
def pick(j,prev):
    cs=[x for x in dets.get(j,[]) if x[0][1]>=.25*H and .5*Lmed<=x[1]<=2*Lmed and np.linalg.norm(x[0]-prev)<JUMP*W]
    if not cs: return None
    cs.sort(key=lambda x:np.linalg.norm(x[0]-prev))
    if len(cs)>1 and np.linalg.norm(cs[0][0]-cs[1][0])>JUMP/2*W: return None      # two phones near: ambiguous
    return cs[0]
def chain(frames,uv0):
    out=[]; prev=uv0
    for j in frames:
        x=pick(j,prev)
        if x is None: break
        out.append((j,x[0],x[1])); prev=x[0]
    return out
def quat(R):
    w=np.sqrt(max(1e-12,1+R[0,0]+R[1,1]+R[2,2]))/2; q=np.array([w,(R[2,1]-R[1,2])/(4*w),(R[0,2]-R[2,0])/(4*w),(R[1,0]-R[0,1])/(4*w)])
    if w<1e-3:
        A=np.array([[R[0,0]-R[1,1]-R[2,2],R[0,1]+R[1,0],R[0,2]+R[2,0],R[2,1]-R[1,2]],[R[0,1]+R[1,0],R[1,1]-R[0,0]-R[2,2],R[1,2]+R[2,1],R[0,2]-R[2,0]],
                    [R[0,2]+R[2,0],R[1,2]+R[2,1],R[2,2]-R[0,0]-R[1,1],R[1,0]-R[0,1]],[R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1],R[0,0]+R[1,1]+R[2,2]]])/3
        v=np.linalg.eigh(A)[1][:,-1]; q=np.array([v[3],v[0],v[1],v[2]])
    return q/np.linalg.norm(q)
def qmat(q):
    w,x,y,z=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def slerp(q0,q1,t):
    d=float(np.dot(q0,q1))
    if d<0: q1=-q1; d=-d
    if d>.9995: q=q0+t*(q1-q0); return q/np.linalg.norm(q)
    a=np.arccos(d); return (np.sin((1-t)*a)*q0+np.sin(t*a)*q1)/np.sin(a)
# ---- static occluders (world OBBs): parts if they look world-placed, else the object's frame -1 box ----
OCC=[]
for ob in s["objects"]:
    if ob.get("kind")=="human" or str(ob.get("id","")).startswith("wearer") or "poly" in ob: continue
    st=[b for b in ob.get("boxes",[]) if b.get("frame",-1)==-1]
    if len(st)!=1 or len(ob.get("boxes",[]))!=1: continue          # moving / per-frame objects: skip (conservative for occlusion = fewer rejects)
    bx=st[0]; bc=np.array(bx["center"],float); bd=np.linalg.norm(bx["size"])
    pts=ob.get("parts") or []
    if pts and all(np.linalg.norm(np.array(p["center"],float)-bc)<=bd for p in pts):
        for p in pts: OCC.append((np.array(p["center"],float),np.array(p["size"],float)/2,np.array(p["R"],float)))
    else: OCC.append((bc,np.array(bx["size"],float)/2,np.array(bx["R"],float)))
def ray_hit(o_,d_,tmax):
    for c,h,R in OCC:
        lo=R.T@(o_-c); ld=R.T@d_; t0,t1=0.,tmax
        ok=True
        for k in range(3):
            if abs(ld[k])<1e-9:
                if abs(lo[k])>h[k]: ok=False; break
            else:
                a=(-h[k]-lo[k])/ld[k]; b=(h[k]-lo[k])/ld[k]
                if a>b: a,b=b,a
                t0=max(t0,a); t1=min(t1,b)
                if t0>t1: ok=False; break
        if ok and t0<tmax: return True
    return False
def proj_long(c,Rc,Kc,p,R,sz):
    hs=np.array(sz)/2; uv=[]
    for sx in(-1,1):
        for sy in(-1,1):
            for sz_ in(-1,1):
                q=Rc.T@(p+R@(hs*np.array([sx,sy,sz_]))-c)
                if q[2]<=.01: return 1e9
                uv.append([Kc[0,0]*q[0]/q[2]+Kc[0,2],Kc[1,1]*q[1]/q[2]+Kc[1,2]])
    uv=np.array(uv); return float(max(uv[:,0].max()-uv[:,0].min(),uv[:,1].max()-uv[:,1].min()))
def rej(g): rep["rej"][g]=rep["rej"].get(g,0)+1
miss=[j for j in range(n) if j not in bm]; runs=[]
for j in miss:
    if runs and j==runs[-1][-1]+1: runs[-1].append(j)
    else: runs.append([j])
new=[]
for run in runs:
    a=run[0]-1; b=run[-1]+1
    if a not in bm or b not in bm or len(run)>GMAX or len(run)<2: continue
    pa,Ra,uva=rel(a); pb,Rb,uvb=rel(b)
    if uva is None or uvb is None: continue
    L=chain(run,uva); R_=[]; why="left"
    if len(L)==len(run):
        if np.linalg.norm(L[-1][1]-uvb)>=JUMP*W: L=[]; why="left_not_closing"
    if len(L)<len(run):
        got={x[0] for x in L}; R_=chain([j for j in run[::-1] if j not in got],uvb)
        if L and R_ and R_[-1][0]==L[-1][0]+1 and np.linalg.norm(R_[-1][1]-L[-1][1])>=JUMP*W: R_=[]; why="junction_jump"
    keep=[x for x in (L if len(L)>=2 else [])]+[x for x in (R_ if len(R_)>=2 else [])]
    qa,qb=quat(Ra),quat(Rb); acc=[]
    for j,uv,dl in keep:
        t=(j-a)/(b-a); z=pa[2]+(pb[2]-pa[2])*t
        if not np.isfinite(z) or not (ZMIN<=z<=ZMAX): rej("G2_depth"); continue
        c,Rc,Kc=cam(j); ray=np.array([(uv[0]-Kc[0,2])/Kc[0,0],(uv[1]-Kc[1,2])/Kc[1,1],1.]); p=c+Rc@(ray*z)
        Rw=Rc@qmat(slerp(qa,qb,t))
        if proj_long(c,Rc,Kc,p,Rw,size)>SZK*dl+SZA: rej("G1_size"); continue
        dw=p-c; dist=float(np.linalg.norm(dw))
        if ray_hit(c,dw/dist,dist-.03): rej("G3_occluded"); continue
        acc.append(dict(frame=j,center=p.tolist(),size=list(size),R=Rw.tolist(),pf=1))
    acc.sort(key=lambda d:d["frame"]); grp=[]
    for d in acc:
        if grp and d["frame"]==grp[-1][-1]["frame"]+1: grp[-1].append(d)
        else: grp.append([d])
    kept=[d for g in grp if len(g)>=RUNMIN for d in g]; rep["rej"]["G4_short_run"]=rep["rej"].get("G4_short_run",0)+len(acc)-len(kept)
    rep["gaps"].append(dict(a=run[0],b=run[-1],len=len(run),left=len(L),right=len(R_),cand=len(keep),kept=len(kept),why=why))
    new+=kept
o["boxes"]+=new; rep["filled"]=len(new)
done("ok")
