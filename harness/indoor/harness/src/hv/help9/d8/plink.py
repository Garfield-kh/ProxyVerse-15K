#!/usr/bin/env python
"""plink.py KEY...: people rebuilt as continuous tracks over the whole recording. Writes pp10/KEY_A_B/scene_p.json only (never scene_m / l / r).
0 dedup   : two ids whose bodies sit on the same SAM person mask at the same time are one person drawn twice (Loc29 97.9): the one less on the mask loses those frames.
1 segments: every id is cut into runs of consecutive frames, also where the pelvis jumps > SPLIT in one frame (labels crossed over).
2 chains  : run -> following run by place (<= REACH + SPEED*dt, within MAXGAP); clothes must agree unless the gap is tiny. One chain = one person = one id, so one colour.
3 depth   : pelvis depth along the camera ray is median-smoothed where it shakes. The body moves along the ray, so its place in the picture stays.
2b fakes  : a chain whose body sits on wearer arm masks and off person masks on >=70% of the frames that have arm masks (Loc29 130.9) is removed. Absence of a mask is never evidence: Loc24 lost real people that way.
4 gaps    : holes in a chain are filled by interpolation (pelvis lerp, pose blended under interpolated yaw). A hole is only filled if the body lands on SAM person masks,
            or the hole is <= TINY frames, or it is out of view. Otherwise it is left empty: the person is really not in the photo.
5 ends    : a track that stops while the photo still shows the person walks on along that person\x27s mask track (tracks.npz), at most MAXEXT frames each way, also over window joins.
            Pose stays, the body follows the mask: pelvis = camera ray through the moved mask centre, cut with the pelvis height. Masks another person sits on, wearer arms and masks at the bottom edge are refused.
env PL_NODEPTH=1 skips step 3, PL_NOEXT=1 skips step 5."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,glob,json,os,re,collections,copy
import numpy as np
os.chdir((V2B_HV + "/help9"))
MAXEXT=60; STEP=.25; FPS=15; SPLIT=.6; REACH=.7; SPEED=1.5; MAXGAP=45; TINY=5; CLOTH=.3; DW=15; SHAKE=2.5
PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]; BC=np.array(PAR[1:]); BK=np.arange(1,24); BW=np.linspace(.1,.9,5)[None,:,None]
def body(J): return np.vstack([J,(J[BC][:,None]*(1-BW)+J[BK][:,None]*BW).reshape(-1,3)])
def yaw(J):
    a=J[16]-J[17]; u=J[12]-J[0]; f=np.cross(a,u); return float(np.arctan2(f[1],f[0]))
def rz(J,c,t):
    R=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1]]); return (J-c)@R.T
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
class Win: pass
def load(k):
    r=[]
    for d in glob.glob(f"pp10/{k}_*_*/row.mp4"):
        m=re.search(r"_(\d+)_(\d+)/row.mp4$",d)
        if m and d.split("/")[1]==f"{k}_{m.group(1)}_{m.group(2)}": r.append((int(m.group(1)),int(m.group(2))))
    r=sorted(r)
    if k=="ego_cab_h_tables_r1": r=[w for w in r if w[1]!=18]
    W=[]
    for a,b in r:
        w=Win(); w.a,w.b=a,b; w.N=f"pp10/{k}_{a}_{b}"; f=next(x for x in("scene_m.json","scene_l.json","scene_r.json") if os.path.exists(f"{w.N}/{x}")); w.src=f; w.s=json.load(open(f"{w.N}/{f}"))
        cj=json.load(open(w.N+"/cameras.json")); c=cj["frames"]; w.W,w.H=cj["width"],cj["height"]; w.T=np.array([x["c2w"] for x in c],float); w.K=np.array(c[0]["K"],float); w.ts=[x["t"] for x in c]; w.n=len(c); w.sam=None; w.mk={}; W.append(w)
    return W
def sam(w,k):
    if w.sam is None:
        p=f"{w.N}/sam/{k}.json"; w.sam=False
        if os.path.exists(p):
            d=json.load(open(p)); w.SM=np.load(f"{w.N}/sam/{k}.npz")["m"]; w.PM=collections.defaultdict(list); w.AM=collections.defaultdict(list)
            for r in d["dets"]:
                if r["prompt"]=="person": w.PM[int(r["frame"])].append(r["row"])
                if r["prompt"] in("human arm","hand","gloved hand"): w.AM[int(r["frame"])].append(r["row"])
            w.sam=True
    return w.sam
def mask(w,f):
    if f not in w.mk:
        u=np.zeros((w.H,w.W),bool)
        for r in w.PM.get(f,[]): u|=np.unpackbits(w.SM[r])[:w.W*w.H].reshape(w.H,w.W).astype(bool)
        w.mk[f]=u
    return w.mk[f]
def onmask(w,k,J,f):
    """share of body on person masks at f (best of f-1..f+1); None if the body is out of view"""
    B=body(J); T=w.T[f]; q=(B-T[:3,3])@T[:3,:3]; z=q[:,2]; ok=z>.12
    u=w.K[0,0]*q[:,0]/np.maximum(z,.05)+w.K[0,2]; v=w.K[1,1]*q[:,1]/np.maximum(z,.05)+w.K[1,2]; i=ok&(u>=0)&(u<w.W)&(v>=0)&(v<w.H)
    if i.sum()<12: return None
    if not sam(w,k): return -1.
    x,y=u[i].astype(int),v[i].astype(int); return max(float(mask(w,g)[y,x].mean()) for g in (f-1,f,f+1) if 0<=g<w.n)
def mt(w):
    if not hasattr(w,"tm"):
        w.tm=collections.defaultdict(dict); p=w.N+"/tracks.npz"
        if os.path.exists(p):
            z=np.load(p); w.TM=z["m"]
            for i,(t,f) in enumerate(z["items"]): w.tm[int(f)][int(t)]=i
    return w.tm
def tmask(w,i): return np.unpackbits(w.TM[i])[:w.W*w.H].reshape(w.H,w.W).astype(bool)
def pix(w,P,f):
    T=w.T[f]; q=(P-T[:3,3])@T[:3,:3]; z=q[:,2]; ok=z>.12
    u=w.K[0,0]*q[:,0]/np.maximum(z,.05)+w.K[0,2]; v=w.K[1,1]*q[:,1]/np.maximum(z,.05)+w.K[1,2]; return u,v,ok&(u>=0)&(u<w.W)&(v>=0)&(v<w.H)
def share(w,J,f,m):
    u,v,i=pix(w,body(J),f)
    return float(m[v[i].astype(int),u[i].astype(int)].mean()) if i.sum()>=12 else 0.
def okmask(w,m):
    ys,xs=np.nonzero(m)
    return len(ys)>=.01*w.W*w.H and not(ys.max()>=w.H-6 and ys.mean()>.5*w.H)
def extend(ch,out,G,st):
    tr=ch["tr"]
    for d in (1,-1):
        g=max(tr) if d>0 else min(tr); n=0; tid=None; cw=None
        while n<MAXEXT and g+d in G and g+d not in tr:
            w,f=G[g]; J=tr[g]; w2,f2=G[g+d]; tm=mt(w2)
            if not tm: break
            if w2 is not cw or tid is None:   # pick the mask track under the body (at f, or at the first frame of the next window)
                best=None
                for t,i in mt(w).get(f,{}).items() if w2 is w else tm.get(f2,{}).items():
                    c=share(w2 if w2 is not w else w,J,f2 if w2 is not w else f,tmask(w2 if w2 is not w else w,i))
                    if c>=.3 and (best is None or c>best[0]): best=(c,t)
                if best is None: break
                tid=best[1]; cw=w2
            i2=tm.get(f2,{}).get(tid)
            if i2 is None: break
            m2=tmask(w2,i2)
            if not okmask(w2,m2): break
            i1=mt(w).get(f,{}).get(tid) if w is w2 else None
            ys,xs=np.nonzero(m2); c2=np.array([xs.mean(),ys.mean()])
            if i1 is not None:
                y1,x1=np.nonzero(tmask(w,i1)); du=c2-np.array([x1.mean(),y1.mean()])
            else: du=np.zeros(2)
            u,v,_=pix(w,J[:1],f); px=np.array([u[0],v[0]])+du
            T=w2.T[f2]; r=T[:3,:3]@np.array([(px[0]-w2.K[0,2])/w2.K[0,0],(px[1]-w2.K[1,2])/w2.K[1,1],1.]); cam=T[:3,3]
            if abs(r[2])>.15*np.linalg.norm(r) and (J[0,2]-cam[2])/r[2]>0: Pn=cam+r*((J[0,2]-cam[2])/r[2])
            else:
                z=float((J[0]-cam)@T[:3,2]); Pn=cam+r*z
            mv=Pn-J[0]; L=np.linalg.norm(mv)
            if L>STEP: mv=mv*STEP/L
            Jn=J+mv
            if share(w2,Jn,f2,m2)<.2: break
            if any(q is not ch and g+d in q["tr"] and (np.linalg.norm(q["tr"][g+d][0]-Jn[0])<.5 or share(w2,q["tr"][g+d],f2,m2)>=.3) for q in out): break
            tr[g+d]=Jn; g+=d; n+=1
        if n: st["ends_extended"]+=1; st["frames_extended"]+=n
def rowm(w,r): return np.unpackbits(w.SM[r])[:w.W*w.H].reshape(w.H,w.W).astype(bool)
def inst(w,k,J,f):
    """best SAM person instance under the body at f: (row, share), wearer arms removed; a low mask at the bottom edge does not count"""
    if not sam(w,k): return None
    u,v,i=pix(w,body(J),f)
    if i.sum()<12: return None
    arm=np.zeros((w.H,w.W),bool)
    for r in w.AM.get(f,[]): arm|=rowm(w,r)
    x,y=u[i].astype(int),v[i].astype(int); best=(-1,0.)
    for r in w.PM.get(f,[]):
        m=rowm(w,r)&~arm; ys=np.nonzero(m.any(1))[0]
        if not len(ys) or (ys[-1]>=w.H-6 and ys[0]>.35*w.H): continue
        c=float(m[y,x].mean())
        if c>best[1]: best=(r,c)
    return best
def dedup(k,tracks,G,st):
    ids=list(tracks)
    for a in range(len(ids)):
        for b in range(a+1,len(ids)):
            A,B=tracks[ids[a]],tracks[ids[b]]; ov=sorted(set(A)&set(B))
            if len(ov)<8: continue
            same=n=0; ca=cb=0.; 
            for g in ov[::3]:
                if np.linalg.norm(A[g][0]-B[g][0])>1.6: continue
                w,f=G[g]; x,y=inst(w,k,A[g],f),inst(w,k,B[g],f)
                if x is None or y is None: continue
                n+=1; ca+=x[1]; cb+=y[1]; same+=(x[0]==y[0] and x[0]>=0 and x[1]>=.3 and y[1]>=.3)
            if n>=3 and same>=.6*n:
                L,Wn=(A,ids[b]) if ca<cb else (B,ids[a])
                for g in ov: L.pop(g,None)
                st["dup_pairs"]+=1; st["dup_frames"]+=len(ov)
    for i in [i for i,t in tracks.items() if not t]: del tracks[i]
def fake(k,ch,G):
    """positive evidence only: the body is on wearer arm masks and off person masks. A frame with no arm mask says nothing, so an unsure chain stays."""
    n=arm_n=0; rec=[]
    for g in sorted(ch["tr"])[::5]:
        w,f=G[g]
        if not sam(w,k) or not w.AM.get(f): continue
        u,v,i=pix(w,body(ch["tr"][g]),f)
        if i.sum()<12: continue
        m=np.zeros((w.H,w.W),bool)
        for r in w.AM[f]: m|=rowm(w,r)
        c=float(m[v[i].astype(int),u[i].astype(int)].mean()); x=inst(w,k,ch["tr"][g],f); n+=1; arm_n+=(c>=.5 and (x is None or x[1]<.2))
    return n>=4 and arm_n>=.7*n
def run(k):
    W=load(k); st=collections.Counter()
    # global frame index g = window start*FPS + local frame; G[g]=(w,local)
    G={}
    for w in W:
        for f in range(w.n): G[w.a*FPS+f]=(w,f)
    tracks=collections.defaultdict(dict); tmpl={}
    for w in W:
        for o in w.s["objects"]:
            if o.get("kind")!="human" or not o.get("poses"): continue
            for fs,J in o["poses"].items():
                f=int(fs)
                if f<w.n: tracks[o["id"]][w.a*FPS+f]=np.array(J,float)
            tmpl.setdefault(o["id"],o)
    dedup(k,tracks,G,st)
    segs=[]
    for i,tr in tracks.items():
        g=sorted(tr); cur=[g[0]]
        for x,y in zip(g,g[1:]):
            if y!=x+1 or np.linalg.norm(tr[y][0]-tr[x][0])>SPLIT: segs.append((i,cur)); cur=[]
            cur.append(y)
        segs.append((i,cur))
    S=[dict(id=i,fr=fr,J={g:tracks[i][g] for g in fr},nxt=None,prv=None) for i,fr in segs]
    st["segments"]=len(S)
    def cloth(i): return np.array(((tmpl[i].get("cloth") or {}).get("shirt")) or [np.nan]*3,float)
    C=[]
    for ai,a in enumerate(S):
        for bi,b in enumerate(S):
            if ai==bi: continue
            dt=b["fr"][0]-a["fr"][-1]
            if dt<1 or dt>MAXGAP: continue
            d=float(np.linalg.norm(b["J"][b["fr"][0]][0]-a["J"][a["fr"][-1]][0]))
            if d>REACH+SPEED*dt/FPS: continue
            if dt>2 and a["id"]!=b["id"]:
                c=np.linalg.norm(cloth(a["id"])-cloth(b["id"]))
                if c>CLOTH: st["refused_clothes"]+=1; continue
            C.append((d+(0 if a["id"]==b["id"] else .3)+.02*dt,ai,bi))
    for _,ai,bi in sorted(C):
        if S[ai]["nxt"] is None and S[bi]["prv"] is None:
            S[ai]["nxt"]=bi; S[bi]["prv"]=ai
    chains=[]
    for i,s in enumerate(S):
        if s["prv"] is None:
            c=[i]
            while S[c[-1]]["nxt"] is not None: c.append(S[c[-1]]["nxt"])
            chains.append(c)
    chains.sort(key=lambda c:-sum(len(S[i]["fr"]) for i in c)); used=set(); out=[]
    for n,c in enumerate(chains):
        cnt=collections.Counter()
        for i in c: cnt[re.sub(r"_h\d+$","",S[i]["id"])]+=len(S[i]["fr"])
        lab=next((x for x,_ in cnt.most_common() if x not in used),None) or f"pp_c{n}"
        used.add(lab); src=next(S[i]["id"] for i in c if re.sub(r"_h\d+$","",S[i]["id"])==lab) if lab in cnt else S[c[0]]["id"]
        tr={}
        for i in c: tr.update(S[i]["J"])
        out.append(dict(id=lab,tr=tr,src=src,segs=c))
    st["chains"]=len(out); st["ids_before"]=len(tracks)
    fk=[c for c in out if fake(k,c,G)]; st["fake_chains"]=len(fk); st["fake_frames"]=sum(len(c["tr"]) for c in fk); ch_ids=[c["id"] for c in fk]; out=[c for c in out if c not in fk]
    if ch_ids: print(k,"fake",ch_ids,flush=True)
    # 3 depth along the ray
    if not os.environ.get("PL_NODEPTH"):
        for ch in out:
            tr=ch["tr"]; g=sorted(tr); 
            if len(g)<DW: continue
            cam=np.array([G[x][0].T[G[x][1]][:3,3] for x in g]); P=np.array([tr[x][0] for x in g]); ray=P-cam; dep=np.linalg.norm(ray,axis=1); ray=ray/np.maximum(dep[:,None],1e-6)
            sp=np.r_[0,np.abs(np.diff(dep))]*FPS/np.maximum(np.r_[1,np.diff(g)],1)
            bad=np.convolve(sp>SHAKE,np.ones(2*DW+1),"same")>0
            if not bad.any(): continue
            med=np.array([np.median(dep[max(0,i-DW):i+DW+1]) for i in range(len(g))])
            sm=np.convolve(np.pad(med,5,mode="edge"),np.ones(11)/11,"valid")
            for i,x in enumerate(g):
                if bad[i]:
                    tr[x]=tr[x]+ray[i]*(sm[i]-dep[i]); st["depth_frames"]+=1
    # 4 holes
    for ch in out:
        tr=ch["tr"]; g=sorted(tr)
        for x,y in zip(g,g[1:]):
            n=y-x-1
            if n<=0: continue
            st["holes"]+=1
            A,B=tr[x],tr[y]; ya,yb=yaw(A),yaw(B); dy=wrap(yb-ya); new={}
            for q in range(x+1,y):
                if q not in G: continue
                t=(q-x)/(y-x); s=t*t*(3-2*t); p=A[0]*(1-t)+B[0]*t; yy=dy*s
                new[q]=p+(1-s)*rz(A,A[0],yy)+s*rz(B,B[0],yy-dy)
            vis=hit=0
            for q,J in list(new.items())[::2]:
                w,f=G[q]; c=onmask(w,k,J,f)
                if c is None: continue
                vis+=1; hit+=(c>=.25 or c<0)
            if n<=TINY or vis==0 or hit/vis>=.4: tr.update(new); st["holes_filled"]+=1; st["frames_filled"]+=len(new)
            else: st["holes_refused"]+=1
    if not os.environ.get("PL_NOEXT"):
        for ch in out: extend(ch,out,G,st)
    # write
    for w in W:
        keep=[o for o in w.s["objects"] if not(o.get("kind")=="human" and o.get("poses"))]; add=[]
        for ch in out:
            ps={g-w.a*FPS:J for g,J in ch["tr"].items() if g in G and G[g][0] is w}
            if not ps: continue
            t=tmpl[ch["src"]]; o={k_:v for k_,v in t.items() if k_ not in("poses","boxes","state")}; o["id"]=ch["id"]; o["poses"]={}; o["boxes"]=[]
            b0=t["boxes"][0]; sz=b0["size"]
            for f in sorted(ps):
                J=ps[f]; o["poses"][str(f)]=np.round(J,4).tolist(); lo,hi=J.min(0),J.max(0); c=(lo+hi)/2; o["boxes"].append(dict(b0,frame=f,center=c.tolist(),size=[sz[0],sz[1],float(hi[2]-lo[2])]))
            add.append(o)
        s=dict(w.s,objects=keep+add); t=w.N+"/.scene_p.tmp"; json.dump(s,open(t,"w")); os.replace(t,w.N+"/scene_p.json")
    return st
for k in sys.argv[1:]:
    print(k,dict(run(k)),flush=True)
