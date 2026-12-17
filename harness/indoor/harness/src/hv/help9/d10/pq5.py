#!/usr/bin/env python
"""pq.py KEY...: one people layer from two sources, written to pp10/WIN/scene_q.json only (never scene_m / l / r, people3 untouched).
Sources: reference humans (scene_m > l > r) and gold help humans (gh.json). The photo decides: the per-window person mask tracks (tracks.npz; ego: built from SAM person masks).
1 attribute: every candidate body, every frame -> the mask track it covers most.
2 per mask track: Viterbi over candidates (cost = off-mask share, switch cost) -> exactly one body per mask per frame. A candidate serves one mask per frame.
3 no body on a mask: hole inside the track is interpolated; at the ends the last pose follows the mask (<= MAXEXT frames).
4 left-over reference runs (off every mask track): dropped if they duplicate a kept person; cut where the photo is positively empty (see empty()). Left-over gold help runs are dropped: no evidence.
5 chains: pieces are linked over windows by place; one chain = one person = one id, so one colour. Ids are picked so people on screen together differ in colour.
6 fakes (body on wearer arm masks), depth shake along the ray, source switches and joins cross-faded (never a jump)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,glob,json,os,re,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); import plink as L
from plink import FPS,body,pix,rowm,okmask
P=(V2B_PROJ); sys.path.insert(0,f"{P}/code/common/scripts")
import gpu_render as GR
MAXEXT=30; ON=.25; SW=.6; FADE=12; EMPTY_RUN=6; DUP=.7; HOLE=45; EV=os.environ
def cands(w):
    """{cid:(src,obj)} for this window; gold help observer excluded"""
    c={}
    for o in w.s["objects"]:
        if o.get("kind")=="human" and o.get("poses"): c["d:"+re.sub(r"_h\d+$","",o["id"])+("" if not re.search(r"_h\d+$",o["id"]) else "")]=c.get("d:"+re.sub(r"_h\d+$","",o["id"]),[])+[o]
    if os.path.exists(w.N+"/gh.json"):
        for o in json.load(open(w.N+"/gh.json"))["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not o.get("is_observer"): c.setdefault("h:"+o["id"],[]).append(o)
    return c
def masks(w,k):
    """{tid:{f:bool mask}} lazily as index table: (tm, get)"""
    if os.path.exists(w.N+"/tracks.npz"):
        tm=L.mt(w); T=collections.defaultdict(dict)
        for f,d in tm.items():
            for t,i in d.items(): T[t][f]=("t",i)
        return T
    T=collections.defaultdict(dict)
    if not L.sam(w,k): return T
    nxt=0; live={}
    for f in range(w.n):
        arm=np.zeros((w.H,w.W),bool)
        for r in w.AM.get(f,[]): arm|=rowm(w,r)
        cur={}
        for r in w.PM.get(f,[]):
            m=rowm(w,r)&~arm; ys=np.nonzero(m.any(1))[0]
            if m.sum()<.005*w.W*w.H or (ys[-1]>=w.H-6 and ys[0]>.35*w.H): continue
            d=m[::4,::4]; best=None
            for t,(g,dm) in live.items():
                if f-g>8 or t in cur: continue
                io=(d&dm).sum()/max(1,(d|dm).sum())
                if io>.3 and (best is None or io>best[0]): best=(io,t)
            t=best[1] if best else nxt
            if not best: nxt+=1
            cur[t]=(f,d); T[t][f]=("r",r)
        live.update(cur)
    return {t:v for t,v in T.items() if len(v)>=8}
IMG=("picture","mirror","display","screen","tv","painting","poster","monitor")
def imgpoly(w,f):
    """union of projected picture / mirror / screen boxes at f, dilated a little"""
    import cv2
    u8=np.zeros((w.H,w.W),np.uint8)
    for o in w.s["objects"]:
        if str(o.get("category")).split("__")[0] not in IMG or not o.get("boxes"): continue
        b=o["boxes"][0]; c=np.array(b["center"],float); h=np.array(b["size"],float)/2
        if abs(c[2]-w.T[f][2,3])>1.8: continue   # another floor: seen through nothing (Loc47 loft monitor, ensuite mirror)
        R=np.array(b.get("R") or b.get("rot") or np.eye(3),float).reshape(3,3) if (b.get("R") or b.get("rot")) else None
        if R is None:
            y=float(b.get("yaw",0)); R=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]])
        Cn=np.array([[i,j,k] for i in(-1,1) for j in(-1,1) for k in(-1,1)],float)*h; Pp=c+Cn@R.T
        T=w.T[f]; q=(Pp-T[:3,3])@T[:3,:3]
        if (q[:,2]<.1).any(): continue
        uv=np.c_[w.K[0,0]*q[:,0]/q[:,2]+w.K[0,2],w.K[1,1]*q[:,1]/q[:,2]+w.K[1,2]]
        cv2.fillConvexPoly(u8,cv2.convexHull(uv.astype(np.int32)),1)
    return cv2.dilate(u8,np.ones((15,15),np.uint8))>0
def wallimg(w,fm):
    """a person mask track that is a picture, mirror or screen of the scene: a person in an image, not in the room.
    Positive evidence, one of: (tight) >=90% of the mask inside the object on >=80% of sampled frames;
    (loose + still) >=60% inside on >=60% of frames, and the rays through the mask centre meet in one 3D point inside that object (+.25 m) while the camera travels >=.3 m.
    A real person in front of a tapestry sticks out of it, or the rays meet in front of it (Loc24 5 s, 80 s, 280 s). A mask on the bottom edge is never an image (Loc24 27 s, 58 s)."""
    fr=sorted(fm)[::max(1,len(fm)//10)]; tight=loose=low=0; O=[]; D=[]
    for f in fr:
        m=getm(w,fm[f]); p=imgpoly(w,f); a=(m&p).sum()/max(1,m.sum()); tight+=a>=.9; loose+=a>=.6
        ys,xs=np.nonzero(m); T=w.T[f]
        if not len(ys): continue
        low+=ys.max()>=w.H-6
        if xs.min()<=4 or xs.max()>=w.W-5 or ys.min()<=4 or ys.max()>=w.H-5: continue
        d=T[:3,:3]@np.array([(xs.mean()-w.K[0,2])/w.K[0,0],(ys.mean()-w.K[1,2])/w.K[1,1],1.]); O.append(T[:3,3]); D.append(d/np.linalg.norm(d))
    if low>=.3*len(fr): return False
    T_=tight>=.8*len(fr)
    if not T_ and (loose<.6*len(fr) or len(O)<4): return False
    if len(O)<4: return False   # no parallax, no proof: a person sitting still in front of a mirror looks the same (Loc47 168 s). Deleting needs positive evidence
    O=np.array(O); D=np.array(D)
    if np.linalg.norm(O.max(0)-O.min(0))<.3: return False
    A_=np.zeros((3,3)); b_=np.zeros(3)
    for o,d in zip(O,D):
        Q=np.eye(3)-np.outer(d,d); A_+=Q; b_+=Q@o
    X=np.linalg.lstsq(A_,b_,rcond=None)[0]; res=np.median([np.linalg.norm((np.eye(3)-np.outer(d,d))@(X-o)) for o,d in zip(O,D)])
    if os.environ.get("WIDBG"): print("wi",res,X,T_,flush=True)
    if res>.2: return T_   # the mask moves: a reflection or a walker, only the tight test can tell
    cm=O.mean(0); near=None
    for o in w.s["objects"]:
        if str(o.get("category")).split("__")[0] in IMG and o.get("boxes"):
            b=o["boxes"][0]; R=np.array(b.get("R") or np.eye(3),float).reshape(3,3); c=np.array(b["center"],float)
            if (np.abs(R.T@(X-c))-np.array(b["size"])/2).max()<.25: return True
            u=(c-cm)/np.linalg.norm(c-cm); v=(X-cm)/np.linalg.norm(X-cm)
            if u@v>.98 and np.linalg.norm(X-cm)>np.linalg.norm(c-cm)+.25: near=True
    if near: return T_   # behind the glass: a reflection that stands still
    return False   # still, and in the room in front of the object: a real person seen across it (Loc47 168 s, 214 s; Loc34 233 s)
def getm(w,e):
    if e[0]=="t": return L.tmask(w,e[1])
    return rowm(w,e[1])
def anyperson(w,k,f):
    if not L.sam(w,k): return None
    return np.logical_or.reduce([L.mask(w,g) for g in (f-1,f,f+1) if 0<=g<w.n])
def empty(w,k,J,f):
    """True only if the body is well in view and no person mask of f-1..f+1 touches its box. None = cannot tell"""
    u,v,i=pix(w,body(J),f)
    if i.sum()<.6*len(u) or i.sum()<12: return None
    m=anyperson(w,k,f)
    if m is None: return None
    m=m.copy()
    for g in (f-1,f,f+1):
        for e in getattr(w,"XM",{}).get(g,[]): m&=~getm(w,e)
    x0,x1,y0,y1=int(u[i].min()),int(u[i].max())+1,int(v[i].min()),int(v[i].max())+1
    if (x1-x0)*(y1-y0)<150: return None
    return float(m[y0:y1,x0:x1].mean())<.03
def viterbi(fr,opts):
    """fr: frames; opts[f]={cid:(cost,J)}; returns {f:cid or None}"""
    S=[{None:(1.2,None)}]; 
    prev=None
    for n,f in enumerate(fr):
        cur={c:v[0] for c,v in opts[f].items()}; cur[None]=1.2; row={}
        if n==0: row={c:(x,None) for c,x in cur.items()}
        else:
            for c,x in cur.items():
                b=None
                for p,(pc,_) in prev.items():
                    t=pc+x
                    if p!=c:
                        t+=SW*(.5 if p is None or c is None else 1)
                        if p is not None and c is not None:
                            Jp=opts[fr[n-1]].get(p); Jc=opts[f].get(c)
                            if Jp is not None and Jc is not None: t+=min(2.,float(np.linalg.norm(Jp[1][0]-Jc[1][0])))*.5
                    if b is None or t<b[0]: b=(t,p)
                row[c]=b
        S.append(row); prev=row
    c=min(prev,key=lambda x:prev[x][0]); out={}
    for n in range(len(fr)-1,-1,-1):
        out[fr[n]]=c; c=S[n+1][c][1]
    return out
def follow(w,J,f,m1,f2,m2):
    """body J at f, next frame's mask m2 -> moved body (<= .25 m). None if it loses the mask"""
    y1,x1=np.nonzero(m1); y2,x2=np.nonzero(m2)
    if not len(y1) or not len(y2): return None
    u,v,_=pix(w,J[:1],f); px=np.array([u[0],v[0]])+np.array([x2.mean()-x1.mean(),y2.mean()-y1.mean()])
    T=w.T[f2]; r=T[:3,:3]@np.array([(px[0]-w.K[0,2])/w.K[0,0],(px[1]-w.K[1,2])/w.K[1,1],1.]); cam=T[:3,3]
    if abs(r[2])>.15*np.linalg.norm(r) and (J[0,2]-cam[2])/r[2]>0: Pn=cam+r*((J[0,2]-cam[2])/r[2])
    else: Pn=cam+r*float((J[0]-cam)@T[:3,2])
    mv=Pn-J[0]; n=np.linalg.norm(mv)
    if n>.25: mv=mv*.25/n
    Jn=J+mv
    return Jn if L.share(w,Jn,f2,m2)>=.15 else None
def run(k):
    W=L.load(k); st=collections.Counter(); G={}
    for w in W:
        for f in range(w.n): G[w.a*FPS+f]=(w,f)
    tmpl={}; pieces=[]; left=collections.defaultdict(dict)
    for w in W:
        C=cands(w); fr_c=collections.defaultdict(dict)
        for c,os_ in C.items():
            for o in os_:
                tmpl.setdefault(c,o)
                for fs,J in o["poses"].items():
                    f=int(fs)
                    if f<w.n: fr_c[c][f]=np.array(J,float)[:24]
        T=masks(w,k); used=collections.defaultdict(set); w.XM={}
        def realbody(fm):
            """a body sits on this mask clearly nearer than every image object on the floor: a real person, whatever the box says"""
            v=[]
            for f in sorted(fm)[::max(1,len(fm)//6)]:
                m=getm(w,fm[f]); best=None
                for c,tr in fr_c.items():
                    J=tr.get(f)
                    if J is None: continue
                    q=L.share(w,J,f,m)
                    if q>=.4 and (best is None or q>best[0]): best=(q,J)
                if best is None: continue
                cam=w.T[f][:3,3]; d=np.linalg.norm(best[1][0]-cam); ds=[np.linalg.norm(np.array(o["boxes"][0]["center"],float)-cam) for o in w.s["objects"] if str(o.get("category")).split("__")[0] in IMG and o.get("boxes") and abs(o["boxes"][0]["center"][2]-cam[2])<=1.8]
                if ds: v.append(d<min(ds)-.7)
            return len(v)>=3 and sum(v)>=.6*len(v)
        for t in [t for t in T if wallimg(w,T[t]) and not realbody(T[t])]:
            for f,e in T[t].items(): w.XM.setdefault(f,[]).append(e)
            st["wall_image_tracks"]+=1; print(k,"wall image track",w.a,t,min(T[t]),max(T[t]),flush=True); del T[t]
        taken=collections.defaultdict(list)
        # attribute
        att=collections.defaultdict(lambda:collections.defaultdict(dict))  # t -> f -> c -> (cost,J)
        for t,fm in T.items():
            for f,e in fm.items():
                m=getm(w,e)
                for c,tr in fr_c.items():
                    J=tr.get(f)
                    if J is None: continue
                    s=L.share(w,J,f,m)
                    if s>=ON: att[t][f][c]=(1-s+(.0 if c[0]=="d" else .05),J)
        for t in sorted(T,key=lambda t:-len(T[t])):
            fm=T[t]; fr=sorted(fm)
            if not okmask(w,getm(w,fm[fr[len(fr)//2]])): st["mask_low_edge"]+=1
            opts={f:{c:v for c,v in att[t][f].items() if f not in used[c]} for f in fr}
            pth=viterbi(fr,opts); got=[f for f in fr if pth[f]]
            if not got: st["mask_no_body"]+=1; continue
            for f in got: used[pth[f]].add(f)
            for f in fr: taken[f].append(fm[f])
            tr={}; src={}
            for f in got: tr[f]=opts[f][pth[f]][1]; src[f]=pth[f]
            # holes inside the mask track
            for x,y in zip(got,got[1:]):
                if y-x>1 and y-x<=HOLE:
                    for q in range(x+1,y):
                        if q in fm:
                            s=(q-x)/(y-x); tr[q]=tr[x]*(1-s)+tr[y]*s; src[q]="fill"; st["fill_frames"]+=1
            # ends follow the mask
            for d in (1,-1):
                g=max(tr) if d>0 else min(tr); n=0
                while n<MAXEXT and g+d in fm:
                    Jn=follow(w,tr[g],g,getm(w,fm[g]),g+d,getm(w,fm[g+d]))
                    if Jn is None: break
                    tr[g+d]=Jn; src[g+d]="follow"; g+=d; n+=1; st["follow_frames"]+=1
            pieces.append(dict(tr={w.a*FPS+f:J for f,J in tr.items()},src={w.a*FPS+f:c for f,c in src.items()},kind="mask",w=w,t=t))
            st["mask_pieces"]+=1
        # left-overs
        for c,tr in fr_c.items():
            for f,J in tr.items():
                if f in used[c]: continue
                if any(L.share(w,J,f,getm(w,e))>=ON for e in taken[f]): st["left_on_taken"]+=1; continue
                left[c][w.a*FPS+f]=J
        w.sm_done=True
    # drop duplicates of kept people, keep reference left-overs only
    byf=collections.defaultdict(list)
    for p in pieces:
        for g,J in p["tr"].items(): byf[g].append(J[0])
    for c,tr in left.items():
        if c[0]!="d": st["gh_left_dropped"]+=len(tr); continue
        keep={}
        for g,J in tr.items():
            if any(np.linalg.norm(J[0]-q)<DUP for q in byf[g]): st["left_dup_frames"]+=1; continue
            keep[g]=J
        if not keep: continue
        gs=sorted(keep); run_=[gs[0]]; runs=[]
        for x,y in zip(gs,gs[1:]):
            if y!=x+1 or np.linalg.norm(keep[y][0]-keep[x][0])>L.SPLIT: runs.append(run_); run_=[]
            run_.append(y)
        runs.append(run_)
        for r in runs:
            e=[empty(*G[g][:1],k,keep[g],G[g][1]) for g in r]
            # positively empty stretches go; unknown frames do not count
            i=0; cut=set(); 
            while i<len(r):
                if e[i]:
                    j=i
                    while j+1<len(r) and e[j+1] is not False: j+=1
                    if j-i+1>=EMPTY_RUN or (i==0 and j==len(r)-1): cut|=set(r[i:j+1])
                    i=j+1
                else: i+=1
            st["empty_cut_frames"]+=len(cut); kept=[g for g in r if g not in cut]
            if len(kept)>=3:
                pieces.append(dict(tr={g:keep[g] for g in kept},src={g:c for g in kept},kind="left",w=None,t=None)); st["left_pieces"]+=1; st["left_frames"]+=len(kept)
            else: st["left_tiny_frames"]+=len(kept)
    # chains by place: mask pieces first, in time order, then left-overs. A piece joins the nearest chain; overlap in time is allowed if it is the same body, the chain keeps its frames
    import bisect
    chains=[]
    order=sorted([p for p in pieces if p["kind"]=="mask"],key=lambda p:min(p["tr"]))+sorted([p for p in pieces if p["kind"]!="mask"],key=lambda p:min(p["tr"]))
    for p in order:
        fr=sorted(p["tr"]); a,b=fr[0],fr[-1]; best=None
        for c in chains:
            g=c["g"]; ov=[x for x in fr if x in c["tr"]]
            if ov:
                d=float(np.median([np.linalg.norm(p["tr"][x][0]-c["tr"][x][0]) for x in ov[::3]]))
                if d>=DUP: continue
                cost=d
            else:
                cost=None; i_=bisect.bisect_left(g,a)
                if i_>0:
                    dt=a-g[i_-1]; d=float(np.linalg.norm(p["tr"][a][0]-c["tr"][g[i_-1]][0]))
                    if dt<=L.MAXGAP and d<=L.REACH+L.SPEED*dt/FPS: cost=d+.02*dt
                if i_<len(g):
                    dt=g[i_]-b; d=float(np.linalg.norm(p["tr"][b][0]-c["tr"][g[i_]][0]))
                    if dt<=L.MAXGAP and d<=L.REACH+L.SPEED*dt/FPS and (cost is None or d+.02*dt<cost): cost=d+.02*dt
                if cost is None: continue
            if best is None or cost<best[0]: best=(cost,c)
        if best:
            c=best[1]
            for x in fr:
                if x not in c["tr"]: c["tr"][x]=p["tr"][x]; c["src"][x]=p["src"][x]
            c["g"]=sorted(c["tr"])
        else: chains.append(dict(tr=dict(p["tr"]),src=dict(p["src"]),g=fr))
    st["chains"]=len(chains)
    # fakes
    out=[]
    for ch in chains:
        if L.fake(k,ch,G): st["fake_chains"]+=1; st["fake_frames"]+=len(ch["tr"]); print(k,"fake",min(ch["tr"])/FPS,max(ch["tr"])/FPS,flush=True); continue
        out.append(ch)
    # depth shake
    for ch in out:
        tr=ch["tr"]; g=sorted(tr)
        if len(g)<L.DW: continue
        cam=np.array([G[x][0].T[G[x][1]][:3,3] for x in g]); Pp=np.array([tr[x][0] for x in g]); ray=Pp-cam; dep=np.linalg.norm(ray,axis=1); ray=ray/np.maximum(dep[:,None],1e-6)
        sp=np.r_[0,np.abs(np.diff(dep))]*FPS/np.maximum(np.r_[1,np.diff(g)],1)
        bad=np.convolve(sp>L.SHAKE,np.ones(2*L.DW+1),"same")>0
        if not bad.any(): continue
        med=np.array([np.median(dep[max(0,i-L.DW):i+L.DW+1]) for i in range(len(g))]); sm=np.convolve(np.pad(med,5,mode="edge"),np.ones(11)/11,"valid")
        for i,x in enumerate(g):
            if bad[i]: tr[x]=tr[x]+ray[i]*(sm[i]-dep[i]); st["depth_frames"]+=1
    # switches and joins, also over holes: fade the difference away at <= ~.1 m a frame, never a jump
    for ch in out:
        tr=ch["tr"]; g=sorted(tr)
        for x,y in zip(g,g[1:]):
            n=y-x; dp=np.linalg.norm(tr[y][0]-tr[x][0]); dj=np.abs(tr[y]-tr[x]).max()
            if not ((n==1 and ch["src"].get(x)!=ch["src"].get(y) and (dp>.05 or dj>.12)) or dp/n>.2): continue
            D=tr[x]-tr[y]; st["fades"]+=1; Ln=int(min(45,max(FADE,np.ceil(dp/.1))))
            for i in range(Ln):
                q=y+i
                if q not in tr: break
                tr[q]=tr[q]+D*(1-i/Ln)
    # holes between pieces of a chain
    for ch in out:
        tr=ch["tr"]; g=sorted(tr)
        for x,y in zip(g,g[1:]):
            n=y-x-1
            if n<=0: continue
            st["holes"]+=1; A_,B_=tr[x],tr[y]; new={}
            for q in range(x+1,y):
                if q not in G: continue
                t=(q-x)/(y-x); s=t*t*(3-2*t); new[q]=A_*(1-s)+B_*s
            e=[empty(G[q][0],k,J,G[q][1]) for q,J in new.items()]
            if n<=L.TINY or sum(1 for z in e if z)<.5*max(1,sum(1 for z in e if z is not None)): tr.update(new); st["holes_filled"]+=1; st["hole_frames"]+=len(new)
            else: st["holes_refused"]+=1
    # body on the lens: joints within .3 m of the camera and the photo has no person filling the frame (Loc25 250.0: full-screen flash for 2 frames). Positive evidence, those frames go
    for ch in out:
        for g_ in sorted(ch["tr"]):
            w,f=G[g_]; J=ch["tr"][g_]; cam=w.T[f][:3,3]
            if np.linalg.norm(J-cam,axis=1).min()<.3:
                m=anyperson(w,k,f)
                if m is not None and m.mean()<.3: del ch["tr"][g_]; ch["src"].pop(g_,None); st["lens_cut_frames"]+=1
    n0=len(out); out=[c for c in out if len(c["tr"])>=3]; st["tiny_chains"]+=n0-len(out)
    # ids: colour differs among people who overlap in time
    out.sort(key=lambda c:-len(c["tr"])); nc=len(GR.SHIRTS); taken=[]; n=0
    for ch in out:
        fr=set(ch["tr"])
        while True:
            i=f"pq{n}"; n+=1; col=int(GR.h01(i)*nc)
            if not any(c==col and fr&f for c,f in taken) or n>500: break
        ch["id"]=i; taken.append((col,fr))
    # template: any reference one, else gold help
    t0=next((o for c,o in tmpl.items() if c[0]=="d"),None) or next(iter(tmpl.values()),None)
    for w in W:
        keep=[o for o in w.s["objects"] if not(o.get("kind")=="human" and o.get("poses"))]; add=[]
        for ch in out:
            ps={g-w.a*FPS:J for g,J in ch["tr"].items() if g in G and G[g][0] is w}
            if not ps: continue
            cs=collections.Counter(c for g,c in ch["src"].items() if c in tmpl).most_common(1); t=tmpl[cs[0][0]] if cs else t0
            o={a:b for a,b in t.items() if a not in("poses","boxes","state")}; o["id"]=ch["id"]; o["poses"]={}; o["boxes"]=[]
            b0=t["boxes"][0]; sz=b0["size"]
            for f in sorted(ps):
                J=ps[f]; o["poses"][str(f)]=np.round(J,4).tolist(); lo,hi=J.min(0),J.max(0); c=(lo+hi)/2; o["boxes"].append(dict(b0,frame=f,center=c.tolist(),size=[sz[0],sz[1],float(hi[2]-lo[2])]))
            add.append(o)
        s=dict(w.s,objects=keep+add); t=w.N+"/.scene_q5.tmp"; json.dump(s,open(t,"w")); os.replace(t,w.N+"/scene_q5.json")
    json.dump([dict(id=c["id"],t0=min(c["tr"])/FPS,t1=max(c["tr"])/FPS,n=len(c["tr"]),src=collections.Counter(x.split(":")[0] if ":" in x else x for x in c["src"].values()).most_common()) for c in out],open(f"d9/chains_{k}.json","w"))
    return st
for k in A[1:]:
    print(k,dict(run(k)),flush=True)
