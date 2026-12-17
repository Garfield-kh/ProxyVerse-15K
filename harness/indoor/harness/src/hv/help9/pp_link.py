#!/usr/bin/env python
"""pp_link.py KEY: people across windows, whole recording (people vanish; join tracks over the whole recording, then render per window). Windows are rebuilt independently, so the same person can sit on another seat in the next window, or stop a few frames before the join.
Checks are against SAM person masks of the frames themselves (body samples on a mask, scene depth for occlusion, same maths as pp_ghost).
1 fix: a piece of person whose body is not on any mask, next to a neighbour-window piece that is, is moved by the junction offset if that puts it on the masks. 2 link: pieces in adjacent windows join into one person by junction distance. 3 gaps and ends: missing frames are filled (interpolated between linked pieces, held at the ends) only while the frame has a mask under the body (evidence gate), at most GAP s. 4 one person = one id and one set of clothes.
Writes pp10/KEY_A_B/scene_l.json for windows that changed and d6/link/KEY.json. Never touches scene_r.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,os,json,glob,numpy as np,cv2
P=(V2B_PROJ); sys.path[:0]=[f"{P}/code/common/scripts",f"{P}/code/blockout_gold/blk_v17",f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"]
import gpu_render as GR,people_patch,hd_patch
people_patch.install(GR); hd_patch.install(GR)
K=sys.argv[1]; GAP=2.; SEAT=30.; DS=.25; ras=GR.Raster("cuda"); PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]; BC=np.array(PAR[1:]); BK=np.arange(1,24); BW=np.linspace(.1,.9,5)[None,:,None]
class Win: pass
Ws=[]
for d in glob.glob(f"pp10/{K}_*_*/row.mp4"):
    a,b=map(int,d.split("/")[1][len(K)+1:].split("_"))
    if K=="ego_cab_h_tables_r1" and b==18: continue
    Ws.append((a,b))
Ws=[w for w in sorted(Ws)]; WW=[]
for a,b in Ws:
    w=Win(); w.a,w.b=a,b; w.N=f"pp10/{K}_{a}_{b}"; cj=json.load(open(w.N+"/cameras.json")); c=cj["frames"]; w.ts=np.array([x["t"] for x in c],float); w.T=np.array([x["c2w"] for x in c],float); w.K=np.array(c[0]["K"],float); w.W,w.H=cj["width"],cj["height"]; w.n=len(c)
    d=json.load(open(f"{w.N}/sam/{K}.json")); w.M=np.load(f"{w.N}/sam/{K}.npz")["m"]; w.by={}
    for r in d["dets"]:
        if r["prompt"]=="person": w.by.setdefault(int(r["frame"]),[]).append(r["row"])
    w.um={}; w.s=json.load(open(w.N+"/scene_r.json")); st=json.loads(json.dumps(w.s)); st["objects"]=[o for o in st["objects"] if not (o.get("kind") in("human","dynamic") or str(o.get("id")).startswith(("wearer_","pp_")))]
    w.st=st; w.dep=None; w.dirty=False; WW.append(w)
def dep(w):
    if w.dep is None:
        w.dep={}; fr=[f["frame"] for f in w.s["frames"]]
        for k in range(0,len(fr),16):
            r=GR.passes(json.loads(json.dumps(w.st)),fr[k:k+16],DS,raster=ras,scene_dir=os.path.abspath(w.N))
            for f_,v in r.items(): w.dep[int(f_)]=np.asarray(v[0].cpu() if hasattr(v[0],"cpu") else v[0])
    return w.dep
def mask(w,f):
    if f not in w.um:
        g=np.zeros((w.H,w.W),np.uint8)
        for r in w.by.get(f,[]): g|=np.unpackbits(w.M[r])[:w.W*w.H].reshape(w.H,w.W)
        w.um[f]=cv2.dilate(g,np.ones((15,15),np.uint8))>0
    return w.um[f]
def cov(w,f,J):
    """(visible body samples, share of them on a person mask)"""
    Pb=np.vstack([J,(J[BC][:,None]*(1-BW)+J[BK][:,None]*BW).reshape(-1,3)]); q=(Pb-w.T[f][:3,3])@w.T[f][:3,:3]; z=q[:,2]; ok=z>.12; Kc=w.K; u=Kc[0,0]*q[:,0]/np.maximum(z,.05)+Kc[0,2]; v=Kc[1,1]*q[:,1]/np.maximum(z,.05)+Kc[1,2]; inn=ok&(u>=0)&(u<w.W)&(v>=0)&(v<w.H)
    if inn.sum()<10: return 0,0.
    uu=u[inn]; vv=v[inn]; dp=dep(w)[f]; dd=dp[(vv*DS).astype(int).clip(0,dp.shape[0]-1),(uu*DS).astype(int).clip(0,dp.shape[1]-1)]; vis=(dd<=0)|(dd>z[inn]-.25)
    if vis.sum()<10: return 0,0.
    return int(vis.sum()),float(mask(w,f)[vv[vis].astype(int),uu[vis].astype(int)].mean())
class Fr: pass
F=[]; nsplit=[0]
for wi,w in enumerate(WW):
    w.hum=[o for o in w.s["objects"] if o.get("kind")=="human" and o.get("poses")]
    new=[]
    for o in w.hum:
        ks=sorted(int(k) for k in o["poses"]); sc0=float(o.get("pose_units_to_m",1.)); R=[np.array(o["poses"][str(k)][0],float)*sc0 for k in ks]; cut=[0]
        for i in range(1,len(ks)):
            dt=(ks[i]-ks[i-1])/15.; d_=float(np.linalg.norm((R[i]-R[i-1])[:2]))
            if d_>.5+1.5*dt: cut.append(i)
        cut.append(len(ks))
        if len(cut)==2: new.append(o); continue
        w.s["objects"].remove(o); w.dirty=True; nsplit[0]+=len(cut)-2
        for j in range(len(cut)-1):
            kk=set(ks[cut[j]:cut[j+1]]); p=dict(o); p["id"]=str(o["id"])+"_s%d"%j; p["poses"]={str(k):o["poses"][str(k)] for k in kk}; p["boxes"]=[b for b in o["boxes"] if int(b["frame"]) in kk]; p.pop("state",None); w.s["objects"].append(p); new.append(p)
    w.hum=new
    for o in w.hum:
        f=Fr(); f.w=wi; f.o=o; sc=float(o.get("pose_units_to_m",1.)); f.sc=sc; f.J={int(k):np.array(v,float)*sc for k,v in o["poses"].items()}; f.d=np.zeros(3); f.fs=sorted(f.J); f.t0=w.ts[f.fs[0]]; f.t1=w.ts[f.fs[-1]]; f.next=None; f.prev=None; f.add={}; F.append(f)
def fcov(f,d=None,fs=None):
    d=f.d if d is None else d; w=WW[f.w]; c=[]; n=0
    fs=fs if fs is not None else f.fs[::4]
    for g in fs:
        v,x=cov(w,g,f.J[g]+d)
        if v: c.append(x); n+=1
    return (float(np.mean(c)) if c else -1.),n
def root(f,end): return f.J[f.fs[-1 if end else 0]][0]+f.d
def edge(f,end,s=1.):
    w=WW[f.w]; t=f.t1-s if end else f.t0+s
    return [g for g in f.fs if (w.ts[g]>=t if end else w.ts[g]<=t)][::2]
for f in F: f.c0=fcov(f)
if os.environ.get("PPDBG"):
    for f in F: print("frag",WW[f.w].a,WW[f.w].b,f.o["id"],"t",round(f.t0,1),round(f.t1,1),"cov",round(f.c0[0],2),"n",f.c0[1],"p0",root(f,0).round(2).tolist(),"p1",root(f,1).round(2).tolist(),"edgecov",round(fcov(f,fs=edge(f,0))[0],2),round(fcov(f,fs=edge(f,1))[0],2))
moved=[]
for it in range(4):
    ch=0
    for f in sorted(F,key=lambda x:x.c0[0]):
        c,n=fcov(f)
        if c>=.3: continue          # on the masks already, or never in view (c=-1 handled below)
        best=None
        for g in F:
            if abs(g.w-f.w)!=1: continue
            fe=g.w>f.w; gap=(g.t0-f.t1) if fe else (f.t0-g.t1)
            if not (-.2<=gap<=GAP): continue
            ge,gn=fcov(g,fs=edge(g,not fe))
            if ge<.4: continue
            d=root(g,not fe)-root(f,fe)
            if np.linalg.norm(d[:2])<.3: continue
            c2,n2=fcov(f,f.d+d)
            if c2>=.4 and c2>=c+.25 and n2>=max(3,.5*max(n,1)) and (best is None or c2>best[0]): best=(c2,d,n2)
        if best:
            moved.append(dict(win=[WW[f.w].a,WW[f.w].b],id=f.o["id"],cov0=round(c,2),cov1=round(best[0],2),m=round(float(np.linalg.norm(best[1][:2])),2))); f.d=f.d+best[1]; ch+=1
    if not ch: break
def still(f,end):
    e=edge(f,end,1.5); r=np.array([f.J[g][0] for g in e]) if e else None
    return r is not None and len(r)>=3 and float(np.linalg.norm(r.max(0)[:2]-r.min(0)[:2]))<.35
pairs=[]
for f in F:
    for g in F:
        if g is f or g.w<f.w: continue
        gap=g.t0-f.t1
        if not(-.2<=gap<=SEAT): continue
        dist=float(np.linalg.norm((root(g,0)-root(f,1))[:2]))
        if gap<=GAP and dist<=.5+.8*max(gap,0): pairs.append((dist+gap,dist,f,g))
        elif still(f,1) and still(g,0) and dist<=.4: pairs.append((dist+gap,dist,f,g))
pairs.sort(key=lambda x:x[0])
for _,dist,f,g in pairs:
    if f.next is None and g.prev is None: f.next=g; g.prev=f
chains=[]
for f in F:
    if f.prev is None:
        c=[f]
        while c[-1].next: c.append(c[-1].next)
        chains.append(c)
def loc(t):
    best=None
    for wi,w in enumerate(WW):
        if w.a-.1<=t<=w.b+.1:
            g=int(np.argmin(np.abs(w.ts-t))); d=abs(w.ts[g]-t)
            if d<.04 and (best is None or d<best[0]): best=(d,wi,g)
    return best[1:] if best else None
fill=dict(gap=0,hold=0,gate=0); step=1/15.
def put(owner,wi,g,J):
    owner.add[(wi,g)]=J
for ci,c in enumerate(chains):
    # gaps inside one piece and between linked pieces
    for f in c:
        w=WW[f.w]
        for x,y in zip(f.fs,f.fs[1:]):
            if 1<y-x and w.ts[y]-w.ts[x]<=GAP:
                for g in range(x+1,y):
                    a_=(g-x)/(y-x); J=f.J[x]*(1-a_)+f.J[y]*a_+f.d; v,cv=cov(w,g,J)
                    if v and cv>=.3: put(f,f.w,g,J); fill["gap"]+=1
                    else: fill["gate"]+=1
    for f,g2 in zip(c,c[1:]):
        Ja=f.J[f.fs[-1]]+f.d; Jb=g2.J[g2.fs[0]]+g2.d; t=f.t1+step; 
        while t<g2.t0-step/2:
            l=loc(t)
            if l:
                a_=(t-f.t1)/max(g2.t0-f.t1,1e-3); J=Ja*(1-a_)+Jb*a_; v,cv=cov(WW[l[0]],l[1],J)
                if v and cv>=.3: put(f,l[0],l[1],J); fill["gap"]+=1
                else: fill["gate"]+=1
            t+=step
    for f,sgn in ((c[-1],1),(c[0],-1)):
        J=f.J[f.fs[-1 if sgn>0 else 0]]+f.d; t=(f.t1 if sgn>0 else f.t0)+sgn*step; t_end=t+sgn*GAP
        while (t<t_end if sgn>0 else t>t_end):
            l=loc(t)
            if not l: break
            v,cv=cov(WW[l[0]],l[1],J)
            if not v or cv<.5: break
            put(f,l[0],l[1],J); fill["hold"]+=1; t+=sgn*step
for ci,c in enumerate(chains):
    best=max(c,key=lambda f:len(f.fs) if f.o.get("cloth") else 0); cl=best.o.get("cloth")
    obj={}
    for f in c:
        w=WW[f.w]; o=f.o; nid=f"pp_g{ci}"; ch=np.any(f.d!=0) or (cl and o.get("cloth")!=cl) or f.add
        o["id"]=nid
        if cl: o["cloth"]=cl
        if np.any(f.d!=0):
            s=f.d/f.sc; o["poses"]={k:(np.array(v,float)+s).tolist() for k,v in o["poses"].items()}
            for b in o["boxes"]: b["center"]=(np.array(b["center"],float)+f.d).tolist()
        if ch: w.dirty=True
        if f.w in obj:
            q=obj[f.w]; q["poses"].update(o["poses"]); q["boxes"]+=o["boxes"]; w.s["objects"]=[x for x in w.s["objects"] if x is not o]; w.dirty=True
        else: obj[f.w]=o
    for f in c:
        for (wi,g),J in f.add.items():
            w=WW[wi]; o=obj.get(wi)
            if o is None:
                o=json.loads(json.dumps(f.o)); o["poses"]={}; o["boxes"]=[]; o.pop("state",None); w.s["objects"].append(o); obj[wi]=o
            if str(g) in o["poses"]: continue
            o["poses"][str(g)]=(J/f.sc).tolist(); o["boxes"].append(dict(frame=g,center=(J[0]).tolist(),size=(f.o["boxes"][0].get("size") or [.5,.5,1.7]))); w.dirty=True
    for o in obj.values(): o["boxes"].sort(key=lambda b:int(b["frame"]))
def rgb(c): return np.array([int(c[i:i+2],16) for i in (1,3,5)],float)
GR_={"hand":("wearer_grip",),"arm":("wearer_forearm","wearer_uarm"),"phone":("wearer_phone",)}; wear={}
for nm,pre in GR_.items():
    V=[];Wt=[]
    for w in WW:
        for o in w.s["objects"]:
            if str(o.get("id")).startswith(pre) and isinstance(o.get("color"),str) and o["color"].startswith("#"): V.append(rgb(o["color"])); Wt.append(len(o.get("boxes") or []))
    if not V: continue
    V=np.array(V); Wt=np.array(Wt,float); m=[]
    for c in range(3):
        i=np.argsort(V[:,c]); cs=np.cumsum(Wt[i]); m.append(V[i,c][np.searchsorted(cs,cs[-1]/2)])
    col="#%02x%02x%02x"%tuple(int(x) for x in m); wear[nm]=col
    for w in WW:
        for o in w.s["objects"]:
            if str(o.get("id")).startswith(pre) and o.get("color")!=col:
                old=o.get("color"); o["color"]=col; o["category"]=str(o.get("category")).split("__#")[0]+("__#"+col[1:] if "__#" in str(o.get("category")) else ""); w.dirty=True
ch=[]
for w in WW:
    if w.dirty: json.dump(w.s,open(w.N+"/scene_l.json","w")); ch.append([w.a,w.b])
    elif os.path.exists(w.N+"/scene_l.json"): os.remove(w.N+"/scene_l.json")
os.makedirs("d6/link",exist_ok=True); rep=dict(key=K,wear=wear,windows=len(WW),pieces=len(F),people=len(chains),moved=moved,fill=fill,changed=ch,chains=[[[WW[f.w].a,f.o["id"],round(f.t0,1),round(f.t1,1)] for f in c] for c in chains if len(c)>1],low=[[WW[f.w].a,WW[f.w].b,f.o["id"],round(fcov(f)[0],2),fcov(f)[1]] for f in F if 0<=fcov(f)[0]<.3])
json.dump(rep,open(f"d6/link/{K}.json","w"),indent=0); print(K,"windows",len(WW),"pieces",len(F),"people",len(chains),"moved",len(moved),"split",nsplit[0],fill,"changed",len(ch),"still off masks",len(rep["low"]))
for m in moved: print(" moved",m)
