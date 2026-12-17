#!/usr/bin/env python
"""idfix.py IN OUT KEY...: one photo person = one id, before place.py smooths anything. Check -> local repair -> log d17/idfix/KEY.json. GT bodies are not touched.
Seen on Loc47 250.7-251.4 s: fast camera pan, the box tracker bridges with interpolated frames and comes out shifted by one person (det 6 orange -> white, det 5 white -> table man, det 7 table man -> wearer arm). Body ids go with it: a jump, which earlier steps smooth into a 1.5 m slide. Det tracks are not identity across such a bridge; the world place of the person is.
cut   : an id with no key detection for >= CG frames that comes out > CD m from where it went in is cut there. The bridge frames are set aside.
tail  : same at a run end: it drifts > CD m with nothing under it (no key det, SAM mask share < .35): dropped.
relink: pieces at cuts are joined again by world place: piece end -> piece start, nearest first (<= LK + .03/frame of gap, position or constant speed). Same id back together restores the bridge frames. Other pieces (run starts/ends of any id within the gap) take part.
dup   : two ids within .35 m for >= 5 frames: one person, so the two chains are one id if they never disagree elsewhere.
A piece that finds no partner keeps a new id, unless it is short (< SHORT frames) and lies on wearer arm masks or has no person mask: then it is a fake and dropped.
Bodies with no det at all are left alone: absence of a det is not proof of absence (Loc24)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11"))
os.chdir((V2B_HV + "/help9"))
import plink as L, pmatch as M
IN,OUT=A[1:3]; KEYS=A[3:]; FPS=15; CG=4; CD=.5; LK=.35; GAP=40; SHORT=45; ME=.15; os.makedirs("d17/idfix",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def endp(t,fr,last):
    m=fr[-3:] if last else fr[:3]; return np.median([t[g][0,:2] for g in m],axis=0)
def vel(t,fr,last):
    q=fr[-10:] if last else fr[:10]
    return (t[q[-1]][0,:2]-t[q[0]][0,:2])/max(q[-1]-q[0],1) if len(q)>=5 else np.zeros(2)
for k in KEYS:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; MT=collections.defaultdict(set); ML=collections.defaultdict(set); log=dict(cut=[],tail=[],link=[],dup=[],fake=[],new=[]); gtids=set(); proto={}
    for w in Ws:
        s=S[w.a]=json.load(open(f"{w.N}/{IN}")); D,_=M.dets(w.N); L.sam(w,k)
        Hm={str(o["id"]):o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")}
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for i,o in Hm.items():
            if isgt(o): gtids.add(i); continue
            OB[(w.a,i)]=o; proto.setdefault(i,o)
            for f,J in o["poses"].items():
                if int(f)<w.n: TR[i][w.a*FPS+int(f)]=np.array(J,float)
        for f in range(w.n):
            B={i:np.array(o["poses"][str(f)],float)[:24] for i,o in Hm.items() if str(f) in o["poses"]}
            for i,(d_,e_) in M.assign(w.K,w.T[f],B,D.get(f,[])).items():
                ML[i].add(w.a*FPS+f)
                if e_<ME: MT[i].add(w.a*FPS+f)
    for i in list(MT):
        r=[]; o_=set()
        for g in sorted(MT[i])+[10**9]:
            if r and g-r[-1]>3:
                if len(r)>=4: o_|=set(r)
                r=[]
            r.append(g)
        MT[i]=o_
    def onm(i,g):
        w,f=wf[g]
        if not w.sam: return None
        return L.onmask(w,k,TR[i][g][:24],f)
    def arm(i,g):
        w,f=wf[g]
        if not w.sam: return 0.
        u=np.zeros((w.H,w.W),bool)
        for r in w.AM.get(f,[]): u|=np.unpackbits(w.SM[r])[:w.W*w.H].reshape(w.H,w.W).astype(bool)
        if not u.any(): return 0.
        return L.share(w,TR[i][g][:24],f,u)
    # pieces
    pieces=[]; held={}; softs={}
    for i,t in TR.items():
        fs=sorted(t); ms=[g for g in fs if g in MT[i]]; cuts=[]
        for a,b in zip(ms,ms[1:]):
            if CG<b-a<=30 and np.linalg.norm(t[a][0,:2]-t[b][0,:2])>CD: cuts.append((a,b)); log["cut"].append(dict(id=i,t0=round(a/FPS,2),t1=round(b/FPS,2),d=round(float(np.linalg.norm(t[a][0,:2]-t[b][0,:2])),2)))
        # tails after last match of each run and before first match
        drop=set(); soft=set()
        R=[]
        for g in fs:
            if R and g-R[-1][-1]<=12: R[-1].append(g)
            else: R.append([g])
        for r in R:
            m=[g for g in r if g in MT[i]]
            if not m: continue
            for ends,ref in ([g for g in r if g>m[-1]],m[-1]),([g for g in r if g<m[0]][::-1],m[0]):
                p=t[ref][0,:2]
                far=[g for g in ends if np.linalg.norm(t[g][0,:2]-p)>CD]
                if len(ends)<4 or not far: continue
                x=next(q for q,g in enumerate(ends) if np.linalg.norm(t[g][0,:2]-p)>.15); tl=ends[x:]
                sh=[onm(i,g) for g in tl[::3]]; sh=[v for v in sh if v is not None and v>=0]
                if sh and np.mean([v>=.35 for v in sh])>=.5: softs[(i,ref)]=tl; soft|=set(tl); continue
                drop|=set(tl); log["tail"].append(dict(id=i,t=round(tl[0]/FPS,2),n=len(tl)))
        for g in drop: t.pop(g); 
        fs=[g for g in sorted(t) if g not in soft]; bounds=[fs[0]-1 if fs else 0]; prev=None
        segs=[]; cur=[]; ci=0; cuts=sorted(cuts)
        for g in fs:
            while ci<len(cuts) and g>cuts[ci][1]-1 and cur:
                segs.append((cur,cuts[ci])); cur=[]; ci+=1
            if ci<len(cuts) and cuts[ci][0]<g<cuts[ci][1]: held.setdefault((i,cuts[ci]),[]).append(g); continue
            cur.append(g)
        if cur: segs.append((cur,None))
        for fr,c in segs: pieces.append(dict(id=i,fr=fr,cut=c,nxt=None,prv=None))
    if os.environ.get("IDDBG"):
        for p in pieces:
            if p["id"] in os.environ["IDDBG"].split(","): print("piece",p["id"],round(p["fr"][0]/FPS,2),round(p["fr"][-1]/FPS,2),len(p["fr"]),p["cut"],[round(g/FPS,2) for g in sorted(MT[p["id"]]) if p["fr"][0]<=g<=p["fr"][-1]][-3:])
        print("softs",[(i,round(r/FPS,2),len(tl)) for (i,r),tl in softs.items() if i in os.environ["IDDBG"].split(",")])
    # relink at cuts: candidate pairs among pieces; only pairs where one side is at a cut are looked at
    C=[]
    for x,a in enumerate(pieces):
        ta=TR[a["id"]]; ea=a["fr"][-1]; pa=endp(ta,a["fr"],True); va=vel(ta,a["fr"],True)
        for y,b in enumerate(pieces):
            if x==y: continue
            sb=b["fr"][0]; gap=sb-ea
            if gap<-6 or gap>GAP: continue
            cutrel=a["cut"] is not None or any(p["id"]==b["id"] and p["cut"] is not None and p["fr"][-1]<sb and sb-p["fr"][-1]<=GAP for p in pieces)
            if not cutrel: continue
            tb=TR[b["id"]]; pb=endp(tb,b["fr"],False); d=min(np.linalg.norm(pb-pa),np.linalg.norm(pb-pa-va*max(gap,0)))
            if d>LK+.01*max(gap,0): continue
            C.append((d-(.1 if a["id"]==b["id"] else 0),x,y,gap))
    for d,x,y,gap in sorted(C):
        a,b=pieces[x],pieces[y]
        if a["nxt"] is None and b["prv"] is None:
            # no loop
            q=a; loop=False
            while q["prv"] is not None:
                q=pieces[q["prv"]]
                if q is b: loop=True
            if loop: continue
            a["nxt"]=y; b["prv"]=x
    # chains
    NEW=collections.defaultdict(dict); used={}; DROP=[]
    chains=[]
    for x,p in enumerate(pieces):
        if p["prv"] is None:
            c=[x]
            while pieces[c[-1]]["nxt"] is not None: c.append(pieces[c[-1]]["nxt"])
            chains.append(c)
    chains.sort(key=lambda c:-sum(len(pieces[x]["fr"]) for x in c))
    for c in chains:
        n=sum(len(pieces[x]["fr"]) for x in c); ids=[pieces[x]["id"] for x in c]
        best=collections.Counter()
        for x in c: best[pieces[x]["id"]]+=len(pieces[x]["fr"])
        lone=len(c)==1 and pieces[c[0]]["cut"] is None and not any(p["id"]==ids[0] for p in pieces if p is not pieces[c[0]])
        if n<SHORT and not lone and not any(g in MT[ids[0]] for x in c[:1] for g in []):
            fr=[(pieces[x]["id"],g) for x in c for g in pieces[x]["fr"][::3]]
            am=np.mean([arm(i,g) for i,g in fr]); on=[onm(i,g) for i,g in fr]; on=[v for v in on if v is not None and v>=0]
            lm=np.mean([g in ML[i] for i,g in fr])
            if lm<.3 and (am>.3 or (on and np.mean(on)<.2)):
                log["fake"].append(dict(id=ids[0],t=round(pieces[c[0]]["fr"][0]/FPS,2),n=n,arm=round(float(am),2))); continue
        lab=next((i for i,_ in best.most_common() if i not in used),None)
        if lab is None: lab=best.most_common(1)[0][0]+"c%d"%len(used); proto[lab]=proto[best.most_common(1)[0][0]]; log["new"].append(dict(id=lab,t=round(pieces[c[0]]["fr"][0]/FPS,2),n=n))
        used[lab]=1
        for q,x in enumerate(c):
            p=pieces[x]; t=TR[p["id"]]; p["lab"]=lab
            for g in p["fr"]: NEW[lab][g]=t[g]
            if q+1<len(c):
                nx=pieces[c[q+1]]
                if nx["id"]==p["id"] and p["cut"] is not None:
                    for g in held.get((p["id"],p["cut"]),[]): NEW[lab][g]=t[g]
                if nx["id"]!=p["id"] or True:
                    log["link"].append(dict(a=p["id"],b=nx["id"],t=round(p["fr"][-1]/FPS,2),gap=nx["fr"][0]-p["fr"][-1]))
    # soft tails: kept unless somebody else took over that spot
    for (i,ref),tl in softs.items():
        p=next((p for p in pieces if p["id"]==i and ref in p["fr"]),None)
        if p is None: continue
        side="nxt" if tl[0]>ref else "prv"
        lab=p.get("lab")
        if lab is None: log["tail"].append(dict(id=i,t=round(tl[0]/FPS,2),n=len(tl),soft=2)); continue
        if p[side] is not None and ref in (p["fr"][-1],p["fr"][0]): log["tail"].append(dict(id=i,t=round(tl[0]/FPS,2),n=len(tl),soft=1)); continue
        for g in tl: NEW[lab][g]=TR[i][g]
    # write back
    for (wa,i),o in OB.items(): o["poses"]={}; o["boxes"]=[]
    for i,t in NEW.items():
        for g,J in sorted(t.items()):
            w,f=wf[g]; o=OB.get((w.a,i))
            if o is None:
                o=dict({x:y for x,y in proto[i].items() if x not in("poses","boxes","low_conf")},poses={},boxes=[],id=i); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
            o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
            o["boxes"].append(dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)]))
    for w in Ws:
        s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/idfix/{k}.json","w")); print(k,{x:len(v) for x,v in log.items()},"tailframes",sum(x["n"] for x in log["tail"]),flush=True)
