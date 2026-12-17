#!/usr/bin/env python
"""tail.py IN OUT KEY...: a person must not vanish while still in the picture, and must not slide at the end of a track. Not for GT bodies. Log d12/tail/KEY.json.
trim : last frames of a run (up to TRIM) where the root moves faster than VMAX m/frame in the world are the detector losing the person: removed. Seen Loc04 pq0 60.5-60.7.
hold : after the end (and before the start) of a run the body keeps its pose and carries on in the world at its own speed, slowing down, until it is out of the picture. Camera turning away takes it out by itself. Seen Loc24 pq0 211.7.
stop : the part of the body inside the picture has no person mask under it for BADN frames in a row -> nothing is there; those frames go. Also stops at another body or at the next run of the same id, and after MAXF frames."""
import os
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys
sys.path.insert(0,(V2B_HV + "/help9/d12"))
A=sys.argv; sys.argv=A[:1]
from armlib import *
os.chdir((V2B_HV + "/help9")); IN,OUT=A[1:3]; KEYS=A[3:]; VMAX=.15; TRIM=12; MAXF=45; BADN=4; SH=.25; DAMP=.9; FPS=15; MINRUN=15
os.makedirs("d12/tail",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def nomask(w,J,f):
    """the part of the body inside the picture has no person mask under it; False when too little of it is inside to say"""
    u,v,ok=L.pix(w,L.body(J[:24]),f)
    if ok.sum()<8: return False
    m=L.mask(w,f); return float(m[v[ok].astype(int),u[ok].astype(int)].mean())<SH
for k in KEYS:
    Ws=L.load(k); log=[]; S={}; wf={}; has=L.sam
    for w in Ws:
        S[w.a]=json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
    TR=collections.defaultdict(dict); OB={}
    for w in Ws:
        for o in S[w.a]["objects"]:
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                i=str(o["id"]); OB[(w.a,i)]=o
                for f in o["poses"]: TR[i][w.a*FPS+int(f)]=np.array(o["poses"][f],float)
    occ=collections.defaultdict(set)
    for i,t in TR.items():
        for g in t: occ[g].add(i)
    def put(i,g,J):
        w,f=wf[g]; o=OB.get((w.a,i))
        if o is None:
            src=next(v for (a,q),v in OB.items() if q==i); o=dict({x:y for x,y in src.items() if x not in("poses","boxes","low_conf")},poses={},boxes=[]); S[w.a]["objects"].append(o); OB[(w.a,i)]=o
        o["poses"][str(f)]=np.round(J,4).tolist(); z=J[:24,2]
        o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]+[dict(frame=f,center=[round(float(J[0,0]),4),round(float(J[0,1]),4),round(float((z.min()+z.max())/2),4)],size=[.5,.5,round(float(np.ptp(z)),4)])]; o["boxes"].sort(key=lambda b:int(b["frame"]))
    def rm(i,g):
        w,f=wf[g]; o=OB.get((w.a,i))
        if o: o["poses"].pop(str(f),None); o["boxes"]=[b for b in o["boxes"] if int(b["frame"])!=f]
    for i,t in list(TR.items()):
        gs=sorted(t); R=[]
        for g in gs:
            if R and g-R[-1][-1]<=2: R[-1].append(g)
            else: R.append([g])
        for ri,r in enumerate(R):
            if len(r)<MINRUN: continue
            for side in (1,-1):
                seq=[g for g in (r if side==1 else r[::-1]) if g in t]; n=0
                if len(seq)<MINRUN: continue
                for x in range(1,min(TRIM,len(seq)-5)):      # fast tail, searched from the end inwards
                    if np.linalg.norm(t[seq[-x]][0]-t[seq[-x-1]][0])>VMAX: n=x
                for x in range(1,min(MAXF,len(seq)-5)):      # tail with nothing under it in the photo (Loc04 77.5 s white head)
                    w0,f0=wf[seq[-x]]
                    if L.sam(w0,k) and nomask(w0,t[seq[-x]],f0): n=max(n,x)
                    elif x>n+BADN: break
                nxt=(R[ri+1][0] if ri+1<len(R) else None) if side==1 else (R[ri-1][-1] if ri>0 else None)
                for g in seq[len(seq)-n:]:
                    rm(i,g); occ[g].discard(i); t.pop(g)
                seq=seq[:len(seq)-n]; e=seq[-1]; J=t[e]; b=seq[max(0,len(seq)-9)]; v=(t[e][0]-t[b][0])/max(1,abs(e-b)); v[2]=0
                if np.linalg.norm(v)>VMAX: v=v*VMAX/np.linalg.norm(v)
                add=[]; off=np.zeros(3); bad=0; why="max"; vv=v.copy()
                for x in range(1,MAXF+1):
                    g=e+side*x
                    if g not in wf: why="end"; break
                    if nxt is not None and (g-nxt)*side>=0: why="next"; break
                    w,f=wf[g]; off=off+vv; vv=vv*DAMP; Jn=J+off; u,v_,ok=L.pix(w,Jn[:24],f)
                    if ok.sum()<3: why="out"; break
                    if any(q!=i and np.linalg.norm(TR[q][g][0]-Jn[0])<.5 for q in occ[g] if g in TR[q]): why="other"; break
                    if L.sam(w,k) and nomask(w,Jn,f):
                        bad+=1
                        if bad>=BADN: why="nomask"; add=add[:-(BADN-1)] if BADN>1 else add; break
                    else: bad=0
                    add.append((g,Jn))
                for g,Jn in add: put(i,g,Jn); t[g]=Jn; occ[g].add(i)
                if n or add: log.append(dict(id=i,side=side,t=round(e/FPS,2),trim=n,hold=len(add),why=why))
    for w in Ws:
        s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d12/tail/{k}.json","w")); c=collections.Counter(x["why"] for x in log); print(k,"ends",len(log),"trim frames",sum(x["trim"] for x in log),"hold frames",sum(x["hold"] for x in log),dict(c),flush=True)
