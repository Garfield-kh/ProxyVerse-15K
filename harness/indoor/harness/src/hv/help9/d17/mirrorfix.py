#!/usr/bin/env python
"""mirrorfix.py IN OUT KEY...: people seen in a mirror are not people in the room (Loc04 pq8 246-258 s, Loc31 pq5 / pq5x5 88-104 s; photo seen).
check : mirror boxes of the scene, corners in front of the camera, hull in the picture, mirror within 6 m. A frame is in the mirror when >= 75% of the joints that are in the picture lie in the hull (>= 8 joints in the picture). A run of an id (gap <= 15 frames) with >= 15 such frames and >= 50% of its in-picture frames.
repair: the run is removed. GT bodies are not touched. Log d17/mirror/fix_KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,itertools,collections
import numpy as np,cv2
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); os.chdir((V2B_HV + "/help9")); import plink as L
IN,OUT=A[1:3]; FPS=15; os.makedirs("d17/mirror",exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
for k in A[3:]:
    Ws=L.load(k); S={}; wf={}; TR=collections.defaultdict(dict); OB={}; MI={}; log=[]
    for w in Ws:
        s=S[w.a]=json.load(open(f"{w.N}/{IN}")); Ms=[]
        for f in range(w.n): wf[w.a*FPS+f]=(w,f)
        for o in s["objects"]:
            if "mirror" in str(o.get("category")):
                for b in o.get("boxes") or []:
                    c=np.array(b["center"],float); h=np.array(b["size"],float)/2; R=np.array(b.get("R",np.eye(3)),float).reshape(3,3)
                    Ms.append(np.array([c+R@(h*np.array(x)) for x in itertools.product((-1,1),repeat=3)]))
            if o.get("kind")=="human" and o.get("poses") and not isgt(o):
                i=str(o["id"]); OB[(w.a,i)]=o
                for f,J in o["poses"].items():
                    if int(f)<w.n: TR[i][w.a*FPS+int(f)]=np.array(J,float)
        MI[w.a]=Ms
    def inm(g,J):
        w,f=wf[g]; u,v,ok=L.pix(w,J[:24],f)
        if ok.sum()<8: return None
        T=w.T[f]
        for C in MI[w.a]:
            if np.linalg.norm(C.mean(0)-T[:3,3])>6: continue
            q=(C-T[:3,3])@T[:3,:3]
            if (q[:,2]<.15).any(): continue
            hull=cv2.convexHull(np.c_[w.K[0,0]*q[:,0]/q[:,2]+w.K[0,2],w.K[1,1]*q[:,1]/q[:,2]+w.K[1,2]].astype(np.float32))
            if np.mean([cv2.pointPolygonTest(hull,(float(x),float(y)),False)>=0 for x,y in zip(u[ok],v[ok])])>=.75: return True
        return False
    for i,t in TR.items():
        R=[]
        for g in sorted(t):
            if R and g-R[-1][-1]<=15: R[-1].append(g)
            else: R.append([g])
        for r in R:
            v=[inm(g,t[g]) for g in r[::2]]; v=[x for x in v if x is not None]
            if not v or sum(v)*2<15 or np.mean(v)<.5: continue
            for g in r:
                w,f=wf[g]; o=OB[(w.a,i)]; o["poses"].pop(str(f),None); o["boxes"]=[b for b in o.get("boxes",[]) if int(b["frame"])!=f]
            log.append(dict(id=i,t0=round(r[0]/FPS,2),t1=round(r[-1]/FPS,2),n=len(r),share=round(float(np.mean(v)),2)))
    for w in Ws:
        s=S[w.a]; s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        p=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(p,"w")); os.replace(p,f"{w.N}/{OUT}")
    json.dump(log,open(f"d17/mirror/fix_{k}.json","w")); print(k,"mirror runs",len(log),log[:6],flush=True)
