#!/usr/bin/env python
"""pe.py SCENE KEY...: photo error of placed bodies. Detection tied to the y7 body; for each scene: head/neck/pelvis pixel error over detection height, kp err. Prints counts; d17/pe/SCENE_KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,collections
import numpy as np
A=sys.argv; sys.argv=A[:1]
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11"))
import plink as L, pmatch as M
os.chdir((V2B_HV + "/help9")); os.makedirs("d17/pe",exist_ok=True); SC=A[1]
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def H(s): return {str(o["id"]):o for o in s["objects"] if o.get("kind")=="human" and o.get("poses") and not isgt(o)}
for k in A[2:]:
    n=bad=lost=0; ey=[];es=[];ev=[]
    for w in L.load(k):
        p=f"{w.N}/{SC}"
        if SC=="scene_s9.json" and os.path.exists(p+".pre"): p+=".pre"
        Y=H(json.load(open(f"{w.N}/scene_y7.json"))); S=H(json.load(open(p))); D,_=M.dets(w.N)
        for f in range(w.n):
            By={i:np.array(o["poses"][str(f)],float)[:24] for i,o in Y.items() if str(f) in o["poses"]}; Bs={i:np.array(o["poses"][str(f)],float)[:24] for i,o in S.items() if str(f) in o["poses"]}
            if not By or not D.get(f): continue
            ay=M.assign(w.K,w.T[f],By,D[f]); a_=M.assign(w.K,w.T[f],Bs,D[f]); ds={(d["t"],d["i"]):(i,e) for i,(d,e) in a_.items()}
            for iy,(d,e0) in ay.items():
                n+=1; q=ds.get((d["t"],d["i"]))
                if q is None: lost+=1; ev.append((round(w.a+f/15,2),iy,None,round(e0,3))); continue
                ey.append(e0); es.append(q[1])
                if q[1]>.15 and q[1]>1.5*max(e0,.02): bad+=1; ev.append((round(w.a+f/15,2),q[0],round(q[1],3),round(e0,3)))
    json.dump(ev,open(f"d17/pe/{SC}_{k}.json","w"))
    print(k,SC,"dets",n,"worse",bad,"lost",lost,"err med/p90 y7",np.round(np.percentile(ey,[50,90]),3).tolist(),"new",np.round(np.percentile(es,[50,90]),3).tolist(),flush=True)
