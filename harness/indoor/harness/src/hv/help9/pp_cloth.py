#!/usr/bin/env python
"""pp_cloth.py SCENE_T: person clothes from the photo (palette colours on every person). Id pass on sample frames, rows between neck and hip = shirt, below hip = legs, eroded, per-frame median, median over frames. Writes o["cloth"]; render_dg.py applies it. Detector: person with no cloth field = palette colour. Render copy only."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,os,json,math,numpy as np,cv2
P=(V2B_PROJ)
for p in (f"{P}/code/common/scripts",f"{P}/code/blockout_gold/blk_v17",f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"): sys.path.insert(0,p)
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
f=sys.argv[1]; sc=json.load(open(f)); fr=sc["frames"]; raster=GR.Raster("cuda")
inv=lambda p,lam=.85:min(max(-math.log(max(1-min(p,.985)**1.6,1e-3))/(1.9*lam),.025),2.5)
O=sc["objects"]; Hh={i:o for i,o in enumerate(O) if o.get("kind")=="human" and o.get("poses")}
acc={i:{"shirt":[],"legs":[],"head":[]} for i in Hh}; fs=[x["frame"] for x in fr[::max(1,len(fr)//48)]]; byf={x["frame"]:x for x in fr}
for k in range(0,len(fs),16):
    ch=fs[k:k+16]; r=GR.passes(json.loads(json.dumps(sc)),ch,.5,raster=raster,scene_dir=os.path.dirname(os.path.abspath(f)),shade=False)
    for g in ch:
        idx=r[g][1]; idx=idx.cpu().numpy() if hasattr(idx,"cpu") else np.asarray(idx); ph=cv2.imread(byf[g]["image"])
        if ph is None: continue
        h,w=idx.shape; ph=cv2.resize(ph,(w,h),interpolation=cv2.INTER_AREA); F=byf[g]; T=np.array(F["c2w"],float); K=np.array(F["K"],float); sy=h/sc["height"]
        for i,o in Hh.items():
            J=o["poses"].get(str(g))
            if J is None: continue
            m=cv2.erode((idx==i+1).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            if m.sum()<40: continue
            J=np.array(J,float); q=(J[[12,0]]-T[:3,3])@T[:3,:3]
            yn,yh=[(K[1,1]*a[1]/max(a[2],.05)+K[1,2])*sy if a[2]>.05 else None for a in q]
            rows=np.arange(h)[:,None]
            if yn is None or yh is None or yh-yn<6: continue
            for nm,sel in (("shirt",(rows>yn)&(rows<yh)),("legs",rows>=yh),("head",rows<=yn)):
                mm=m&sel
                if mm.sum()>=25: acc[i][nm].append(np.median(ph[mm],0)[::-1]/255)
rep={}
for i,o in Hh.items():
    c={k:[inv(float(x)) for x in np.median(np.array(v),0)] for k,v in acc[i].items() if len(v)>=3}
    if c: o["cloth"]=c
    rep[str(o["id"])]={k:["#%02x%02x%02x"%tuple(int(x*255) for x in np.median(np.array(v),0)),len(v)] for k,v in acc[i].items() if v}
best=max(Hh.values(),key=lambda o:len(o.get("poses") if o.get("cloth") else ()),default=None)
for o in Hh.values():  # too few visible samples (Loc35 161.2 one green frame): same colours as the best seen person of this window
    if best is not None and best.get("cloth"):
        for k,v in best["cloth"].items(): o.setdefault("cloth",{}).setdefault(k,v)
json.dump(sc,open(f,"w")); print("cloth3",rep)
