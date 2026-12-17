#!/usr/bin/env python
"""pp_tint.py SCENE_PP OUT: harness step, wearer hand, sleeve and phone colours from the photo (glove is black, phone screen is lit). Render id pass on sampled frames, photo median where each wearer piece is the visible one, write rgb (albedo through the same tone inverse as render_dg). Writes color field too; report in OUT.tint.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,os,json,math,numpy as np,cv2
P=(V2B_PROJ)
for p in (f"{P}/code/common/scripts",f"{P}/code/blockout_gold/blk_v17",f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"): sys.path.insert(0,p)
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
inp,out=sys.argv[1:3]; sc=json.load(open(inp)); fr=sc["frames"]; raster=GR.Raster("cuda")
inv=lambda p,lam=.85:min(max(-math.log(max(1-min(p,.985)**1.6,1e-3))/(1.9*lam),.025),2.5)
O=sc["objects"]; W={i:str(o.get("id")) for i,o in enumerate(O) if str(o.get("id")).startswith("wearer_")}
fam=lambda s:"phone" if "phone" in s else "hand" if ("hand" in s or "grip" in s) else "arm"
acc={}; fs=[f["frame"] for f in fr[::max(1,len(fr)//60)]]; byf={f["frame"]:f for f in fr}
for k in range(0,len(fs),16):
    ch=fs[k:k+16]; r=GR.passes(json.loads(json.dumps(sc)),ch,.5,raster=raster,scene_dir=os.path.dirname(os.path.abspath(inp)),shade=False)
    for g in ch:
        idx=r[g][1]; idx=idx.cpu().numpy() if hasattr(idx,"cpu") else np.asarray(idx); ph=cv2.imread(byf[g]["image"])
        if ph is None: continue
        ph=cv2.resize(ph,(idx.shape[1],idx.shape[0]),interpolation=cv2.INTER_AREA)
        for i,s in W.items():
            m=cv2.erode((idx==i+1).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            if m.sum()>=30: acc.setdefault(fam(s),[]).append(np.median(ph[m],0)[::-1])
col={k:np.median(np.array(v),0)/255 for k,v in acc.items() if len(v)>=3}; rep={k:["#%02x%02x%02x"%tuple(int(c*255) for c in v),len(acc[k])] for k,v in col.items()}
n=0
for i,s in W.items():
    c=col.get(fam(s))
    if c is None: continue
    o=O[i]; a=[inv(float(x)) for x in c]; o["color"]=rep[fam(s)][0]; n+=1
    for p in o.get("lparts") or []: p["rgb"]=a
    o["tint_rgb"]=a
json.dump(sc,open(out,"w")); json.dump(rep,open(out+".tint.json","w")); print("tint",n,rep,sorted(set(W.values()))[:9])
