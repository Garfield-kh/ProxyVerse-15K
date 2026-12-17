#!/usr/bin/env python
"""ego_hand.py N: EgoBody window, wearer forearm + hand from GT SMPL-X joints (wearer_gt.npz), on frames where any hand joint is in view (+-3 frames). foodlab 54 s: photo has the hand, model had none; pp_egomerge only counted wrists. Writes into N/scene_pp.json, idempotent. Colours come after from pp_tint. Not for public pages."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import json,sys,re,numpy as np
N=sys.argv[1]; f=N+"/scene_pp.json"; s=json.load(open(f)); fr=s["frames"]; W,H=s["width"],s["height"]
src=open((V2B_HV + "/pp_v35/code/pp_hand.py")).read(); a=src.index("def lparts(sd,grip):"); b=src.index("    return PR\n",a)+len("    return PR\n")
SKIN=[.6,.45,.4]; exec(src[a:b])
s["objects"]=[o for o in s["objects"] if not str(o.get("id")).startswith("wearer_")]
import os
if os.path.exists(N+"/hand.json"):
    h=[o for o in json.load(open(N+"/hand.json"))["objects"] if str(o.get("id")).startswith("wearer_")]
    if h:
        s["objects"]+=h; json.dump(s,open(f,"w")); print("EGO_HAND sam",N,{o["id"]:len(o["boxes"]) for o in h}); sys.exit(0)
z=np.load(N+"/wearer_gt.npz"); idx=[int(i) for i in z["idx"]]; JJ=z["J"]; S={"L":(25,20,18),"R":(40,21,19)}; rep={}
un=lambda v:v/max(np.linalg.norm(v),1e-6)
for sd,(hb,wr,el) in S.items():
    vis=[]
    for i,J in zip(idx,JJ):
        T=np.array(fr[i]["c2w"]); K=np.array(fr[i]["K"]); q=(J[hb:hb+15]-T[:3,3])@T[:3,:3]; d=np.maximum(q[:,2],.05)
        u=K[0,0]*q[:,0]/d+K[0,2]; v=K[1,1]*q[:,1]/d+K[1,2]; vis.append(bool(((q[:,2]>.05)&(u>=0)&(u<W)&(v>=0)&(v<H)).any()))
    vis=np.array(vis); on=np.convolve(vis,np.ones(7),"same")>0; rep[sd]=[int(vis.sum()),int(on.sum())]
    if not on.any(): continue
    Bh=[];Bf=[]
    for k in np.where(on)[0]:
        J=JJ[k]; g=fr[idx[k]]["frame"]; w=J[wr]; x=un(J[hb+3]-w); ac=J[hb]-J[hb+6]; y=ac if sd=="R" else -ac; y=un(y-x*(y@x)); zz=np.cross(x,y)
        Bh.append(dict(frame=g,center=(w+x*.09).round(4).tolist(),size=[.18,.1,.04],R=np.c_[x,y,zz].round(5).tolist()))
        e=J[el]; v=w-e; L=float(np.linalg.norm(v)); x2=un(v); y2=un(np.cross(x2,[0,0,1.])); Bf.append(dict(frame=g,center=((w+e)/2).round(4).tolist(),size=[round(L,4),.055,.055],R=np.c_[x2,y2,np.cross(x2,y2)].round(5).tolist()))
    base=dict(kind="dynamic",layer="human",wearer=True,template="hand_v4",provenance=dict(src="ego_hand: EgoBody GT SMPL-X joints"))
    s["objects"].append(dict(base,id=f"wearer_hand_{sd}",boxes=Bh,category="human_hand",lparts=lparts(sd,0),lparts_size=[.18,.1,.04]))
    s["objects"].append(dict(base,id=f"wearer_forearm_{sd}",boxes=Bf,category="human_forearm",lparts=[dict(shape="cyl",axis=0,center=[0,0,0],size=[.26,.045,.045],R=np.eye(3).tolist(),rgb=SKIN)],lparts_size=[.26,.045,.045]))
json.dump(s,open(f,"w")); print("EGO_HAND",N,rep)
