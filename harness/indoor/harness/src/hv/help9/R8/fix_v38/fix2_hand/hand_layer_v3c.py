#!/usr/bin/env python
"""hand_layer_v3c.py WIN IN OUT LOG [--mode on|off]   (v3b = v3 + 'human arm' dets also count (SAM misses mocap-gloved hands:
 Loc46 piano hands dropped by v3) + when a hand frame is dropped, the same side's wearer forearm/uarm boxes of that frame go too (Loc17: v3 left
 floating black forearm stubs). Base v3 note follows.)  (fix3 after a second check of the results)
= hand_layer.py v2 (--mode on: scale up wearer objects cut by the renderer's 0.12 m min_size, picture-identical) PLUS a photo gate:
 for every wearer hand object that v2 rescued (hl_k set, category human_hand), a frame's box is kept only if the SAM 'hand' /
 'gloved hand' detection (score >= 0.5) of that frame contains the projected box centre (det box grown by 25 % of its size + 20 px).
 Frames without such a detection are dropped from that hand (v2 Loc26 m00fg0l: no hand in the photo, a floating hand on the counter).
 If fewer than 3 frames survive, the hand object is restored to its v2-unrescued state (dropped: same as before the fix).
--mode off is identical to v2."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,subprocess,os,numpy as np
a=[x for x in sys.argv[1:] if not x.startswith("--")]; WIN,IN,OUT,LOG=a[:4]
MODE=sys.argv[sys.argv.index("--mode")+1] if "--mode" in sys.argv else "on"
V2=os.path.join(os.path.dirname(os.path.abspath(__file__)),"hand_layer.py")
r=subprocess.run([sys.executable,V2,WIN,IN,OUT,LOG,"--mode",MODE],capture_output=True,text=True)
if r.returncode: sys.stderr.write(r.stderr); sys.exit(r.returncode)
if MODE=="off": print(r.stdout.strip()); sys.exit(0)
SMIN=.5; GROW=0.; PAD=None; KEEPMIN=3   # v3c: PAD = 0.2*W (keep roughly placed hands when the photo has a hand nearby; only drop hands with no photo hand at all near)
K=WIN.rsplit("_",2)[0]; P=(V2B_HV + "/help9/pp10/")+WIN
s=json.load(open(OUT)); rep=json.load(open(LOG)); FR=s["frames"]; n=len(FR); rep["v3"]={}
try: sam=json.load(open(P+"/sam/"+K+".json"))
except Exception: sam=None
if sam is None or (sam.get("W"),sam.get("H"))!=(s["width"],s["height"]) or any(int(f["frame"])!=i for i,f in enumerate(FR)):
    rep["v3_note"]="no sam / size or frame mapping not verified: v2 output kept"; json.dump(rep,open(LOG,"w"),indent=1)
    print(json.dumps(dict(win=WIN,v3="skipped"))); sys.exit(0)
H={}; PAD=.2*s["width"]
for d in sam["dets"]:
    if d.get("prompt") in("hand","gloved hand","human arm") and d["score"]>=SMIN and 0<=int(d["j"])<n:
        b=d["box"]; w,h=b[2]-b[0],b[3]-b[1]; g=GROW*max(w,h)+PAD; H.setdefault(int(d["j"]),[]).append((b[0]-g,b[1]-g,b[2]+g,b[3]+g))
def uv(j,c):
    M=np.array(FR[j]["c2w"],float); Kc=np.array(FR[j]["K"],float); p=M[:3,:3].T@(np.array(c,float)-M[:3,3])
    return None if p[2]<=.02 else (Kc[0,0]*p[0]/p[2]+Kc[0,2],Kc[1,1]*p[1]/p[2]+Kc[1,2])
keep=[]; DROP={}
for o in s["objects"]:
    if not (str(o.get("id","")).startswith("wearer_") and o.get("category")=="human_hand" and "hl_k" in o): keep.append(o); continue
    nb=[]; drop=0
    for b in o["boxes"]:
        j=b.get("frame",-1); q=uv(j,b["center"]) if 0<=j<n else None
        if q is not None and any(x0<=q[0]<=x1 and y0<=q[1]<=y1 for x0,y0,x1,y1 in H.get(j,[])): nb.append(b)
        else: drop+=1; DROP.setdefault(str(o["id"])[-1],set()).add(j)
    if len(nb)<KEEPMIN:
        DROP.setdefault(str(o["id"])[-1],set()).update(b.get("frame",-1) for b in nb)
        rep["v3"][o["id"]]=dict(kept=len(nb),dropped=drop,action="removed (as before the fix: renderer would cut it)"); continue
    o["boxes"]=nb; rep["v3"][o["id"]]=dict(kept=len(nb),dropped=drop); keep.append(o)
arm=0
for o in keep:
    i=str(o.get("id",""))
    if i.startswith("wearer_") and o.get("category")=="human_forearm" and i[-1] in DROP:
        nb=[b for b in o["boxes"] if b.get("frame",-1) not in DROP[i[-1]]]; arm+=len(o["boxes"])-len(nb); o["boxes"]=nb
keep=[o for o in keep if not (str(o.get("id","")).startswith("wearer_") and o.get("category")=="human_forearm" and not o["boxes"])]
rep["v3_arm_frames_dropped"]=arm
s["objects"]=keep
json.dump(s,open(OUT,"w")); json.dump(rep,open(LOG,"w"),indent=1)
print(json.dumps(dict(win=WIN,v3=rep["v3"])))
