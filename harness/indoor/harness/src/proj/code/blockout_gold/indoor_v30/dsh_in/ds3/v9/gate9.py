#!/usr/bin/env python
"""gate9.py KEY ROUND NEW: gate8 without the answer scene. Route 3 used the reference's gap table as trigger; replaced by: camera passes through the solid in >=1 frame, the sensor never lands on the piece (n_all 0), photos say the view goes past it (no>=1, yes 0). dev count on 21 recordings: DeepSeek side 2 (Loc25 walls, both real), reference side 0 false alarms. Misses 2 of the 4 pieces the old route took (Loc31 wall, Loc35 closure).
1 block: blockd hits are deleted only if photos say no twice, none says yes, and the sensor over the recording hardly lands on the piece (on_all<.15 with n_all>=2). Same test on the reference's 21 scenes: 0 hits.
2 fallback: a piece moved or resized from the start goes back to the start if the sensor lands clearly less on it than before (on share down >=.15 with at least 6 frames each). Depth is a guard here: only sends a change back, never makes one.
Writes runs/NEW/ds3/out/ds/KEY/{final_scene.json,DECIDE.json,GATE8.json}."""
import sys,os,json,shutil,subprocess,numpy as np
X=os.environ["X"]; T=os.environ["R3"]; PY=os.environ["PY"]; sys.path.insert(0,X); sys.path.insert(0,X+"/v6"); import eye3,gone5
K,R,N=sys.argv[1:4]; s=f"{T}/runs/{R}/ds3/out/ds/{K}"; o=f"{T}/runs/{N}/ds3/out/ds/{K}"; os.makedirs(o,exist_ok=True); F=json.load(open(s+"/final_scene.json")); S={str(q["id"]):q for q in json.load(open(f"{T}/starts/{K}/start.json"))["objects"]}
G=dict(deleted=[],kept=[],reverted=[]); E=eye3.Eye(K)
def on(q):
    Q=gone5.pts(q,eye3,4); Q=Q[::max(1,len(Q)//600)]; L=[v for v in gone5.scan(E,Q,4,4.5) if v["blk"]<.5]
    return (float(np.mean([v["on"] for v in L])),len(L)) if L else (None,0)
def bb(q):
    Y=eye3.corners(q); return None if Y is None else (Y.min(0),Y.max(0))
for i,q in enumerate(F["objects"]):
    p=S.get(str(q["id"]))
    if p is None or q.get("kind") in("human","dynamic"): continue
    a,b=bb(p),bb(q)
    if a is None or b is None or (np.linalg.norm((a[0]+a[1])/2-(b[0]+b[1])/2)<.1 and np.abs((a[1]-a[0])-(b[1]-b[0])).max()<.1): continue
    x,nx=on(p); y,ny=on(q)
    if x is not None and y is not None and nx>=6 and ny>=6 and x-y>=.15:
        F["objects"][i]=p; G["reverted"].append(dict(id=str(q["id"]),on_start=round(x,2),on_new=round(y,2)))
p0=f"{o}/pre_gate.json"; json.dump(F,open(p0,"w")); hf=f"{o}/block.jsonl"
subprocess.run([PY,X+"/v8/blockd.py",K,p0,hf],check=True,capture_output=True)
rm=set()
for l in open(hf):
    r=json.loads(l)
    if not r["hit"]: continue
    if not (r["no"]>=2 and r["yes"]==0 and (r.get("n_all") or 0)>=2 and (r.get("on_all") if r.get("on_all") is not None else 1)<.15): G["kept"].append(r); continue     # the photo answer alone hit 31 pieces on the reference too (sinks, counters, walls, a fridge the wearer "walks through"): needs the sensor to confirm nothing is there
    rm.add(r["id"]); G["deleted"].append(r)
have={str(q["id"]) for q in F["objects"]}; ww=[str(q["id"]) for q in F["objects"] if __import__("re").search("wall|partition|closure",str(q.get("category")).lower()+" "+str(q["id"]).lower()) and not __import__("re").search("foundation|window|door|glass|railing|ceiling|floor",str(q.get("category")).lower()) and q.get("kind")!="human" and str(q["id"]) not in rm]
if ww:
    h2=f"{o}/block_w.jsonl"; subprocess.run([PY,X+"/v8/blockd.py",K,p0,h2],check=True,capture_output=True,env=dict(os.environ,ONLY=",".join(ww)))
    for l in open(h2):
        r=json.loads(l)
        if r["hit"] and r["walked"]>=1 and not (r.get("n_all") or 0): rm.add(r["id"]); G["deleted"].append(dict(r,why="walked_no_sensor"))
F["objects"]=[q for q in F["objects"] if str(q["id"]) not in rm]
json.dump(F,open(o+"/final_scene.json","w")); shutil.copy(s+"/DECIDE.json",o+"/DECIDE.json"); json.dump(G,open(o+"/GATE8.json","w"),ensure_ascii=False)
print(K,"deleted",[d["id"] for d in G["deleted"]],"kept",[d["id"] for d in G["kept"]],"reverted",[d["id"] for d in G["reverted"]])
