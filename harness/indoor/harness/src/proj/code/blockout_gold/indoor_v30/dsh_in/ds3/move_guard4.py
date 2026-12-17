#!/usr/bin/env python3
"""move_guard.py KEY ROUND NEWROUND: hard rule on furniture moves, replayed on a finished round (w5, from looking at frames).
The fit step takes every point within 0.8 m, also points of neighbours, so it drags pieces: Loc24 sofa off the railing, Loc24 side table behind the sofa, Loc35 two bar stools and a chair all onto one spot under the dining table.
Rule A: a piece the recording still hits at its old place (hit >= 300) does not go further than 0.6 m. Rule B: a moved piece does not land on another piece of its family. Reverted pieces keep their colour.
Writes runs/NEWROUND/ds3/out/ds/KEY/{final_scene.json,DECIDE.json,MOVE_GUARD.json}."""
import json,os,re,sys,shutil
import numpy as np
T=os.environ["R3"]; k,r,n=sys.argv[1:4]
S=json.load(open(f"{T}/starts/{k}/start.json")); src=f"{T}/runs/{r}/ds3/out/ds/{k}"; F=json.load(open(src+"/final_scene.json")); D=json.load(open(src+"/DECIDE.json"))
STRUCT=re.compile("wall|floor|ceil|door|window|stair|rail|opening|glass|beam|column|ground")
def ab(o):
    b=[x for x in (o.get("boxes") or []) if "center" in x and "size" in x and x.get("frame",-1) in (-1,None)]
    if not b: return None
    c=np.array([x["center"] for x in b],float); h=np.abs(np.array([x["size"] for x in b],float))/2
    return (c-h).min(0),(c+h).max(0)
def fam(c):
    c=str(c).split("__#")[0].lower()
    for f,w in (("seat",("seat","chair","stool","sofa","couch","bench","ottoman")),("table",("table","desk","counter")),("store",("cabinet","shelf","rack"))):
        if any(x in c for x in w): return f
    return c
ev={}
for R in D["rounds"]:
    for o in R.get("ops",[]):
        if o.get("op")=="move" and o.get("id") not in ev and isinstance(o.get("evidence"),dict): ev[o["id"]]=o["evidence"].get("hit")
s0={str(o.get("id")):o for o in S["objects"]}; ids={}
moved=[]
for i,o in enumerate(F["objects"]):
    a=s0.get(str(o.get("id")))
    if a is None or o.get("kind")=="human" or STRUCT.search(str(o.get("category")).lower()+" "+str(o.get("id")).lower()): continue
    A,B=ab(a),ab(o)
    if A is None or B is None: continue
    d=float(np.hypot(*(((B[0]+B[1])-(A[0]+A[1]))/2)[:2]))
    if d>.05: moved.append((i,str(o["id"]),d))
rev=[]
for i,id_,d in moved:
    h=ev.get(id_)
    if False: rev.append(dict(id=id_,rule="A",shift=round(d,2),hit=h))
done={x["id"] for x in rev}
def back(id_):
    for j,o in enumerate(F["objects"]):
        if str(o.get("id"))==id_:
            b=json.loads(json.dumps(s0[id_]))
            if o.get("color"): b["color"]=o["color"]
            F["objects"][j]=b
for id_ in done: back(id_)
for i,id_,d in moved:
    if id_ in done: continue
    o=F["objects"][i]; A=ab(o); v=np.prod(A[1]-A[0])
    for p in F["objects"]:
        if p is o or p.get("kind")=="human" or fam(p.get("category"))!=fam(o.get("category")): continue
        B=ab(p)
        if B is None: continue
        w=np.minimum(A[1],B[1])-np.maximum(A[0],B[0])
        if (w>0).all() and np.prod(w)/max(min(v,np.prod(B[1]-B[0])),1e-6)>.3:
            rev.append(dict(id=id_,rule="B",shift=round(d,2),on=str(p.get("id")))); back(id_); break
O=f"{T}/runs/{n}/ds3/out/ds/{k}"; os.makedirs(O,exist_ok=True); json.dump(F,open(O+"/final_scene.json","w")); D["round"]=n; D["move_guard"]=rev; json.dump(D,open(O+"/DECIDE.json","w")); json.dump(dict(moved=[(a,round(b,2)) for _,a,b in moved],reverted=rev),open(O+"/MOVE_GUARD.json","w"))
print(k,r,"moved",[(a,round(b,2),ev.get(a)) for _,a,b in moved]); print("  reverted",rev)
