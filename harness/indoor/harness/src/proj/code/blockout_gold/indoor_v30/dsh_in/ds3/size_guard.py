#!/usr/bin/env python3
"""size_guard.py KEY ROUND NEWROUND [--dry]: big furniture of the whole-home start is a template fitted on another recording; when the same piece in this recording gold help (fitted on this recording, centre within 0.6 m, same family) has a long side under 85% of the home piece, swap to the gold help shape and keep id and colour. Loc32 h0_v_couch_3: 2.38 m back against 1.95 m, 99-108 s the sofa ran up to the dining table."""
import json,os,sys,shutil
import numpy as np
T=os.environ["R3"]; k,r,n=sys.argv[1:4]; dry="--dry" in sys.argv
src=f"{T}/runs/{r}/ds3/out/ds/{k}"; F=json.load(open(src+"/final_scene.json")); g=json.load(open(f"{T}/starts/{k}/start_gh.json"))
def fam(c):
    c=str(c).split("__#")[0].lower()
    for f,w in (("seat",("seat","chair","stool","sofa","couch","bench","ottoman")),("table",("table","desk")),("bed",("bed",))):
        if any(x in c for x in w): return f
def geo(o):
    P=o.get("parts") or []; B=[b for b in (o.get("boxes") or []) if "center" in b and b.get("frame",-1) in (-1,None)]
    if not B: return None
    c=np.mean([b["center"] for b in B],0)[:2]; S=[p["size"] for p in P if "size" in p] or [b["size"] for b in B]
    return c,max(max(abs(s[0]),abs(s[1])) for s in S)
G=[(o,geo(o)) for o in g["objects"] if o.get("kind")!="human" and fam(o.get("category")) and geo(o)]
out=[]
for i,o in enumerate(F["objects"]):
    f=fam(o.get("category"))
    if not f or o.get("kind")=="human" or not str(o.get("src","")).startswith("gold_template"): continue
    a=geo(o)
    if not a or a[1]<1.4: continue
    c=[(np.linalg.norm(a[0]-b[0]),p,b) for p,b in G if fam(p.get("category"))==f and np.linalg.norm(a[0]-b[0])<.6]
    if not c: continue
    d,p,b=min(c,key=lambda x:x[0])
    if b[1]<.85*a[1]:
        out.append(dict(id=str(o["id"]),gh=str(p["id"]),home_long=round(a[1],2),gh_long=round(b[1],2),dist=round(float(d),2)))
        if not dry:
            q=json.loads(json.dumps(p)); q["id"]=o["id"]; q["src"]="gold_help_size"
            if o.get("color"): q["color"]=o["color"]
            F["objects"][i]=q
print(k,r,out)
if not dry:
    O=f"{T}/runs/{n}/ds3/out/ds/{k}"; os.makedirs(O,exist_ok=True); json.dump(F,open(O+"/final_scene.json","w")); shutil.copy(src+"/DECIDE.json",O+"/DECIDE.json"); json.dump(out,open(O+"/SIZE_GUARD.json","w"))
