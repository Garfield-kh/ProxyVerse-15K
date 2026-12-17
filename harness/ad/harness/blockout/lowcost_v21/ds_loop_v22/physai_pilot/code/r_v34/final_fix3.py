

import json,os,sys,math
RE=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/registry_eval3"); sys.path.insert(0,RE)
import reglib as RL, detectors as DT
K,SEED,CAND,OUT=sys.argv[1:5]; NEAR=float(os.environ.get("FIX3_NEAR",15)); ROAD_MAX=float(os.environ.get("FIX3_ROAD_MAX",100)); OK={"building","wall"}
ri0=DT.road_intrusion(RL.Ctx(SEED,key=K)); CAP=max(ri0["n_bld"],1); s0=[i["at"][:2] for i in ri0["items"] if i["kind"]=="bld_on_road"]
S=json.load(open(CAND)); tmp=OUT+".tmp.json"; log=[]
def ri(): json.dump(S,open(tmp,"w")); return DT.road_intrusion(RL.Ctx(tmp,key=K))
def vol(o):
    P=o.get("parts") or []
    return sum(p["size"][0]*p["size"][1]*p["size"][2] for p in P if p.get("size")) if P else 1e9
cur=ri(); log.append(("start",cur["n_bld"],CAP))
for it in range(6):
    if cur["n_bld"]<=CAP: break
    new=[i for i in cur["items"] if i["kind"]=="bld_on_road" and i["area_m2"]<=ROAD_MAX and all(math.hypot(i["at"][0]-a[0],i["at"][1]-a[1])>NEAR for a in s0)]
    if not new: log.append(("no_new_item",)); break
    i=min(new,key=lambda x:x["area_m2"]); done=False; by={o.get("id"):o for o in S["objects"]}
    for d in sorted([d for d in i["ids"] if d in by and by[d].get("category") in OK],key=lambda d:vol(by[d])):
        keep=S["objects"]; S["objects"]=[o for o in keep if o.get("id")!=d]; r=ri()
        if r["n_bld"]<cur["n_bld"]: log.append(("del",d,i["area_m2"],i["at"],vol(by[d]))); cur=r; done=True; break
        S["objects"]=keep
    if not done: log.append(("cannot_clear",i["ids"],i["area_m2"])); break
if os.path.exists(tmp): os.remove(tmp)
json.dump(S,open(OUT,"w")); json.dump(dict(log=log,cap=CAP,last=cur["n_bld"]),open(OUT+".fix3.json","w"),default=float); print("FIX3",K,"last",cur["n_bld"],"cap",CAP,"log",log)
