

import json,os,sys
RE=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/registry_eval3"); sys.path.insert(0,RE)
import reglib as RL, detectors as DT
K,SEED,CAND,OUT=sys.argv[1:5]; IT=int(os.environ.get("FIX_ITERS",8)); OK={"building","wall"}; ROAD_MAX=100.
GM=dict(n_bld=1,bld_float=2,float_parts=8)
def counts(c):
    fp=DT.float_parts(c); bf=DT.bld_float(c); ri=DT.road_intrusion(c); w=DT.w7_thin(c)
    return dict(w7=w["n"],n_bld=ri.get("n_bld",0),bld_float=bf["n"],float_parts=fp["n"]),bf,fp,ri,w
base,*_=counts(RL.Ctx(SEED,key=K)); CAP=dict(w7=base["w7"],**{m:max(base[m],GM[m]) for m in GM})
sid={o.get("id") for o in json.load(open(SEED))["objects"]}; S=json.load(open(CAND)); log=[]; snapped=set(); tried=set()
def ext(o):
    if o.get("poly"):
        z=[p[2] for p in o["poly"]]; x=[p[0] for p in o["poly"]]; y=[p[1] for p in o["poly"]]; return min(z),min(z)+o.get("height",0),max(max(x)-min(x),max(y)-min(y))
    P=o.get("parts") or []
    if not P or any(p.get("shape")!="box" or abs(p["R"][2][2])<.99 for p in P): return None
    lo=[p["center"][2]-p["size"][2]/2 for p in P]; hi=[p["center"][2]+p["size"][2]/2 for p in P]; r=[max(p["size"][:2])/2 for p in P]
    x=[c for p,q in zip(P,r) for c in(p["center"][0]-q,p["center"][0]+q)]; y=[c for p,q in zip(P,r) for c in(p["center"][1]-q,p["center"][1]+q)]
    return min(lo),max(hi),max(max(x)-min(x),max(y)-min(y))
def snap(o,g):
    if o.get("poly"):
        d=o["poly"][0][2]-g
        for p in o["poly"]: p[2]=g
        o["height"]=o.get("height",0)+d
    else:
        z0=ext(o)[0]
        for p in o["parts"]:
            b=p["center"][2]-p["size"][2]/2
            if b<=z0+1.0: d=b-g; p["size"][2]+=d; p["center"][2]-=d/2
def vol(o):
    e=ext(o); return (e[1]-e[0])*e[2]**2 if e else 1e9
tmp=OUT+".tmp.json"; last=None
for it in range(IT):
    json.dump(S,open(tmp,"w")); c=RL.Ctx(tmp,key=K); by={o.get("id"):o for o in S["objects"]}; N,bf,fp,ri,w=counts(c); last=N
    items=bf["items"]+[x for x in fp["items"] if OK&set(x.get("cats") or [])]; sn={}; dl={}
    for i in items:
        g=i["at"][2]-i["lift"]
        for d in i["ids"]:
            o=by.get(d)
            if o is None or d in sid or o.get("category") not in OK or d in tried: continue
            e=ext(o)
            if e and e[1]-e[0]>=1.0 and (e[1]-g)/max(e[2],.1)<=6 and e[0]-g>0: sn[d]=(round(g,3),round(e[0]-g,2))
    if sn:
        for d,a in sn.items(): snap(by[d],a[0]); tried.add(d); snapped.add(d); log.append((it,d,"snap",a[1]))
        continue
    if N["float_parts"]>CAP["float_parts"] or N["bld_float"]>CAP["bld_float"]:
        for i in items:
            for d in i["ids"]:
                if d in by and d not in sid and by[d].get("category") in OK: dl[d]="float"
    if N["n_bld"]>CAP["n_bld"]:
        for i in ri["items"]:
            if i.get("kind")=="bld_on_road" and (i.get("area_m2") or 0)<=ROAD_MAX:
                for d in i["ids"]:
                    if d in by and d not in sid and by[d].get("category") in OK: dl[d]="road %s"%i.get("area_m2")
    if N["w7"]>CAP["w7"]:
        for i in w["items"]:
            if i.get("id") in snapped: dl[i["id"]]="thin after snap"
    if not dl: break
    d=min(dl,key=lambda x:vol(by[x])); log.append((it,d,"del",dl[d])); S["objects"]=[o for o in S["objects"] if o.get("id")!=d]
else:
    json.dump(S,open(tmp,"w")); last=counts(RL.Ctx(tmp,key=K))[0]
if os.path.exists(tmp): os.remove(tmp)
json.dump(S,open(OUT,"w")); json.dump(dict(log=log,cap=CAP,base=base,last=last),open(OUT+".log.json","w")); print("FIX",K,"snap",sum(l[2]=="snap" for l in log),"del",sum(l[2]=="del" for l in log),"last",last,"cap",CAP)
