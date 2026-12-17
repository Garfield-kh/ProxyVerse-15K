

import json,os,subprocess,sys
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0,PP+"/code/preshow"); sys.path.insert(0,PP+"/code/gate9b"); import preshow_qa as PQ, scene_metrics as SM
GD=json.load(open(PP+"/code/r_v34/gold_dist_physai.json")); IT=("reg.w7_thin.n","reg.road_intrusion.n_bld","reg.bld_float.n","reg.float_parts.n")
POL=os.environ.get("FINAL_POL","w7rel")
K,S0,S1,OD=sys.argv[1:5]; R=sys.argv[5:7]; os.makedirs(OD,exist_ok=True)
def raw(sc,tag,pre=""):
    if pre and all(os.path.exists(f"{pre}/{t}.json") for t in("reg","sky")): o=pre
    else:
        o=f"{OD}/raw_{tag}"
        if not os.path.exists(o+"/reg.json"):
            os.makedirs(o,exist_ok=True); subprocess.run(["bash",PP+"/code/preshow/one_key.sh","A5G",K,sc,o],cwd=PP,env=dict(os.environ,PQ_ONLY="reg,sky"),stdout=open(o+"/one_key.out","w"),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    return PQ.flat("A5G",K,o)[0]
A=raw(S0,"s",R[0] if R else ""); B=raw(S1,"c",R[1] if len(R)>1 else ""); a9,_=SM.metrics(json.load(open(S0))); b9,_=SM.metrics(json.load(open(S1)))
out=dict(key=K,seed=S0,cand=S1,items={}); W={"rel":[],"p90":[],"max":[],"w7rel":[]}
for m in IT:
    b,c=A.get(m),B.get(m); out["items"][m]=(b,c,GD[m]["p90"],GD[m]["max"])
    if c is None: [W[p].append(m+" missing") for p in W]; continue
    for p,cap in(("rel",b or 0),("p90",max(b or 0,GD[m]["p90"])),("max",max(b or 0,GD[m]["max"])),("w7rel",(b or 0) if m=="reg.w7_thin.n" else max(b or 0,GD[m]["max"]))):
        if c>cap: W[p].append(f"{m} {b}->{c}")
ds,rp=b9["bld_small"]-a9["bld_small"],b9["bld_parts"]/max(a9["bld_parts"],1); out["bld_small"]=(a9["bld_small"],b9["bld_small"]); out["bld_parts"]=(a9["bld_parts"],b9["bld_parts"]); out["bld"]=(a9.get("bld_ent"),b9.get("bld_ent"))
for p in W:
    if ds>30: W[p].append("bld_small %s->%s"%(a9["bld_small"],b9["bld_small"]))
    if a9["bld_parts"]>=10 and rp>3: W[p].append("bld_parts %s->%s"%(a9["bld_parts"],b9["bld_parts"]))
out["why"]=W; out["pol"]=POL; json.dump(out,open(OD+"/final_bld.json","w"),default=float)
print(json.dumps({p:W[p] for p in W})); print(("FAIL " if W[POL] else "PASS ")+";".join(W[POL]))
