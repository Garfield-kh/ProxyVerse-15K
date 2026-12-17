

import json,sys,os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from concurrent.futures import ProcessPoolExecutor as E
STG=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_staging");AD=(__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref")
def ev(a):
    tag,K,p=a;S=json.load(open(p));Cf=json.load(open(f"{STG}/{K}/materials/cameras.json"))["frames"]
    V=[]
    for o in S["objects"]:
        c=str(o.get("category")).lower()
        if c in("terrain","ground") and o.get("poly"):
            q=np.array(o["poly"],float)
            if q.ndim==2 and q.shape[1]>=3: V.append(q[:,:3])
    V=np.vstack(V);G=np.load(f"{AD}/{K}/ground.npz")["G"].astype(float);G=G[::max(1,len(G)//600000)]
    fr=[];
    for f in range(0,len(Cf),20):
        M=np.array(Cf[f]["c2w"]);c=M[:3,3];d=M[:3,2][:2];d=d/np.linalg.norm(d);n=np.array([-d[1],d[0]])
        def ring(P):
            r=P[:,:2]-c[:2];return r@d,r@n
        ta,tb=ring(V);ga,gb=ring(G);hm=-1e3;el=-90;at=0
        for lo in range(60,300,20):
            m=(ta>=lo)&(ta<lo+20)&(np.abs(tb)<30);g=(ga>=lo)&(ga<lo+20)&(np.abs(gb)<30)
            if m.sum()<5: continue
            e=float(np.degrees(np.arctan2(np.median(V[m,2])-c[2],lo+10)));el=max(el,e)
            if g.sum()<20: continue
            h=float(np.median(V[m,2])-np.median(G[g,2]))
            if h>hm: hm=h;at=lo
        fr.append((f,round(hm,1),round(el,2),at))
    H=[x[1] for x in fr if x[1]>-999];r=dict(tag=tag,key=K,hump=max(H) if H else None,bad=sum(h>=2 for h in H),nf=len(H),elev=max(x[2] for x in fr),worst=max(fr,key=lambda x:x[1]))
    return r
if __name__=="__main__":
    a=sys.argv[1:];J=[tuple(x.split(":",2)) for x in a[1:]]
    with E(14) as ex: R=list(ex.map(ev,J))
    open(a[0],"w").write("".join(json.dumps(r)+"\n" for r in R))
    d={}
    for r in R: d.setdefault(r["key"][7:13],{})[r["tag"]]=r
    for k,v in sorted(d.items(),key=lambda kv:-(kv[1].get("e",{}).get("hump") or -9)): print(k," ".join(f"{t}:hump{x['hump']} bad{x['bad']}/{x['nf']} el{x['elev']} w{x['worst']}" for t,x in sorted(v.items())))
