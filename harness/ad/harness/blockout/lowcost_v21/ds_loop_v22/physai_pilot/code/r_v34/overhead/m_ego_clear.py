

import argparse,json,os,copy
import numpy as np
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",default=""); a.add_argument("--scan",action="store_true"); x=a.parse_args()
S=json.load(open(x.i)); K=x.key; O=S["objects"]; C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])
SKIP=("terrain","road","curb","marking","sidewalk","ground","tree","shrub","hedge","veg","person","pedestrian","car","vehicle","truck","bus","bicycle","motorcycle","pole","sign","light","lamp")
log=[]; X=None; drop=[]; extra=[]
for o in O:
    cat=str(o.get("category")).lower()
    if any(t in cat for t in SKIP): continue
    new=[]; ch=False
    for p in o.get("parts") or []:
        s=p.get("size"); c=p.get("center"); hit=None
        if s and c is not None and p.get("shape") in (None,"box"):
            R=np.asarray(p.get("R",np.eye(3)),float); c=np.asarray(c,float); s=np.asarray(s,float)
            if abs(R[2,2])>.95:
                for dz in (-1.3,-.3,.7,1.8):
                    q=(C+np.array([0,0,dz])-c)@R; ins=np.all(np.abs(q)<=s/2+np.array([.8,.8,0]),axis=1)
                    if ins.any(): hit=int(np.where(ins)[0][len(np.where(ins)[0])//2]); break
        if hit is None: new.append(p); continue
        e=dict(id=o.get("id"),cat=cat,size=[round(float(v),1) for v in s],f=hit,sec=round(hit/10,1))
        if x.scan: log.append(e); new.append(p); continue
        if X is None: X=np.load(f"{PP}/a6/pts/{K}.npz")["X"].astype(float)
        ax=0 if s[0]>=s[1] else 1; u=R[:,ax]; w=R[:,1-ax]; g=C[hit,2]-1.6; s0=float((C[hit]-c)@u); half=s[ax]/2; top=c[2]+s[2]/2
        if s[ax]<6: e["act"]="drop"; log.append(e); ch=True; continue
        dx=X-c; ss=dx@u; ww=dx@w; hz=X[:,2]-g; A=(np.abs(ww)<=1.5+s[1-ax]/2)&(np.abs(ss)<=half)
        B=A&(np.abs(ss-s0)<=6)&(hz>3.4)&(hz<14); zb=float(np.percentile(hz[B],5)) if B.sum()>=20 else 4.8; zb=min(max(zb,4.2),8.)
        lo=A&(hz>.5)&(hz<3); bins=np.floor(ss[lo]+half).astype(int); nb=int(np.ceil(2*half)); cnt=np.bincount(np.clip(bins,0,nb-1),minlength=nb); occ=cnt>=15
        b0=int(s0+half); occ[max(b0-3,0):b0+4]=False
        U=B&(hz>zb); zt=float(np.percentile(hz[U],95))+.2 if U.sum()>=20 else zb+1.5; ztop=min(top,g+max(zt,zb+.8))
        def piece(b1,b2,z1,z2):
            q=copy.deepcopy(p); sz=list(map(float,s)); sz[ax]=b2-b1; sz[2]=z2-z1; ctr=c+u*((b1+b2)/2); ctr[2]=(z1+z2)/2; q["size"]=sz; q["center"]=ctr.tolist(); return q
        zbot=c[2]-s[2]/2; bp=[piece(-half,half,g+zb,ztop)]; runs=[]; i0=None
        for b in range(nb+1):
            o_=b<nb and occ[b]
            if o_ and i0 is None: i0=b
            if not o_ and i0 is not None:
                if b-i0>=1: runs.append((i0-half,min(b-half,half)))
                i0=None
        for r1,r2 in runs: bp.append(piece(r1,r2,zbot,g+zb))
        extra.append(dict(id=f"r23_bridge_{len(extra)}",category="bridge",kind="static",parts=bp,boxes=[dict(frame=-1,center=bp[0]["center"],size=bp[0]["size"],R=bp[0].get("R",np.eye(3).tolist()))],provenance=dict(r23_ego_clear=1,src=o.get("id"))))
        e.update(zb=round(zb,2),ztop=round(ztop-g,2),n_up=int(B.sum()),legs=[[round(a_,1),round(b_,1)] for a_,b_ in runs],act="deck")
        log.append(e); ch=True
    if ch:
        o["parts"]=new; pv=o.get("provenance"); o["provenance"]=dict(pv if isinstance(pv,dict) else {"src":pv},r23_ego_clear=1)
        if not new: drop.append(o.get("id"))
if x.scan: print("SCAN",K,len(log),log[:6]); raise SystemExit
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+"/ego_clear_log.json","w"),indent=0)
if log: S["objects"]=[o for o in O if o.get("id") not in drop]+extra; json.dump(S,open(x.out+"/scene.json","w"))
print("EGO_CLEAR",len(log),log)
