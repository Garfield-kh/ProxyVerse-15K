

import json,sys,os,copy,argparse,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import det_veg73 as V,objst
D=V.D
from shapely import STRtree
from scipy.spatial import cKDTree
KEEP=float(os.environ.get("VC_KEEP",.7));MINW=float(os.environ.get("VC_MINW",.4));FIN=float(os.environ.get("VC_FIN",.6));DEN=float(os.environ.get("VC_DEN",15));FREE=float(os.environ.get("VC_FREE",.3));TRK=int(os.environ.get("VC_TRK",5));PAD=.06
def is_trunk(p): return p.get("shape")=="cyl" and max(p["size"][:2])<.8
def body_pts(S,parts):

    T=STRtree([x[3].buffer(1.) for x in parts]);B,_=V.bodies(S);out=[[] for _ in parts]
    for vid,f,c,s,R,m in B:
        g=D.rect(c,s,R);zlo=c[2]-s[2]/2+.2;zhi=c[2]+s[2]/2;pts=None
        for i in T.query(g):
            lo,hi=parts[i][4],parts[i][5]
            if hi<zlo-1 or lo>zhi+1: continue
            if pts is None: pts=c+V.grid(s)@R.T;pts=pts[pts[:,2]>=zlo]
            out[i].append(pts)
    return [np.unique(np.round(np.vstack(x)/.1)*.1,axis=0) if x else np.zeros((0,3)) for x in out]
def nhit(q,X):
    if not len(X): return 0
    b=dict(q);b["size"]=[float(v)+2*PAD for v in q["size"]];return int(D.inside(X,b).sum())
def setp(p,c=None,s=None):
    q=copy.deepcopy(p)
    if c is not None: q["center"]=[float(x) for x in c]
    if s is not None: q["size"]=[float(x) for x in s]
    return q
def bisect(fn,X,lo):

    if nhit(fn(lo),X): return None
    a,b=lo,1.
    for _ in range(12):
        m=(a+b)/2
        if nhit(fn(m),X): b=m
        else: a=m
    return fn(max(lo,a-.01))
def cands(p,X,crown):
    c=np.asarray(p["center"],float);s=np.asarray(p["size"],float);R=D.Rm(p.get("R"));out=[]
    if abs(R[2,2])<.95: return out
    if crown and abs(R[2,2])>.999:
        H=D.inside(X,p);cut=float(X[H][:,2].max())+.1 if H.any() else -1e9;lo,hi=D.zr(p)
        if hi-cut>=.5:
            h=hi-cut;f=h/s[2];ss=s.copy();ss[2]=h
            if p.get("shape")=="ell": ss[:2]*=np.sqrt(np.clip(f,.05,1))
            elif p.get("shape")=="cone": ss[:2]*=f
            out.append(("lift",setp(p,[c[0],c[1],(hi+cut)/2],ss)))
    for ax in ((0,),(1,),(0,1)):
        lo=max(MINW/s[a] for a in ax)
        if lo>=1: continue
        def fn(f,ax=ax):
            ss=s.copy()
            for a in ax: ss[a]*=f
            return setp(p,None,ss)
        q=bisect(fn,X,lo)
        if q: out.append(("axis"+"".join(map(str,ax)),q))
    for ax in ((0,1) if p.get("shape")=="ell" else ()):
        for d in (-1.,1.):
            lo=max(MINW/s[ax],(MINW/s[1-ax])**2)
            if lo>=1: continue
            def fn(f,ax=ax,d=d):
                ss=s.copy();ss[ax]*=f;ss[1-ax]*=np.sqrt(f);ss[2]*=np.sqrt(f)
                cc=c+R[:,ax]*d*(1-f)*s[ax]/2
                if not crown: cc=cc-[0,0,(s[2]-ss[2])/2]
                return setp(p,cc,ss)
            q=bisect(fn,X,lo)
            if q: out.append(("side%d%s"%(ax,"p" if d>0 else "m"),q))
    return out
def subset(q,p):

    u=np.random.default_rng(0).normal(size=(200,3));u/=np.linalg.norm(u,axis=1,keepdims=True)
    X=np.asarray(q["center"],float)+(u*np.asarray(q["size"],float)/2)@D.Rm(q.get("R")).T
    b=dict(p);b["size"]=[float(v)*1.03 for v in p["size"]];return bool(D.inside(X[X[:,2]>=D.zr(p)[0]],b).all())
def trunk_ok(q,T):

    c=np.asarray(T["center"],float);h=T["size"][2];z=np.linspace(c[2]-h/2,c[2]+h/2+.15,12);A=np.c_[np.full(12,c[0]),np.full(12,c[1]),z]
    return bool(D.inside(A,q).any())
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--key");ap.add_argument("--in",dest="inp");ap.add_argument("--out");ap.add_argument("--dry",action="store_true");a=ap.parse_args()
    S=json.load(open(a.inp));res,parts=V.hits(S);log=[];unres=[];nchg=0;rm=set()
    if res:
        rows={(r["id"],r["pi"]):r for r in V.scan(a.inp,a.key)};BP=body_pts(S,parts);idx={(x[0]["id"],x[1]):i for i,x in enumerate(parts)}
        M=f"{V.PP}/_staging/{a.key}/materials";Z=np.load(M+"/points.npz")["P"].astype(float);pk=V.park_boxes(S)
        for c,s,R in pk: Z=Z[~(np.abs((Z-c)@R)<=s/2).all(1)]
        ZT=cKDTree(Z[:,:2])
        def inpts(p):
            c=np.asarray(p["center"],float);i=ZT.query_ball_point(c[:2],float(max(p["size"]))*.75);u=Z[i] if i else np.zeros((0,3));return u[D.inside(u,p)] if len(u) else u
        def lid(p):
            c=np.asarray(p["center"],float);r=float(max(p["size"]))*.75;i=ZT.query_ball_point(c[:2],r);return int(D.inside(Z[i],p).sum()) if i else 0
        ST=objst.stat(S,a.key,res)
        from shapely.geometry import Point
        from shapely.ops import unary_union
        rd=[D.Polygon(np.asarray(o["poly"],float)[:,:2]).buffer(0) for o in S["objects"] if str(o.get("category")).lower()=="road" and len(o.get("poly") or [])>=3]
        RI=unary_union(rd).buffer(-.5) if rd else None
        def tlid(o):
            n=0
            for q in o["parts"]:
                if "size" in q and is_trunk(q):
                    u=inpts(q);n=max(n,int((u[:,2]>D.zr(q)[0]+.35).sum()) if len(u) else 0)
            return n
        for oid,v in ST.items():
            rr=[r for r in rows.values() if r["id"]==oid];o=next(res[k]["o"] for k in res if k[0]==oid);at=rr[0]["at"]
            onroad=bool(RI is not None and RI.contains(Point(np.mean([q["center"][:2] for q in o["parts"] if "center" in q],axis=0))))
            why=None
            pc=v["car"]>=.5 and v["vs"]<.5
            if (any(r["cls"]=="real" for r in rr) and not pc) or tlid(o)>=TRK: pass
            elif v["fin"]>=FIN and v["den"]<DEN:
                if pc: why="photo_car"
                elif v["fmv"]>=FIN and (v["free"]>=FREE or onroad): why="free" if v["free"]>=FREE else "onroad"
            if why: rm.add(oid);log.append(dict(id=oid,cat=rr[0]["cat"],act="del_ghost",why=why,onroad=onroad,at=at,**v))
        for k,r in sorted(rows.items(),key=lambda x:(x[0][0],-x[1]["nvox"])):
            if k[0] in rm: continue
            o=res[k]["o"];p=o["parts"][k[1]];i=idx[k];X=BP[i];L=dict(id=k[0],cat=r["cat"],pi=k[1],cls=r["cls"],occ=r["occ"],free=r["free"],nvox=r["nvox"],trunk=is_trunk(p),at=r["at"],st=ST[k[0]])
            if r["cls"]=="real": L["act"]="keep_real";unres.append(L);continue
            n0=lid(p);L["lid"]=n0;P0=inpts(p)
            if n0<5 and r["free"]<FREE and r["mv_frac"]<.5 and ST[k[0]]["fpk"]<.05: L["act"]="keep_unknown";unres.append(L);continue
            if is_trunk(p):
                L["act"]="keep_trunk";unres.append(L);continue
            tr=[q for q in o["parts"] if q is not p and is_trunk(q)];crown=bool(tr)
            best=None
            for nm,q in cands(p,X,crown):
                if min(q["size"][:2])<MINW-.01 or nhit(q,X): continue
                if p.get("shape")=="ell" and not subset(q,p): continue
                keep=float(D.inside(P0,q).mean()) if len(P0)>=5 else None
                if keep is not None and keep<KEEP: continue
                if tr and not any(trunk_ok(q,t) for t in tr): continue
                keep=1. if keep is None else keep
                vol=float(np.prod(q["size"]));sc=(round(keep,1),vol)
                if best is None or sc>best[0]: best=(sc,nm,q,keep)
            if best:
                sc,nm,q,keep=best;L.update(act=nm,keep=round(keep,2),vol=round(float(np.prod(q["size"])/np.prod(p["size"])),2),before=dict(c=p["center"],s=p["size"]),after=dict(c=q["center"],s=q["size"]))
                p.clear();p.update(q);nchg+=1;log.append(L)
            else:
                L["act"]="keep_nocand";unres.append(L)
    S["objects"]=[o for o in S["objects"] if o["id"] not in rm]
    if not a.dry:
        os.makedirs(a.out,exist_ok=True);json.dump(S,open(a.out+"/scene.json","w"));json.dump(dict(log=log,unres=unres),open(a.out+"/veg73.json","w"))
    c={}
    for x in log+unres: c[x["act"]]=c.get(x["act"],0)+1
    print(json.dumps(dict(k=a.key,chg=nchg,rm=len(rm),acts=c)),flush=True)
if __name__=="__main__": main()
