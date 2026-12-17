"""Block road detection (read-only): for road added in candidate vs input, compute area/rectangularity/LiDAR votes/vehicles per connected component. import score(base,cand,key) -> list; CLI scans all CARR7 in B."""
import json,os,sys,numpy as np,shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); H=os.path.realpath(PP+"/../harness_gold_v3/ds/runs")
R45=os.environ.get("R45_DIR",PP+"/road45")
def rp(S):
    return unary_union([Polygon(np.array(o["poly"])[:,:2]).buffer(0) for o in S["objects"] if o.get("kind")=="stuff" and o.get("category")=="road" and len(o.get("poly") or [])>=3]).buffer(0)
VEH=("car","truck","bus","van","vehicle","trailer","motor")
def score(base,cand,key,amin=60.):
    S0,S1=json.load(open(base)),json.load(open(cand)); U0,U1=rp(S0),rp(S1); D=U1.difference(U0.buffer(.5)).buffer(-.5).buffer(.5)
    b=np.load(f"{R45}/bev/{key}.npz"); rv,ov,lo=b["road_v"],b["oth_v"],b["lo"]; C=.5
    vc=[]
    for o in S1["objects"]:
        if any(w in str(o.get("category","")).lower() for w in VEH):
            for x in (o.get("boxes") or [])[:: max(1,len(o.get("boxes") or [])//6)]:
                if "center" in x: vc.append(x["center"][:2])
    vc=np.array(vc) if vc else np.zeros((0,2)); cam=np.array([np.array(f["c2w"])[:3,3][:2] for f in S1["frames"]]); R=[]
    for g in getattr(D,"geoms",[D]):
        if g.geom_type!="Polygon" or g.area<amin: continue
        x0,y0,x1,y1=g.bounds; I=np.arange(max(0,int((x0-lo[0])/C)),min(rv.shape[0],int((x1-lo[0])/C)+1)); J=np.arange(max(0,int((y0-lo[1])/C)),min(rv.shape[1],int((y1-lo[1])/C)+1))
        if len(I)==0 or len(J)==0: ob=rd=ng=0;n=1
        else:
            A=lo[0]+(I[:,None]+.5)*C*np.ones((len(I),len(J))); B_=lo[1]+(J[None,:]+.5)*C*np.ones((len(I),len(J))); ins=shapely.contains_xy(g,A,B_); r=rv[np.ix_(I,J)][ins]; o=ov[np.ix_(I,J)][ins]; n=max(ins.sum(),1); ob=((r+o)>0).sum(); rd=((r>0)&(r>=o)).sum(); ng=(((r+o)>0)&~((r>0)&(r>=o))).sum()
        rect=g.area/max(g.minimum_rotated_rectangle.area,1e-6); nv=int(shapely.contains_xy(g,vc[:,0],vc[:,1]).sum()) if len(vc) else 0
        ed=float(np.min(np.linalg.norm(cam-np.array(g.representative_point().coords[0]),axis=1)))
        R.append(dict(a=round(g.area),rect=round(rect,2),ob=round(ob/n,2),rd=round(rd/n,2),ng=round(ng/n,2),nv=nv,ed=round(ed),xy=[round(v) for v in g.representative_point().coords[0]]))
    return sorted(R,key=lambda x:-x["a"])

# nv is sampled box points (~6 per vehicle), nveh is distinct vehicles: 3+ distinct vehicles on a piece means it is road, never cut (n6db03868 8 vehicles on the opposite carriageway; n32999289 wedge has 2 and stays cut)
def bad_piece(x): return (x["rd"]<.5 and x["nv"]<=1) or (x["ng"]>=.6 and x["ob"]>=.6 and x.get("nveh",0)<3)
def pieces(U0,R,S,key,amin=60.):
    # connected components in R beyond input road U0; returns [(statistics, geometry)]
    D=R.difference(U0.buffer(.5)).buffer(-.5).buffer(.5); b=np.load(f"{R45}/bev/{key}.npz"); rv,ov,lo=b["road_v"],b["oth_v"],b["lo"]; C=.5; vc=[]; vi=[]
    for oi,o in enumerate(S["objects"]):
        if any(w in str(o.get("category","")).lower() for w in VEH):
            bs=o.get("boxes") or []
            for x in bs[::max(1,len(bs)//6)]:
                if "center" in x: vc.append(x["center"][:2]); vi.append(oi)
    vc=np.array(vc) if vc else np.zeros((0,2)); vi=np.array(vi,int); out=[]
    for g in getattr(D,"geoms",[D]):
        if g.geom_type!="Polygon" or g.area<amin: continue
        x0,y0,x1,y1=g.bounds; I=np.arange(max(0,int((x0-lo[0])/C)),min(rv.shape[0],int((x1-lo[0])/C)+1)); J=np.arange(max(0,int((y0-lo[1])/C)),min(rv.shape[1],int((y1-lo[1])/C)+1)); ob=rd=ng=0; n=1
        if len(I) and len(J):
            A=lo[0]+(I[:,None]+.5)*C*np.ones((len(I),len(J))); B_=lo[1]+(J[None,:]+.5)*C*np.ones((len(I),len(J))); ins=shapely.contains_xy(g,A,B_); r=rv[np.ix_(I,J)][ins]; o=ov[np.ix_(I,J)][ins]; n=max(ins.sum(),1); ob=((r+o)>0).sum(); rd=((r>0)&(r>=o)).sum(); ng=(((r+o)>0)&~((r>0)&(r>=o))).sum()
        inv=shapely.contains_xy(g,vc[:,0],vc[:,1]) if len(vc) else np.zeros(0,bool); nv=int(inv.sum()); nveh=len(set(vi[inv].tolist()))
        out.append((dict(a=round(g.area),ob=round(ob/n,2),rd=round(rd/n,2),ng=round(ng/n,2),nv=nv,nveh=nveh),g))
    return out
if __name__=="__main__":
    T=dict(n4f2bc7be="BAD",n32999289="BADw",nb37d1b02="good",n4576b37f="good",nd83905d1="good",n97b4b734="good",nfa047e5b="good",n6e6a41dc="good",n8d9722d5="=",nca1847b8="=",nd3ebf85d="=",d3ebf85d="=",n32889d9d="=",n9bd00e9c="=")
    HR=H+"/PHYSAI_R_v34_B"
    for k in sorted(os.listdir(HR)):
        f=f"{HR}/{k}/chain.tsv"
        if not k.startswith("physai_") or not os.path.exists(f): continue
        c=[l.rstrip("\n").split("\t") for l in open(f)]; I=[i for i,r in enumerate(c) if r[1]=="ROAD_CARR7"]
        if not I or c[I[0]][2]!="PASS": continue
        i=I[0]
        try: r=score(c[i-1][5],c[i][5],k)
        except Exception as e: print(k,"ERR",repr(e)[:100]); continue
        print(k[7:],T.get(k[7:],"-"),"CUT",[x["a"] for x in r if bad_piece(x)],"KEEP",[x["a"] for x in r if not bad_piece(x)],"|","; ".join("a%d rect%.2f ob%.2f rd%.2f ng%.2f nv%d ed%d"%(x["a"],x["rect"],x["ob"],x["rd"],x["ng"],x["nv"],x["ed"]) for x in r[:0]),flush=True)
