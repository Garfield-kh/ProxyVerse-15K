

import argparse,json,os,sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import b48_evlib as E
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",required=True); x=a.parse_args()
k=x.key; S=json.load(open(x.i)); ev=E.Ev(k); PP=E.PP; I3=np.eye(3).tolist(); log=[]; changed=False
z=np.load(f"{PP}/a6/pts/{k}.npz"); PX=z["X"].astype(np.float64); PL=z["L"]; m=~np.isin(PL,[0,1,9,8,10]+list(range(11,19))); PX=PX[m]
G=np.load(f"{E.AD}/{k}/ground.npz")["G"].astype(np.float64); G=G[::max(1,len(G)//200000)]; T=cKDTree(G[:,:2])
def gz(xy): return float(G[T.query(xy,k=1)[1],2])
def wall_top(c,e,R):

    up=int(np.argmax(np.abs(R[2]))); z0=c[2]-e[up]; z1=c[2]+e[up]; e2=np.maximum(e,.25)
    Xl=(ev.X-c)@R; Ol=(ev.Oi-c)@R; Dl=Xl-Ol
    with np.errstate(divide="ignore",invalid="ignore"): t1=(-e2-Ol)/Dl; t2=(e2-Ol)/Dl
    tin=np.nanmax(np.minimum(t1,t2),axis=1); tout=np.nanmin(np.maximum(t1,t2),axis=1); L=np.linalg.norm(Dl,axis=1); cr=(tin<tout)&(tout>0)&(tin<1)&(tin>0); ps=cr&((1-tout)*L>1.)
    zc=ev.Oi[ps,2]+(ev.X[ps,2]-ev.Oi[ps,2])*(tin[ps]+tout[ps])/2; hit=np.all(np.abs(Xl)<=e2+.75,axis=1)&ev.up; zh=ev.X[hit,2]
    b=np.arange(z0,z1+.25,.25); hp,_=np.histogram(zc,b); hh,_=np.histogram(zh,b)
    for i in range(len(hp)-1,-1,-1):
        if hp[i]+hh[i]>=10 and hp[i]/(hp[i]+hh[i])<.5: return float(b[i+1])
    return z0
def box(c,s,R,role,rgb): return dict(shape="box",center=[float(v) for v in c],size=[float(v) for v in s],R=R,rgb=rgb,role=role)
from shapely.geometry import MultiPoint
SH=[]
for o in S["objects"]:
    if str(o.get("category")) in ("shelter","kiosk") and str(o["id"]).startswith("sbox_"):
        for fld,i,c,e,R in E.units(o): SH.append(MultiPoint((np.array([[a_,b_,0] for a_ in(-1,1) for b_ in(-1,1)])*e@R.T+c)[:,:2]).convex_hull)
def plate_band(c,e,R):

    e2=np.maximum(e,.5); Xl=(ev.X-c)@R; hit=np.all(np.abs(Xl)<=e2,axis=1)&ev.up; zh=ev.X[hit,2]
    if len(zh)<30: return None
    C8=np.array([[a_,b_,g_] for a_ in(-1,1) for b_ in(-1,1) for g_ in(-1,1)])*e@R.T+c; lo,hi=C8[:,2].min(),C8[:,2].max(); b=np.arange(lo,hi+.25,.25); h,_=np.histogram(zh,b)
    if h.max()==0: return None
    i=int(np.argmax(h)); th=.2*h.max(); a_=i; b_=i
    while a_>0 and h[a_-1]>=th: a_-=1
    while b_<len(h)-1 and h[b_+1]>=th: b_+=1
    return float(b[a_]),float(b[b_+1])
keep=[]
for o in S["objects"]:
    cat=str(o.get("category")); oid=str(o["id"])
    if cat in ("building","wall") and o.get("parts"):
        NP=[]; ch=False
        for p in o["parts"]:
            if p.get("shape","box")!="box" or p.get("size") is None or "center" not in p: NP.append(p); continue
            c=np.array(p["center"],float); e=np.abs(np.array(p["size"],float))/2; R=np.array(p.get("R",I3),float); C8=np.array([[a_,b_,g_] for a_ in(-1,1) for b_ in(-1,1) for g_ in(-1,1)])*e@R.T+c
            H_=float(C8[:,2].max()-C8[:,2].min()); L_=float(np.ptp(C8[:,:2],axis=0).max())
            dt=ev.dtraj(c[:2])
            if 2*e.min()>=.1 or dt>60 or float(C8[:,2].min()-gz(c[:2]))<1.8: NP.append(p); continue
            sk=ev.seg(E.samples(c,e,R,.5))["sky"]
            if sk>=.1: log.append(("plate_sky",oid,round(L_,1),round(H_,1),sk)); ch=True; continue
            if H_<1.5 or L_<2 or dt>12: NP.append(p); continue
            bd=plate_band(c,e,R)
            if bd is None or bd[1]-bd[0]<.3: log.append(("plate_drop",oid,round(L_,1),round(H_,1))); ch=True; continue
            if bd[1]-bd[0]>=H_-.3: NP.append(p); continue
            up=int(np.argmax(np.abs(R[2]))); zc=(bd[0]+bd[1])/2; p["center"]=[float(c[0]),float(c[1]),zc]; sz=list(p["size"]); sz[up]=float((bd[1]-bd[0])/max(abs(R[2,up]),.1)); p["size"]=sz; NP.append(p); ch=True; log.append(("plate_band",oid,round(L_,1),round(H_,1),round(bd[1]-bd[0],1)))
        if ch:
            changed=True
            if not NP: continue
            o["parts"]=NP; E.fixbox(o)
    if cat=="building" and o.get("poly") and SH:
        U=E.units(o)
        if U:
            fld,i,c,e,R=U[0]; A=4*e[0]*e[1]; fp=MultiPoint((np.array([[a_,b_,0] for a_ in(-1,1) for b_ in(-1,1)])*e@R.T+c)[:,:2]).convex_hull
            if A<=120 and any(fp.intersection(h).area>=.3*h.area for h in SH):
                ps,hit=ev.rays(c,e,R); pf=ps/max(ps+hit,1)
                if pf>=.15 and ps+hit>=50: log.append(("shelter_dup",oid,round(A),round(pf,2))); changed=True; continue
    if o.get("kind")=="dynamic": keep.append(o); continue
    drop=False

    if cat=="wall":
        U=E.units(o)
        if len(U)==1 and U[0][0]=="parts":
            fld,i,c,e,R=U[0]; L=2*max(e[:2]); Hh=2*e[2]
            if L>=8 and Hh<=4 and abs(R[2,2])>.9:
                ps,hit=ev.rays(c,e,R); pf=ps/max(ps+hit,1)
                if ps+hit>=50 and pf>=.5 and Hh<=2.5:
                    log.append(("wall_drop",oid,round(L,1),round(Hh,2),round(pf,2))); changed=True; continue
                if ps+hit>=50 and pf>=.18 and Hh<=2.5:
                    ax=R[:,int(np.argmax(e[:2]))]; ax=ax/np.linalg.norm(ax[:2]); yaw=float(np.arctan2(ax[1],ax[0])); Rb=[[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]]; rgb=[.55,.56,.55]; z0=c[2]-e[2]; zt=c[2]+e[2]; g0=max(z0,gz(c[:2])); h=max(zt-g0,.8); P=[]
                    for t in np.arange(-L/2,L/2+.01,2.5):
                        q=c+ax*t; P.append(box([q[0],q[1],g0+h/2],[.08,.08,h],Rb,"post",rgb))
                    for f in (.5,.97):
                        P.append(box([c[0],c[1],g0+f*h],[L,.05,.05],Rb,"rail",rgb))
                    log.append(("wall_fence",oid,round(L,1),round(Hh,2),round(pf,2))); changed=True; keep.append(E.fixbox(dict(id=oid+"_fence",category="fence",kind="static",parts=P,provenance=dict(module="m_bld_thin")))); continue
                if ps+hit>=50 and pf>=.1:
                    t=wall_top(c,e,R); z0=c[2]-e[2]
                    if t<z0+2*e[2]-.3:
                        log.append(("wall_top",oid,round(L,1),round(Hh,2),round(t-z0,2),round(pf,2))); changed=True
                        if t-z0<.5: drop=True
                        else:
                            p=o["parts"][0]; p["center"][2]=float((z0+t)/2); p["size"][2]=float(t-z0); E.fixbox(o)

    if cat=="shelter" and oid.startswith("sbox_") and len(o.get("parts") or [])==1 and o["parts"][0].get("size"):
        p=o["parts"][0]; s=[float(v) for v in p["size"]]; c=np.array(p["center"],float); R=np.array(p.get("R",I3),float); L,W=max(s[:2]),min(s[:2]); Hh=s[2]
        if L>=2.5 and W>=1.2 and Hh<=4.5:
            ps,hit=ev.rays(c,np.array(s)/2,R); pf=ps/max(ps+hit,1)
            if pf>=.1:
                hx,hy=s[0]/2,s[1]/2; lax=0 if s[0]>=s[1] else 1; sax=1-lax; rgb=p.get("rgb") or [.5,.52,.55]

                n=R[:,sax]*(s[sax]/2); bk=1. if ev.dtraj((c+n)[:2])>ev.dtraj((c-n)[:2]) else -1.
                P=[box(c+R@np.array([0,0,Hh/2-.08]),[s[0],s[1],.16],R.tolist(),"roof",rgb)]
                for ax,ay in ((1,1),(1,-1),(-1,1),(-1,-1)): P.append(box(c+R@np.array([ax*(hx-.08),ay*(hy-.08),-.08]),[.12,.12,Hh-.16],R.tolist(),"post",rgb))
                off=np.zeros(3); off[sax]=bk*(s[sax]/2-.05); off[2]=.1; sz=list(s); sz[sax]=.08; sz[2]=Hh-.9
                P.append(box(c+R@off,sz,R.tolist(),"back",rgb)); o["parts"]=P; E.fixbox(o); pv=o.get("provenance"); o["provenance"]=dict(pv if isinstance(pv,dict) else {"src":pv},b48="shelter_open"); log.append(("shelter",oid,round(L,1),round(W,1),round(Hh,1),round(pf,2))); changed=True

    if cat=="building" and o.get("poly"):
        U=E.units(o)
        if U:
            fld,i,c,e,R=U[0]; A=4*e[0]*e[1]; d=ev.dtraj(c[:2])
            if A<=80 and d<=45:
                pl=(PX-c)@R; mk=np.all(np.abs(pl)<=e+.5,axis=1); Q=PX[mk]
                ps_,hit_=ev.rays(c,e,R)
                if len(Q)>=150 and ps_/max(ps_+hit_,1)>=.15:
                    g=gz(c[:2]); Q=Q[Q[:,2]>g+.6]
                else: Q=Q[:0]
                if len(Q)>=150:
                    rs=np.random.RandomState(0); best=0; bn=None; Q2=Q[rs.choice(len(Q),min(len(Q),4000),replace=False),:2]
                    for _ in range(200):
                        p1,p2=Q2[rs.choice(len(Q2),2,replace=False)]; dv=p2-p1; ln=np.linalg.norm(dv)
                        if ln<1: continue
                        nv=np.array([-dv[1],dv[0]])/ln; cnt=int((np.abs((Q2-p1)@nv)<.2).sum())
                        if cnt>best: best=cnt; bn=(nv,p1)
                    sg=best/len(Q2); nrm=np.array([1.,0,0])
                    if bn is not None and sg>=.55:
                        Q=Q[np.abs((Q[:,:2]-bn[1])@bn[0])<.3]; mu=Q.mean(0); nrm=np.r_[bn[0],0.]
                        ax=np.array([-nrm[1],nrm[0],0.]); ax/=np.linalg.norm(ax); t=(Q-mu)@ax; t0,t1=np.percentile(t,[1,99]); z0,z1=np.percentile(Q[:,2],[1,99]); Lb=float(t1-t0); Hb=float(z1-z0)
                        if Lb>=3 and 1<=Hb<=min(8,1.2*Lb):
                            yaw=float(np.arctan2(ax[1],ax[0])); Rb=[[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]]; cc=mu+ax*((t0+t1)/2); cc[2]=(z0+z1)/2; rgb=[.42,.44,.48]; P=[box(cc,[Lb,.25,Hb],Rb,"board",rgb)]
                            if z0-g>=1:
                                for f in (-.35,.35):
                                    pc=cc+ax*(f*Lb); P.append(box([pc[0],pc[1],(g+z0)/2],[.2,.2,z0-g],Rb,"post",rgb))
                            log.append(("board",oid,round(A),round(Lb,1),round(Hb,1),round(float(z0-g),1),round(sg,2))); keep.append(E.fixbox(dict(id=oid+"_board",category="sign",kind="static",parts=P,provenance=dict(module="m_bld_thin")))); changed=True; continue
    if not drop: keep.append(o)
print("BLD_THIN",k[7:13],len(log),log[:10])
os.makedirs(x.out,exist_ok=True); json.dump(log,open(x.out+"/thin.json","w"))
if changed: S["objects"]=keep; json.dump(S,open(x.out+"/scene.json","w"))
