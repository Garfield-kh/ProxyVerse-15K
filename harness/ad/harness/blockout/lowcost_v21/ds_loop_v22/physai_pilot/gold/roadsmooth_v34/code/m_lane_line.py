

import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));G=os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0,HERE);sys.path.insert(0,G+"/snowlane_v34/code");sys.path.insert(0,G+"/rfix/h6")
import numpy as np,cv2
from scipy.ndimage import median_filter,gaussian_filter1d,uniform_filter
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from shapely import contains_xy
import snow_road_lib as L
import m_road_regpoly_v2 as V2
import paint_bev as PB
from det_lane import piece
F=lambda k,d:float(os.environ.get(k,d))
TOL,SIG,SNAP,MAXS,VT,MINLEN,DARK,LIFT=F("LL_TOL",.3),F("LL_SIG",8),F("LL_SNAP",.5),F("LL_MAXSHIFT",.7),F("LL_VT",.25),F("LL_MINLEN",20),F("LL_DARK",70),F("LL_LIFT",.014)

def link(rows):
    rows.sort(key=lambda r:r["s0"]);T=[]
    for r in rows:
        best=None;bc=1e9
        for t in T:
            e=t[-1];g=r["s0"]-e["s1"]
            if g>30 or g<-6: continue
            dd=abs(r["d"][0]-(e["d"][-1] if g>=0 else float(np.interp(r["s0"],e["s"],e["d"]))))
            if dd<=(.12 if g<.5 else TOL+.03*g) and dd+.02*max(g,0)<bc: best=t;bc=dd+.02*max(g,0)
        (T.append([r]) if best is None else best.append(r))
    return T

class Axis:
    def __init__(s,xy,nrm,step): s.xy,s.nrm,s.step=xy,nrm,step;s.i=np.arange(len(xy))
    def at(s,S,D):
        f=np.asarray(S,float)/s.step;p=np.c_[np.interp(f,s.i,s.xy[:,0]),np.interp(f,s.i,s.xy[:,1])];n=np.c_[np.interp(f,s.i,s.nrm[:,0]),np.interp(f,s.i,s.nrm[:,1])];n/=np.linalg.norm(n,axis=1,keepdims=True)
        return p+np.asarray(D,float)[:,None]*n,n

def strip(ax,sf,a,b,dfun,w,base,idn):

    out=[];k=max(1,int(np.ceil((b-a)/3)))
    for j in range(k):
        s=np.linspace(a+(b-a)*j/k,a+(b-a)*(j+1)/k,3);p,n=ax.at(s,dfun(s));A=p+n*w/2;B=(p-n*w/2)[::-1];P=np.vstack([A,B]);z,_=sf(P)
        o=dict(base);o.update(id=f"{idn}_{j}",poly=np.c_[P,z+LIFT].round(4).tolist());out.append(o)
    return out

def peaks_tracks(R,rin,ds,dd,dmax):

    win=int(6/ds);hop=int(2/ds);ns,nd=R.shape;T=[];Rm=np.where(rin,R,0)
    for a in range(0,ns-win,hop):
        pr=Rm[a:a+win].mean(0);pr=uniform_filter(pr,3);pk,inf=find_peaks(pr,height=VT*.6,prominence=VT*.5,width=(1,int(.6/dd)))
        s=(a+win/2)*ds
        for c,h in zip(pk,inf["peak_heights"]):
            d=-dmax+(c+.5)*dd;best=None
            for t in T:
                if 0<s-t["s"][-1]<=6 and abs(d-t["d"][-1])<=.3 and (best is None or abs(d-t["d"][-1])<abs(d-best["d"][-1])): best=t
            if best is None: T.append(dict(s=[s],d=[d],h=[h]))
            else: best["s"].append(s);best["d"].append(d);best["h"].append(h)
    return [t for t in T if t["s"][-1]-t["s"][0]>=MINLEN]

def main():
    a=sys.argv;inp=a[a.index("--in")+1];out=a[a.index("--out")+1];os.makedirs(out,exist_ok=True);noadd="--no-add" in a or os.environ.get("LL_ADD","1")!="1"
    S=json.load(open(inp));O=S["objects"];cams=np.array([np.array(f["c2w"])[:3,3] for f in S["frames"]]);U=L.road_union(O);log=dict(module="m_lane_line")
    if U.is_empty: json.dump(S,open(out+"/scene.json","w"));return
    A=L.analyze(U,cams);xy,nrm,step=A["xy"],A["nrm"],A["step"];ax=Axis(xy,nrm,step);tree=cKDTree(xy);sf=V2.Surf([o["poly"] for o in O if o.get("category")=="road" and o.get("kind")=="stuff" and len(o.get("poly") or [])>=3])
    G_=PB.accum(S,xy,nrm,step);R=G_["R"];ds,dd,dmax=G_["ds"],G_["dd"],G_["dmax"];Rv=uniform_filter(R,size=(9,1));ns,nd=R.shape

    Ls=[]
    for f in S["frames"][::40]:
        im=cv2.imread(f["image"])
        if im is not None: h,w=im.shape[:2];Ls.append(np.median(cv2.cvtColor(im[:int(h*.3)],cv2.COLOR_BGR2LAB)[...,0]))
    Lr=float(np.median(Ls)) if Ls else 0;log["sky_L"]=round(Lr,1)
    mk=[o for o in O if o.get("kind")=="stuff" and o.get("category")=="marking" and len(o.get("poly") or [])>=3];rows=[]
    for o in mk:
        p=piece(o)
        if p is None or p["len"]<.6: continue
        i=tree.query(p["pts"])[1];tan=np.c_[-nrm[i,1],nrm[i,0]];ang=np.degrees(np.arccos(np.minimum(1,np.abs(tan@p["u"]))));d=((p["pts"]-xy[i])*nrm[i]).sum(1)
        if np.median(ang)>=25 or p["len"]<p["w"]*1.5 or np.abs(d).max()>dmax-1 or len(p["P"])>40: continue
        s=i*step
        if s[0]>s[-1]: s,d=s[::-1],d[::-1]
        if s[-1]-s[0]<.3: continue
        rows.append(dict(s=s.astype(float),d=d,s0=float(s[0]),s1=float(s[-1]),p=p,o=o))
    T=link(rows);new=[];gone=set();LINES=[];rec=[];len_in=len_out=0.;allD=[]
    for k,t in enumerate(T):
        s=np.concatenate([r["s"] for r in t]);d=np.concatenate([r["d"] for r in t]);q=np.argsort(s);s,d=s[q],d[q];s0,s1=s[0],s[-1];span=s1-s0
        if span<10: continue
        g=np.arange(s0,s1+1,1.);raw=np.interp(g,s,d);n_=min(11,(len(g)//2)*2-1);dm=median_filter(raw,size=max(n_,1),mode="nearest");ds_=gaussian_filter1d(dm,SIG,mode="nearest")

        ia=np.clip((g/ds).astype(int),0,ns-1);c0=((ds_+dmax)/dd).astype(int);hw=int(.6/dd);dl=np.full(len(g),np.nan)
        for j,(a_,c) in enumerate(zip(ia,c0)):
            if c-hw<0 or c+hw>=nd: continue
            seg=Rv[a_,c-hw:c+hw+1]
            if seg.max()>=VT: dl[j]=(np.argmax(seg)-hw)*dd
        fin=np.isfinite(dl);snap=0.
        if fin.sum()>=20 and Lr>=DARK:
            w=gaussian_filter1d(fin.astype(float),20,mode="nearest");v=gaussian_filter1d(np.where(fin,dl,0),20,mode="nearest")/np.maximum(w,1e-3);v=np.clip(v,-SNAP,SNAP)*np.minimum(1,w/.3);ds_=ds_+v;snap=float(np.abs(v).max())
        sh=float(np.percentile(np.abs(ds_-raw),95))
        if sh>MAXS: rec.append(dict(k=k,span=round(span),skip="shift",sh=round(sh,2)));continue
        dfun=lambda x,g=g,v=ds_:np.interp(x,g,v);iv=sorted((r["s0"],r["s1"]) for r in t);M=[list(iv[0])]
        for a_,b_ in iv[1:]:
            if a_<=M[-1][1]+.2: M[-1][1]=max(M[-1][1],b_)
            else: M.append([a_,b_])
        cov=sum(b_-a_ for a_,b_ in M)/span;solid=bool(cov>=.7);li=sum(b_-a_ for a_,b_ in M);len_in+=li
        if solid:
            N=[M[0][:]]
            for a_,b_ in M[1:]:
                if a_-N[-1][1]<4: N[-1][1]=b_
                else: N.append([a_,b_])
            M=N
        w=float(np.clip(np.median([r["p"]["w"] for r in t]),.1,.3));base={x:y for x,y in t[0]["o"].items() if x not in("id","poly")}
        pv=base.get("provenance");base["provenance"]=dict(module="m_lane_line",src=pv if isinstance(pv,(str,dict)) else None,kind="solid" if solid else "dash")
        for j,(a_,b_) in enumerate(M):
            new+=strip(ax,sf,a_,b_,dfun,w,base,f"ll{k}_{j}");len_out+=b_-a_
        gone|={r["o"]["id"] for r in t};allD.append((g,ds_));LINES.append((g,ds_,solid,[tuple(x) for x in M],w,base,k));rec.append(dict(k=k,span=round(span),n=len(t),solid=bool(solid),sh=round(sh,2),snap=round(snap,2)))
    log.update(n_in=len(mk),tracks=len(allD),gone=len(gone),len_in=round(len_in),len_out=round(len_out),rec=rec[:40])

    add=[]
    if noadd: log["add"]="off"
    elif Lr<DARK: log["add"]=f"dark {Lr:.0f}"
    else:
        rows_=np.clip(np.arange(ns)*ds/step,0,len(xy)-1).astype(int);dv=-dmax+(np.arange(nd)+.5)*dd
        Pw=xy[rows_,None,:]+dv[None,:,None]*nrm[rows_,None,:];rin=contains_xy(U.buffer(-.5),Pw[...,0],Pw[...,1])
        kept=[o for o in O if not(o.get("category")=="marking" and o["id"] in gone) and o.get("category")=="marking" and len(o.get("poly") or [])>=3]
        lng=[o for o in kept if o["id"] not in gone and (piece(o) or dict(len=0))["len"]>3]
        have=np.array([p for o in lng for p in np.array(o["poly"],float)[:,:2]]+[p for o in new for p in np.array(o["poly"],float)[:,:2]]).reshape(-1,2)
        if len(have):
            ht=cKDTree(have)
        for k,t in enumerate(peaks_tracks(R,rin,ds,dd,dmax)):
            s=np.array(t["s"]);d=np.array(t["d"]);n_=max(1,min(5,(len(s)//2)*2-1));dm=median_filter(d,size=n_,mode="nearest");d2=gaussian_filter1d(dm,3,mode="nearest")
            ie=tree.query(cams[:,:2])[1];de=((cams[:,:2]-xy[ie])*nrm[ie]).sum(1);ego=np.interp(s,ie*step,de,left=np.nan,right=np.nan)
            if np.nanmean(np.abs(d2-ego)<.8)>.5: rec.append(dict(rej="ego",s0=round(s[0]),d=round(float(np.median(d2)),1)));continue
            sl=float(np.percentile(np.abs(np.gradient(d2,s)),95))
            if sl>.2: rec.append(dict(rej="slope",s0=round(s[0]),d=round(float(np.median(d2)),1),sl=round(sl,2)));continue
            g=np.arange(s[0],s[-1],1.);dg=np.interp(g,s,d2);P,_=ax.at(g,dg)
            near=(ht.query(P)[0]<.6) if len(have) else np.zeros(len(g),bool)
            if near.mean()>.3: rec.append(dict(rej="near",s0=round(s[0]),d=round(float(np.median(d2)),1),nr=round(float(near.mean()),2)));continue

            ia=np.clip((g/ds).astype(int),0,ns-1);c=np.clip(((dg+dmax)/dd).astype(int),4,nd-5);R3=uniform_filter(R,size=(3,1));vm=np.array([R3[a_,c_-4:c_+5].max() for a_,c_ in zip(ia,c)]);on=(vm>=max(VT*.5,.5*np.percentile(vm,80)))&~near
            solid=on.mean()>=.7;dfun=lambda x,g=g,v=dg:np.interp(x,g,v);runs=[];i=0
            if solid:
                j=0;m=~near
                while j<len(g):
                    if not m[j]: j+=1;continue
                    e=j
                    while e+1<len(g) and m[e+1]: e+=1
                    if g[e]-g[j]>=8: runs.append((g[j],g[e]))
                    j=e+1
            else:
                j=0
                while j<len(g):
                    if not on[j]: j+=1;continue
                    e=j
                    while e+1<len(g) and on[e+1]: e+=1
                    if g[e]-g[j]>=1: runs.append((g[j],g[e]+1))
                    j=e+1
            base=dict(category="marking",kind="stuff",thickness=.012,provenance=dict(module="m_lane_line",kind="solid" if solid else "dash",add="photo votes"))
            for j,(a_,b_) in enumerate(runs): add+=strip(ax,sf,a_,b_,dfun,.15,base,f"lladd{k}_{j}")
            if runs: LINES.append((g,dg,bool(solid),[tuple(x) for x in runs],.15,base,1000+k))
            if runs: rec.append(dict(add=k,s0=round(s[0]),s1=round(s[-1]),d=round(float(np.median(d2)),1),solid=bool(solid),n=len(runs),h=round(float(np.median(t["h"])),2)))
        log["add_tracks"]=sum(1 for r in rec if "add" in r);log["add_pieces"]=len(add);log["adds"]=[r for r in rec if "add" in r or "rej" in r]

    small=0
    if LINES:
        for o in mk:
            if o["id"] in gone: continue
            p=piece(o)
            if p is None or p["len"]>3: continue
            i=int(tree.query(p["c"])[1]);sc=i*step;dc=float(((p["c"]-xy[i])*nrm[i]).sum());tan=np.array([-nrm[i,1],nrm[i,0]])
            if p["len"]>=1 and np.degrees(np.arccos(min(1,abs(float(tan@p["u"])))))>=25: continue
            for g,v,solid,M,w,base,k in LINES:
                if not(g[0]-1<=sc<=g[-1]+1): continue
                if abs(dc-float(np.interp(sc,g,v)))>.45: continue
                gone.add(o["id"]);small+=1
                if not(solid and any(a_-.5<=sc<=b_+.5 for a_,b_ in M)):
                    h=max(p["len"]/2,.3);new.extend(strip(ax,sf,sc-h,sc+h,(lambda x,g=g,v=v:np.interp(x,g,v)),w,base,f"lls{k}_{small}"))
                break
    log["small"]=small
    S["objects"]=[o for o in O if o["id"] not in gone]+new+add
    json.dump(S,open(out+"/scene.json","w"));json.dump(log,open(out+"/lane_line.json","w"),indent=1)
    print({k:v for k,v in log.items() if k not in("rec",)})
if __name__=="__main__": main()
