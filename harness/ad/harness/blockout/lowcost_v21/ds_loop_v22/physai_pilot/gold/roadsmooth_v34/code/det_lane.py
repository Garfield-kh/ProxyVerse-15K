

import json,os,sys
os.environ.setdefault("OMP_NUM_THREADS","1")
LIB=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/gold/snowlane_v34/code")
sys.path.insert(0,LIB)
import numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor as E
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely import contains_xy
import snow_road_lib as L
STRIP=None

def piece(o):
    P=np.array(o["poly"],float)
    if len(P)<3: return None
    (cx,cy),(a,b),ang=cv2.minAreaRect(P[:,:2].astype(np.float32))
    th=np.radians(ang)
    if a>=b: u=np.array([np.cos(th),np.sin(th)]);ln,w=a,b
    else: u=np.array([-np.sin(th),np.cos(th)]);ln,w=b,a

    c=np.array([cx,cy]);t=(P[:,:2]-c)@u
    n=max(2,int(ln)+1);ts=np.linspace(-ln/2,ln/2,n)
    return dict(id=o["id"],c=c,u=u,len=float(ln),w=float(w),pts=c+ts[:,None]*u,z=float(np.mean(P[:,2])),P=P)

def tracks(ps,tree,xy,nrm,step):

    rows=[]
    for p in ps:
        i=tree.query(p["pts"])[1];d=((p["pts"]-xy[i])*nrm[i]).sum(1);s=i*step
        if s[0]>s[-1]: s,d=s[::-1],d[::-1]
        rows.append(dict(s=s,d=d,s0=float(s[0]),s1=float(s[-1]),p=p))
    rows.sort(key=lambda r:r["s0"]);T=[]
    for r in rows:
        best=None;bc=1e9
        for t in T:
            e=t[-1];gap=r["s0"]-e["s1"]
            if gap>30 or gap<-6: continue
            dd=abs(r["d"][0]-(e["d"][-1] if gap>=0 else float(np.interp(r["s0"],e["s"],e["d"]))))
            if dd<=(.12 if gap<.5 else .3+.03*gap) and dd+0.02*max(gap,0)<bc: best=t;bc=dd+0.02*max(gap,0)
        if best is None: T.append([r])
        else: best.append(r)
    return T

def ev(a):
    tag,K,sc=a;cv2.setNumThreads(1)
    S=json.load(open(sc));O=S["objects"];cams=np.array([np.array(f["c2w"])[:3,3] for f in S["frames"]])
    U=L.road_union(O)
    mk=[o for o in O if o.get("kind")=="stuff" and o.get("category")=="marking" and len(o.get("poly") or [])>=3]
    r=dict(tag=tag,key=K,nm=len(mk),nroad=sum(1 for o in O if o.get("category")=="road"))
    if U.is_empty: r["skip"]="noroad";return r
    A=L.analyze(U,cams);xy,nrm,step=A["xy"],A["nrm"],A["step"];tree=cKDTree(xy)

    ic=tree.query(cams[:,:2])[1];sc_=ic*step
    def t_of(i):
        return float(np.argmin(np.abs(ic-i)))/10
    ok=A["inr"]&np.isfinite(A["L"])&np.isfinite(A["R"])
    r["dist"]=round(float(sc_.max()-sc_.min()))
    if ok.sum()<20: r["skip"]="static";return r
    e=np.r_[np.abs(A["L"]-A["Ls"])[ok],np.abs(A["R"]-A["Rs"])[ok]];W=(A["L"]-A["R"])[ok]
    r["wmed"]=round(float(np.median(W)),1);r["ewig90"]=round(float(np.percentile(e,90)),2)
    n=max(1,int(1/step));r["jag90"]=round(float(np.percentile(np.abs(W[n:]-W[:-n]),90)),2)

    cor=xy[:,None,:];per=max(U.length,1)
    op=U.buffer(-1).buffer(1);cl=U.buffer(1).buffer(-1)
    r["tooth"]=round(U.difference(op).area/per,3);r["notch"]=round(cl.difference(U).area/per,3)
    G=[g for g in getattr(U,"geoms",[U]) if g.geom_type=="Polygon"];G.sort(key=lambda g:-g.area)
    r["island"]=sum(1 for g in G[1:] if g.area>=5)
    r["holes"]=sum(1 for g in G for h in g.interiors if Polygon(h).area>=1)
    r["road_m2"]=int(U.area)

    Uo=U.buffer(-3).buffer(3)
    Pg=xy[:,None,:]+A["dd"][None,:,None]*nrm[:,None,:]
    Io=contains_xy(Uo,Pg[...,0],Pg[...,1]);Lo,Ro=L.runs(Io,A["dd"],int(L.DMAX/L.DD))
    runs=[]
    for sgn,E_,Es,Eo,nm in((1,A["L"],A["Ls"],Lo,"L"),(-1,A["R"],A["Rs"],Ro,"R")):
        dev=sgn*(E_-Es);dev=np.where(ok,dev,0)
        m=np.abs(dev)>=1.0;i=0
        while i<len(m):
            if not m[i]: i+=1;continue
            j=i
            while j+1<len(m) and (m[j+1] or (j+int(3/step)<len(m) and m[j+1:j+int(3/step)].any())): j+=1
            seg=dev[i:j+1];amp=float(seg[np.argmax(np.abs(seg))]);ln=(j-i+1)*step
            dvo=sgn*(Eo-Es)[i:j+1];wide=bool(np.nanmax(np.abs(dvo)) >= 1.0) if np.isfinite(dvo).any() else False
            runs.append(dict(side=nm,t0=round(t_of(i),1),t1=round(t_of(j),1),len=round(ln,1),amp=round(amp,1),wide=wide))
            i=j+1
    r["run_wide"]=sum(1 for x in runs if x["wide"]);r["run_jag"]=sum(1 for x in runs if not x["wide"])
    r["run_wide_m"]=round(sum(x["len"] for x in runs if x["wide"]));r["run_jag_m"]=round(sum(x["len"] for x in runs if not x["wide"]))
    r["runs"]=runs

    if os.path.exists((pp:=os.path.join(os.path.dirname(os.path.dirname(S["frames"][0]["image"])),"points.npz"))):
        try:
            eL,eR=L.lidar_edges(np.load(pp)["P"],xy,nrm,step);fin=np.isfinite(eL)&np.isfinite(eR)&ok
            if fin.sum()>10: r["lidar_w"]=round(float(np.median((eL-eR)[fin])),1)
        except Exception as x: r["lidar_w"]=None

    Ps=[p for p in (piece(o) for o in mk) if p]
    i=tree.query([p["c"] for p in Ps])[1] if Ps else np.zeros(0,int)
    lon=[];tra=[];far=0
    for p,k in zip(Ps,i):
        dp=float(((p["c"]-xy[k])*nrm[k]).sum())
        tan=np.array([-nrm[k,1],nrm[k,0]]);ang=np.degrees(np.arccos(min(1,abs(float(p["u"]@tan)))))
        if abs(dp)>40 or np.linalg.norm(p["c"]-xy[k])>40: far+=1;continue
        (lon if (ang<35 and p["len"]>=p["w"]*1.5) else tra).append(p)
    r["nlong"]=len(lon);r["ntrans"]=len(tra);r["nfar"]=far
    if lon:
        T=tracks(lon,tree,xy,nrm,step);res=[];step_n=kink=gap=0;ntrk=short=0;tot=0;ev_mark=[]
        for t in T:
            s=np.concatenate([x["s"] for x in t]);d=np.concatenate([x["d"] for x in t]);o_=np.argsort(s);s,d=s[o_],d[o_];span=s[-1]-s[0]
            if span<10: short+=1
            if span>=20:
                ntrk+=1;tot+=span
                ss=np.arange(s[0],s[-1],1.0);dd=np.interp(ss,s,d);ms=median_filter(dd,size=31,mode="nearest");rr=np.abs(dd-ms);res.append(rr)
                for a_,b_ in zip(t[:-1],t[1:]):
                    g=b_["s0"]-a_["s1"]
                    if g>=15: gap+=1;ev_mark.append(("gap",round(t_of(int(a_["s1"]/step)),1),round(g,1)))
                    if g<6:
                        off=abs(b_["d"][0]-a_["d"][-1])
                        if off>=.2: step_n+=1;ev_mark.append(("step",round(t_of(int(a_["s1"]/step)),1),round(off,2)))
                    aa=np.degrees(np.arccos(min(1,abs(float(a_["p"]["u"]@b_["p"]["u"])))))
                    if aa>=8 and min(a_["p"]["len"],b_["p"]["len"])>=1.5 and g<8: kink+=1;ev_mark.append(("kink",round(t_of(int(a_["s1"]/step)),1),round(aa,1)))
        rr=np.concatenate(res) if res else np.zeros(1)
        r.update(ntrk=ntrk,short=short,mk_m=round(float(tot)),jit90=round(float(np.percentile(rr,90)),2),jit_n=int((rr>=.25).sum()),step=step_n,kink=kink,gap=gap,marks=ev_mark[:60])
    Cc=np.array([p["c"] for p in Ps]) if Ps else np.zeros((0,2))
    if len(Cc):
        r["out"]=round(float((~contains_xy(U.buffer(.2),Cc[:,0],Cc[:,1])).mean()),3)

    pr=[];un=[]
    if Ps:
        ctrs=np.vstack([p["pts"] for p in Ps]);zs=np.concatenate([np.full(len(p["pts"]),p["z"]) for p in Ps])
        for f in S["frames"][5:-5:19]:
            im=cv2.imread(f["image"])
            if im is None: continue
            h,w=im.shape[:2];sx=w/f.get("width",S["width"]);sy=h/f.get("height",S["height"]);Kk=np.array(f["K"]);c=np.array(f["c2w"]);w2c=np.linalg.inv(c)
            Lc=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[...,0];k=max(9,int(w/60))|1
            th=cv2.morphologyEx(Lc,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(k,1)));pa=(th>=max(18,0.12*np.median(Lc)+10)).astype(np.uint8)
            q=(w2c[:3,:3]@np.c_[ctrs,zs].T+w2c[:3,3:4]).T;m=(q[:,2]>4)&(q[:,2]<40);q=q[m]
            if len(q)<10: continue
            u=(Kk@q.T).T;x=u[:,0]/u[:,2]*sx;y=u[:,1]/u[:,2]*sy;v=(x>=0)&(x<w)&(y>=0)&(y<h);x,y=x[v].astype(int),y[v].astype(int)
            if len(x)<10: continue
            dt=cv2.distanceTransform(1-pa,cv2.DIST_L2,3);pr.append(float((dt[y,x]<=4*w/1024).mean()))
    if pr: r["pprec"]=round(float(np.median(pr)),2)
    if STRIP: strip(S,K,A,xy,nrm,step,ic,r,tag)
    return r

def strip(S,K,A,xy,nrm,step,ic,r,tag):

    RES=.08;org=xy.min(0)-25;sz=np.ceil((xy.max(0)-xy.min(0)+50)/RES).astype(int)[::-1]
    if sz.prod()>1.2e8: RES=.12;sz=np.ceil((xy.max(0)-xy.min(0)+50)/RES).astype(int)[::-1]
    im=np.full((*sz,3),30,np.uint8);O=S["objects"]
    col={"terrain":(50,80,50),"ground":(50,80,50),"sidewalk":(170,170,60),"curb":(40,40,220),"road":(135,135,135),"marking":(255,255,255)}
    for c in("terrain","ground","sidewalk","curb","road","marking"):
        for o in O:
            if o.get("category")==c and o.get("kind")=="stuff" and len(o.get("poly") or [])>=3:
                cv2.fillPoly(im,[np.round((np.array(o["poly"],float)[:,:2]-org)/RES).astype(np.int32)],col[c])
    a,b=max(0,ic.min()-int(25/step)),min(len(xy),ic.max()+int(25/step))
    ss=np.arange(a,b,max(1,int(.25/step)));dd=np.arange(20,-20,-.125)
    P=xy[ss,None,:]+dd[None,:,None]*nrm[ss,None,:];mx=((P[...,0]-org[0])/RES).astype(np.float32);my=((P[...,1]-org[1])/RES).astype(np.float32)
    o=cv2.remap(im,mx,my,cv2.INTER_NEAREST,borderValue=(0,0,0)).transpose(1,0,2).copy()

    dc=((cv2_cam:=np.array([np.array(f["c2w"])[:3,3][:2] for f in S["frames"]]))-xy[ic])
    d0=(dc*nrm[ic]).sum(1)
    for fi,(i,dv) in enumerate(zip(ic,d0)):
        x=int((i-a)/max(1,int(.25/step)));y=int((20-dv)/.125)
        if 0<=x<o.shape[1] and 0<=y<o.shape[0]: o[y,x]=(255,0,255)
        if fi%20==0 and 0<=x<o.shape[1]:
            cv2.line(o,(x,0),(x,8),(0,255,255),1);cv2.putText(o,str(fi//10),(x+2,18),0,.45,(0,255,255),1)
    cv2.putText(o,f"{K[7:]} w{r.get('wmed')} wig{r.get('ewig90')} tooth{r.get('tooth')} jag{r.get('run_jag')}/{r.get('run_wide')} nm{r.get('nm')} jit{r.get('jit90')} step{r.get('step')} gap{r.get('gap')}",(30,o.shape[0]-8),0,.55,(0,230,255),1)
    cv2.imwrite(f"{STRIP}/{K[7:]}_{tag}.png",o)

if __name__=="__main__":
    a=sys.argv[1:];out=a.pop(0);J=[];rj=None
    while a:
        k=a.pop(0)
        if k=="--list": J=[l.split() for l in open(a.pop(0)) if l.strip()]
        elif k=="--strip": STRIP=a.pop(0);os.makedirs(STRIP,exist_ok=True)
        elif k=="--runs": rj=a.pop(0)
    with E(int(os.environ.get("RS_PAR","8"))) as ex: R=list(ex.map(ev,J))
    C=["tag","key","dist","road_m2","nroad","wmed","lidar_w","ewig90","jag90","tooth","notch","island","holes","run_jag","run_jag_m","run_wide","run_wide_m","nm","nlong","ntrans","nfar","ntrk","mk_m","short","jit90","jit_n","step","kink","gap","out","pprec","skip"]
    with open(out+".tmp","w") as f:
        f.write("\t".join(C)+"\n")
        for r in R: f.write("\t".join(str(r.get(c,"")) for c in C)+"\n")
    os.replace(out+".tmp",out)
    if rj: json.dump({r["key"]:dict(runs=r.get("runs",[]),marks=r.get("marks",[])) for r in R},open(rj,"w"))
    print("DET_DONE",len(R))
