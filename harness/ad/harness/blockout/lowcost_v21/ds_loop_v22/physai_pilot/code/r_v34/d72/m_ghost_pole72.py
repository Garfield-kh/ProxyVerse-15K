

import json,sys,os,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import det_hit as D
from scipy.spatial import cKDTree
POLE=("pole","sign","street lamp","traffic light","bollard","delineator","post")
CMAX=float(os.environ.get("GP_C1",.6));TH=float(os.environ.get("GP_TH",10));DEP=float(os.environ.get("GP_DEP",.3));NEED=3;HANG=("sign","traffic light","street lamp","beam","arm","gantry")
def pj(Kk,Mi,X):
    p=Mi@np.r_[X,1]
    return (None,p[2]) if p[2]<=.5 else ((Kk@(p[:3]/p[2]))[:2],p[2])
def road_z(xy,tiles,TR):

    from shapely.geometry import Point
    ii=[k for k in TR.query(Point(xy)) if tiles[k][0].contains(Point(xy))]
    if not ii: return None
    zs=[]
    for k in ii:
        q=tiles[k][1];A=np.c_[q[:,:2],np.ones(len(q))];c=np.linalg.lstsq(A,q[:,2],rcond=None)[0];zs.append(float(xy[0]*c[0]+xy[1]*c[1]+c[2]))
    return None if max(zs)-min(zs)>1.5 else float(np.median(zs))
def evid(S,o,xy,lo,hi,rz,byf,cache):
    base=max(lo,rz);top=min(hi,base+1.6)
    if top-base<.3: return None,0,[],"short"
    w=max(max(p["size"][0],p["size"][1]) for p in o["parts"] if "size" in p);W,H=S["width"],S["height"];sc=[]
    for f in range(len(S["frames"])):
        fr=S["frames"][f];Kk=np.asarray(fr["K"],float);M=np.asarray(fr["c2w"],float);Mi=np.linalg.inv(M);a,za=pj(Kk,Mi,np.r_[xy,base]);b,zb=pj(Kk,Mi,np.r_[xy,top])
        if a is None or b is None or not 5<za<45 or not(12<a[0]<W-12 and 12<b[0]<W-12 and 4<a[1]<H-4 and 4<b[1]<H-4): continue
        occ=False
        for bx in byf.get(f,[]):
            q,zq=pj(Kk,Mi,np.asarray(bx["center"],float))
            if q is None or zq>za+3: continue
            s=np.asarray(bx["size"],float);ww=(s[0]+s[1])*.5*Kk[0,0]/zq;hh=s[2]*.6*Kk[0,0]/zq
            if abs(q[0]-a[0])<ww and abs(q[1]-(a[1]+b[1])/2)<hh+abs(a[1]-b[1])/2: occ=True
        if not occ: sc.append((za,f,a,b,Kk[0,0],M[:3,3]))
    sc=sorted(sc,key=lambda x:x[0]);v=[];shots=[];pos=[]
    for za,f,a,b,fx,cp in sc:
        if len(v)>=8: break
        if pos and min(np.linalg.norm(cp-q) for q in pos)<.7: continue
        pth=S["frames"][f]["image"]
        if pth not in cache: cache[pth]=cv2.imread(pth)
        C=cache[pth]
        if C is None or C.shape[0]!=H or C.shape[1]!=W: continue
        I=cv2.cvtColor(C,cv2.COLOR_BGR2GRAY).astype(float);y0,y1=int(max(min(a[1],b[1])-10,0)),int(min(max(a[1],b[1])+10,H));x0,x1=int(max(a[0]-30,0)),int(min(a[0]+30,W));P=I[y0:y1,x0:x1]
        if P.size<50 or P.mean()<20 or cv2.Laplacian(P,cv2.CV_64F).var()<6: continue
        px=max(w*fx/za,1.);k=min(int(px)+3,30);n=max(int(abs(a[1]-b[1])),6);t=np.linspace(.05,.95,n);X=(a[0]+(b[0]-a[0])*t);Y=np.clip((a[1]+(b[1]-a[1])*t).astype(int),0,H-1);best=0.
        for sh in range(-3,4):
            xi=np.clip((X+sh).astype(int),k+1,W-2-k);c_=I[Y,xi];l_=I[Y,xi-k];r_=I[Y,xi+k];best=max(best,float(((c_-l_>=TH)&(c_-r_>=TH)).mean()),float(((l_-c_>=TH)&(r_-c_>=TH)).mean()))
        v.append(best);pos.append(cp);shots.append((f,za,a,b))
    if not v: return None,0,[],"novis"
    s=sorted(v,reverse=True);base_=np.linalg.norm(np.ptp(np.array(pos),axis=0)) if len(pos)>1 else 0.
    return round(s[1] if len(s)>1 else s[0],2),len(v),shots,("ok" if base_>=1.5 else "noparallax")
def main():
    a=sys.argv[1:];IN,OUT,K=a[:3];dry="--dry" in a;sheet=a[a.index("--sheet")+1] if "--sheet" in a else None
    S=json.load(open(IN));r=D.scan(IN);O={o["id"]:o for o in S["objects"]}
    from shapely.geometry import Polygon
    from shapely import STRtree
    tiles=[]
    for o in S["objects"]:
        if str(o.get("category")).lower()=="road" and len(o.get("poly") or [])>=3:
            q=np.asarray(o["poly"],float)[:,:3];g=Polygon(q[:,:2]).buffer(0)
            if not g.is_empty: tiles.append((g,q))
    TR=STRtree([t[0] for t in tiles]) if tiles else None
    byf={};mov=[];per={}
    for o in S["objects"]:
        if o.get("kind")!="dynamic": continue
        for b in o.get("boxes") or []: byf.setdefault(int(b.get("frame",-1)),[]).append(b)
        if str(o.get("category")).lower() in D.VEH:
            C=np.array([b["center"][:2] for b in o.get("boxes") or [] if b.get("frame",-1)>=0],float)
            if len(C)>=2 and np.linalg.norm(C.max(0)-C.min(0))>=3: mov.append(C);per[o["id"]]=C
    E=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]])[:,:2];TT=cKDTree(np.vstack(mov+[E]));cache={};dec=[]
    cand={}
    for kind in("veh","ego"):
        for i,h in r[kind].items():
            if str(h["cat"]).lower() in POLE and h["thin"] and h["m"]>=DEP:
                if kind=="veh" and not any(v in per for v in h["veh"]): continue
                cand[i]=dict(h,tier="ego" if kind=="ego" else "T1")
    for i,h in r["road"].items():
        if i not in cand and str(h["cat"]).lower() in POLE and h["thin"] and TT.query(h["at"])[0]<1.6: cand[i]=dict(h,tier="T2")
    rm=set()
    def hang(o,xy,lo):
        for q in S["objects"]:
            if q is o or q.get("kind")=="dynamic" or not any(c in str(q.get("category")).lower() for c in HANG): continue
            for p in q.get("parts") or []:
                if "center" in p and np.hypot(*(np.asarray(p["center"][:2],float)-xy))<2 and p["center"][2]>lo+1.5: return q["id"]
        return None
    for i,h in cand.items():
        o=O[i];P=o.get("parts") or [];xy=np.asarray(h["at"],float)
        if h["tier"]=="T2": dec.append(dict(id=i,cat=h["cat"],tier="T2",at=h["at"],act="review"));continue
        sz=[D.rect(p["center"],p["size"],p.get("R")).bounds for p in P if "center" in p and "size" in p]
        span=max(max(b[2] for b in sz)-min(b[0] for b in sz),max(b[3] for b in sz)-min(b[1] for b in sz)) if sz else 9
        if not P or len(sz)<len(P) or span>=.8 or max(max(b[2]-b[0],b[3]-b[1]) for b in sz)>=.6: dec.append(dict(id=i,cat=h["cat"],tier=h["tier"],act="keep_big"));continue
        hg=hang(o,xy,h["lo"])
        if hg: dec.append(dict(id=i,cat=h["cat"],tier=h["tier"],act="keep_hang",hang=hg));continue
        rz=road_z(xy,tiles,TR) if TR else None
        if rz is None: dec.append(dict(id=i,cat=h["cat"],tier=h["tier"],act="keep_noroad"));continue
        col,vis,shots,st=evid(S,o,xy,h["lo"],h["hi"],rz,byf,cache)
        act="keep_"+st if st!="ok" else ("keep_novis" if vis<NEED else ("del" if col<CMAX else "keep_photo"))
        if act=="del": rm.add(i)
        dec.append(dict(id=i,cat=h["cat"],tier=h["tier"],m=h.get("m"),n=h.get("n"),at=h["at"],lo=h["lo"],hi=h["hi"],rz=round(rz,2),foot_below=bool(h["lo"]<rz-.4),col=col,vis=vis,act=act))
        if sheet and shots:
            os.makedirs(sheet,exist_ok=True);pics=[]
            for f,za,a_,b_ in shots[:3]:
                C=cache[S["frames"][f]["image"]];W,H=S["width"],S["height"];y0=int(max(min(a_[1],b_[1])-70,0));x0=int(np.clip(a_[0]-90,0,W-180));c=C[y0:y0+150,x0:x0+180].copy();c=cv2.copyMakeBorder(c,0,150-c.shape[0],0,180-c.shape[1],0);cv2.line(c,(int(a_[0]-x0)-5,int(a_[1]-y0)),(int(a_[0]-x0)+5,int(a_[1]-y0)),(0,255,255),1);cv2.line(c,(int(b_[0]-x0)-5,int(b_[1]-y0)),(int(b_[0]-x0)+5,int(b_[1]-y0)),(0,255,255),1);cv2.putText(c,f"{f} {za:.0f}m",(2,12),0,.38,(0,255,0),1);pics.append(c)
            t=np.hstack(pics+[np.zeros((150,180,3),np.uint8)]*(3-len(pics)));cv2.putText(t,f"{K[7:13]} {i[:18]} {h['tier']} {act} c{dec[-1]['col']}",(2,146),0,.42,(0,255,255),1);cv2.imwrite(f"{sheet}/{h['tier']}_{K[7:13]}_{i[:24]}.jpg",t)
    if not dry:
        S["objects"]=[o for o in S["objects"] if o["id"] not in rm];os.makedirs(os.path.dirname(OUT) or ".",exist_ok=True);json.dump(S,open(OUT,"w"));json.dump(dec,open(OUT+".ghost.json","w"))
    print(json.dumps(dict(k=K,cand=len(dec),rm=len(rm),dec=dec)),flush=True)
if __name__=="__main__": main()
