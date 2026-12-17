

import json,sys,numpy as np
from shapely.geometry import Polygon,Point
from shapely import STRtree
from shapely.ops import unary_union
VEH=("car","truck","bus","van","vehicle","trailer","motorcycle","pickup","suv")
def Rm(R): return np.asarray(R,float) if R is not None else np.eye(3)
def rect(c,sz,R):
    R=Rm(R);c=np.asarray(c,float);h=np.abs(R[:2,:2])@(np.asarray(sz,float)[:2]/2)
    a,b=R[:2,0],R[:2,1];e=np.asarray(sz,float)/2
    if np.linalg.norm(a)<.2 or np.linalg.norm(b)<.2:
        return Polygon([(c[0]-h[0],c[1]-h[1]),(c[0]+h[0],c[1]-h[1]),(c[0]+h[0],c[1]+h[1]),(c[0]-h[0],c[1]+h[1])])
    return Polygon([c[:2]+a*e[0]+b*e[1],c[:2]+a*e[0]-b*e[1],c[:2]-a*e[0]-b*e[1],c[:2]-a*e[0]+b*e[1]]).buffer(0)
def inside(X,p):
    c=np.asarray(p["center"],float);s=np.asarray(p["size"],float)/2;R=Rm(p.get("R"));L=(X-c)@R;sh=p.get("shape","box")
    s=np.maximum(s,1e-3)
    if sh=="ell": return ((L/s)**2).sum(1)<=1
    if sh=="cyl": return ((L[:,:2]/s[:2])**2).sum(1)<=1
    if sh=="cone":
        k=np.clip((s[2]-L[:,2])/(2*s[2]),0,1);return (((L[:,:2]/s[:2])**2).sum(1)<=k*k)&(np.abs(L[:,2])<=s[2])
    return (np.abs(L)<=s).all(1)
def zr(p):
    c=np.asarray(p["center"],float);R=Rm(p.get("R"));e=np.abs(R)@(np.asarray(p["size"],float)/2);return c[2]-e[2],c[2]+e[2]
def solids(S):
    out=[]
    for o in S["objects"]:
        if o.get("kind")=="dynamic" or str(o.get("category")).lower() in VEH: continue
        P=o.get("parts") or ([b for b in (o.get("boxes") or []) if b.get("frame",-1)<0] if o.get("kind")=="static" else [])
        for p in P:
            if "center" not in p or "size" not in p or len(p["size"])<3: continue
            g=rect(p["center"],p["size"],p.get("R"))
            if g.is_empty or g.area<=0: g=Point(p["center"][:2]).buffer(.03)
            lo,hi=zr(p);thin=max(p["size"][0],p["size"][1])<.6 and p.get("shape","box") in("cyl","box")
            out.append((o,p,g,lo,hi,thin))
    return out
gx,gy,gz=np.meshgrid(np.linspace(-.47,.47,9),np.linspace(-.47,.47,5),np.linspace(-.47,.47,4),indexing="ij");GR=np.c_[gx.ravel(),gy.ravel(),gz.ravel()]
def scan(path):
    S=json.load(open(path));so=solids(S);T=STRtree([x[2] for x in so]);res=dict(veh={},ego={},road={});bodies=[];trk=[]
    for o in S["objects"]:
        if o.get("kind")!="dynamic" or str(o.get("category")).lower() not in VEH: continue
        for b in o.get("boxes") or []:
            if b.get("frame",-1)<0: continue
            c=np.asarray(b["center"],float);s=np.asarray(b["size"],float);R=Rm(b.get("R"))
            bodies.append(("veh",o["id"],int(b["frame"]),c,s,R));trk.append(c[:2])
    F=[np.asarray(f["c2w"],float) for f in S["frames"]];X=np.array([m[:3,3] for m in F])
    for i in range(len(X)):
        j=min(i+3,len(X)-1);k=max(j-6,0);d=X[j,:2]-X[k,:2]
        if np.linalg.norm(d)<.2: continue
        a=np.arctan2(d[1],d[0]);R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        c=X[i]-[0,0,.6];bodies.append(("ego","ego",i,c,np.array([4.4,1.9,1.8]),R));trk.append(X[i,:2])
    for kind,vid,f,c,s,R in bodies:
        g=rect(c,s,R);zlo=c[2]-s[2]/2+.2;zhi=c[2]+s[2]/2;pts=None
        for i in T.query(g):
            o,p,pg,lo,hi,thin=so[i]
            if hi<zlo or lo>zhi: continue
            if thin:
                L=(np.asarray(p["center"],float)-c)@R;r=max(p["size"][0],p["size"][1])/2;dep=min(s[0]/2-abs(L[0]),s[1]/2-abs(L[1]))+r
                if dep<.05: continue
                val=round(float(dep),2)
            else:
                if pts is None: pts=c+(GR*s)@R.T;pts=pts[pts[:,2]>=zlo]
                n=int(inside(pts,p).sum())
                if n<3: continue
                val=round(n/len(pts),3)
            Rr=res[kind].setdefault(o["id"],dict(cat=o.get("category"),thin=bool(thin),f0=f,f1=f,n=0,veh=[],m=0.,at=[round(float(v),1) for v in pg.centroid.coords[0]],lo=round(float(lo),2),hi=round(float(hi),2)))
            Rr["f0"]=min(Rr["f0"],f);Rr["f1"]=max(Rr["f1"],f);Rr["n"]+=1;Rr["m"]=max(Rr["m"],val)
            if vid not in Rr["veh"]: Rr["veh"].append(vid)
    rd=[(np.asarray(o["poly"],float)) for o in S["objects"] if str(o.get("category")).lower()=="road" and len(o.get("poly") or [])>=3]
    if rd and trk:
        U=unary_union([Polygon(q[:,:2]).buffer(0) for q in rd]);I=U.buffer(-.5);from scipy.spatial import cKDTree;tt=cKDTree(np.array(trk));cz=cKDTree(np.vstack([q[:,:2] for q in rd]));zz=np.concatenate([q[:,2] for q in rd])
        for o,p,pg,lo,hi,thin in so:
            if str(o.get("category")).lower() in("wall","building","canopy","bridge"): continue
            c=pg.centroid;z=float(zz[cz.query([c.x,c.y])[1]])
            if lo<z+2.5 and tt.query([c.x,c.y])[0]<6 and I.contains(c):
                res["road"].setdefault(o["id"],dict(cat=o.get("category"),thin=bool(thin),at=[round(c.x,1),round(c.y,1)],lo=round(float(lo),2),hi=round(float(hi),2),rz=round(z,2)))
    return res
if __name__=="__main__":
    out=open(sys.argv[1],"a")
    for s in sys.argv[2:]:
        tag,k,p=s.split(":",2);r=scan(p);tv=[v for v in r["veh"].values() if v["thin"]];ov=[v for v in r["veh"].values() if not v["thin"]]
        row=dict(tag=tag,k=k,thin_veh=len(tv),other_veh=len(ov),n_ego=len(r["ego"]),n_road=len(r["road"]),**r);out.write(json.dumps(row)+"\n");out.flush()
        print(tag,k[7:13],"thin",len(tv),"other",len(ov),"ego",len(r["ego"]),"road",len(r["road"]),"maxdep",max([v["m"] for v in tv] or [0]),[(a[:16],b["cat"],b["n"],b["m"]) for a,b in sorted(r["veh"].items(),key=lambda x:-x[1]["n"]*x[1]["m"])[:4]],[(a[:14],b["cat"],b["m"]) for a,b in r["ego"].items()][:3],flush=True)
