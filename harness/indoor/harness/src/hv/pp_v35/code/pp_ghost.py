

import sys,os,json,numpy as np,cv2
P=os.environ["V2B_PROJ"]; sys.path.insert(0,f"{P}/code/common/scripts"); sys.path.insert(0,f"{P}/code/blockout_gold/blk_v17"); sys.path.insert(0,f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd")
import gpu_render as GR,people_patch,hd_patch
people_patch.install(GR); hd_patch.install(GR)
N,KEY=sys.argv[1:3]; cj=json.load(open(N+"/cameras.json")); cam=cj["frames"]; n=len(cam); ts=np.array([c["t"] for c in cam]); T=np.array([c["c2w"] for c in cam],float); Kc=np.array(cam[0]["K"],float); W,H=cj["width"],cj["height"]; fps=(n-1)/(ts[-1]-ts[0])
d=json.load(open(f"{N}/sam/{KEY}.json")); M=np.load(f"{N}/sam/{KEY}.npz")["m"]; byf={}
for r in d["dets"]:
    if r["prompt"] in("person","human arm","hand"): byf.setdefault(int(r["frame"]),[]).append(r)
def um(f):
    g=np.zeros((H,W),np.uint8)
    for r in byf.get(f,[]): g|=np.unpackbits(M[r["row"]])[:W*H].reshape(H,W)
    return cv2.dilate(g,np.ones((15,15),np.uint8))>0
PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]; BC=np.array(PAR[1:]); BK=np.arange(1,24); BW=np.linspace(.1,.9,5)[None,:,None]
ras=GR.Raster("cuda"); DS=.25; DEP={}
s0=json.load(open(sys.argv[3])); fr_=[f["frame"] for f in s0["frames"]]; st=json.loads(json.dumps(s0)); st["objects"]=[o for o in st["objects"] if not (o.get("kind") in("human","dynamic") or str(o.get("id")).startswith(("wearer_","pp_")))]
for k in range(0,n,16):
    r=GR.passes(json.loads(json.dumps(st)),fr_[k:k+16],DS,raster=ras,scene_dir=os.path.dirname(os.path.abspath(sys.argv[3])))
    for f_,v in r.items(): DEP[int(f_)]=np.asarray(v[0].cpu() if hasattr(v[0],"cpu") else v[0])
UM={}; BASE=None
for path in sys.argv[3:]:
    s=json.load(open(path)); tot=0; runs=[]; seen=0; CNT={}; NOM={}
    for o in s["objects"]:
        ps=o.get("poses")
        if o.get("kind")!="human" or not ps: continue
        g=[]
        for k,v in ps.items():
            f=int(k); Jf=np.array(v,float)*float(o.get("pose_units_to_m",1.)); Pb=np.vstack([Jf,(Jf[BC][:,None]*(1-BW)+Jf[BK][:,None]*BW).reshape(-1,3)]); q=(Pb-T[f][:3,3])@T[f][:3,:3]; z=q[:,2]; ok=z>.12; u=Kc[0,0]*q[:,0]/np.maximum(z,.05)+Kc[0,2]; w=Kc[1,1]*q[:,1]/np.maximum(z,.05)+Kc[1,2]; mg=Kc[0,0]*.15/np.maximum(z,.05); inn=ok&(u>=-mg)&(u<W+mg)&(w>=-mg)&(w<H+mg)
            if inn.sum()<10: continue
            uu=u[inn].clip(0,W-1); ww=w[inn].clip(0,H-1); dp=DEP[f]; dd=dp[(ww*DS).astype(int).clip(0,dp.shape[0]-1),(uu*DS).astype(int).clip(0,dp.shape[1]-1)]; vis=(dd<=0)|(dd>z[inn]-.25)
            if vis.sum()<10: continue
            seen+=1
            if f not in UM: UM[f]=um(f)
            cov=UM[f][ww[vis].astype(int),uu[vis].astype(int)].mean(); CNT[f]=CNT.get(f,0)+1
            if cov<.15: g.append(f); NOM[f]=NOM.get(f,0)+1
        tot+=len(g)
        if g:
            g=np.array(sorted(g))
            for x in np.split(g,np.where(np.diff(g)>3)[0]+1):
                if ts[x[-1]]-ts[x[0]]>=.3: runs.append((o.get("id"),round(float(ts[x[0]]),2),round(float(ts[x[-1]]),2)))
    extra=None
    if path!=sys.argv[3] and BASE is not None:                                                                                                                                   
        ex=np.array(sorted(f for f in CNT if CNT[f]>BASE.get(f,0)),int); exg=sum(1 for f in ex if NOM.get(f,0)>0); er=[]
        for x in (np.split(ex,np.where(np.diff(ex)>3)[0]+1) if len(ex) else []):
            if ts[x[-1]]-ts[x[0]]>=.3: er.append((round(float(ts[x[0]]),2),round(float(ts[x[-1]]),2),sum(1 for f in x if NOM.get(f,0)>0)))
        extra=dict(frames=len(ex),no_mask=exg,runs=er)
    if path==sys.argv[3]: BASE=dict(CNT)
    json.dump(dict(frames=tot,seen=seen,runs=runs,extra=extra),open(path+".ghost.json","w")); print(os.path.basename(path),"ghost_frames",tot,"of",seen,"runs",runs,"extra_vs_first",extra,flush=True)
