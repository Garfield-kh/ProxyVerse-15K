"""handfix3 xlib: wearer XSens (nym_wearer.py head-locked wearer_body.npz) -> per-frame elbow/wrist/hand-centre in the window world."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ_LOCAL = _v2b_os.environ["V2B_PROJ_LOCAL"]
import json,glob,os,numpy as np
NG=(V2B_PROJ_LOCAL + "/data/indoor_v30/local_p1/_nymgt"); PP=(V2B_HV + "/help9/pp10")
R8=(V2B_HV + "/help9/R8/fix_v38"); RF=R8+"/refine_v41"
SEG={"R":(9,10),"L":(13,14)}   # (forearm origin = elbow, hand origin = wrist), as _armfit.py
HC=0.08                          # hand centre = wrist + HC along elbow->wrist
def seq_of(w):
    h=w.split("_")[2][1:]; c=[p for p in glob.glob(f"{NG}/*_{h}") if os.path.isdir(p)]; return os.path.basename(c[0]) if c else None
def site_final(w):
    for b in (f"{RF}/roll776/chain/{w}/final.json",f"{RF}/full/chain/{w}/final.json",f"{R8}/full_v40/run/{w}/final.json"):
        if os.path.exists(b) and os.path.getsize(b)>0: return b
def load(w):
    s=seq_of(w)
    if s is None or not os.path.exists(f"{NG}/{s}/wearer_body.npz"): return None
    z=np.load(f"{NG}/{s}/wearer_body.npz"); T=z["t"]; S=z["S"]
    c=json.load(open(f"{PP}/{w}/cameras.json")); ts=np.array([f["t_device_s"] for f in c["frames"]])
    out={}
    for side,(e,r) in SEG.items():
        E=np.stack([np.interp(ts,T,S[:,e,k]) for k in range(3)],1); Wr=np.stack([np.interp(ts,T,S[:,r,k]) for k in range(3)],1)
        d=Wr-E; d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9
        out[side]=dict(E=E,W=Wr,C=Wr+HC*d,d=d)
    out["ok"]=(ts>T[0])&(ts<T[-1]); out["seq"]=s; out["W"]=c["width"]; out["H"]=c["height"]
    out["K"]=[np.array(f["K"],float) for f in c["frames"]]; out["c2w"]=[np.array(f["c2w"],float) for f in c["frames"]]
    return out
def proj(K,c2w,X):
    p=c2w[:3,:3].T@(np.asarray(X,float)-c2w[:3,3]); z=p[2]
    if z<=0.02: return None,z,p
    return np.array([K[0,0]*p[0]/z+K[0,2],K[1,1]*p[1]/z+K[1,2]]),z,p
def inframe(uv,z,W,H,m=0.05,zmin=0.2,zmax=0.9):
    return uv is not None and m*W<=uv[0]<=(1-m)*W and m*H<=uv[1]<=(1-m)*H and zmin<=z<=zmax
