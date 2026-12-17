#!/usr/bin/env python
"""phys.py SCENE KEY...: physics check of every drawn person against the scene. Reads only. Log d12/phys/<SCENE>_KEY.json, one line per recording.
float : feet > FL above the floor under them, nothing to stand on, not seated.   sink : feet > SK under that floor.
height: bone chain differs > HT from that body's median.                         jump : root moves > JM m in one frame.
pen   : torso or leg joint inside a solid furniture part (seat/bed: only pelvis deeper than DEEP under the top).
seat  : thighs level, pelvis over a seat, gap to the seat top outside SEAT range.  Runs shorter than RUN frames are not counted. GT bodies are counted apart."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,glob,collections
import numpy as np,cv2
os.chdir((V2B_HV + "/help9")); SC=sys.argv[1]; KEYS=sys.argv[2:]; FL=.10; SK=.08; HT=.06; JM=.30; DEEP=.12; RUN=5; SEAT=(-.05,.22); SHR=.06
os.makedirs("d12/phys",exist_ok=True)
SOFT=("rug","door","curtain","picture","window","wall","ceiling","floor","mirror","lamp","plant","light","arch","railing","tv","art","poster")
SEATS=("seat","sofa","couch","chair","bed","bench","stool")
CH=[(7,4),(4,1),(1,0),(0,3),(3,6),(6,9),(9,12),(12,15)]; CH2=[(8,5),(5,2),(2,0)]; JT=[0,3,6,9,12,1,2,4,5]
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def chain(J): return sum(np.linalg.norm(J[a]-J[b]) for a,b in CH)
def parts(s):
    P=[]
    for o in s["objects"]:
        if o.get("kind")!="static": continue
        c=str(o.get("category","")).split("__")[0]
        if any(x in c for x in SOFT): continue
        for p in o.get("parts") or []:
            if p.get("shape","box")!="box" or "size" not in p: continue
            P.append((c,np.array(p["center"],float),np.array(p["size"],float)/2,np.array(p.get("R",np.eye(3)),float).reshape(3,3)))
    return P
def floors(s):
    F=[]
    for o in s["objects"]:
        if "floor" not in str(o.get("category")): continue
        if o.get("poly"):
            q=np.array(o["poly"],float); F.append(("p",q[:,:2].astype(np.float32),float(q[:,2].mean()) if q.shape[1]>2 else float(o.get("z",0))))
        elif o.get("boxes"):
            b=o["boxes"][0]; c=np.array(b["center"],float); h=np.array(b["size"],float)/2; F.append(("b",c,h,float(c[2]+h[2])))
    return F
def floorz(F,x,y,z,dflt):
    best=None
    for f in F:
        if f[0]=="p": ins=cv2.pointPolygonTest(f[1],(float(x),float(y)),False)>=0; t=f[2]
        else: ins=abs(x-f[1][0])<=f[2][0] and abs(y-f[1][1])<=f[2][1]; t=f[3]
        if ins and t<=z+.3 and (best is None or t>best): best=t
    return dflt if best is None else best
def runs(fs):
    r=[]
    for f in sorted(fs):
        if r and f-r[-1][-1]<=2: r[-1].append(f)
        else: r.append([f])
    return [x for x in r if len(x)>=RUN]
for k in KEYS:
    D=sorted(d for d in glob.glob(f"pp10/{k}_*_*") if re.search(rf"{k}_\d+_\d+$",d)); C=collections.Counter(); R=[]; med={}
    S={}
    for d in D:
        if not os.path.exists(f"{d}/{SC}"): continue
        S[d]=json.load(open(f"{d}/{SC}"))
        for o in S[d]["objects"]:
            if o.get("kind")=="human" and o.get("poses"):
                med.setdefault(str(o["id"]),[]).extend(chain(np.array(J,float)[:24]) for J in list(o["poses"].values())[::5])
    med={i:float(np.median(v)) for i,v in med.items()}
    for d,s in S.items():
        a=int(re.search(r"_(\d+)_\d+$",d).group(1)); P=parts(s); F=floors(s); cz=[f["c2w"][2][3] for f in json.load(open(d+"/cameras.json"))["frames"]]; dflt=float(np.percentile(cz,90))-1.55
        for o in s["objects"]:
            if o.get("kind")!="human" or not o.get("poses"): continue
            g=isgt(o); tag="gt_" if g else ""; B=collections.defaultdict(list); prev=None; fs=sorted(map(int,o["poses"]))
            for f in fs:
                J=np.array(o["poses"][str(f)],float)[:24]; C[tag+"frames"]+=1
                foot=J[[7,8,10,11]]; fz=foot[:,2].min(); fl=floorz(F,J[0,0],J[0,1],J[0,2],dflt); seated=False; sup=False; gap=None
                level=abs(J[[1,2],2].mean()-J[[4,5],2].mean())<.2
                inside=False
                for c,ctr,h,Rp in P:
                    q=(J-ctr)@Rp; top=ctr[2]+h[2]
                    xy=(abs(q[:,0])<h[0]+.05)&(abs(q[:,1])<h[1]+.05)
                    if xy[[7,8,10,11]].any() and -.05<fz-top<.2: sup=True
                    if any(x in c for x in SEATS):
                        if xy[0] and level and -.5<J[0,2]-top<.6: seated=True; gap=J[0,2]-top-.1 if gap is None else min(gap,J[0,2]-top-.1,key=abs)
                        if xy[0] and top-J[0,2]>DEEP and abs(q[0,2])<h[2]: inside=True
                    else:
                        ins=(abs(q[JT])<h-SHR).all(1)
                        if ins.any(): inside=True
                if fz-fl>FL and not sup and not seated: B["float"].append(f)
                if fz-fl<-SK: B["sink"].append(f)
                if str(o["id"]) in med and abs(chain(J)/med[str(o["id"])]-1)>HT: B["height"].append(f)
                if prev is not None and prev[0]==f-1 and np.linalg.norm(J[0]-prev[1])>JM: B["jump"].append(f)
                if inside: B["pen"].append(f)
                if seated and gap is not None and not SEAT[0]<gap<SEAT[1]: B["seat"].append(f)
                prev=(f,J[0])
            for c,fl_ in B.items():
                rr=runs(fl_) if c!="jump" else [[f] for f in fl_]
                for r in rr:
                    C[tag+c]+=len(r); C[tag+c+"_runs"]+=1; R.append(dict(c=tag+c,id=str(o["id"]),t0=round(a+r[0]/15,2),t1=round(a+r[-1]/15,2),n=len(r)))
    json.dump(dict(sum=C,runs=R),open(f"d12/phys/{SC}_{k}.json","w")); print(k,dict(sorted(C.items())),flush=True)
