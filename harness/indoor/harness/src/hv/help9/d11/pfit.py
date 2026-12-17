#!/usr/bin/env python
"""pfit.py IN OUT KEY...: check drawn people against the photo, repair the bad runs, re-check. Whole track, not frame by frame. Writes pp10/WIN/OUT, log d11/pfit/KEY.json.
check : every frame, every body is matched one-to-one to a photo detection by 2D keypoints (pmatch.assign).
dup   : a run a body has no detection of its own while lying on a detection another body serves -> drawn twice, run removed (also 3D-depth-different copies).
split : one detection track = one person. A body id riding two tracks that live at the same time is two people glued: pieces get the id of their track.
refit : run on one track with keypoint error > BAD: the body is replaced by the track own camera-frame pose, scaled about the camera to the person fixed height (scaling about the camera keeps the image fit). Ends cross-faded.
GT    : EgoBody GT and bodies with GT head root are never refit or split; only copies of them are removed.
low   : a run still bad after refit, or with no detection for > LOWN frames, is listed low confidence, nothing invented."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,os,re,collections
import numpy as np
sys.path.insert(0,(V2B_HV + "/help9/d8")); sys.path.insert(0,(V2B_HV + "/help9/d11"))
A=sys.argv; sys.argv=A[:1]
import plink as L, pmatch as M
os.chdir((V2B_HV + "/help9")); IN,OUT=A[1:3]; KEYS=A[3:]; BAD=.10; MINRUN=5; FADE=6; DUPRUN=3; LOWN=45; GAPF=3
def gt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def ego(o): return "EgoBody" in str(o.get("src"))
def J(o,f): return np.array(o["poses"][str(f)],float)[:24]
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); i=x*y
    return i/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def runs(fs,gap=GAPF):
    fs=sorted(fs); r=[]
    for f in fs:
        if r and f-r[-1][-1]<=gap: r[-1].append(f)
        else: r.append([f])
    return r
def setbody(o,f,Jn,box):
    o["poses"][str(f)]=np.round(Jn,4).tolist(); box["center"]=[round(float(Jn[0,0]),4),round(float(Jn[0,1]),4),round(float((Jn[:,2].min()+Jn[:,2].max())/2),4)]; box["size"]=[.5,.5,round(float(np.ptp(Jn[:,2])),4)]
for k in KEYS:
    Wn=L.load(k); log=dict(dup=[],split=[],refit=[],low=[],before=[],after=[],ren=[]); ren={}
    for w in Wn:
        s=json.load(open(f"{w.N}/{IN}"))
        for o in s["objects"]:     # identity decided in the window before carries on
            if o.get("kind")=="human" and str(o["id"]) in ren: o["id_pfit"]=o["id"]; o["id"]=ren[str(o["id"])]
        H={str(o["id"]):o for o in s["objects"] if o.get("kind")=="human" and o.get("poses")}
        D,Tk=M.dets(w.N); K=w.K
        def match():
            m={}
            for f in range(w.n):
                B={i:J(o,f) for i,o in H.items() if str(f) in o["poses"]}
                m[f]=(B,M.assign(K,w.T[f],B,D.get(f,[])))
            return m
        m=match(); e0=[v[1] for f,(B,a) in m.items() for v in a.values()]; log["before"]+=[len(e0),float(np.sum(np.array(e0)>BAD)) if e0 else 0,sum(len(B)-len(a) for B,a in m.values())]
        if not Tk:
            t=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(t,"w")); os.replace(t,f"{w.N}/{OUT}"); continue
        # dup
        for i,o in list(H.items()):
            un=[f for f,(B,a) in m.items() if i in B and i not in a]
            for r in runs(un):
                if len(r)<DUPRUN: continue
                hit=0
                for f in r:
                    B,a=m[f]; u,v,ok=L.pix(w,L.body(B[i]),f)
                    if ok.sum()<6: continue
                    bx=(u[ok].min(),v[ok].min(),u[ok].max(),v[ok].max())
                    hit+=any(iou(bx,x[0]["box"])>=.1 for q,x in a.items() if q!=i)
                if hit>=.5*len(r) and not ego(o):
                    rs=set(r); o["poses"]={f:x for f,x in o["poses"].items() if int(f) not in rs}; o["boxes"]=[x for x in o["boxes"] if int(x["frame"]) not in rs]
                    log["dup"].append(dict(id=i,t0=round(w.a+r[0]/15,2),t1=round(w.a+r[-1]/15,2),n=len(r),hit=hit))
            if not o["poses"]: del H[i]
        m=match()
        # who rides which track
        ride=collections.defaultdict(lambda:collections.defaultdict(list))
        for f,(B,a) in m.items():
            for i,(d,e) in a.items(): ride[d["t"]][i].append(f)
        owner={}; 
        for t in sorted(ride,key=lambda t:-sum(map(len,ride[t].values()))):
            fr=set(map(int,Tk[t]["frames"])); first=min(fr); c=sorted(ride[t],key=lambda i:(min(ride[t][i]),-len(ride[t][i])) if first<=2 else (1e9,-len(ride[t][i])))
            for i in c:
                if gt(H[i]) or not any(owner[q]==i and fr&set(map(int,Tk[q]["frames"])) for q in owner): owner[t]=i; break
            else: owner[t]=f"{c[0]}x{t}"
        pieces=[]; moved={}
        for t,by in ride.items():
            for i,fs in by.items():
                if i==owner[t] or gt(H[i]): continue
                pieces.append((t,i,fs))
        for t,i,fs in pieces+pieces:   # twice: a piece may wait for the body in its way to move out
            for r in runs(fs,8):
                if len(r)<MINRUN: continue
                span=[f for f in range(r[0],r[-1]+1) if str(f) in H[i]["poses"]]; dst=owner[t]
                if dst in H:     # frames of dst that are on no track of its own lose to the piece on this track
                    dmatch={f for f,(B,a) in m.items() if dst in a and a[dst][0]["t"]==t}
                    gone={f for f in span if str(f) in H[dst]["poses"] and f not in dmatch}; span=[f for f in span if f not in dmatch]
                    H[dst]["poses"]={f:x for f,x in H[dst]["poses"].items() if int(f) not in gone}; H[dst]["boxes"]=[x for x in H[dst]["boxes"] if int(x["frame"]) not in gone]
                span=[f for f in span if str(f) in H[i]["poses"]] if i in H else []
                if not span: continue
                if dst not in H:
                    o=dict(H[i],id=dst,poses={},boxes=[]); s["objects"].append(o); H[dst]=o
                src=H[i]; ss=set(span); mv=[b for b in src["boxes"] if int(b["frame"]) in ss]
                H[dst]["boxes"]=sorted(H[dst]["boxes"]+mv,key=lambda b:int(b["frame"]))
                for f in span: H[dst]["poses"][str(f)]=src["poses"].pop(str(f))
                if span[-1]>=w.n-3: moved[i]=dst
                src["boxes"]=[b for b in src["boxes"] if int(b["frame"]) not in ss]
                log["split"].append(dict(frm=i,to=dst,t0=round(w.a+span[0]/15,2),t1=round(w.a+span[-1]/15,2),n=len(span)))
        for i in [i for i,o in H.items() if not o["poses"]]: del H[i]
        m=match()
        # a stub left by a split, on no detection, goes
        for i,o in list(H.items()):
            if gt(o): continue
            for r in runs(map(int,o["poses"]),1):
                if len(r)<5 and not any(i in m[f][1] for f in r):
                    rs=set(r); o["poses"]={f:x for f,x in o["poses"].items() if int(f) not in rs}; o["boxes"]=[x for x in o["boxes"] if int(x["frame"]) not in rs]; log["split"].append(dict(stub=i,t0=round(w.a+r[0]/15,2),n=len(r)))
            if not o["poses"]: del H[i]
        # a person leaving or entering: track frames beyond the body, on its own pose (up to 15 frames, no other body in the way)
        for t,i in owner.items():
            if i not in H or gt(H[i]): continue
            o=H[i]; tf={int(f):x for x,f in enumerate(Tk[t]["frames"])}; have=sorted(f for f in map(int,o["poses"]) if f in tf)
            if not have: continue
            sc=1.; ref=have[-1]; add=[]
            for stp,ed in ((1,have[-1]),(-1,have[0])):
                for x in range(1,16):
                    f=ed+stp*x
                    if f not in tf or str(f) in o["poses"] or not 0<=f<w.n or (np.array(Tk[t]["kp2d"][tf[f]])[M.CK,2]>M.CONF).sum()<M.KPOK: break
                    add.append((f,ed))
            for f,ed in add:
                q=np.array(Tk[t]["Jc"][tf[ed]],float); Tn=w.T[ed]; sc=float(np.linalg.norm(J(o,ed)[0]-Tn[:3,3])/max(.2,np.linalg.norm(q[0])))
                Jn=np.array(Tk[t]["Jc"][tf[f]],float)*sc; T=w.T[f]; Jn=Jn@T[:3,:3].T+T[:3,3]; b=dict(frame=f,center=[0,0,0],size=[.5,.5,1]); setbody(o,f,Jn,b); o["boxes"].append(b)
            if add: o["boxes"].sort(key=lambda b:int(b["frame"])); log["split"].append(dict(extend=i,track=t,t0=round(w.a+min(a for a,_ in add)/15,2),n=len(add)))
        m=match()
        # refit
        ride=collections.defaultdict(lambda:collections.defaultdict(list))
        for f,(B,a) in m.items():
            for i,(d,e) in a.items(): ride[i][d["t"]].append((f,e))
        for i,by in ride.items():
            o=H[i]
            if gt(o): continue
            wts=[(float(Tk[t]["stature"]),len(v)) for t,v in by.items()]; st=np.array(sorted(wts)); Hh=float(st[np.searchsorted(np.cumsum(st[:,1]),st[:,1].sum()/2),0])
            for t,v in by.items():
                tf={int(f):x for x,f in enumerate(Tk[t]["frames"])}; ee=dict(v)
                fs_=sorted(ee); sm={f:float(np.median([ee[x] for x in fs_[max(0,j-2):j+3]])) for j,f in enumerate(fs_)}   # local: a bad head of a good track counts
                for r in runs([f for f in fs_ if sm[f]>BAD]):
                    if len(r)<MINRUN: continue
                    sc=Hh/float(Tk[t]["stature"]); bx={int(b["frame"]):b for b in o["boxes"]}; new={}
                    for f in range(r[0],r[-1]+1):
                        if f in tf and f in bx:
                            q=np.array(Tk[t]["Jc"][tf[f]],float)*sc; T=w.T[f]; new[f]=q@T[:3,:3].T+T[:3,3]
                    if not new: continue
                    old={f:J(o,f) for f in new}; ks=sorted(new)
                    for f,Jn in new.items(): setbody(o,f,Jn,bx[f])
                    for side,ed,stp in ((0,ks[0],-1),(1,ks[-1],1)):   # fade the shift out on neighbouring frames
                        dlt=new[ed]-old[ed]
                        for x in range(1,FADE+1):
                            f=ed+stp*x
                            if str(f) in o["poses"] and f in bx and f not in new: setbody(o,f,J(o,f)+dlt*(1-x/(FADE+1)),bx[f])
                    log["refit"].append(dict(id=i,track=t,t0=round(w.a+r[0]/15,2),t1=round(w.a+r[-1]/15,2),n=len(new),e0=round(float(np.median([ee[f] for f in r])),3),sc=round(sc,3)))
        m=match(); e1=[v[1] for f,(B,a) in m.items() for v in a.values()]; log["after"]+=[len(e1),float(np.sum(np.array(e1)>BAD)) if e1 else 0,sum(len(B)-len(a) for B,a in m.values())]
        for i,o in H.items():
            un=[f for f,(B,a) in m.items() if i in B and (i not in a or a[i][1]>BAD)]
            for r in runs(un):
                if len(r)>=LOWN and not gt(o): log["low"].append(dict(id=i,t0=round(w.a+r[0]/15,2),t1=round(w.a+r[-1]/15,2),n=len(r)))
            o["low_conf"]=[[w.a+r[0]/15,w.a+r[-1]/15] for r in runs(un) if len(r)>=LOWN]
        s["objects"]=[o for o in s["objects"] if not(o.get("kind")=="human" and not o.get("poses"))]
        for c,d in list(moved.items()):      # c ended the window as d; whoever was d swaps
            if d not in moved: moved[d]=c
        for r in {str(o.get("id_pfit") or o.get("id")) for o in json.load(open(f"{w.N}/{IN}"))["objects"] if o.get("kind")=="human"}|set(ren)|set(moved):
            c=ren.get(r,r)
            if c in moved: ren[r]=moved[c]
        log["ren"].append([w.a,dict(moved)])
        t=f"{w.N}/.{OUT}.tmp"; json.dump(s,open(t,"w")); os.replace(t,f"{w.N}/{OUT}")
    b=np.array(log["before"]).reshape(-1,3).sum(0); a=np.array(log["after"]).reshape(-1,3).sum(0); log["sum"]=dict(before=b.tolist(),after=a.tolist())
    json.dump(log,open(f"d11/pfit/{k}.json","w"))
    print(k,"matched/bad/unmatched",b.astype(int).tolist(),"->",a.astype(int).tolist(),"dup",len(log["dup"]),"split",len(log["split"]),"refit",len(log["refit"]),"low",len(log["low"]),flush=True)
