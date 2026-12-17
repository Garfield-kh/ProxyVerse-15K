#!/usr/bin/env python3
"""m_road_obj.py --key K --in scene.json --out DIR [--cache f.jsonl]
Static objects on the road are re-checked against photos. Candidates: shrubs/trees/buildings/walls with more than half on the road surface. The object is projected into two photos >= 8 frames apart and the vision model is asked what is in the box.
Shrubs: no photo says plant and one says empty road or vehicle -> delete (empty road = fake object; vehicle = LiDAR residue of a passing vehicle; disagreeing answers also mean nothing fixed is in the box).
Shrubs: all say sign/pole and a sign/pole exists within 2.5 m -> delete (the same pole built twice); unchanged if no sign/pole is nearby.
Buildings/walls/trees: all readable views say empty road -> delete. Unclear or too dark: unchanged. Road surface and other objects are not changed."""
import argparse,base64,json,os,re,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor as TP
import numpy as np,cv2
from shapely.geometry import Polygon
from shapely.ops import unary_union
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
EP=os.environ.get("RO_EP",((__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions")))
Q="""这是行车记录仪照片，红框是一个 3D 模型投回画面的位置。只看红框里面真实照片有什么，选一项：
R：路面或空地，框里没有竖立的东西。
V：树或灌木。
W：墙、楼、围栏、隔音板等实体。
S：路牌、杆子、灯柱、广告牌。
C：车。
U：太暗或看不清。
先用一句话写看到的，最后一行只写一个字母。"""
VEG={"shrub"}; SOLID={"building","wall","tree","bare tree"}; POLE={"pole","sign","street lamp","traffic light","signal"}
def rect(b):
    c=np.asarray(b["center"],float); s=np.asarray(b["size"],float); R=np.asarray(b.get("R",np.eye(3)),float)
    q=np.array([[a,d,0] for a,d in((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])*s
    return Polygon(((R@q.T).T+c)[:,:2]),c[2]-s[2]/2,c[2]+s[2]/2
def cands(S):
    rp=[]
    for o in S["objects"]:
        if str(o.get("category")).lower()=="road" and o.get("poly") and len(o["poly"])>=3:
            p=Polygon(np.asarray(o["poly"],float)[:,:2]); p=p if p.is_valid else p.buffer(0)
            if p.area>0: rp.append(p)
    road=unary_union(rp) if rp else Polygon(); out=[]
    for o in S["objects"]:
        c=str(o.get("category")).lower()
        if c not in VEG|SOLID or not o.get("parts"): continue
        for b in o["parts"]:
            if "size" not in b or "center" not in b: continue
            try: p,z0,z1=rect(b)
            except Exception: continue
            if not p.is_valid or p.area<=0: p=p.buffer(.05)
            fr=p.intersection(road).area/max(p.area,1e-6)
            if fr<.5 or z1-z0<=.4: continue
            if c in VEG|{"tree","bare tree"} and not (b["size"][2]>=1.2 and max(b["size"][:2])>=.5): continue
            out.append((o,c,round(fr,2))); break
    return out
def crops(K,S,o):
    b=max(o["parts"],key=lambda p:float(np.prod(np.maximum(p.get("size",[0,0,0]),.1)))); c=np.asarray(b["center"],float); s=np.asarray(b["size"],float); R=np.asarray(b.get("R",np.eye(3)),float)
    q=np.array([[x,y,z] for x in(-.5,.5) for y in(-.5,.5) for z in(-.5,.5)])*s; W=(R@q.T).T+c
    C=json.load(open(f"{PP}/aspect169/{K}/cams169.json")); w,h=C["width"],C["height"]; L=[]
    for i,f in enumerate(S["frames"]):
        M=np.asarray(f["c2w"],float); d=(W-M[:3,3])@M[:3,:3]
        if (d[:,2]<3).any() or d[:,2].mean()>45: continue
        Kk=np.asarray(f["K"],float); u=Kk[0,0]*d[:,0]/d[:,2]+Kk[0,2]; v=Kk[1,1]*d[:,1]/d[:,2]+Kk[1,2]; x0,x1,y0,y1=u.min(),u.max(),v.min(),v.max()
        if x1<0 or x0>=w or y1<0 or y0>=h or (x1-x0)<14 or (x1-x0)*(y1-y0)>.5*w*h: continue
        if (min(x1,w)-max(x0,0))*(min(y1,h)-max(y0,0))/max((x1-x0)*(y1-y0),1)<.7: continue
        L.append(((x1-x0)*(y1-y0),i,x0,x1,y0,y1))
    L.sort(reverse=True); out=[]
    for c_ in L:
        if all(abs(c_[1]-o2[1])>=8 for o2 in out): out.append(c_)
        if len(out)==2: break
    R_=[]
    for a,i,x0,x1,y0,y1 in out:
        im=cv2.imread(f"{PP}/_staging/{K}/materials/frames_all/{i:05d}.jpg")
        if im is None: im=cv2.imread(f"{PP}/aspect169/{K}/frames/{i:05d}.jpg")
        if im is None: continue
        im=cv2.resize(im,(w,h)); cv2.rectangle(im,(int(x0),int(y0)),(int(x1),int(y1)),(0,0,255),2)
        m=max(x1-x0,y1-y0)*1.2+40; im=im[int(max(y0-m,0)):int(min(y1+m,h)),int(max(x0-m,0)):int(min(x1+m,w))]; sc=512/max(im.shape[:2]); im=cv2.resize(im,None,fx=sc,fy=sc)
        R_.append((i,cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()))
    return R_
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":1500,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(urllib.request.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=200))["choices"][0]["message"]["content"]; m=re.findall(r"\b[RVWSCU]\b",s); return (m[-1] if m else "U"),s[:80]
        except Exception as e: err=str(e)
    return "E",err[:60]
def decide(cat,ans,near):
    a=set(ans)-{"U","E"}
    if not a: return None
    if cat in VEG:
        if "V" in a: return None
        if a=={"S"}: return "dup_pole" if near<=2.5 else None
        if a&{"R","C"}: return "ghost"
        return None
    return "empty" if a=={"R"} else None
def main():
    p=argparse.ArgumentParser(); p.add_argument("--key"); p.add_argument("--in",dest="i"); p.add_argument("--out"); p.add_argument("--cache",default=""); A=p.parse_args()
    S=json.load(open(A.i)); K=A.key; cache={}
    if A.cache and os.path.exists(A.cache):
        for l in open(A.cache):
            r=json.loads(l)
            if r["a"]!="E": cache[(r["id"],r["f"])]=r
    C=cands(S); poles=[np.asarray(q["center"][:2],float) for o in S["objects"] if str(o.get("category")).lower() in POLE for q in o.get("parts",[]) if "center" in q]
    jobs=[]; views={}
    for o,c,fr in C:
        views[o["id"]]=[]
        for i,b in crops(K,S,o):
            views[o["id"]].append(i)
            if (o["id"],i) not in cache: jobs.append((o["id"],i,b))
    with TP(5) as e: res=list(e.map(lambda t:(t[0],t[1],ask(t[2])),jobs))
    for oid,i,(a,s) in res:
        cache[(oid,i)]=dict(id=oid,f=i,a=a,s=s)
    if A.cache:
        os.makedirs(os.path.dirname(A.cache),exist_ok=True)
        with open(A.cache,"w") as w:
            for r in cache.values(): w.write(json.dumps(r,ensure_ascii=False)+"\n")
    rm={}; rows=[]
    for o,c,fr in C:
        ans=[cache[(o["id"],i)]["a"] for i in views[o["id"]] if (o["id"],i) in cache]
        q=np.asarray(o["parts"][0]["center"][:2],float); near=min([float(np.hypot(*(q-x))) for x in poles],default=1e9)
        d=decide(c,ans,near); rows.append(dict(id=o["id"],cat=c,road=fr,ans=ans,near=round(near,1),act=d))
        if d: rm[o["id"]]=d
    S["objects"]=[o for o in S["objects"] if o.get("id") not in rm]
    os.makedirs(A.out,exist_ok=True); json.dump(S,open(A.out+"/scene.json","w")); json.dump(rows,open(A.out+"/rows.json","w"),ensure_ascii=False,indent=0)
    n={}
    for v in rm.values(): n[v]=n.get(v,0)+1
    print(f"road_obj {K} cand={len(C)} views={sum(map(len,views.values()))} asked={len(jobs)} del={len(rm)} {n}")
main()
