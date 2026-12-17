import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
import os as _o; PP_=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); ASKR=_o.environ.get("ASKROOT",PP_+"/r_v34/r26/ask")
"""sign_ask.py MODE RUN KEY... (r23): LiDAR label 7 clusters (>=80 points, 1.2-8 m above ground, <25 m from the trajectory), crop the photo and ask DeepSeek flash (1 pass). calib: a gold sign within 2.5 m counts as a positive sample, used only for calibration. run: clusters on RUN/KEY/final, skip if a sign already exists within 1.5 m, results in r_v34/r23/sign/K.json ([{c,n,sz,a}])."""
import base64,json,os,re,sys,urllib.request,collections as CC
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/bare_tree'))
import numpy as np,cv2,bare_lib as B
from scipy.ndimage import label as CL
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions"))
Q="""这是行车记录仪照片里裁出的一块，只看画面正中间的东西。选一项：
A：交通标志或路牌（立在路边、杆上或路上方，给司机看的）。
B：商店招牌、广告牌、贴在楼上的字。
C：不是牌（树、楼、车、杆子本身、灯）。
D：太黑太糊看不清。
先用一句话写看到的，最后一行只写一个字母。"""
def clusters(K,S):
    d=np.load(f"{B.PP}/a6/pts/{K}.npz"); P=d["X"].astype(float)[d["L"]==7]; C=np.array([np.asarray(f["c2w"],float)[:3,3] for f in S["frames"]]); out=[]
    if len(P)<80: return out
    q=np.floor(P/.6).astype(int); q-=q.min(0); G=np.zeros(q.max(0)+1,bool); G[tuple(q.T)]=True; lab,n=CL(G,structure=np.ones((3,3,3))); l=lab[tuple(q.T)]
    for i in range(1,n+1):
        p=P[l==i]
        if len(p)<80: continue
        c=np.median(p,axis=0); dist=np.linalg.norm(C[:,:2]-c[:2],axis=1); f=int(dist.argmin()); hz=c[2]-(C[f,2]-1.6)
        if 1.2<hz<8 and dist[f]<25: out.append(dict(c=c.tolist(),n=len(p),sz=(np.percentile(p,97,axis=0)-np.percentile(p,3,axis=0)).tolist(),f=f,hz=float(hz)))
    return out
def crop(G,c,r=2.):
    c=np.asarray(c,float); best=None
    for i,M in enumerate(G.cam):
        d=M[:3,:3].T@(c-M[:3,3])
        if not 4<d[2]<30: continue
        K=np.asarray(G.C["frames"][i]["K"],float); u=K[0,0]*d[0]/d[2]+K[0,2]; v=K[1,1]*d[1]/d[2]+K[1,2]; ru=K[0,0]*r/d[2]; rv=K[1,1]*r/d[2]
        x0,x1,y0,y1=int(u-ru),int(u+ru),int(v-rv),int(v+rv)
        if x0<0 or x1>=G.W or y1>=G.H or y0<0 or x1-x0<36: continue
        if best is None or x1-x0>best[0]: best=(x1-x0,i,x0,x1,y0,y1)
    if best is None: return None
    w,i,x0,x1,y0,y1=best; im=cv2.imread(f"{B.PP}/_staging/{G.K}/materials/frames_all/{i:05d}.jpg")
    if im is None: return None
    im=cv2.resize(im,(G.W,G.H))[y0:y1,x0:x1]; s=384/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); return cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; return (re.findall(r"[ABCD]",s.strip().split("\n")[-1]) or ["?"])[-1]
        except Exception: pass
    return "ERR"
MODE,RUN=sys.argv[1:3]; H=os.path.realpath(B.PP+"/../harness_gold_v3/ds/runs"); OD=ASKR+"/sign"; os.makedirs(OD,exist_ok=True)
if MODE=="calib":
    T=CC.Counter()
    for K in sys.argv[3:]:
        S=json.load(open(f"{B.PP}/gold/hfinal/{K}/scene.json")); G=B.Seg(K,S); gs=np.array([p["center"] for o in S["objects"] if str(o.get("category")).lower()=="sign" for p in (o.get("parts") or [])[:1]]).reshape(-1,3)
        for c in clusters(K,S)[:12]:
            b=crop(G,c["c"])
            if not b: T[("nocrop",)]+=1; continue
            pos=bool(len(gs)) and np.linalg.norm(gs[:,:2]-np.array(c["c"][:2]),axis=1).min()<2.5; a=ask(b); T[("gold_sign" if pos else "gold_none",a)]+=1; print(K[7:13],pos,c["n"],round(c["hz"],1),a,flush=True)
    print(sorted(T.items(),key=str)); print("SIGN_CALIB_DONE")
else:
    for K in sys.argv[3:]:
        S=json.load(open(f"{H}/{RUN}/{K}/final/scene.json")); G=B.Seg(K,S); sg=np.array([p["center"] for o in S["objects"] if str(o.get("category")).lower()=="sign" for p in o.get("parts") or []]).reshape(-1,3); R=[]
        for c in clusters(K,S):
            if len(sg) and np.linalg.norm(sg[:,:2]-np.array(c["c"][:2]),axis=1).min()<1.5: continue
            b=crop(G,c["c"]); c["a"]=ask(b) if b else "NOCROP"; R.append(c)
            if b: os.makedirs(OD+"/crops",exist_ok=True); open(f"{OD}/crops/{K[7:13]}_{len(R)}_{c['a']}.jpg","wb").write(b)
        json.dump(R,open(f"{OD}/{K}.json","w")); print(K,len(R),CC.Counter(c["a"] for c in R).most_common(),flush=True)
    print("SIGN_ASK_DONE")
