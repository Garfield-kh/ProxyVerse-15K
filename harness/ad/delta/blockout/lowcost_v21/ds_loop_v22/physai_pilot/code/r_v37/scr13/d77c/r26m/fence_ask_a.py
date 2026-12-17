import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
import os as _o; PP_=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); ASKR=_o.environ.get("ASKROOT",PP_+"/r_v34/r26/ask")
"""fence_ask.py MODE RUN KEY... (r24): fence_lib crops photos along line segments, asks DeepSeek flash (2 passes).
MODE=calib: existing objects are not given (measures the full set of lines), scene takes the camera from RUN=gold/hfinal, results in r_v34/r24/fence/cal_K.json.
MODE=run: based on RUN/KEY/final, points already covered are removed first, results in r_v34/r24/fence/K.json. Input is only LiDAR and photos; it never reads gold."""
import base64,json,os,re,sys,urllib.request,collections as CC
from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,PP_+"/code/r_v34/fence"); sys.path.insert(0,PP_+"/code/r_v34/bare_tree")
import numpy as np,cv2,bare_lib as B,fence_lib as FL
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions"))
Q="""这是行车记录仪照片里裁出的一块，只看画面正中间、靠近地面的那条长条状的东西。选一项：
A：金属护栏（路边或中间带的波形钢板防撞栏、管状护栏）。
B：透空的栅栏或栏杆（铁栏杆、铁丝网、木栅栏、人行道护栏）。
C：低矮实心隔离（混凝土隔离墩、水马、矮墙，高度不过胸口）。
D：高的实心墙、院墙、隔音墙、楼。
E：树、灌木、绿篱、草。
F：别的（车、人、杆子、牌、地面，或画面中间什么长条都没有）。
G：太黑太糊看不清。
先用一句话写看到的，最后一行只写一个字母。"""
def pts_for(r):
    L=r["len"]; n=1 if L<12 else 2 if L<40 else 3
    a,b=np.array(r["p0"]),np.array(r["p1"]); return [a+(b-a)*(i+.5)/n for i in range(n)]
def crop(G,r,xy):
    a,b=np.array(r["p0"]),np.array(r["p1"]); v=(b-a)/max(np.linalg.norm(b-a),1e-6); z0=r["gz0"]+(r["gz1"]-r["gz0"])*float((xy-a)@v/max(r["len"],.1)); top=max(r["top"],1.0)
    c8=[np.r_[xy+s*v*1.6,z0+h] for s in (-1,1) for h in (0,top+.3)]; best=None
    for i,M in enumerate(G.cam):
        d=[M[:3,:3].T@(c-M[:3,3]) for c in c8]
        if min(x[2] for x in d)<2.5 or max(x[2] for x in d)>28: continue
        Kk=np.asarray(G.C["frames"][i]["K"],float); u=[Kk[0,0]*x[0]/x[2]+Kk[0,2] for x in d]; w=[Kk[1,1]*x[1]/x[2]+Kk[1,2] for x in d]
        x0,x1,y0,y1=min(u),max(u),min(w),max(w); pw,ph=(x1-x0)*.35+12,(y1-y0)*.35+12; x0,x1,y0,y1=int(x0-pw),int(x1+pw),int(y0-ph),int(y1+ph)
        A0=(x1-x0)*(y1-y0); x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,G.W-1),min(y1,G.H-1)
        if x1-x0<36 or y1-y0<28 or (x1-x0)*(y1-y0)<.6*A0: continue
        s=(x1-x0)*(y1-y0)
        if best is None or s>best[0]: best=(s,i,x0,x1,y0,y1)
    if best is None: return None
    _,i,x0,x1,y0,y1=best; im=cv2.imread(f"{B.PP}/_staging/{G.K}/materials/frames_all/{i:05d}.jpg")
    if im is None: return None
    im=cv2.resize(im,(G.W,G.H))[y0:y1,x0:x1]; s=448/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); return i,cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; return (re.findall(r"[ABCDEFG]",s.strip().split("\n")[-1]) or ["?"])[-1]
        except Exception: pass
    return "ERR"
def vote(a):
    c=CC.Counter(x for x in a if x in "ABCDEF")
    if not c: return "G"
    top=c.most_common(1)[0]; return top[0] if top[1]*2>=sum(c.values()) else "?"
MODE,RUN=sys.argv[1:3]; H=os.path.realpath(B.PP+"/../harness_gold_v3/ds/runs"); OD=ASKR+"/fence"; os.makedirs(OD+"/crops",exist_ok=True)
for K in sys.argv[3:]:
    if MODE=="run" and os.path.exists(OD+"/"+K+".json"): continue
    f=f"{B.PP}/gold/hfinal/{K}/scene.json" if MODE=="calib" else f"{H}/{RUN}/{K}/final/scene.json"
    S=json.load(open(f)); G=B.Seg(K,S); C=np.array([np.asarray(x["c2w"],float)[:3,3] for x in S["frames"]])
    R=FL.runs(K,C,() if MODE=="calib" else S["objects"]); J=[]
    # r24: tall lines of pure wall class are walls, not asked; short lines need a fence-point majority (most of the 140 lines in n34ed and 113 in n6db are these two kinds)
    R=[r for r in R if not (r["fr"]<.2 and r["top"]>1.6) and not (r["len"]<6 and r["fr"]<.5)]
    for ri,r in enumerate(R):
        r["ans"]=[]; r["fr_i"]=[]
        for q,xy in enumerate(pts_for(r)):
            c=crop(G,r,xy)
            if c: J.append((ri,q,c))
    with TP(3) as ex: A=list(ex.map(lambda j:ask(j[2][1]),J))
    for (ri,q,c),a in zip(J,A):
        R[ri]["ans"].append(a); R[ri]["fr_i"].append(c[0]); open(f"{OD}/crops/{MODE[0]}_{K[7:13]}_{ri}_{q}_{a}.jpg","wb").write(c[1])
    for r in R: r["v"]=vote(r["ans"]) if r["ans"] else "NOCROP"
    json.dump(R,open(OD+"/"+("cal_" if MODE=="calib" else "")+K+".json","w")); print(K,len(R),"m",round(sum(r["len"] for r in R)),CC.Counter(r["v"] for r in R).most_common(),flush=True)
print("FENCE_ASK_DONE")
