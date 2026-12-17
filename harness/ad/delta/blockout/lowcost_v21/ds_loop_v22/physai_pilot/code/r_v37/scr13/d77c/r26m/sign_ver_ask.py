import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
"""sign_ver_ask.py RUN KEY (r26, replaces R25_FIX deleting r23_sign_9 by id): r23_sign_* ask flash again from another view >=10 frames apart (same question as sign_ask). Results in ask/signv/K.json {"x_y":answer}."""
import base64,json,os,re,sys,urllib.request
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); sys.path.insert(0,PP+"/code/r_v34/bare_tree")
import numpy as np,cv2,bare_lib as B
from concurrent.futures import ThreadPoolExecutor as TP
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions")); RUN,K=sys.argv[1:3]; H=os.path.realpath(PP+"/../harness_gold_v3/ds/runs"); OD=os.environ.get("ASKROOT",PP+"/r_v34/r26/ask")+"/signv"; os.makedirs(OD,exist_ok=True); f=f"{OD}/{K}.json"
if os.path.exists(f): raise SystemExit
Q="""这是行车记录仪照片里裁出的一块，只看画面正中间的东西。选一项：
A：交通标志或路牌（立在路边、杆上或路上方，给司机看的）。
B：商店招牌、广告牌、贴在楼上的字。
C：不是牌（树、楼、车、杆子本身、灯）。
D：太黑太糊看不清。
先用一句话写看到的，最后一行只写一个字母。"""
S=json.load(open(f"{H}/{RUN}/{K}/final/scene.json")); G=B.Seg(K,S)
def views(c,r=2.):
    L=[]
    for i,M in enumerate(G.cam):
        d=M[:3,:3].T@(c-M[:3,3])
        if not 4<d[2]<30: continue
        Kk=np.asarray(G.C["frames"][i]["K"],float); u=Kk[0,0]*d[0]/d[2]+Kk[0,2]; v=Kk[1,1]*d[1]/d[2]+Kk[1,2]; ru=Kk[0,0]*r/d[2]; rv=Kk[1,1]*r/d[2]
        x0,x1,y0,y1=int(u-ru),int(u+ru),int(v-rv),int(v+rv)
        if x0<0 or x1>=G.W or y1>=G.H or y0<0 or x1-x0<36: continue
        L.append((x1-x0,i,x0,x1,y0,y1))
    L.sort(reverse=True)
    for w in L[1:]:
        if abs(w[1]-L[0][1])>=10:
            _,i,x0,x1,y0,y1=w; im=cv2.imread(f"{PP}/_staging/{K}/materials/frames_all/{i:05d}.jpg")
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
J=[]
for o in S["objects"]:
    if str(o.get("id")).startswith("r23_sign_"):
        c=np.asarray(o["parts"][0]["center"],float); b=views(c)
        if b: J.append((f"{round(c[0])}_{round(c[1])}",b))
with TP(3) as ex: A=list(ex.map(lambda j:ask(j[1]),J))
json.dump({j[0]:a for j,a in zip(J,A)},open(f,"w")); print(K,len(J),A)
