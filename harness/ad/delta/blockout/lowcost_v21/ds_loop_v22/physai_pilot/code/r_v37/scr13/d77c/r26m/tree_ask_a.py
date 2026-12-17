import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
import os as _o; PP_=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); ASKR=_o.environ.get("ASKROOT",PP_+"/r_v34/r26/ask")
"""tree_kind_ask.py RUN KEY... (r24, frame review: pine forest all turned into spheres): nearby trees with a crown, crop two viewpoints >=8 frames apart and ask the model for tree type (3 runs). Both viewpoint answers must agree, otherwise U (uncertain, no change). Result r_v34/r24/treek/K.json {"x_y":"N/L/P/U"}. Input is only photos."""
import base64,json,os,re,sys,urllib.request,collections as CC
from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/bare_tree'))
import numpy as np,cv2,bare_lib as B
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions"))
Q="""这是行车记录仪照片裁出的一棵路边的树。只看画面中间这棵树的整体形状，选一项：
N：针叶树（松、杉、柏），树形尖塔或层层下垂的针叶枝，不是阔叶。
L：阔叶树，树冠圆或不规则（光枝的落叶树也选这个）。
P：棕榈，细长直干，顶上一簇大叶。
U：看不清，或者不是一棵树。
先用一句话写看到的，最后一行只写一个字母。"""
def crops(G,cc,r,hz):
    cc=np.asarray(cc,float); C=[]
    for i,M in enumerate(G.cam):
        d=M[:3,:3].T@(cc-M[:3,3])
        if not 6<d[2]<35: continue
        K=np.asarray(G.C["frames"][i]["K"],float); u=K[0,0]*d[0]/d[2]+K[0,2]; v=K[1,1]*d[1]/d[2]+K[1,2]; ru=K[0,0]*r/d[2]*1.4; rv=K[1,1]*hz/d[2]*1.5
        x0,x1,y0,y1=int(u-ru),int(u+ru),int(v-rv),int(v+rv*1.4)
        if x0<0 or x1>=G.W or y1>=G.H or y0<-.3*(y1-y0) or x1-x0<36: continue
        C.append((x1-x0,i,x0,x1,max(y0,0),y1))
    C.sort(reverse=True); out=[]
    for c in C:
        if all(abs(c[1]-o[1])>=8 for o in out): out.append(c)
        if len(out)==2: break
    R=[]
    for w,i,x0,x1,y0,y1 in out:
        im=cv2.imread(f"{B.PP}/_staging/{G.K}/materials/frames_all/{i:05d}.jpg")
        if im is None: continue
        im=cv2.resize(im,(G.W,G.H))[y0:y1,x0:x1]; s=384/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s); R.append(cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes())
    return R
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; return (re.findall(r"[NLPU]",s.strip().split("\n")[-1]) or ["U"])[-1]
        except Exception: pass
    return "U"
RUN=sys.argv[1]; H=os.path.realpath(B.PP+"/../harness_gold_v3/ds/runs"); OD=ASKR+"/treek"; os.makedirs(OD+"/crops",exist_ok=True)
for K in sys.argv[2:]:
    f=f"{OD}/{K}.json"
    if os.path.exists(f): continue
    S=json.load(open(f"{H}/{RUN}/{K}/final/scene.json")); G=B.Seg(K,S); J=[]; C_=np.array([np.asarray(q["c2w"],float)[:3,3] for q in S["frames"]])
    for o in S["objects"]:
        if str(o.get("category")).lower()!="tree": continue
        P=[p for p in o.get("parts") or [] if p.get("role")=="crown" or p.get("shape")=="ell"]
        if not P: continue
        c=np.asarray(P[0]["center"],float); s=P[0]["size"]
        if s[2]<2.5: continue
        b=crops(G,c,max(1.5,max(s[:2])/2),s[2]/2)
        if len(b)==2: J.append((f"{round(c[0])}_{round(c[1])}",b,float(min(np.linalg.norm(C_[:,:2]-c[:2],axis=1)))))
    J=[j[:2] for j in sorted(J,key=lambda j:j[2])[:50]]; flat=[(k,x) for k,b in J for x in b]
    with TP(3) as ex: A=list(ex.map(lambda t:ask(t[1]),flat))
    R={}
    for i,(k,b) in enumerate(J):
        a,c=A[2*i],A[2*i+1]; R[k]=a if a==c else "U"; open(f"{OD}/crops/{K[7:13]}_{k}_{a}{c}.jpg","wb").write(b[0])
    json.dump(R,open(f,"w")); print(K,len(R),CC.Counter(R.values()).most_common(),flush=True)
print("TREEK_DONE")
