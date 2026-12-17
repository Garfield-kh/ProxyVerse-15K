import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
import os as _o; PP_=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); ASKR=_o.environ.get("ASKROOT",PP_+"/r_v34/r26/ask")
"""bare_ask.py RUN KEY... (r22): crop nearby-tree photos from RUN/KEY/final and ask DeepSeek flash whether the tree is leafy or bare-branched (only 2 routes enabled). Result r_v34/r22/bare/<KEY>.json: {"x_y":answer}. Already-asked trees are not asked again. Calibration: gold bare-branch 43 trees, 33 judged B; labeled leafy 37 trees, 6 judged B (r21)."""
import base64,json,os,re,sys,urllib.request,concurrent.futures as cf
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/bare_tree'))
import numpy as np,cv2,bare_lib as B
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions"))
Q="""这是行车记录仪照片里裁出的一棵路边的树。只看画面中间这棵树的树冠，选一项：
A：有叶子的阔叶树，树冠实心，看不到枝条间的天空。
B：落叶光枝树，只有枝条，枝条间能看到天空或背后景物。
C：常绿针叶树或棕榈。
D：不是树，或者太黑太糊看不清。
先用一句话写看到的，最后一行只写一个字母。"""
def crop(G,cc,r,hz):
    cc=np.asarray(cc,float); best=None
    for i,M in enumerate(G.cam):
        d=M[:3,:3].T@(cc-M[:3,3])
        if not 6<d[2]<30: continue
        K=np.asarray(G.C['frames'][i]['K'],float); u=K[0,0]*d[0]/d[2]+K[0,2]; v=K[1,1]*d[1]/d[2]+K[1,2]; ru=K[0,0]*r/d[2]*1.3; rv=K[1,1]*hz/d[2]*1.3
        x0,x1,y0,y1=int(u-ru),int(u+ru),int(v-rv),int(v+rv)
        if x0<0 or x1>=G.W or y1>=G.H or y0<-.3*(y1-y0) or x1-x0<40: continue
        if best is None or x1-x0>best[0]: best=(x1-x0,i,x0,x1,max(y0,0),y1)
    if best is None: return None
    w,i,x0,x1,y0,y1=best; im=cv2.imread(f'{B.PP}/_staging/{G.K}/materials/frames_all/{i:05d}.jpg')
    if im is None: return None
    im=cv2.resize(im,(G.W,G.H))[y0:y1,x0:x1]; s=384/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s); return w,cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; return (re.findall(r"[ABCD]",s.strip().split("\n")[-1]) or ["?"])[-1]
        except Exception as e: err=repr(e)[:60]
    return 'ERR'
RUN=sys.argv[1]; H=os.path.realpath(B.PP+'/../harness_gold_v3/ds/runs'); OD=ASKR+'/bare'; os.makedirs(OD,exist_ok=True)
for K in sys.argv[2:]:
    S=json.load(open(f'{H}/{RUN}/{K}/final/scene.json')); G=B.Seg(K,S); f=f'{OD}/{K}.json'; R=json.load(open(f)) if os.path.exists(f) else {}; J=[]
    for o in S['objects']:
        if str(o.get('category')).lower()!='tree': continue
        P=[p for p in o.get('parts') or [] if p.get('role')=='crown']
        if not P: continue
        c=np.asarray(P[0]['center'],float); s=P[0]['size']; k=f"{round(c[0])}_{round(c[1])}"
        if k in R or s[2]<2.5: continue
        b=crop(G,c,max(1.5,max(s[:2])/2),s[2]/2)
        if b: J.append((b[0],k,b[1]))
    J=sorted(J,key=lambda t:-t[0])[:45]
    with cf.ThreadPoolExecutor(2) as ex: A=list(ex.map(lambda j:ask(j[2]),J))
    for j,a in zip(J,A): R[j[1]]=a
    json.dump(R,open(f,'w')); import collections as C; print(K,len(J),C.Counter(R.values()).most_common(),flush=True)
print('BARE_ASK_DONE')
