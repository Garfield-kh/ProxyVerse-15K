import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
import os as _o; PP_=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); ASKR=_o.environ.get("ASKROOT",PP_+"/r_v34/r26/ask")
"""pole_ask.py MODE RUN KEY... (r22): pole/lamp confusion. Crop the top of the pole from the photo and ask DS flash (2 variants). MODE=calib: RUN ignored, calibrate on poles labeled pole/street lamp in gold, gold is only used as calibration labels. MODE=run: poles with category pole in RUN/KEY/final, result in r_v34/r22/pole/<KEY>.json {id:answer}."""
import base64,json,os,re,sys,urllib.request,concurrent.futures as cf,collections as C
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/bare_tree'))
import numpy as np,cv2,bare_lib as B
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions"))
Q="""这是行车记录仪照片里裁出的路边一根杆子的上半段，只看画面中间这根杆。选一项：
A：路灯，杆顶或伸出的灯臂上有灯头。
B：电线杆或无灯的杆，顶上没有灯头，可能有电线。
C：交通信号灯杆，上面挂红绿灯。
D：标志牌杆，上面是路牌。
E：不是杆，或太黑太糊看不清。
先用一句话写看到的，最后一行只写一个字母。"""
def crop(G,top,r=2.5):
    c=np.asarray(top,float)-[0,0,1.2]; best=None
    for i,M in enumerate(G.cam):
        d=M[:3,:3].T@(c-M[:3,3])
        if not 5<d[2]<35: continue
        K=np.asarray(G.C['frames'][i]['K'],float); u=K[0,0]*d[0]/d[2]+K[0,2]; v=K[1,1]*d[1]/d[2]+K[1,2]; ru=K[0,0]*r/d[2]; rv=K[1,1]*r/d[2]
        x0,x1,y0,y1=int(u-ru),int(u+ru),int(v-rv),int(v+rv)
        if x0<0 or x1>=G.W or y1>=G.H or y0<-.4*(y1-y0) or x1-x0<36: continue
        if best is None or x1-x0>best[0]: best=(x1-x0,i,x0,x1,max(y0,0),y1)
    if best is None: return None
    w,i,x0,x1,y0,y1=best; im=cv2.imread(f'{B.PP}/_staging/{G.K}/materials/frames_all/{i:05d}.jpg')
    if im is None: return None
    im=cv2.resize(im,(G.W,G.H))[y0:y1,x0:x1]; s=384/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); return cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; return (re.findall(r"[ABCDE]",s.strip().split("\n")[-1]) or ["?"])[-1]
        except Exception as e: pass
    return 'ERR'
def tops(S,cats):
    for o in S['objects']:
        c=str(o.get('category')).lower()
        if c not in cats: continue
        P=[p for p in o.get('parts') or [] if p.get('size') and p['size'][2]>=2 and p['size'][2]>=3*max(p['size'][:2])]
        if not P: continue
        p=max(P,key=lambda q:q['size'][2]); ct=np.asarray(p['center'],float); yield o['id'],c,[ct[0],ct[1],ct[2]+p['size'][2]/2],p['size'][2]
MODE,RUN=sys.argv[1:3]; H=os.path.realpath(B.PP+'/../harness_gold_v3/ds/runs'); OD=ASKR+'/pole'; os.makedirs(OD,exist_ok=True); T=[]
if MODE=='calib':
    for K in sys.argv[3:]:
        S=json.load(open(f'{B.PP}/gold/hfinal/{K}/scene.json')); G=B.Seg(K,S); n=C.Counter()
        for i,c,t,h in tops(S,('pole','street lamp')):
            if n[c]>=8: continue
            b=crop(G,t)
            if b: T.append((K,c,i,b)); n[c]+=1
    print('crops',len(T),flush=True)
    with cf.ThreadPoolExecutor(2) as ex: A=list(ex.map(lambda j:ask(j[3]),T))
    print(sorted(C.Counter((j[1],a) for j,a in zip(T,A)).items())); print('POLE_CALIB_DONE')
else:
    for K in sys.argv[3:]:
        S=json.load(open(f'{H}/{RUN}/{K}/final/scene.json')); G=B.Seg(K,S); f=f'{OD}/{K}.json'; R=json.load(open(f)) if os.path.exists(f) else {}; J=[]
        for i,c,t,h in tops(S,('pole',)):
            if i in R or h<4: continue
            b=crop(G,t)
            if b: J.append((i,b))
        with cf.ThreadPoolExecutor(2) as ex: A=list(ex.map(lambda j:ask(j[1]),J))
        for j,a in zip(J,A): R[j[0]]=a
        json.dump(R,open(f,'w')); print(K,len(J),C.Counter(R.values()).most_common(),flush=True)
    print('POLE_ASK_DONE')
