import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
"""bare_vote.py RUN KEY (r26): bare-tree auto trigger, replaces per-segment tree removal (n03e n34ed). Reads the first-view answer from ask/bare/K.json, r=B/(A+B):
r>=.7 segment-level bare, keep all B; r<.25 segment-level leafy, drop all B (leafy false positives 6/37); for mid segments re-ask B from a second view >=8 frames apart, keep only if both views answer B. When A+B<5, treat as a mid segment.
Input is only the photo and the current scene. Writes back to K.json (changed entries marked b), the original answers are stored in K.raw.json."""
import json,os,sys,re,base64,urllib.request
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/bare_tree'))
import numpy as np,cv2,bare_lib as B
from concurrent.futures import ThreadPoolExecutor as TP
EP=os.environ.get("SB_ASK_EP",(__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions")); RUN,K=sys.argv[1:3]; H=os.path.realpath(B.PP+'/../harness_gold_v3/ds/runs'); AR=os.environ.get('ASKROOT',B.PP+'/r_v34/r26/ask')+'/bare'; f=f'{AR}/{K}.json'
Q="""这是行车记录仪照片里裁出的一棵路边的树。只看画面中间这棵树的树冠，选一项：
A：有叶子的阔叶树，树冠实心，看不到枝条间的天空。
B：落叶光枝树，只有枝条，枝条间能看到天空或背后景物。
C：常绿针叶树或棕榈。
D：不是树，或者太黑太糊看不清。
先用一句话写看到的，最后一行只写一个字母。"""
R=json.load(open(f)) if os.path.exists(f) else {}
if os.path.exists(f[:-5]+'.raw.json'): print('voted already'); raise SystemExit
json.dump(R,open(f[:-5]+'.raw.json','w')); nA=sum(v=='A' for v in R.values()); nB=sum(v=='B' for v in R.values()); r=nB/max(nA+nB,1)
print(K,'A',nA,'B',nB,'r',round(r,2))
if nB==0 or (r>=.7 and nA+nB>=5): raise SystemExit
if r<.25 and nA+nB>=5:
    json.dump({k:('b' if v=='B' else v) for k,v in R.items()},open(f,'w')); print('all withdrawn'); raise SystemExit
S=json.load(open(f'{H}/{RUN}/{K}/final/scene.json')); G=B.Seg(K,S); T={}
for o in S['objects']:
    if str(o.get('category')).lower()!='tree': continue
    P=[p for p in o.get('parts') or [] if p.get('role')=='crown']
    if P:
        c=np.asarray(P[0]['center'],float); T[f"{round(c[0])}_{round(c[1])}"]=(c,P[0]['size'])
def views(c,s):
    r_=max(1.5,max(s[:2])/2); hz=s[2]/2; L=[]
    for i,M in enumerate(G.cam):
        d=M[:3,:3].T@(c-M[:3,3])
        if not 6<d[2]<30: continue
        Kk=np.asarray(G.C['frames'][i]['K'],float); u=Kk[0,0]*d[0]/d[2]+Kk[0,2]; v=Kk[1,1]*d[1]/d[2]+Kk[1,2]; ru=Kk[0,0]*r_/d[2]*1.3; rv=Kk[1,1]*hz/d[2]*1.3
        x0,x1,y0,y1=int(u-ru),int(u+ru),int(v-rv),int(v+rv)
        if x0<0 or x1>=G.W or y1>=G.H or y0<-.3*(y1-y0) or x1-x0<40: continue
        L.append((x1-x0,i,x0,x1,max(y0,0),y1))
    L.sort(reverse=True)
    if not L: return None
    for w in L[1:]:
        if abs(w[1]-L[0][1])>=8:
            _,i,x0,x1,y0,y1=w; im=cv2.imread(f'{B.PP}/_staging/{K}/materials/frames_all/{i:05d}.jpg')
            if im is None: return None
            im=cv2.resize(im,(G.W,G.H))[y0:y1,x0:x1]; s_=384/max(im.shape[:2]); im=cv2.resize(im,None,fx=s_,fy=s_); return cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
def ask(b):
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
    d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode()
    for t in range(3):
        try:
            s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; return (re.findall(r"[ABCD]",s.strip().split("\n")[-1]) or ["?"])[-1]
        except Exception: pass
    return 'ERR'
J=[(k,views(*T[k])) for k,v in R.items() if v=='B' and k in T]; J=[j for j in J if j[1]]; todo={j[0] for j in J}
with TP(3) as ex: A=list(ex.map(lambda j:ask(j[1]),J))
out=dict(R); keep=0
for (k,_),a in zip(J,A):
    if a=='B': keep+=1
    else: out[k]='b'
for k,v in R.items():
    if v=='B' and k not in todo: out[k]='b'   # no second view: not enough evidence, no change
json.dump(out,open(f,'w')); print('second view keep',keep,'of',nB)
