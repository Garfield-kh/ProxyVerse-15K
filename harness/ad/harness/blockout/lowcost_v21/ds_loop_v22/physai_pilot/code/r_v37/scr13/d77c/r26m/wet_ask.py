import os
import sys as _s77; _s77.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c')); import _d77ask
#!/usr/bin/env python3
"""wet_ask.py KEY... (r22): lane repaint gating. Ask DS flash about road surface wetness on three frames at 2, 10, 18 s. Write DRY only if all three frames answer DRY, otherwise WET/NIGHT. Result in r_v34/r22/wet/<KEY>.txt."""
import base64,json,os,re,sys,urllib.request,cv2
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); EP=os.environ["SB_ASK_EP"]
Q="这是行车记录仪照片。看路面，选一项：DRY：白天，路面干燥，没有积水、反光水痕、积雪。WET：路面潮湿、有水痕或反光、积雪。NIGHT：夜里或太暗看不清路面。先一句话写看到的，最后一行只写一个词。"
for K in sys.argv[1:]:
    V=[]
    for f in (20,100,180):
        im=cv2.imread(f'{PP}/_staging/{K}/materials/frames_all/{f:05d}.jpg'); im=cv2.resize(im,(768,432)); b=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
        c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]
        d=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":2000,"temperature":0}).encode()
        try: s=json.load(_d77ask.urlopen(urllib.request.Request(EP,d,{"Content-Type":"application/json"}),timeout=240))["choices"][0]["message"]["content"]; V.append((re.findall(r"DRY|WET|NIGHT",s.strip().split("\n")[-1]) or ["?"])[-1])
        except Exception: V.append('ERR')
    r='DRY' if all(v=='DRY' for v in V) else ('NIGHT' if 'NIGHT' in V else 'WET'); open(f'{PP}/r_v34/r22/wet/{K}.txt','w').write(r); print(K,V,r,flush=True)
print('WET_DONE')
