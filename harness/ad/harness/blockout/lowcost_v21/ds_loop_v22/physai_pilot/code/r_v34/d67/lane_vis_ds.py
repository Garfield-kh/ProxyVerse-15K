#!/usr/bin/env python3
"""lane_vis_ds.py: DeepSeek looks at the raw driving photos and classifies road conditions (snow, rain, backlight, night) and whether paint lines are legible. Segment-level classification, no line positions. Does not read gold."""
import base64,json,os,re,sys,urllib.request,cv2
from concurrent.futures import ThreadPoolExecutor as TP
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); EP=os.environ.get("RO_EP",((__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions")))
Q="""这是一张车载前视照片。看车前方路面，回答：
road：dry 干路 / wet 湿或有雨 / snow 路面有雪或雪泥覆盖
light：day / dusk / night / glare（逆光强到路面发白）
paint：车前方 30 米内路面上的车道漆线 clear 看得清 / partial 只看清一部分 / none 看不到漆线（这条路本来没线或被盖住）
最后一行只输出 JSON，例如 {"road":"dry","light":"day","paint":"clear"}"""
ks=sys.argv[2:] or [l.split()[0] for l in open(PP+"/r_v34/d67/entry.txt")]; OUT=sys.argv[1] if len(sys.argv)>1 else PP+"/r_v34/d67/vis_ds.jsonl"
def nfr(k): return len(os.listdir(f"{PP}/_staging/{k}/materials/frames_all"))
J=[(k,int(nfr(k)*t)) for k in ks for t in (.25,.5,.75)]
def ask(j):
    k,f=j; im=cv2.imread(f"{PP}/_staging/{k}/materials/frames_all/{f:05d}.jpg"); im=im[int(im.shape[0]*.4):]; b=cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
    c=[{"type":"text","text":Q},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()}}]; q=json.dumps({"model":"deepseek-flash","messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode(); e=""
    for _ in range(2):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(EP,q,{"Content-Type":"application/json"}),timeout=200)); t=r["choices"][0]["message"]["content"] or ""; m=re.findall(r"\{[^{}]*\}",t)
            if m: return dict(k=k,f=f,**json.loads(m[-1]))
            e="nojson"
        except Exception as ex: e=str(ex)[:80]
    return dict(k=k,f=f,err=e)
with TP(3) as ex:
    with open(OUT,"a" if len(sys.argv)>2 else "w") as o:
        for r in ex.map(ask,J): o.write(json.dumps(r)+"\n"); o.flush()
