

import argparse,json,os
import numpy as np
a=argparse.ArgumentParser(); a.add_argument("--key",required=True); a.add_argument("--in",dest="i",required=True); a.add_argument("--out",default=""); a.add_argument("--scan",action="store_true"); x=a.parse_args()
S=json.load(open(x.i)); hits=[]; I3=np.eye(3).tolist(); rgb=[.45,.45,.47]
def box(c,s,R,role): return dict(shape="box",center=[float(v) for v in c],size=[float(v) for v in s],R=R,rgb=rgb,role=role)
for o in S["objects"]:
    if not str(o.get("id")).startswith("sbox_") or o.get("kind")=="dynamic" or str(o.get("category"))!="kiosk": continue
    ps=o.get("parts") or []
    if len(ps)!=1 or ps[0].get("size") is None: continue
    p=ps[0]; s=[float(v) for v in p["size"]]; c=np.asarray(p["center"],float); R=np.asarray(p.get("R",I3),float); h=s[2]; m=max(s[:2])
    if not (h>=3.5 and m<=3.5 and h/m>=1.2): continue
    hits.append((o["id"],str(o.get("category")),[round(v,1) for v in s]))
    if x.scan: continue
    hx,hy,w=s[0]/2,s[1]/2,.14; P=[]
    for ax,ay in ((1,1),(1,-1),(-1,1),(-1,-1)):
        d=R@np.array([ax*(hx-w/2),ay*(hy-w/2),0]); P.append(box(c+d,[w,w,h],R.tolist(),"post"))
    for f in (.3,.6,.95):
        z=c+R@np.array([0,0,-h/2+f*h])
        for ay in (1,-1): P.append(box(z+R@np.array([0,ay*(hy-w/2),0]),[s[0],w*.7,w*.7],R.tolist(),"beam"))
        for ax in (1,-1): P.append(box(z+R@np.array([ax*(hx-w/2),0,0]),[w*.7,s[1],w*.7],R.tolist(),"beam"))
    o["parts"]=P; o["category"]="pole"; pv=o.get("provenance"); o["provenance"]=dict(pv if isinstance(pv,dict) else {"src":pv},r38="tall_box")
print("TALL_BOX",x.key[7:13],len(hits),hits[:6])
if x.scan: raise SystemExit
os.makedirs(x.out,exist_ok=True)
if hits: json.dump(S,open(x.out+"/scene.json","w"))
