#!/usr/bin/env python
"""snap.py: diagnostic / acceptance stills. One row per scene: [orbit 50%] + camera frames (percent); photo in the first row. Given ids can be highlighted in red (--hl ids.txt, applies to all scenes).
python snap.py --key K --scenes A.json,B.json --names "v6|fix" [--hl ids.txt] [--pcts 26,58,90] [--orb 1] --out X.jpg"""
import argparse,json,os,sys,math
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/gold_new'))
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/tape_v36'))
import render_gn as RG, tape_render
tape_render.install(RG.GR)
import numpy as np, cv2
ap=argparse.ArgumentParser();ap.add_argument("--key");ap.add_argument("--scenes");ap.add_argument("--names");ap.add_argument("--hl",default="")
ap.add_argument("--pcts",default="26,58,90");ap.add_argument("--orb",type=int,default=1);ap.add_argument("--out");ap.add_argument("--w",type=int,default=480)
ap.add_argument("--az",type=float,default=180.)
a=ap.parse_args()
st=f"{RG.V2}/_staging/{a.key}"
hl={}
if a.hl:
    for l in open(a.hl):
        t=l.split()
        if t: hl[t[0]]=tuple(float(x) for x in t[1:4]) if len(t)>=4 else (1.0,0.1,0.1)
raster=RG.GR.Raster("cuda")
def orbit_frame(sc):
    cams=np.array([np.asarray(f["c2w"])[:3,3] for f in sc["frames"]]);lo,hi=cams.min(0),cams.max(0);ctr=(lo+hi)/2;ctr[2]=float(np.median(cams[:,2]))-1.5
    rad=0.5*np.linalg.norm(hi[:2]-lo[:2])+25.0;W,H=1280,720;fx=0.5*W/math.tan(math.radians(30));dist=rad/math.tan(math.radians(30))*1.25
    el=math.radians(50);az=math.radians(a.az)
    C=ctr+dist*np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)])
    return dict(frame=0,t=0.,K=[[fx,0,W/2],[0,fx,H/2],[0,0,1]],c2w=RG.look_at(C,ctr).tolist()),W,H
pcts=[int(p) for p in a.pcts.split(",") if p]
rows=[];names=a.names.split("|")
w=a.w
for i,p in enumerate(a.scenes.split(",")):
    sc=json.load(open(p));n=len(sc["frames"]);fids=[min(n-1,int(round(q/100*(n-1)))) for q in pcts]
    if hl:
        for o in sc["objects"]:
            if o.get("id") in hl: o["_cc"]=hl[o["id"]]
    cells=[]
    if a.orb:
        f,W,H=orbit_frame(sc);s2=RG.staticize(sc);s2=dict(s2,frames=[f],width=W,height=H)
        im=RG.render_all(s2,[0],1.0,raster,os.path.dirname(p))[0];im=cv2.resize(im,(int(w*1.6),int(w*1.6*H/W)));RG.namebox(im,names[i]+" orbit",1);cells.append(im)
    sc2=sc;res=RG.render_all(sc2,fids,w/sc["width"],raster,os.path.dirname(p))
    hh=int(round(w*sc["height"]/sc["width"]))
    for q,fi in zip(pcts,fids):
        im=cv2.resize(res[fi],(w,hh));RG.namebox(im,f"{names[i]} {q}%",1);cells.append(im)
    if i==0:
        ph=[]
        if a.orb: ph.append(np.zeros_like(cells[0]))
        for q,fi in zip(pcts,fids):
            im=cv2.resize(cv2.imread(f"{st}/materials/frames_all/{fi:05d}.jpg"),(w,hh));RG.namebox(im,f"photo {q}%",1);ph.append(im)
        rows.append(ph)
    rows.append(cells)
def hrow(cs):
    H=max(c.shape[0] for c in cs);return np.hstack([np.pad(c,((0,H-c.shape[0]),(0,0),(0,0))) for c in cs])
R=[hrow(r) for r in rows];Wm=max(r.shape[1] for r in R)
cv2.imwrite(a.out,np.vstack([np.pad(r,((0,0),(0,Wm-r.shape[1]),(0,0))) for r in R]),[cv2.IMWRITE_JPEG_QUALITY,88]);print("ok",a.out)
