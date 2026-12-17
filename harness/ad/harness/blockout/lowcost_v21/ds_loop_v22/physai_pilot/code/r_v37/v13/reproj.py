

import json,os,sys,argparse,re,math
import numpy as np, cv2
P=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
R0=(__import__("os").environ["V2B_PROJ"])
sys.path.insert(0,f'{R0}/archive/workspace_v14/harness_gt_v33'); sys.path.insert(0,f'{R0}/code/common/scripts')
import hg_core as C
LB=__import__("os").environ.get("PV_PAI_LABELS") or (__import__("os").environ["V2B_PROJ"] + '/data/physicalai_av/_meta/labels_all.csv')
SKY=10; DYN=set(range(11,19))
STRUCT=re.compile(r'build|wall|house|garage|shed|barn|canopy|tunnel|station|shelter|kiosk|store|church|tower|block|box|struct|bridge|deck|fence|barrier|guard|billboard|sign|board|facade|roof|stair')
VEG=re.compile(r'tree|shrub|bush|hedge|veg|plant|palm|pine|conifer|crown|grass')
POLE=re.compile(r'pole|lamp|light|post|signal|hydrant|bollard|cone')
def group(cat):
    c=cat.lower()
    if VEG.search(c): return 'veg'
    if POLE.search(c): return 'pole'
    if STRUCT.search(c): return 'struct'
    return 'other'

OK={'struct':{2,3,4,5,6,7},'veg':{8,9},'pole':{5,6,7,8,2,3,4},'other':{2,3,4,5,6,7,8}}
NAME={0:'road',1:'sidewalk',2:'building',3:'wall',4:'fence',5:'pole',6:'light',7:'sign',8:'vegetation',9:'terrain',10:'sky'}
def label(key):
    k=key.replace('physai_','');k=k[1:] if k.startswith('n') else k
    for l in open(LB):
        if l.startswith(k): return l.strip().split(',')
    return None
def run(scene,key,nfr=10,scale=.5,gpu=None):
    sc=json.load(open(scene)); W,H=sc['width'],sc['height']; M=f'{P}/_staging/{key}/materials'
    nf=len(sc['frames']); frs=sorted(set(int(round(x)) for x in np.linspace(5,nf-6,nfr)))
    lab=label(key); night=bool(lab and lab[5]=='night')
    objs=sc['objects']; stat={i for i,o in enumerate(objs) if 'poly' not in o and o.get('kind') not in('dynamic','human') and (o.get('parts') or o.get('boxes'))}
    polyset={i for i,o in enumerate(objs) if 'poly' in o}
    RP=C.render_passes(sc,frs,scale,nproc=1,tag='rpj')
    per={}; miss=[]
    for f in frs:
        if f not in RP: continue
        dep,idx=RP[f]; h,w=idx.shape
        fid=int(sc['frames'][f].get('frame',f))
        sp=f'{M}/labels/seg/{fid:05d}.png'
        if not os.path.exists(sp): continue
        sg=cv2.resize(cv2.imread(sp,-1),(w,h),interpolation=cv2.INTER_NEAREST)
        valid=(sg!=255)&~np.isin(sg,list(DYN))
        dp=f'{M}/labels/depth/{fid:05d}.png'; cp=f'{M}/labels/depth_conf/{fid:05d}.png'
        if os.path.exists(dp) and os.path.exists(cp):
            sd=cv2.resize(cv2.imread(dp,-1).astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST)/1000.
            cf=cv2.resize(cv2.imread(cp,-1),(w,h),interpolation=cv2.INTER_NEAREST)
            occl=(cf==4)&(sd>0)&(sd<.85*dep)&(idx>0)
            valid&=~occl
            lid=(cf==4)&(sd>0); thru_m=lid&(sd>dep+np.maximum(2.,.15*dep))
        else: lid=np.zeros_like(valid); thru_m=lid
        minpx=max(200,.0005*W*H)*(scale**2)
        ids=np.unique(idx[valid]);
        for v in ids:
            i=int(v)-1
            if i<0 or i not in stat: continue
            m=valid&(idx==v); n=int(m.sum())
            if n<minpx: continue
            d=float(np.median(dep[m]))
            if d>40: continue
            g=group(str(objs[i].get('category','')))
            s=sg[m]; bad=~np.isin(s,list(OK[g]))
            fr=float(bad.mean()); maj=int(np.bincount(s,minlength=256).argmax())
            mi=(idx==v); nl=int((mi&lid).sum()); th=round(float((mi&thru_m).sum())/nl,2) if nl>=20 else None
            per.setdefault(i,[]).append(dict(f=f,n=n,frac=round(fr,2),d=round(d,1),photo=NAME.get(maj,str(maj)),thru=th,nl=nl))

        near_photo=valid&np.isin(sg,[2,3,8])
        empty=(idx==0)|np.isin(idx-1,list(polyset))
        miss.append(dict(f=f,miss_frac=round(float((near_photo&empty).sum())/max(1,int(valid.sum())),4)))
    items=[]
    for i,L in per.items():
        badf=[x for x in L if x['frac']>.6]
        if len(badf)>=2:
            o=objs[i]; items.append(dict(id=o['id'],cat=o.get('category'),grp=group(str(o.get('category',''))),nbad=len(badf),frames=[x['f'] for x in badf][:6],frac=max(x['frac'] for x in badf),photo=max(set(x['photo'] for x in badf),key=[x['photo'] for x in badf].count),d=min(x['d'] for x in badf),px=sum(x['n'] for x in badf),thru=[x['thru'] for x in L if x['thru'] is not None][:8],best=[x['f'] for x in sorted(badf,key=lambda z:-z['n'])][:2]))
    items.sort(key=lambda r:(-r['nbad'],r['d']))
    return dict(n=len(items),low_conf=night,frames=frs,miss=round(float(np.mean([m['miss_frac'] for m in miss])) if miss else 0.,4),items=items[:200])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('scene');a.add_argument('key');a.add_argument('--frames',type=int,default=10);a.add_argument('--scale',type=float,default=.5);a.add_argument('--out',default='');A=a.parse_args()
    r=run(A.scene,A.key,A.frames,A.scale)
    s=json.dumps(r,default=str)
    if A.out: open(A.out,'w').write(s)
    print(s)
