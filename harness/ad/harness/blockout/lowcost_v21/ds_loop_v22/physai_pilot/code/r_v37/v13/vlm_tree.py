#!/usr/bin/env python3
"""vlm_tree.py SCENE KEY OUT.jsonl [--ids a,b] [--max 60] [--dist 35] [--crops DIR] (R_v37): targeted question -- what this "tree" is in the photo.
Each tree (including lollipop trees other than street lamps) is projected onto the 2 clearest photo frames (whole box inside the image, near the image center, box height 60-700 px), cropped to the box + 30% margin,
target marked with a red box, Qwen3-VL asked a 1-of-5 choice: bare / leafy / conifer / not_tree / unclear. The two answers disagree -> unclear.
Each result line: id, scene md5, frame number, image md5, answer, raw reply. Endpoint VLM_EP (default $V2B_QWEN_VL_BASE)."""
import json,os,sys,argparse,base64,hashlib,math,urllib.request
from concurrent.futures import ThreadPoolExecutor as E
import numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import det_v37 as D
EP=os.environ.get('VLM_EP2') or os.environ.get('VLM_EP',(os.environ.get('V2B_QWEN_VL_BASE', '<unset:V2B_QWEN_VL_BASE>') + '/v1/chat/completions'))
MODEL=os.environ.get('VLM_MODEL','qwen3-vl-30b-a3b'); PAR=int(os.environ.get('VLM_PAR','8'))
XK=dict(chat_template_kwargs={'enable_thinking':False}) if 'qwen3.8' in MODEL else {}
Q=("The red box marks one object in a street photo (two views of the same object). What is it? Answer with exactly one word:\n"
   "bare = a deciduous tree with no leaves (bare branches, winter)\n"
   "bare_narrow = a leafless deciduous tree with a tall narrow pointed outline (like a poplar)\n"
   "leafy = a broadleaf tree with leaves (green or autumn colours)\n"
   "conifer = an evergreen needle tree with a pointed/conical shape (spruce, fir)\n"
   "tall_pine = a tall pine with a long bare straight trunk and foliage only at the top\n"
   "palm = a palm tree (slender trunk, fronds only at the top)\n"
   "not_tree = not a tree (sign, pole, lamp, building, wall, vehicle, fence, nothing)\n"
   "unclear = too dark, too small, blocked or the box is on several things\n"
   "One word only.")
OPT=('bare_narrow','bare','leafy','conifer','tall_pine','palm','not_tree','unclear')
def corners(o):
    if o.get('poly'):
        q=np.asarray(o['poly'],float);h=float(o.get('height') or 0);return np.vstack([q,q+[0,0,h]]) if q.shape[1]==3 else np.zeros((0,3))
    P=o.get('parts') or [b for b in o.get('boxes',[]) if b.get('frame',-1)<0][:1];X=[]
    for p in P:
        c=np.asarray(p['center'],float);e=D.ext(p)
        for sx in(-1,1):
            for sy in(-1,1):
                for sz in(-1,1): X.append(c+e*[sx,sy,sz])
    return np.array(X)
BF=dict(ins=.85,hmax=700,hmin=40)
def best_frames(c,o,k=2):
    X=corners(o);cand=[]
    if len(X)==0: return []
    for i in range(len(c.X)):
        w2c=np.linalg.inv(c.C2W[i]);Y=X@w2c[:3,:3].T+w2c[:3,3]
        if (Y[:,2]<1.).any(): continue
        K=c.K[i];u=K[0,0]*Y[:,0]/Y[:,2]+K[0,2];v=K[1,1]*Y[:,1]/Y[:,2]+K[1,2]
        u0,u1,v0,v1=u.min(),u.max(),v.min(),v.max();h=v1-v0;w=u1-u0
        if h<BF['hmin'] or h>BF['hmax'] or w<(20 if BF['hmin']>=40 else 3): continue
        ins=(min(u1,c.W)-max(u0,0))*(min(v1,c.H)-max(v0,0))/max(w*h,1)
        if ins<BF['ins']: continue
        cen=math.hypot((u0+u1)/2-c.W/2,(v0+v1)/2-c.H/2)/math.hypot(c.W/2,c.H/2)
        cand.append((h*(1-.6*cen),i,(u0,v0,u1,v1)))
    cand.sort(reverse=True);out=[]
    for s,i,b in cand:
        if all(abs(i-j)>=15 for _,j,_ in out): out.append((s,i,b))
        if len(out)==k: break
    return out
QX={'wall':(None,'wall_pattern'),
 'roof':(("The red box marks a building. What is the shape of its roof as seen in the photo? Answer one word: gable (pitched / sloped roof, two or more slopes), flat, or unclear.",('gable','flat','unclear')),'gable'),
 'road':(("The red box marks a spot on or next to the road. Is there really a standing object there in the photo (a board, sign, barrier, pole, wall, post)? Answer one word: object, clear (nothing stands there, only road/ground/background), or unclear.",('object','clear','unclear')),'clear'),
 'roadveg':(("The red box marks something that was modelled as a bush or plant standing on the road. What is really there in the photo? Answer one word: plant (a real bush, hedge or tree foliage stands there), pole (a street lamp, pole, post or traffic light), sign (a road sign, direction board or billboard panel), barrier (fence, guardrail, wall, cabinet), nothing (only road surface), or unclear.",('plant','pole','sign','barrier','nothing','unclear')),None),
 'topvis':(("The red box marks something modelled as a solid wall or building. Look at the real wall or building inside the box in the photo. Is it a LOW wall (about one storey, roughly 2-4 m, with trees, sky or other things clearly visible above it inside the box) or is it TALL (the real wall/building fills the box up to its top, or its top is hidden by trees)? Answer one word: low, tall, or unclear.",('low','tall','unclear')),'low'),
 'struct':(("The red box marks something modelled as a solid block. What is it in the photo? Answer one word: building, billboard (a large sign board on posts or a frame), wall, fence, vehicle, nothing, or unclear.",('building','billboard','wall','fence','vehicle','nothing','unclear')),None)}
def askw(ims,q='wall'):
    QQ=QW if q=='wall' else QX[q][0]
    C=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()).decode()}} for im in ims]
    b=dict(model=MODEL,**XK,messages=[{'role':'user','content':C+[{'type':'text','text':QQ[0]}]}],max_tokens=8,temperature=0)
    r=json.load(urllib.request.urlopen(urllib.request.Request(EP,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=120))
    t=r['choices'][0]['message']['content'].strip().lower().strip('.').replace(' ','_')
    return next((o for o in QQ[1] if t.startswith(o)),'unclear'),t
def crop(img,b):
    u0,v0,u1,v1=b;H,W=img.shape[:2];w=u1-u0;h=v1-v0;m=.3
    x0=int(max(u0-m*w,0));x1=int(min(u1+m*w,W));y0=int(max(v0-m*h,0));y1=int(min(v1+m*h,H))
    im=img.copy();cv2.rectangle(im,(int(u0),int(v0)),(int(u1),int(v1)),(0,0,255),2);im=im[y0:y1,x0:x1]
    if im.size==0: return None   # when the box falls outside the image the crop is empty, which used to fail the whole segment in resize (2 gold automation segments); now this view simply does not count
    s=448/max(im.shape[:2]);im=cv2.resize(im,(max(int(im.shape[1]*s),8),max(int(im.shape[0]*s),8))) if s<1 or max(im.shape[:2])<300 else im
    return im
def ask(ims):
    C=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()).decode()}} for im in ims]
    b=dict(model=MODEL,**XK,messages=[{'role':'user','content':C+[{'type':'text','text':Q}]}],max_tokens=8,temperature=0)
    r=json.load(urllib.request.urlopen(urllib.request.Request(EP,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=120))
    t=r['choices'][0]['message']['content'].strip().lower().strip('.').replace('-','_').replace(' ','_')
    return next((o for o in OPT if t.startswith(o)),'unclear'),t
QS=("Look at the trees in this street photo. Are their leaves: all_bare (winter, every deciduous tree leafless), leafy (trees have leaves), mixed (some bare, some leafy or evergreen), no_trees? One word only.",('all_bare','leafy','mixed','no_trees'))
QT=("Is the camera inside a tunnel, or under a bridge deck or a roof, at this moment (is there a ceiling directly above the road ahead of the car)? Answer yes or no. One word only.",('yes','no'))
def ask1(im,q,opts):
    C=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()).decode()}}]
    b=dict(model=MODEL,**XK,messages=[{'role':'user','content':C+[{'type':'text','text':q}]}],max_tokens=8,temperature=0)
    r=json.load(urllib.request.urlopen(urllib.request.Request(EP,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=120))
    t=r['choices'][0]['message']['content'].strip().lower().strip('.').replace(' ','_')
    return next((o for o in opts if t.startswith(o)),'unclear')
def frames_q(scene,key,out):
    """Whole-segment questions: season (majority of 3 frames), whether under a tunnel / canopy every 10 frames"""
    S=json.load(open(scene));n=len(S['frames'])
    def img(i):
        p=S['frames'][i].get('image');q=f"{D.PK}/{key}/work/newlabels/frames_all/{i:05d}.jpg";im=cv2.imread(p) if p and os.path.exists(p) else cv2.imread(q)
        return cv2.resize(im,(768,int(im.shape[0]*768/im.shape[1]))) if im is not None else None
    ss=[ask1(img(i),*QS) for i in (0,n//2,n-1) if img(i) is not None and float(img(i).mean())>=45];season=max(set(ss),key=ss.count) if ss else 'unclear'   # v13f: dark images cast no season vote
    tun={}
    with E(PAR) as ex:
        F=list(range(0,n,10));R=list(ex.map(lambda i:(i,ask1(img(i),*QT) if img(i) is not None else 'unclear'),F))
    tun={i:a for i,a in R}
    QM=("Look at the far distance near the horizon in this street photo. Are there hills or mountains visible in the distance (land rising above the horizon far away, not buildings or trees nearby)? Answer yes or no. One word only.",('yes','no'))
    with E(PAR) as ex:
        F=list(range(0,n,20));RM=list(ex.map(lambda i:(i,ask1(img(i),*QM) if img(i) is not None else 'unclear'),F))
    json.dump(dict(season=season,season_votes=ss,tunnel=tun,mountain={i:a for i,a in RM}),open(out,'w'));return season,tun
QW=("The red box marks something that was modelled as a tree or bush. Look closely: is it a real tree or bush (with its own trunk/branches/leaves standing in space), or is it only a pattern, painting, stain, plant decoration or texture on a wall, tunnel lining or building surface? Answer: tree, wall_pattern, wall_plants (a wall or fence with plants, ivy or grass hanging on it, no tree standing on its own in front), or unclear. One word only.",('tree','wall_pattern','wall_plants','unclear'))
def main():
    a=argparse.ArgumentParser();a.add_argument('scene');a.add_argument('key');a.add_argument('out');a.add_argument('--ids',default='');a.add_argument('--max',type=int,default=60);a.add_argument('--dist',type=float,default=35);a.add_argument('--crops',default='');a.add_argument('--frames',default='');a.add_argument('--q',default='kind');a.add_argument('--support',default='');A=a.parse_args()
    if A.frames: print(frames_q(A.scene,A.key,A.frames))
    if A.q in('roof','struct','road','roadveg','topvis'): BF.update(ins=.5,hmax=1400)
    if A.q=='roadveg': BF.update(hmin=float(os.environ.get('RV_HMIN','20')))   # road vegetation blocks are mostly thin far poles; at 40 px often only 1 view remains -> unclear
    c=D.Ctx(A.scene,A.key);md5=hashlib.md5(open(A.scene,'rb').read()).hexdigest()[:12]
    ids=set(x for x in A.ids.split(',') if x)
    T=[o for o in c.S['objects'] if o.get('id') in ids] if ids else [o for o in c.S['objects'] if D.is_tree(o)]
    if not ids:
        T=[(c.dtraj(np.asarray(D.crowns(o)[0]['center'] if D.crowns(o) else o['parts'][0]['center'],float)),o) for o in T];T=[o for d,o in sorted(T,key=lambda x:x[0]) if d<A.dist][:A.max]
    fr=os.path.dirname(os.path.abspath(A.scene));IM={}
    def img(i):
        if i not in IM:
            p=c.S['frames'][i].get('image');q=f"{D.PK}/{A.key}/work/newlabels/frames_all/{i:05d}.jpg"
            IM[i]=cv2.imread(p) if p and os.path.exists(p) else cv2.imread(q)
        return IM[i]
    SUP=set(x for x in A.support.split(',') if x)
    jobs=[]
    for o in T:
        F=best_frames(c,o)
        if not F: jobs.append((o,[],None));continue
        ims=[x for x in (crop(img(i),b) for s,i,b in F if img(i) is not None) if x is not None];jobs.append((o,[i for s,i,b in F],ims))
    def run(j):
        o,f,ims=j
        if not ims: return dict(id=o['id'],cat=o.get('category'),ans='unclear',raw='no_view',frames=[])
        dark=min(float(x.mean()) for x in ims)<45
        try:
            if A.q=='kind':
                an,raw=ask(ims)
                if dark and an in('bare','bare_narrow'): an,raw='unclear','too dark: '+raw   # v13f (nb5be714a: unclear cases stay green-crown trees; only clearly winter deciduous trees are switched)
            else:   # the two views are asked separately; counts only if the answers agree; otherwise -> unclear
                aa=[askw([x],A.q) for x in ims];an=aa[0][0] if (len(aa)>=2 and all(x[0]==aa[0][0] for x in aa)) else 'unclear';raw='|'.join(x[1] for x in aa)
        except Exception as e: an,raw='unclear','err:'+repr(e)[:80]
        if A.q!='kind' and dark and an in('wall_pattern','wall_plants','clear','nothing'): an,raw='unclear','too dark: '+raw  # both false positives on gold were dark night images
        # v13 (ne9ff85fc: tunnel walls are not green blocks): independent evidence from photo segmentation back-projection (this vegetation object is drawn where the photo shows wall/building/road/fence, >= 2 frames)
        # + Qwen answers wall pattern in every view (dark images and single views count) -> accepted; any view answering tree -> not accepted
        if A.q=='wall' and o['id'] in SUP and an=='unclear':
            rr=[x for x in raw.replace('too dark: ','').split('|') if x]
            if rr and all(x in('wall_pattern','wall_plants') for x in rr): an,raw=rr[0],'reproj-supported: '+raw
        if A.crops:
            os.makedirs(A.crops,exist_ok=True);cv2.imwrite(f"{A.crops}/{o['id']}_{an}.jpg",np.hstack([cv2.resize(x,(int(x.shape[1]*300/x.shape[0]),300)) for x in ims]))
        return dict(id=o['id'],cat=o.get('category'),ans=an,raw=raw,frames=f,img_md5=hashlib.md5(b''.join(x.tobytes() for x in ims)).hexdigest()[:12])
    with E(PAR) as ex, open(A.out,'a') as fo:
        for r in ex.map(run,jobs):
            r.update(key=A.key,scene_md5=md5);fo.write(json.dumps(r)+'\n');print(r['id'],r['ans'],r['frames'],flush=True)
if __name__=='__main__': main()
