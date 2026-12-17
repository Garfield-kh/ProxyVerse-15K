

import sys,json,os,copy,re,warnings,numpy as np,cv2
warnings.simplefilter('ignore'); cv2.setNumThreads(2)
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0,PP+'/code/r_v34/slab_fix')
from slab_core import box_list
AMIN,RANGE,TOL,THR,MINN,LIFT,MINA=40.,40.,2.,.45,50,1.5,15
EX=re.compile('terrain|road|sidewalk|ground|plaza|crosswalk|parking|grass|marking|curb')
k,sp,out=sys.argv[1:4]; det='--det' in sys.argv; os.makedirs(out,exist_ok=True)
S=json.load(open(sp)); M=f"{PP}/_staging/{k}/materials"; C=json.load(open(M+'/cameras.json')); fr={f['frame']:f for f in C['frames']}
fs=sorted(int(x[:-4]) for x in os.listdir(M+'/sensor_depth') if x.endswith('.png')); DD={}
def depth(f):
    if f not in DD: DD[f]=cv2.imread(f"{M}/sensor_depth/{f:05d}.png",-1).astype(np.float32)*.001
    return DD[f]
h,w=depth(fs[0]).shape; sx,sy=w/C['width'],h/C['height']; cam={f:np.array(fr[f]['c2w'],float) for f in fs}; zc=np.array([cam[f][2,3] for f in fs]); cxy=np.array([cam[f][:2,3] for f in fs])
def probe(ce,sz,R,up,hor):
    a,b=sz[hor[0]],sz[hor[1]]; bot=ce[2]-.5*sz[up]; na,nb=int(np.ceil(a)),int(np.ceil(b)); A,B=np.meshgrid((np.arange(na)+.5)/na*a-a/2,(np.arange(nb)+.5)/nb*b-b/2,indexing='ij')
    P=ce+A[...,None]*R[:,hor[0]]+B[...,None]*R[:,hor[1]]; P[...,2]=bot; sh=P.shape[:2]; P=P.reshape(-1,3); hit=np.zeros(len(P)); thru=hit.copy(); nor=hit.copy()
    for f in fs[::2]:
        c=cam[f]
        if bot<c[2,3]+1: continue
        K=np.array(fr[f]['K']); q=(P-c[:3,3])@c[:3,:3]; z=q[:,2]; ok=(z>.5)&(np.linalg.norm(q,axis=1)<=RANGE); u=(q[:,0]/np.maximum(z,.1)*K[0,0]+K[0,2])*sx; v=(q[:,1]/np.maximum(z,.1)*K[1,1]+K[1,2])*sy; ok&=(u>=2)&(u<w-2)&(v>=2)&(v<h-2); ii=np.nonzero(ok)[0]
        if not len(ii): continue
        D=depth(f); ui,vi=u[ii].astype(int),v[ii].astype(int); st=np.stack([D[vi+dy,ui+dx] for dy in(-1,0,1) for dx in(-1,0,1)]); st[st<=.5]=np.nan; dm=np.nanmedian(st,0); m=np.isnan(dm); nor[ii[m]]+=1; dd=dm-z[ii]; hit[ii[~m&(np.abs(dd)<=TOL)]]+=1; thru[ii[~m&(dd>TOL)]]+=1
    return hit.reshape(sh),thru.reshape(sh),nor.reshape(sh),bot
hits=[]; newobj=[]; drop={}; rec=[]
for oi,o in enumerate(S['objects']):
    cat=str(o.get('category'))
    if o.get('kind')=='dynamic' or EX.search(cat): continue
    for i,ce,sz,R in box_list(o):
        if abs(abs(np.linalg.det(R))-1)>.2: continue
        up=int(np.argmax(np.abs(R[2]))); hor=[j for j in range(3) if j!=up]; a,b=sz[hor[0]],sz[hor[1]]
        if a*b<AMIN or abs(R[2,up])<.9 or sz[up]>max(a,b)*.5: continue
        bot=ce[2]-.5*sz[up]
        if bot-zc.mean()<LIFT: continue
        u0,w0=R[:2,hor[0]],R[:2,hor[1]]; qc=cxy-ce[:2]; un=int(((np.abs(qc@u0/np.maximum(np.linalg.norm(u0),1e-6))<=a/2)&(np.abs(qc@w0/np.maximum(np.linalg.norm(w0),1e-6))<=b/2)&(bot>zc+.3)).sum())
        if un<1:
            cs=np.array([ce[:2]+x*u0*a/2+y*w0*b/2 for x in np.linspace(-1,1,9) for y in np.linspace(-1,1,9)]); dp=float(np.sqrt(((cxy[:,None]-cs[None])**2).sum(2)).min())
            if dp>1: continue
        H_,T_,N_,bot=probe(ce,sz,R,up,hor); nh,nt=int(H_.sum()),int(T_.sum()); thr=nt/max(nh+nt,1)
        r=dict(id=str(o['id']),cat=cat,part=i,a=round(float(a),1),b=round(float(b),1),T=round(float(sz[up]),2),lift=round(float(bot-zc.mean()),1),un=un,hit=nh,thru=nt,nor=int(N_.sum()),thr=round(thr,3),is_hit=bool(thr>=THR and nh+nt>=MINN)); rec.append(r)
        if not r['is_hit']: continue
        hits.append(r)
        if det: continue
        m=((H_>=T_)&(H_>=1)).astype(np.uint8); m2=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,L,st,_=cv2.connectedComponentsWithStats(m2,connectivity=8); comps=[]
        na,nb=m.shape
        def w_(pts):
            pts=np.asarray(pts,float); A=pts[:,0]/na*a-a/2; B=pts[:,1]/nb*b-b/2; return ce[:2]+A[:,None]*R[:2,hor[0]]+B[:,None]*R[:2,hor[1]]
        for c in range(1,n):
            if st[c,cv2.CC_STAT_AREA]<MINA: continue
            ii=(L==c).astype(np.uint8); cnt=max(cv2.findContours(ii,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)

            pts=cnt[:,0,::-1].astype(np.float32)+.5; rect=cv2.minAreaRect(pts); ra=rect[1][0]*rect[1][1]; fill=(st[c,cv2.CC_STAT_AREA])/max(ra+1e-6,1)
            ring=cv2.boxPoints(rect) if fill>=.7 else cv2.approxPolyDP(pts.reshape(-1,1,2),1.0,True)[:,0]
            if len(ring)<3: continue
            comps.append((w_(ring),int(st[c,cv2.CC_STAT_AREA])))
        r['comps']=[x[1] for x in comps]; r['kept_m2']=sum(r['comps'])
        drop.setdefault(oi,[]).append(i)
        for j,(ring,_) in enumerate(comps):
            no={x:copy.deepcopy(v) for x,v in o.items() if x not in('parts','poly','boxes','bbox')}; no['id']=f"{o['id']}_sk{i if i is not None else 'p'}{j}"; no['poly']=[[float(x),float(y),float(bot)] for x,y in ring]; no['height']=float(sz[up]); no['category']='bridge'; no['provenance']=dict(sky_fix=dict(src=str(o['id']),part=i,thr=r['thr'])); newobj.append(no)
json.dump(dict(key=k,n=len(hits),hits=hits,rec=rec),open(out+'/sky.json','w'),indent=0); print('HITS',len(hits),'plates',len(rec))
if det or not hits: sys.exit(0)
O2=[]
for oi,o in enumerate(S['objects']):
    if oi not in drop: O2.append(o); continue
    d=drop[oi]
    if None in d or -1 in d: continue
    pp=[p for j,p in enumerate(o['parts']) if j not in d]
    if pp: o=dict(o); o['parts']=pp; O2.append(o)
S['objects']=O2+newobj; json.dump(S,open(out+'/scene.json','w')); print('NEW',len(newobj))
