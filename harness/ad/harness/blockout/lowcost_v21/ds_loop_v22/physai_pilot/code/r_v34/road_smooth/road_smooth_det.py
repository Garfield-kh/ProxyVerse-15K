

import json,sys,os
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor as E
RES=0.25; COR=30.0
STG=(__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
def traj(K):
    c=json.load(open(f'{STG}/{K}/materials/cameras.json'))['frames']
    return np.array([np.array(f['c2w'])[:3,3] for f in c])
def med(a,n):
    h=n//2; b=np.pad(a,h,mode='edge'); return np.array([np.median(b[i:i+n]) for i in range(len(a))])
def ev(a):
    tag,K,p=a
    os.environ.setdefault('OMP_NUM_THREADS','1')
    cv2.setNumThreads(1)
    o=json.load(open(p))['objects']; T=traj(K)[:,:2]
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(T,axis=0),axis=1))]
    if d[-1]<20: return dict(tag=tag,key=K,skip='static')
    s=np.arange(0,d[-1],1.0); X=np.c_[np.interp(s,d,T[:,0]),np.interp(s,d,T[:,1])]

    tx=np.gradient(med(X[:,0],5)); ty=np.gradient(med(X[:,1],5)); nn=np.hypot(tx,ty)+1e-6; N=np.c_[-ty/nn,tx/nn]
    org=X.min(0)-COR-5; sz=np.ceil((X.max(0)-X.min(0)+2*COR+10)/RES).astype(int)[::-1]
    R=np.zeros(sz,np.uint8); Z=np.zeros(sz,np.float32); cs={}
    for b in o:
        c=str(b.get('category')); pl=b.get('poly')
        if not pl: continue
        P=np.array(pl,float); q=np.round((P[:,:2]-org)/RES).astype(np.int32)
        if c=='road':
            cv2.fillPoly(R,[q],1)
            if P.shape[1]>=3: cv2.fillPoly(Z,[q],float(np.mean(P[:,2])))
        elif c in('terrain','sidewalk','curb','ground'): cs.setdefault(c,[]).append(q)
    def at(pts):
        ij=np.round((pts-org)/RES).astype(int); ok=(ij[:,0]>=0)&(ij[:,1]>=0)&(ij[:,0]<sz[1])&(ij[:,1]<sz[0])
        v=np.zeros(len(pts),np.uint8); v[ok]=R[ij[ok,1],ij[ok,0]]; return v
    t=np.arange(0,COR,RES); L=[];Rr=[]
    for x,n in zip(X,N):
        for sg,out in((1,L),(-1,Rr)):
            v=at(x+sg*t[:,None]*n)

            i0=np.argmax(v) if v.any() else None
            if i0 is None or t[i0]>6: out.append(0.0); continue
            j=i0; gap=0; last=i0
            while j<len(v):
                if v[j]: last=j; gap=0
                else:
                    gap+=1
                    if gap>4: break
                j+=1
            out.append(float(t[last]+RES/2))
    L=np.array(L);Rr=np.array(Rr);W=L+Rr
    ehf=np.r_[np.abs(L-med(L,15)),np.abs(Rr-med(Rr,15))]
    mask=np.zeros(sz,np.uint8); pl=np.round((X-org)/RES).astype(np.int32)
    cv2.polylines(mask,[pl],False,1,thickness=int(2*COR/RES))
    Rc=R&mask
    nn_,lab,st,_=cv2.connectedComponentsWithStats(Rc,connectivity=8)
    nc=int((st[1:,cv2.CC_STAT_AREA]>=2/RES**2).sum()) if nn_>1 else 0

    inv=(1-R).astype(np.uint8)&mask; n2,lab2,st2,_=cv2.connectedComponentsWithStats(inv,connectivity=4)
    h,w=sz; ho=0;hm=0.0
    for i in range(1,n2):
        a=st2[i,cv2.CC_STAT_AREA]*RES**2
        if a<0.5 or a>400: continue
        x0,y0,bw,bh=st2[i,:4]; reg=(lab2[y0:y0+bh,x0:x0+bw]==i).astype(np.uint8)
        k=cv2.dilate(reg,np.ones((3,3),np.uint8))-reg
        rr=R[y0:y0+bh,x0:x0+bw]; bd=k.sum();

        if bd and (k&rr).sum()>=.8*bd: ho+=1; hm+=a
    z=Z[Rc>0]; zv=Z.copy(); zb=cv2.blur(zv,(25,25)); wt=cv2.blur((Z!=0).astype(np.float32),(25,25))+1e-6; zhf=np.abs(zv-zb/wt)[Rc>0]
    r=dict(tag=tag,key=K,len=round(float(d[-1])),w_med=round(float(np.median(W)),1),w_p10=round(float(np.percentile(W,10)),1),on=round(float(((L>0)|(Rr>0)).mean()),3),
      ehf50=round(float(np.percentile(ehf,50)),2),ehf90=round(float(np.percentile(ehf,90)),2),wj90=round(float(np.percentile(np.abs(np.diff(W)),90)),2),
      holes=ho,hole_m2=round(hm,1),nc=nc,road_m2=int(Rc.sum()*RES**2),zhf90=round(float(np.percentile(zhf,90)),3) if len(zhf) else 0,nroad=sum(1 for b in o if b.get('category')=='road'))
    if PNG:
        im=np.full((*sz,3),40,np.uint8)
        for c,col in(('terrain',(60,90,60)),('ground',(70,70,110)),('sidewalk',(40,200,230)),('curb',(0,0,255))):
            for q in cs.get(c,[]): cv2.fillPoly(im,[q],col)
        im[R>0]=(200,200,200)
        for b in o:
            if b.get('category')=='road' and b.get('poly'):
                q=np.round((np.array(b['poly'],float)[:,:2]-org)/RES).astype(np.int32); cv2.polylines(im,[q],True,(120,120,120),1)
        cv2.polylines(im,[pl],False,(255,0,255),2)
        im=im[::-1].copy()
        x0,x1=max(0,int((-COR)/RES)),im.shape[1]
        cv2.putText(im,f'{tag} {K[7:]} w{r["w_med"]} ehf90 {r["ehf90"]} holes {ho} nc {nc}',(10,40),0,1.0,(255,255,255),2)
        cv2.imwrite(f'{PNG}/{K[7:]}_{tag}.jpg',cv2.resize(im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,85])
    return r
PNG=None
if __name__=='__main__':
    a=sys.argv[1:]; out=a.pop(0); J=[]
    if a and a[0]=='--png': a.pop(0); PNG=a.pop(0); os.makedirs(PNG,exist_ok=True)
    if a and a[0]=='--list': a.pop(0); J=[l.split() for l in open(a.pop(0)) if l.strip()]
    J+= [x.split(':',2) for x in a]
    with E(int(os.environ.get('RS_PAR','4'))) as ex: R=list(ex.map(ev,J))
    C=['tag','key','len','w_med','w_p10','on','ehf50','ehf90','wj90','holes','hole_m2','nc','road_m2','zhf90','nroad']
    with open(out+'.tmp','w') as f:
        f.write('\t'.join(C)+'\n')
        for r in R:
            if 'skip' in r: f.write(f"{r['tag']}\t{r['key']}\tSTATIC\n"); continue
            f.write('\t'.join(str(r[c]) for c in C)+'\n')
    os.replace(out+'.tmp',out); print(open(out).read())
