

import argparse,json,os,sys,importlib.util as iu,numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d
import shapely
from shapely import STRtree
PP=(__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
src=open(PP+'/gold/rfix/h6/m_road_regpoly_v2.py').read().split('\n')
_A=__import__('ast'); _T=_A.parse('\n'.join(src)); exec(compile(_A.Module([n for n in _T.body if getattr(n,'name',None) in ('earclip','Surf')],[]),'m_road_regpoly_v2','exec'))
GC=("road","terrain","curb","sidewalk")
def surf(S): return Surf([o['poly'] for o in S['objects'] if o.get('kind')=='stuff' and o.get('category') in GC and o.get('poly')])
def hf(z): return np.abs(z-median_filter(z,9,mode='nearest'))[4:-4]
ap=argparse.ArgumentParser(); ap.add_argument('--key',required=True); ap.add_argument('--in',dest='i',required=True); ap.add_argument('--ref',required=True); ap.add_argument('--out',required=True); ap.add_argument('--rest',type=float,default=.5); ap.add_argument('--maxd',type=float,default=4.0); a=ap.parse_args()
S=json.load(open(a.i)); Rf=json.load(open(a.ref)); Sc=surf(S)
ref={str(o['id']):{b.get('frame'):b['center'][2] for b in o.get('boxes',[]) if 'center' in b} for o in Rf['objects'] if o.get('kind')=='dynamic'}
log=dict(key=a.key,tracks=[]); b0=[];b1=[]
for o in S['objects']:
    B=[b for b in o.get('boxes',[]) if 'center' in b]
    if o.get('kind')!='dynamic' or o.get('category') not in ('car','vehicle','bus','truck') or len(B)<12: continue
    B=sorted(B,key=lambda b:b.get('frame',0)); z=np.array([b['center'][2] for b in B],float); r=ref.get(str(o['id']),{}); zr=np.array([r.get(b.get('frame'),np.nan) for b in B],float)
    if np.isfinite(zr).mean()<.8: log['tracks'].append(dict(id=str(o['id']),how='noref',n=len(z))); continue
    idx=np.arange(len(z)); g=np.isfinite(zr); zr=np.interp(idx,idx[g],zr[g]); xy=np.array([b['center'][:2] for b in B]); H=np.array([b['size'][2] for b in B],float)
    s1,d1=Sc(xy); s1=np.where(np.isfinite(s1),s1,np.nan); gap=z-H/2-s1; rest=np.nanmedian(np.abs(gap)) if np.isfinite(s1).any() else 9.
    if rest<a.rest and (d1<=2).mean()>=.5:
        bad=~np.isfinite(s1)|(d1>2); sg=np.interp(idx,idx[~bad],s1[~bad]); off=np.nanmedian(gap[~bad]); off=float(np.clip(off,-.15,.15))
        sg=gaussian_filter1d(median_filter(sg,15,mode='nearest'),5,mode='nearest'); nz=sg+H/2+off; how='surf'

        if bad.any():
            dd=nz-zr; dd[bad]=np.nan; ok=np.isfinite(dd); dd=np.interp(idx,idx[ok],dd[ok]); nz=np.where(bad,zr+dd,nz)
    else: nz=zr; how='keepref'
    ds=nz-zr
    n=nz
    for b,v in zip(B,n): b['center'][2]=float(v)
    e0,e1=hf(z),hf(n); b0.append(e0); b1.append(e1); gap0=z-H/2-s1; gap1=n-H/2-s1
    log['tracks'].append(dict(id=str(o['id']),how=how,n=len(z),rest=round(float(rest),3),p90_0=round(float(np.percentile(e0,90)),4),p90_1=round(float(np.percentile(e1,90)),4),max_0=round(float(e0.max()),3),max_1=round(float(e1.max()),3),maxshift=round(float(np.abs(n-z).max()),3),maxds=round(float(np.abs(ds).max()),3),gap0=[round(float(x),3) for x in (np.nanmedian(gap0),np.nanpercentile(np.abs(gap0),90),(gap0<-.3).mean(),(gap0>.3).mean())],gap1=[round(float(x),3) for x in (np.nanmedian(gap1),np.nanpercentile(np.abs(gap1),90),(gap1<-.3).mean(),(gap1>.3).mean())]))
if b0:
    a0,a1=np.concatenate(b0),np.concatenate(b1); log.update(p50=[round(float(np.percentile(a0,50)),4),round(float(np.percentile(a1,50)),4)],p90=[round(float(np.percentile(a0,90)),4),round(float(np.percentile(a1,90)),4)],mx=[round(float(a0.max()),3),round(float(a1.max()),3)])
os.makedirs(a.out,exist_ok=True); json.dump(S,open(a.out+'/scene.json','w')); json.dump(log,open(a.out+'/ztrack_log.json','w'),indent=0)
print(a.key,len(log['tracks']),log.get('p50'),log.get('p90'),log.get('mx'),flush=True)
