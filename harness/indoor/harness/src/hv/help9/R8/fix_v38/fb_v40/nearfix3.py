"""nearfix3.py IN OUT  (v3: flagged frames take the monocular pp10 body itself, feet height from the chain; match < .12 W; runs with median shift > 2.5 m skipped)
nearfix2.py IN OUT  (v2: photo gate)
nearfix.py IN OUT  (fb_v40).  Class: a non-GT person that a later placement step (d17/place.py) pulled much
closer to the camera than its monocular PromptHMR body (pp10/WIN/ppl.json), so the body fills the view (looks like a frozen camera)
and snaps back later (looks like a jump).  Per person frame: match the pp10 body by head pixel (same camera); r = horizontal
pelvis-camera distance now / monocular.  Flag r < NF_R and now-distance < NF_D; runs (gaps <= 5 merged) >= NF_MIN frames.
Fix: horizontal shift to the monocular XY on flagged runs (z kept: floor/seat height from the chain), 6-frame linear ramps
at run ends, shift median-5 filtered.  Persons with is_observer / GT provenance are never moved.
OUT='-' : dry run, prints one JSON line of stats.  env NF_R (0.75) NF_D (1.0) NF_MIN (8)."""
import sys,os,json,numpy as np
NF_R=float(os.environ.get('NF_R',.8)); NF_D=float(os.environ.get('NF_D',1.5)); NF_MIN=int(os.environ.get('NF_MIN',8)); RAMP=6
def proj(K,c,X):
    p=c[:3,:3].T@(X-c[:3,3])
    if p[2]<0.05: return None
    u=K@p; return u[:2]/u[2]
def runs(idx,gap=5):
    out=[]
    for i in idx:
        if out and i-out[-1][1]<=gap+1: out[-1][1]=i
        else: out.append([i,i])
    return out
def main(IN,OUT):
    s=json.load(open(IN)); F=s['frames']; C=np.array([f['c2w'] for f in F],float); K=np.array(F[0]['K'],float); W=s['width']
    win=os.path.basename(os.path.dirname(F[0]['image'].rstrip('/').rsplit('/frames',1)[0]+'/x'))
    pp=os.path.dirname(F[0]['image']).rsplit('/frames',1)[0]+'/ppl.json'
    st=dict(win=win,pp=os.path.exists(pp),persons=[])
    if not os.path.exists(pp):
        if OUT!='-': json.dump(s,open(OUT,'w'))
        print(json.dumps(st)); return
    Q=[o for o in json.load(open(pp))['objects'] if 'poses' in o]
    SB={}
    sj=os.path.dirname(pp)+'/sam/'+s['seq']+'.json'
    if os.path.exists(sj):
        for d in json.load(open(sj))['dets']:
            if d['prompt']=='person' and d['score']>=0.5: SB.setdefault(d['frame'],[]).append(d['box'])
    def span(c,Jx):
        a=proj(K,c,Jx[16]); b=proj(K,c,Jx[17])
        if a is None or b is None: return None
        return abs(np.clip(a[0],0,W)-np.clip(b[0],0,W))
    def sbox(c,Jx,f):
        u=proj(K,c,Jx[9])
        if u is None: return None
        bs=[b for b in SB.get(f,[]) if b[0]-20<=u[0]<=b[2]+20 and b[1]-20<=u[1]<=b[3]+20]
        return max(bs,key=lambda b:(b[2]-b[0])*(b[3]-b[1])) if bs else None
    for o in s['objects']:
        if 'poses' not in o or o.get('kind')!='human' or o.get('is_observer') in (True,'True') or 'GT' in str(o.get('provenance','')) : continue
        ks=sorted(o['poses'],key=int); fr=[int(k) for k in ks]
        J={f:np.array(o['poses'][str(f)],float) for f in fr}
        R={}; T={}; QJ={}
        # track-level match: pp10 track with the smallest median chest-pixel distance over common frames (< 0.25 W)
        bestq=None
        for q in Q:
            ds=[]
            for f in fr[::3]:
                Jq=q['poses'].get(str(f))
                if Jq is None or f>=len(C): continue
                a=proj(K,C[f],J[f][9]); b=proj(K,C[f],np.array(Jq,float)[9])
                if a is not None and b is not None: ds.append(np.linalg.norm(np.clip(a,-W,2*W)-np.clip(b,-W,2*W)))
            if len(ds)>=3 and np.median(ds)<0.12*W and (bestq is None or np.median(ds)<bestq[0]): bestq=(np.median(ds),q)
        if bestq is not None:
            q=bestq[1]
            for f in fr:
                Jq=q['poses'].get(str(f))
                if Jq is None or f>=len(C): continue
                Jq=np.array(Jq,float); c=C[f]
                dn=np.linalg.norm(J[f][0,:2]-c[:2,3]); dm=np.linalg.norm(Jq[0,:2]-c[:2,3])
                if dm<0.3: continue
                # photo gate: the chain body's shoulders are wider than the SAM person box, the monocular body's are not
                b=sbox(c,Jq,f)
                if b is None: continue
                bw=b[2]-b[0]; sn=span(c,J[f]); sm_=span(c,Jq)
                if sn is None or sm_ is None: continue
                hn=np.linalg.norm(J[f][15]-c[:3,3]); hm=np.linalg.norm(Jq[15]-c[:3,3])
                eyes=hn<0.45 and hm>1.25*hn      # head inside the wearer's near zone (< 45 cm) and the monocular head clearly farther
                if not ((sn>1.1*bw and sm_<=1.0*bw) or eyes): R[f]=1.0; T[f]=Jq[0,:2]-J[f][0,:2]; continue
                R[f]=dn/dm; T[f]=Jq[0,:2]-J[f][0,:2]; QJ[f]=Jq
        flag=[f for f in fr if f in R and R[f]<NF_R and np.linalg.norm(J[f][0,:2]-C[f][:2,3])<NF_D]
        rr=[r for r in runs(flag) if r[1]-r[0]+1>=NF_MIN]
        if not rr: 
            if R: st['persons'].append(dict(id=o['id'],n=len(fr),matched=len(R),flag=len(flag),fixed=0))
            continue
        frs=np.array(fr); w=np.zeros(len(fr)); D=np.zeros((len(fr),2))
        for a,b in rr:
            inr=[i for i,f in enumerate(fr) if a<=f<=b]
            sh=np.array([T.get(fr[i],[np.nan,np.nan]) for i in inr],float)
            # fill unmatched frames inside the run by nearest, then median-5
            ok=~np.isnan(sh[:,0])
            for j in range(len(sh)):
                if not ok[j]: sh[j]=sh[np.argmin(np.where(ok,np.abs(np.arange(len(sh))-j),1e9))]
            sm=np.array([np.median(sh[max(0,j-2):j+3],axis=0) for j in range(len(sh))])
            for j,i in enumerate(inr): w[i]=1; D[i]=sm[j]
            i0,i1=inr[0],inr[-1]
            for k in range(1,RAMP+1):
                for i,ref,sgn in ((i0-k,i0,-1),(i1+k,i1,1)):
                    if 0<=i<len(fr) and abs(fr[i]-fr[ref])<=k+2 and w[i]<1:
                        ww=1-k/(RAMP+1)
                        if ww>w[i]: w[i]=ww; D[i]=D[ref]
        # v3: target body = monocular pp10 body, lifted so its lowest foot sits where the chain's lowest foot is (median over the run)
        FT=[7,8,10,11]; mv=0; skip=[]
        dz={}
        for a,b in rr:
            zz=[J[f][FT,2].min()-QJ[f][FT,2].min() for f in fr if a<=f<=b and f in QJ]
            sh=[np.linalg.norm(T[f]) for f in fr if a<=f<=b and f in QJ]
            if not zz or np.median(sh)>2.5: skip.append([a,b]); continue
            for f in fr:
                if a-RAMP-2<=f<=b+RAMP+2: dz[f]=float(np.median(zz))
        newJ={}
        last=None
        for i,f in enumerate(fr):
            if w[i]<=0 or f not in dz: continue
            # nearest frame with a pp10 body (ramp frames outside the run may lack one)
            g=f if f in QJ else min(QJ,key=lambda x:abs(x-f))
            if abs(g-f)>RAMP+2: continue
            Tq=QJ[g]+np.array([0,0,dz[f]])
            if g!=f: Tq=Tq-QJ[g][0]+np.r_[J[f][0,:2]+(QJ[g][0,:2]-J[g][0,:2]) if g in J else QJ[g][0,:2],QJ[g][0,2]]
            newJ[f]=(1-w[i])*J[f]+w[i]*Tq
        for f,Jx in newJ.items():
            o['poses'][str(f)]=np.round(Jx,4).tolist(); mv+=1
        for b_ in o.get('boxes',[]):
            f=b_.get('frame')
            if f in newJ:
                d=newJ[f][0]-J[f][0]; b_['center']=[b_['center'][0]+d[0],b_['center'][1]+d[1],b_['center'][2]+d[2]]
        if mv==0:
            st['persons'].append(dict(id=o['id'],n=len(fr),matched=len(R),flag=len(flag),fixed=0,skipped=skip)); continue
        meds=float(np.median(np.linalg.norm(D[w>=1],axis=1)))
        o['nearfix']=dict(code='fb_v40/nearfix3.py',runs=rr,skipped=skip,frames_moved=mv,median_shift_m=round(meds,3))
        st['persons'].append(dict(id=o['id'],n=len(fr),matched=len(R),flag=len(flag),fixed=mv,runs=rr,skipped=skip,med_shift=round(meds,2),rmed=round(float(np.median([R[f] for f in flag])),2)))
    if OUT!='-': json.dump(s,open(OUT,'w'))
    print(json.dumps(st))
if __name__=='__main__': main(sys.argv[1],sys.argv[2])
