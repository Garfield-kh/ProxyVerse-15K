"""seamfix.py KEY OUTDIR [SRC_OVERRIDE_DIR]  (fb_v40).  Class: per-window post steps (phys_fix pen, ppl steps, ...) run
window by window, so the same person id ends window k and starts window k+1 at different places (pelvis gap > SF_GAP m) -> pops at the
24 s seam.  Fix v2: e18w (before the per-window post steps) is continuous at the seam in 145/146 cases -> each side ramps its own post-step offset (n6f - e18w at the seam frame) to zero at the seam over SF_N frames; ids/frames missing in e18w: split the gap, each side takes half with a linear ramp over SF_N frames (horizontal + vertical), so the person is
continuous at the seam.  Only ids present on the last frame of k and the first frame of k+1.  Writes OUTDIR/<win>.json for changed windows."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,os,json,numpy as np
B=(V2B_HV + '/e42w/n6f/'); GAP=float(os.environ.get('SF_GAP',.3)); N=int(os.environ.get('SF_N',15))
key,out=sys.argv[1],sys.argv[2]; ov=sys.argv[3] if len(sys.argv)>3 else None
ws=sorted([w for w in os.listdir(B) if w.rsplit('_',2)[0]==key],key=lambda w:int(w.rsplit('_',2)[1]))
S={}
for w in ws:
    p=(ov+'/'+w+'.json') if ov and os.path.exists(ov+'/'+w+'.json') else B+w+'/scene.json'; S[w]=json.load(open(p))
ch=set(); log=[]; E18={}
for a,b in zip(ws,ws[1:]):
    sa,sb=S[a],S[b]; na=len(sa['frames'])
    if abs(sb['frames'][0]['t']-sa['frames'][-1]['t']-1/15)>0.05: continue
    A={o['id']:o for o in sa['objects'] if 'poses' in o and str(na-1) in o['poses']}
    Bo={o['id']:o for o in sb['objects'] if 'poses' in o and '0' in o['poses']}
    for i in set(A)&set(Bo):
        pa=np.array(A[i]['poses'][str(na-1)])[0]; pb=np.array(Bo[i]['poses']['0'])[0]; g=pb-pa
        if np.linalg.norm(g[:2])<=GAP: continue
        E={}
        for w_,f_ in ((a,na-1),(b,0)):
            try:
                se=E18.get(w_) or json.load(open((V2B_HV + '/e18w/%s/scene.json')%w_)); E18[w_]=se
                E[w_]=next(np.array(x['poses'][str(f_)])[0] for x in se['objects'] if x.get('id')==i and str(f_) in x.get('poses',{}))
            except Exception: E[w_]=None
        if E[a] is not None and E[b] is not None and np.linalg.norm((E[b]-E[a])[:2])<=GAP:
            offs={a:pa-E[a], b:pb-E[b]}; mode='to_e18w'
        else:
            offs={a:-0.5*g, b:0.5*g}; mode='split'
        for o,w_,frs in ((A[i],a,[na-1-k for k in range(N)]),(Bo[i],b,list(range(N)))):
            for k,f in enumerate(frs):
                if str(f) not in o['poses']: continue
                d=-(1-k/N)*offs[w_]
                o['poses'][str(f)]=np.round(np.array(o['poses'][str(f)])+d,4).tolist()
                for bx in o.get('boxes',[]):
                    if bx.get('frame')==f: bx['center']=(np.array(bx['center'])+d).tolist()
            o.setdefault('seamfix',[]).append(dict(code='fb_v40/seamfix.py',seam=[a,b],gap_m=round(float(np.linalg.norm(g)),3),mode=mode))
        ch|={a,b}; log.append((a,i,round(float(np.linalg.norm(g[:2])),2),mode))
os.makedirs(out,exist_ok=True)
for w in ch: json.dump(S[w],open(out+'/'+w+'.json','w'))
print(json.dumps(dict(key=key,seams_fixed=log,changed=sorted(ch))))
