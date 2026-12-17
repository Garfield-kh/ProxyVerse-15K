

import json,os,sys,math
import numpy as np,cv2
P=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
R0=(__import__("os").environ["V2B_PROJ"])
sys.path.insert(0,f'{R0}/archive/workspace_v14/harness_gt_v33'); sys.path.insert(0,f'{R0}/code/common/scripts')
sys.path.insert(0,P+'/code/r_v37/v13')
import det_v37 as D
STRUCT={2,3,4}; VEG={8,9}; DYN=set(range(11,19))
def part_top(p): c=np.asarray(p['center'],float); return float(c[2]+D.ext(p)[2]), float(c[2]-D.ext(p)[2])
def cbot(hx,st,mn):

    if not len(hx): return None
    hb=np.floor(hx/.5).astype(int); top_=None; gap=0
    for z_ in range(max(hb.min(),-2),hb.max()+1):
        sel=hb==z_
        if sel.sum()<mn: gap+=1
        elif st[sel].mean()>=.5: top_=z_; gap=0
        else: gap+=1
        if gap>=2 and top_ is not None: break
    return (top_+1)*.5 if top_ is not None else None
def gz(c,x,y):
    if c.GT is not None:
        d,i=c.GT.query([x,y],k=min(20,len(c.G)))
        i=np.atleast_1d(i)[np.atleast_1d(d)<6]
        if len(i): return float(np.median(c.G[i,2]))
    z=c.sz(x,y); return z
def analyze(scene,key,ids,nfr=20,scale=.5):
    import hg_core as C
    c=D.Ctx(scene,key); sc=c.S; W,H=c.W,c.H; nf=len(sc['frames']); M=f'{P}/_staging/{key}/materials'
    idmap={o['id']:i for i,o in enumerate(sc['objects'])}; want={idmap[i]:i for i in ids if i in idmap}
    okf=[f for f in range(nf) if os.path.exists(f"{M}/labels/seg/{int(sc['frames'][f].get('frame',f)):05d}.png") and os.path.exists(f"{M}/labels/depth/{int(sc['frames'][f].get('frame',f)):05d}.png")]
    frs=sorted(set(okf[int(round(x))] for x in np.linspace(0,len(okf)-1,min(nfr,len(okf))))) if okf else []
    RP=C.render_passes(sc,frs,scale,nproc=1,tag='sv')
    acc={i:dict(px=[],pl=[]) for i in want}
    for f in frs:
        if f not in RP: continue
        dep,idx=RP[f]; h,w=idx.shape; fid=int(sc['frames'][f].get('frame',f))
        sp=f'{M}/labels/seg/{fid:05d}.png'
        if not os.path.exists(sp): continue
        sg=cv2.resize(cv2.imread(sp,-1),(w,h),interpolation=cv2.INTER_NEAREST)
        dp=f'{M}/labels/depth/{fid:05d}.png'; cp=f'{M}/labels/depth_conf/{fid:05d}.png'
        if os.path.exists(dp) and os.path.exists(cp):
            sd=cv2.resize(cv2.imread(dp,-1).astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST)/1000.
            cf=cv2.resize(cv2.imread(cp,-1),(w,h),interpolation=cv2.INTER_NEAREST)
        else: sd=np.zeros((h,w),np.float32); cf=np.zeros((h,w),np.uint8)
        K=c.K[f]; C2W=c.C2W[f]
        def unp(vv,uu,z):
            x=((uu+.5)*W/w-K[0,2])/K[0,0]*z; y=((vv+.5)*H/h-K[1,2])/K[1,1]*z
            Xc=np.stack([x,y,z,np.ones_like(z)],1); return (Xc@C2W.T)[:,:3]
        valid=(sg!=255)&~np.isin(sg,list(DYN))
        occl=(cf==4)&(sd>0)&(sd<.85*dep)&(idx>0)
        for i in want:
            m=(idx==i+1)&valid&~occl
            if m.sum()<30: continue
            vv,uu=np.nonzero(m); Xr=unp(vv,uu,dep[m].astype(float)); acc[i]['px'].append(np.c_[Xr,sg[m],np.full(len(Xr),f)])
            ml=(idx==i+1)&valid&(cf==4)&(sd>0)&(sd>dep-4)&(sd<dep+1)
            if ml.sum():
                vv,uu=np.nonzero(ml); Xl=unp(vv,uu,sd[ml].astype(float)); acc[i]['pl'].append(np.c_[Xl,sg[ml]])
    out={}
    for i,oid in want.items():
        o=sc['objects'][i]; PX=np.vstack(acc[i]['px']) if acc[i]['px'] else np.zeros((0,5)); PL=np.vstack(acc[i]['pl']) if acc[i]['pl'] else np.zeros((0,4))
        parts=o.get('parts') or []
        cen=np.array([p['center'] for p in parts],float) if parts else np.zeros((0,3))
        def assign(X):
            if not len(X) or not len(parts): return np.zeros(len(X),int)
            ins=np.stack([D.inside(X[:,:3],p,thick=.6) if True else None for p in parts],1) if len(parts)>1 else np.ones((len(X),1),bool)
            d=np.linalg.norm(X[:,None,:2]-cen[None,:,:2],axis=2); d[~ins]+=1e3; return d.argmin(1)
        ax=assign(PX); al=assign(PL); R=dict(id=oid,cat=o.get('category'),n_px=int(len(PX)),n_li=int(len(PL)),parts=[])
        if len(PX):
            R['f_veg']=round(float(np.isin(PX[:,3],list(VEG)).mean()),3); R['f_struct']=round(float(np.isin(PX[:,3],list(STRUCT)).mean()),3)
            R['f_sky']=round(float((PX[:,3]==10).mean()),3)
        if len(PL):
            R['li_veg']=int(np.isin(PL[:,3],list(VEG)).sum()); R['li_struct']=int(np.isin(PL[:,3],list(STRUCT)).sum())
        def lg(X):
            if not len(X): return np.zeros(0)
            if c.GT is not None:
                d,j=c.GT.query(X[:,:2],k=min(8,len(c.G))); z=np.median(c.G[j,2],axis=1); bad=d.min(1)>6
            else: z=np.full(len(X),np.nan); bad=np.ones(len(X),bool)
            for t in np.nonzero(bad)[0]: zz=c.sz(X[t,0],X[t,1]); z[t]=zz if zz is not None else np.nan
            return z
        for k,p in enumerate(parts):
            top,bot=part_top(p)
            xs=PX[ax==k]; ls=PL[al==k]
            q=dict(k=k,n_px=int(len(xs)))
            if len(xs)<300: q['why']='few_px'; R['parts'].append(q); continue
            if len(xs)>20000: xs=xs[np.random.default_rng(0).choice(len(xs),20000,replace=False)]
            gx=lg(xs); g=float(np.nanmedian(gx)) if np.isfinite(gx).any() else bot
            hx=xs[:,2]-np.where(np.isfinite(gx),gx,g)
            q.update(top_h=round(top-g,2),bot_h=round(bot-g,2),g=round(g,2))
            st=np.isin(xs[:,3],list(STRUCT)); q['n_px_struct']=int(st.sum()); q['f_struct']=round(float(st.mean()),3); q['f_veg']=round(float(np.isin(xs[:,3],list(VEG)).mean()),3)
            if st.sum()>=150:

                h=cbot(hx,st,20); h=h if h is not None else float(np.percentile(hx[st],50)); q['h_ph']=round(h,2); q['h_ph95']=round(float(np.percentile(hx[st],95)),2)

                fr_=xs[:,4].astype(int); agree=[]
                for f_ in np.unique(fr_):
                    sf=fr_==f_
                    if sf.sum()<300: continue
                    hf=cbot(hx[sf],st[sf],10)
                    if hf is not None and abs(hf-h)<=.5: agree.append(int(f_))
                kept=[]
                for f_ in agree:
                    if all(abs(f_-g_)>=15 for g_ in kept): kept.append(f_)
                q['agree_frames']=agree; q['n_views']=len(kept)
                up=hx>h+1.; q['n_up']=int(up.sum()); q['f_up_struct']=round(float(st[up].mean()),3) if up.sum() else None
            if len(ls):
                gl=lg(ls); hl=ls[:,2]-np.where(np.isfinite(gl),gl,g); sl=np.isin(ls[:,3],list(STRUCT))
                q['n_li']=int(len(ls)); q['n_li_struct']=int(sl.sum())
                if sl.sum()>=30: q['h_li']=round(float(np.percentile(hl[sl],98)),2)
            R['parts'].append(q)
        R['_veg_pts']=PL[np.isin(PL[:,3],list(VEG))][:,:3].round(2).tolist() if len(PL) else []
        out[oid]=R
    return out
def rect_hedges(V,g_of,oid):

    V=np.asarray(V,float); xy=V[:,:2].astype(np.float32); (cx,cy),(a,b),ang=cv2.minAreaRect(xy)
    th=math.radians(ang); ux=np.array([math.cos(th),math.sin(th)]); uy=np.array([-ux[1],ux[0]])
    if b>a: a,b=b,a; ux,uy=uy,ux
    L=(xy-[cx,cy])@ux; out=[]; n=max(1,int(math.ceil(a/8.)))
    edges=np.linspace(L.min(),L.max(),n+1)
    for j in range(n):
        s=(L>=edges[j])&(L<=edges[j+1]+1e-6)
        if s.sum()<10: continue
        Vs=V[s]; Ls=L[s]; Ts=(xy[s]-[cx,cy])@uy
        mid=np.array([cx,cy])+ux*(Ls.min()+Ls.max())/2+uy*(Ts.min()+Ts.max())/2
        g=g_of(mid[0],mid[1]); hh=max(.5,float(np.percentile(Vs[:,2],95))-g)
        wid=max(.6,float(Ts.max()-Ts.min())); ln=max(.8,float(Ls.max()-Ls.min()))
        R=[[ux[0],uy[0],0.],[ux[1],uy[1],0.],[0.,0.,1.]]
        out.append(dict(id=f'{oid}_hedge{j}',category='hedge',kind='static',parts=[dict(shape='box',center=[float(mid[0]),float(mid[1]),g+hh/2],size=[ln,wid,hh],R=R,rgb=[.3,.48,.26],role='crown')],boxes=[dict(frame=-1,center=[float(mid[0]),float(mid[1]),g+hh/2],size=[ln,wid,hh],R=R)],
                        provenance=dict(m_structveg=f'veg_rebuild from {int(s.sum())} LiDAR points labelled vegetation in photos (replaces {oid})')))
    return out
def main():
    op,a,b,key=sys.argv[1:5]; kv=dict(x.split('=',1) for x in sys.argv[5:] if '=' in x)
    ids=[x for x in kv.get('ids','').split(',') if x]
    S=json.load(open(a)); ev=analyze(a,key,ids,int(kv.get('frames',60)))
    rep=[]
    if op=='struct_veg_fix':
        c=D.Ctx(a,key); g_of=lambda x,y:(gz(c,x,y) or 0.)
        TV={}; fv_=os.path.join(os.path.dirname(kv.get('vlm','')),'vlm_topvis.jsonl') if kv.get('vlm') else kv.get('topvis','')
        if fv_ and os.path.exists(fv_):
            for l in open(fv_): r_=json.loads(l); TV[r_['id']]=r_['ans']
        new=[]; drop=set()
        for o in S['objects']:
            R=ev.get(o.get('id'))
            if not R: new.append(o); continue
            fv=R.get('f_veg',0); fs=R.get('f_struct',0); lv=R.get('li_veg',0); ls=R.get('li_struct',0)
            if not any(t in D.cat(o) for t in ('build','wall','fence','house')): rep.append(dict(id=o['id'],act='refused',why='only building/wall/fence')); new.append(o); continue
            if TV.get(o['id'])!='low': rep.append(dict(id=o['id'],act='refused',why=f"photo check (topvis) says {TV.get(o['id'],'(not asked)')}, need low in both views")); new.append(o); continue
            changed=False; parts=[]
            for q,p in zip(R['parts'],o.get('parts') or []):
                hs=[x for x in (q.get('h_ph'),q.get('h_li')) if x is not None]
                if not hs or q.get('h_ph') is None: parts.append(p); continue
                h=max(hs); Hh=q['top_h']

                if not (TV.get(o['id'])=='low' and q.get('n_views',0)>=2): continue_=True
                else: continue_=False
                if not continue_ and h>=1. and q.get('n_up',0)>=300 and (q.get('f_up_struct') or 0)<.1 and Hh-h>=max(2.,.3*Hh):
                    nt=q['g']+max(1.5,h+.3); top,bot=part_top(p)
                    if bot>=nt: changed=True; rep.append(dict(id=o['id'],act='drop_part',k=q['k'],top_h=Hh,h=h)); continue
                    p=json.loads(json.dumps(p)); c0=np.asarray(p['center'],float); R_=D.R_(p)

                    ax=int(np.argmax(np.abs(R_[2,:]))); newh=nt-bot; p['size'][ax]=float(newh/abs(R_[2,ax])); c0[2]=bot+newh/2; p['center']=c0.tolist()
                    changed=True; rep.append(dict(id=o['id'],act='trim',k=q['k'],top_h=Hh,h_ph=q.get('h_ph'),h_li=q.get('h_li'),new_h=round(nt-q['g'],2)))
                parts.append(p)
            if changed:
                if not parts: rep.append(dict(id=o['id'],act='all_parts_dropped')); continue
                o=json.loads(json.dumps(o)); o['parts']=parts
                ztop=max(part_top(p)[0] for p in parts)
                for bx in o.get('boxes') or []:
                    t_,b_=part_top(bx)
                    if t_>ztop: c_=list(bx['center']); R_=D.R_(bx); ax=int(np.argmax(np.abs(R_[2,:]))); nh=max(.2,ztop-b_); bx['size']=list(bx['size']); bx['size'][ax]=float(nh/abs(R_[2,ax])); c_[2]=b_+nh/2; bx['center']=c_
                o.setdefault('provenance',{}) if isinstance(o.get('provenance'),dict) else o.__setitem__('provenance',{'old':o.get('provenance')})
                o['provenance']['m_structveg']='trim: top lowered to photo/LiDAR wall height'
            else: rep.append(dict(id=o['id'],act='none',f_veg=fv,f_struct=fs,li_veg=lv,li_struct=ls))
            new.append(o)
        S['objects']=new; json.dump(S,open(b,'w'))
    for v in ev.values(): v.pop('_veg_pts',None)
    if kv.get('dbg'): json.dump(dict(ev=ev,rep=rep),open(kv['dbg'],'w'),indent=1)
    print(json.dumps(dict(rep=rep,ev={k:{x:y for x,y in v.items() if x!='parts'} for k,v in ev.items()}),default=str))
if __name__=='__main__': main()
