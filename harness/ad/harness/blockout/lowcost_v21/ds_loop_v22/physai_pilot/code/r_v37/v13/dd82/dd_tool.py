

import json,os,re,shlex,shutil,subprocess,tempfile,time
from concurrent.futures import ThreadPoolExecutor as E
P=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); C=P+'/code/r_v34'
G=((__import__("os").environ.get("PV_PY_GEOMCHK") or "python")); O=((__import__("os").environ.get("PV_PY_MAIN") or "python"))
ENV=dict(os.environ,NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',OPENCV_FOR_THREADS_NUM='2',CUDA_VISIBLE_DEVICES='')
N8=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/v13')
NEWOPS=('house_roof','road_clear','to_billboard','far_terrain','tree_pine','tree_palm','tree_bare','tree_conifer','tree_to_sign','tree_wall_delete','tree_reattach','crown_unbury','ego_clear','terrain_spike','branch_clean','tree_connect','road_veg_clear','dup_resolve','tree_upright','struct_phantom_clear','wall_trim')
ENVRE=re.compile(r'^(RE9|RL7|FD|GP|LI7|LC|VC|TF)_[A-Z0-9_]+=-?[0-9.]+$')
def sh(cmd,timeout=900,env=None,cwd=P):
    try:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout,stdin=subprocess.DEVNULL,env=env or ENV,errors='replace',cwd=cwd); return r.returncode,r.stdout,r.stderr
    except subprocess.TimeoutExpired: return 124,'','timeout'
def ap(work,p):
    if p.startswith('/') or '..' in p or not re.match(r'^[\w./-]+$',p): raise ValueError('path must be a plain relative path inside the work dir: '+p)
    return os.path.join(work,p)
def own(p):
    subprocess.run(['chown','-R','65534:65534',p],capture_output=True)
def mosaic(key):
    import glob
    L=sorted(glob.glob(f"{P}/r_v34/d7[0-9]/lane/{key[7:12]}*/*/mosaic.npz"),key=os.path.getmtime)
    return L[-1] if L else '/nonexistent'
def newmod(work,key,name,a,o,kv):
    a0=a; a=ap(work,a); o=ap(work,o); rec=os.environ.get('DD82_REC','')
    x=[G,'-W','ignore',N8+'/m_v37.py',name,a,o+'.tmp',key,'points='+work+'/points.npz']+(['vlm='+rec+'/vlm.jsonl'] if rec else [])
    if kv.get('ids'): x.append('ids='+kv['ids'])
    if kv.get('at'): x.append('at='+kv['at'])
    if kv.get('R'): x.append('R='+kv['R'])
    rc,so,se=sh(x,900); t=(so+se)[-1800:]
    if rc==0 and os.path.exists(o+'.tmp'):
        try:
            A={q.get('id'):json.dumps(q,sort_keys=True) for q in json.load(open(a))['objects'] if not q.get('poly')}
            B={q.get('id'):json.dumps(q,sort_keys=True) for q in json.load(open(o+'.tmp'))['objects'] if not q.get('poly')}
            ch={i:B.get(i) for i in set(A)|set(B) if A.get(i)!=B.get(i)}
            if rec and name!='terrain_spike':
                with open(rec+'/toolx.jsonl','a') as f: f.write(json.dumps(dict(t=time.time(),op=name,ch=ch))+'\n')
        except Exception as e: t+=f'\n(change record failed: {e})'
        shutil.move(o+'.tmp',o); own(o); return f'{name} ok -> {os.path.relpath(o,work)}\n{t}'
    if os.path.exists(o+'.tmp'): os.remove(o+'.tmp')
    return f'{name} FAILED rc={rc} (no output written; input unchanged)\n{t}'
def mod(work,key,name,a,o,envs,base=None):
    a=ap(work,a); o=ap(work,o); env=dict(ENV); d=tempfile.mkdtemp(prefix='m_',dir=work)
    for e in envs: k,v=e.split('=',1); env[k]=v
    M={'road_edge':[G,'-W','ignore',C+'/d69/m_road_edge69.py','--key',key,'--in',a,'--out',d],
       'road_line':[G,'-W','ignore',C+'/d72/m_road_line72.py','--key',key,'--in',a,'--out',d],
       'far_drop':[G,'-W','ignore',C+'/d71/m_far_drop71.py','--key',key,'--in',a,'--out',d],
       'ghost_pole':[G,'-W','ignore',C+'/d72/m_ghost_pole72.py',a,d+'/scene.json',key],
       'lane_infer':[G,'-W','ignore',C+'/d72/m_lane_infer72.py','--key',key,'--in',a,'--base',ap(work,base) if base else a,'--out',d],
       'veg_clear':[G,'-W','ignore',C+'/d73/m_veg_clear73.py','--key',key,'--in',a,'--out',d],
       'lane_clean':[G,'-W','ignore',C+'/d73/m_lane_clean73.py','--key',key,'--in',a,'--mosaic',mosaic(key),'--out',d],
       'finish_tail':['bash',C+'/tail/finish_tail.sh',key,a,d],
       'tree_split':[G,'-W','ignore',C+'/d78b/m_tree78b.py','split',a,d+'/scene.json',work],
       'tree_trunk':[G,'-W','ignore',C+'/d78b/m_tree78b.py','trunk',a,d+'/scene.json',work]}
    rc,so,se=sh(M[name],1500,env); t=(so+se)[-1800:]; f=d+'/scene.json'
    if rc==0 and os.path.exists(f):
        shutil.move(f,o); own(o); r=f'{name} ok -> {os.path.relpath(o,work)}\n{t}'
    else: r=f'{name} FAILED rc={rc} (no output written; input unchanged)\n{t}'
    shutil.rmtree(d,ignore_errors=True); return r
def jl(f):
    return [json.loads(l) for l in open(f) if l.strip().startswith('{')] if os.path.exists(f) else []
ROOF_CUT=float(os.environ.get('ROOF_CUT','2.5'))
def roofcut(src,dst):

    import numpy as np
    S=json.load(open(src)); n=0
    for o in S.get('objects',[]):
        c=str(o.get('category','')).lower()
        if o.get('poly') or not any(t in c for t in ('tree','palm','pine','conifer','bare','cypress')): continue
        P=o.get('parts') or []; tr=[p for p in P if p.get('role')=='trunk' and 'center' in p]
        if not tr: continue
        zb=lambda p:float(p['center'][2])-float((np.abs(np.asarray(p.get('R',[[1,0,0],[0,1,0],[0,0,1]]),float))@(np.asarray(p['size'],float)/2))[2])
        foot=min(zb(p) for p in tr)
        keep=[]
        for p in P:
            if p.get('role')=='trunk' or 'center' not in p or 'size' not in p: keep.append(p); continue
            lo=zb(p)
            if lo-foot>=ROOF_CUT: n+=1; continue
            if p.get('shape')=='cyl' and p.get('role')=='branch':
                R_=np.asarray(p.get('R',[[1,0,0],[0,1,0],[0,0,1]]),float); ax=R_[:,int(p.get('axis',2))]; L_=float(p['size'][int(p.get('axis',2))]); c_=np.asarray(p['center'],float)
                e0,e1=c_-ax*L_/2,c_+ax*L_/2
                if e0[2]>e1[2]: e0,e1=e1,e0
                zc=foot+ROOF_CUT
                if e1[2]>zc and e1[2]-e0[2]>1e-3:
                    t=(zc-e0[2])/(e1[2]-e0[2]); e1=e0+(e1-e0)*t; q=dict(p); nl=float(np.linalg.norm(e1-e0))
                    if nl<.05: n+=1; continue
                    sz=list(q['size']); sz[int(p.get('axis',2))]=nl; q['size']=sz; q['center']=((e0+e1)/2).tolist(); keep.append(q); n+=1; continue
            keep.append(p)
        if len(keep)!=len(P):
            o['parts']=keep; lo_=[];hi_=[]
            for p in keep:
                e_=np.abs(np.asarray(p.get('R',[[1,0,0],[0,1,0],[0,0,1]]),float))@(np.asarray(p['size'],float)/2); c_=np.asarray(p['center'],float); lo_.append(c_-e_); hi_.append(c_+e_)
            lo_=np.min(lo_,0); hi_=np.max(hi_,0)
            o['boxes']=[dict(frame=-1,center=((lo_+hi_)/2).tolist(),size=(hi_-lo_).tolist(),R=[[1,0,0],[0,1,0],[0,0,1]])]
    json.dump(S,open(dst,'w')); return n
def det(work,key,name,a):

    s=ap(work,a); d=tempfile.mkdtemp(prefix='d_',dir=os.environ.get('PV_LOCAL_DIR') or None); j=d+'/o.jsonl'
    if name in('hit','severe') and ROOF_CUT>0:
        try: roofcut(s,d+'/roofcut.json'); s=d+'/roofcut.json'
        except Exception: pass
    tag=f'x:{key}:{s}'
    try:
        if name=='edge': rc,so,se=sh([G,'-W','ignore',C+'/d69/det_edge.py',j,tag]); R=jl(j)
        elif name=='gap': rc,so,se=sh([G,'-W','ignore',C+'/d69/det_gap.py',j,tag],cwd=C+'/d69'); R=jl(j)
        elif name=='far': rc,so,se=sh([G,'-W','ignore',C+'/d69/det_far.py',j,tag],cwd=C+'/d69'); R=jl(j)
        elif name=='hit': rc,so,se=sh([G,'-W','ignore',C+'/d72/det_hit.py',j,tag]); R=jl(j)
        elif name=='severe': rc,so,se=sh([O,C+'/severe.py',s,key]); R=[json.loads(so.strip().split('\n')[-1])] if rc==0 and so.strip() else []
        elif name=='cont': rc,so,se=sh([G,C+'/d74/cont1.py',s]); R=[json.loads(so.strip().split('\n')[-1])] if rc==0 and so.strip() else []
        elif name=='new': rc,so,se=sh([G,'-W','ignore',N8+'/det_v37.py',s,key],env=dict(ENV,DD82_REC=os.environ.get('DD82_REC',''))); R=[json.loads(so.strip().split('\n')[-1])] if rc==0 and so.strip() else []
        else: return dict(err='unknown')
        if not R: return dict(err=(so+se)[-300:])
        return R[-1]
    finally: shutil.rmtree(d,ignore_errors=True)
def slim(n,r):
    if n=='hit':
        c=lambda d,m=30:{k:(v.get('cat'),v.get('at') or v.get('n'),v.get('m')) for k,v in list(d.items())[:m]} if isinstance(d,dict) else d
        return dict(thin_veh=r.get('thin_veh'),other_veh=r.get('other_veh'),n_ego=r.get('n_ego'),n_road=r.get('n_road'),veh=c(r.get('veh',{}),15),road=c(r.get('road',{})),ego=c(r.get('ego',{}),10))
    if n=='edge': return {k:r.get(k) for k in('bump','bump_m','deep','wjump','teeth','tooth95','wmed','wp90','m2','top') if k in r}
    if n=='severe': return r
    if n=='new':
        c=r.get('counts',{}); it=lambda k,m=8:[{x:y for x,y in i.items() if x in('id','kind','v','bld','frac','cat','f0','f1','m','at','res','area','dist')} for i in (r.get(k) or {}).get('items',[])[:m]]
        return dict(counts=c,ids=dict(tree=sorted({i['id'] for i in (r.get('a') or {}).get('items',[]) if i.get('hi')}),bury=sorted({i['id'] for i in (r.get('b') or {}).get('items',[])}),ego=sorted({i['id'] for i in (r.get('c') or {}).get('items',[])})),cam=(r.get('d') or {}),roof=(r.get('f') or {}),tree=it('a'),bury=it('b'),ego=it('c'),spike=it('e'),floating_shrubs=[{x:y for x,y in i.items()} for i in (r.get('g') or {}).get('items',[])[:8]],far_missing={k:(r.get('i') or {}).get(k) for k in ('n','frames')},wall_tree_candidates=(r.get('h') or {}).get('n'),photo_pending={k:(r.get('j') or {}).get(k) for k in ('conifer_pending','winter_green','pine_pending')})
    return {k:v for k,v in r.items() if k not in('tag','key')}
def pair(work,key,name,a,b):
    a=ap(work,a); b=ap(work,b); f={'chkz':'chk_z.py','chkpath':'chk_path.py'}[name]
    rc,so,se=sh([G,'-W','ignore',C+'/d69/'+f,key,a,b]); return (so.strip().split('\n') or [''])[-1][:900] if rc==0 else 'FAILED '+(so+se)[-300:]
def detect(work,key,a,start='scene_start.json'):
    with E(7) as ex:
        F={n:ex.submit(det,work,key,n,a) for n in('edge','gap','far','hit','severe','cont','new')}
        F['chkpath']=ex.submit(pair,work,key,'chkpath',start,a); F['chkz']=ex.submit(pair,work,key,'chkz',start,a)
        return {n:(slim(n,f.result()) if n not in('chkpath','chkz') else f.result()) for n,f in F.items()}
USAGE="""tool commands (run outside the sandbox on files in the work dir; a.json/b.json are relative paths; add NAME=value to tune a module's env parameter):
 road_edge a.json b.json     whole-fit left/right road edges (smooths bumps, width jumps)
 road_line a.json b.json     extend the road to the outer painted lines where road is missing (RL7_SB=.6 RL7_FB=.5 widen fence spacing)
 far_drop a.json b.json      lower far terrain plateaus where raw lidar proves they are too high
 ghost_pole a.json b.json    remove poles a vehicle drives through and the photos do not show
 lane_infer a.json b.json [base=c.json]  add the opposite edge line from road width (base = road before road_line)
 veg_clear a.json b.json     trim/remove vegetation that vehicles pass through where lidar saw nothing (rerun it after any road or terrain change, before finishing)
 lane_clean a.json b.json    remove old unverified lane lines the photos clearly do not show
 tree_split a.json b.json    split an oversized crown (one ellipsoid covering a row of trees) into one tree per LiDAR cluster, new crowns stay inside the old one; skips bare trees and trees with branches (TF_W=9 min crown width, TF_CELL=5.5 target crown width)
 tree_trunk a.json b.json    put every trunk under its crown centre, foot on the LiDAR ground, top at the crown base
 finish_tail a.json b.json   person front tape + sealed car windows (the harness also runs this at the end)
 --- R_v37 tools (trees and ground; ids from the new checks or the photo answers; at most 40 trees per call) ---
 tree_bare a.json b.json ids=t1,t2      bare (leafless) trees -> branch template (trunk + angled branches, no crown); only ids the photo check answered "bare"
 tree_conifer a.json b.json ids=t1,t2   conifers -> thin trunk + cone crown; only ids the photo check answered "conifer"
 tree_pine a.json b.json ids=t1,t2     tall pines (long bare trunk, foliage only at the top) -> crown moved to the top 38% and narrowed; only ids the photo check answered tall_pine
 tree_palm a.json b.json ids=t1,t2     palms -> slender trunk + small crown at the top; only ids the photo check answered palm
 tree_to_sign a.json b.json ids=t1     a "tree" the photo check answered not_tree (often a road sign drawn as a lollipop tree) -> pole + 0.9 m board; only those ids
 far_terrain a.json b.json [R=600]   distant hills/mountains the photos show above the horizon but the model lacks (new check far_missing): adds a coarse far ridge of terrain triangles R metres away along the photo sky-line, only in directions where the existing terrain does not reach the sky-line
 house_roof a.json b.json ids=b1,b2   add a pitched (gable) roof on buildings the photo check answered gable
 to_billboard a.json b.json ids=x1     a solid block the photo check answered billboard -> sign board on two posts
 road_clear a.json b.json ids=x1       delete objects standing on/next to the road where the photo check answered clear (nothing stands there)
 tree_wall_delete a.json b.json ids=t1,t2  delete "trees/bushes" the photo check answered wall_pattern (a stain/pattern on a wall or tunnel lining modelled as a plant); only those ids
 tree_reattach a.json b.json [ids=..]   floating trunk feet onto the ground, crowns joined to their trunk, missing trunk added (new check "tree")
 branch_clean a.json b.json [ids=..]   tree check items branch_float (branch pieces not connected to the trunk, e.g. left after cutting a limb) are removed; bare_leafy_dup (a bare and a leafy tree on the same spot) keeps the one the photo check supports
 crown_unbury a.json b.json [ids=..]    crowns inside buildings: small move (<=0.5 m) / shrink (<=25%) if that clears them; otherwise reports and leaves them to you
 ego_clear a.json b.json [ids=..]       thin poles/trunks standing where our car drove (new check "ego"): moved onto a nearby LiDAR column outside the driven path, else deleted
 tree_connect a.json b.json [ids=..]   crowns not touching their trunk (new check crown_gap, gap > 0.1 m): trunk top raised into the crown (crown may shift <=0.5 m); never a slanted branch
 tree_upright a.json b.json [ids=..]   slanted trunks (new check trunk_tilt): trunk made vertical again (entry trunk restored when it was vertical), slanted joining branches on leafy trees removed, crown joined
 road_veg_clear a.json b.json ids=x1   plant blocks on the road (new check road_veg) the photo check answered pole or nothing: deleted, or turned into a pole when no pole is modelled there; only those ids
 struct_phantom_clear a.json b.json ids=x1   solid blocks the photo check shows as a vehicle in two views and a moving-car track passes through: deleted; only those ids
 wall_trim a.json b.json ids=x1   buildings/walls modelled too tall where the photos show a low wall with trees or sky above it (checked in two views): top lowered to the photo wall height (precomputed plan only)
 dup_resolve a.json b.json ids=t1     a branch-template tree with a green crown on the same spot: decided per tree by the green crown's own photo answer (leafy/conifer: the branch tree is removed; bare: the green crown is removed; unclear: left for you)
 terrain_spike a.json b.json [at=x,y;x,y]  ground spikes / small holes (new check "spike"): re-height the spiky ground pieces from the LiDAR ground locally, patch small holes
 new a.json                  the R_v37 checks only (tree, bury, ego, cam, spike, roof; floating_shrubs is advisory)
 detect a.json               all detectors, compared with the fixed start scene_start.json
 edge|gap|far|hit|severe|cont a.json   one detector
 chkpath a.json b.json       road height change along the driven path; chkz a.json b.json  road change acceptance"""
def run(key,work,line):
    t=shlex.split(line)
    if not t: return USAGE
    c=t[0]; envs=[x for x in t[1:] if ENVRE.match(x)]; base=[x[5:] for x in t[1:] if x.startswith('base=')]; kv=dict(x.split('=',1) for x in t[1:] if x.startswith(('ids=','at=','R=')))
    ar=[x for x in t[1:] if not ENVRE.match(x) and not x.startswith(('base=','ids=','at=','R='))]
    try:
        if c in NEWOPS:
            if len(ar)!=2: return USAGE
            if kv.get('ids') and not re.match(r'^[\w.,-]+$',kv['ids']): return 'bad ids'
            if kv.get('at') and not re.match(r'^[-0-9.,;]+$',kv['at']): return 'bad at'
            if kv.get('R') and not re.match(r'^[0-9.]+$',kv['R']): return 'bad R'
            return newmod(work,key,c,ar[0],ar[1],kv)
        if c in('road_edge','road_line','far_drop','ghost_pole','lane_infer','veg_clear','lane_clean','finish_tail','tree_split','tree_trunk'):
            if len(ar)!=2: return USAGE
            return mod(work,key,c,ar[0],ar[1],envs,base[0] if base else None)
        if c=='detect': return json.dumps(detect(work,key,ar[0]),ensure_ascii=False,default=str)[:6000]
        if c in('edge','gap','far','hit','severe','cont','new'): return json.dumps(slim(c,det(work,key,c,ar[0])),ensure_ascii=False,default=str)[:5000]
        if c in('chkz','chkpath'): return pair(work,key,c,ar[0],ar[1])
    except Exception as e: return f'error: {type(e).__name__}: {e}'
    return USAGE
