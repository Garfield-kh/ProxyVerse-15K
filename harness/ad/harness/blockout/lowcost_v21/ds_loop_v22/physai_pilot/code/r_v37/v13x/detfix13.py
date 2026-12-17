#!/usr/bin/env python3
"""detfix13.py KEY IN OUT REC [GPU] (whatever can be a fixed step is made a fixed step): deterministic fix steps before the DeepSeek repair, no API calls.
Narrow Qwen question answers (vlm_struct / vlm_topvis / vlm_roadveg / vlm.jsonl in REC; asked now if missing, same command as dd_agent) decide which objects change; tools are the same as dd_tool's m_v37 / m_structveg (called read-only, unchanged).
Order: 1 tree_upright (slanted trunks reported by trunk_tilt) -> 2 struct_phantom_clear (both views answered vehicle and a dynamic vehicle track passes through) -> 3 wall_trim (topvis low in two views; m_structveg directly outputs the trimmed scene;
fixes the v13g bug: m_structveg never wrote the plan file, so wall_trim in dd never took effect) -> 4 road_veg_clear (road vegetation blocks answered pole/nothing/sign).
Each step: if the tool fails or writes nothing the previous step's result is used. Report written to detfix_rep.json next to OUT."""
import json,os,subprocess,sys,shutil
K,IN,OUT,REC=sys.argv[1:5]; GPU=sys.argv[5] if len(sys.argv)>5 else '0'
P=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); N8=P+'/code/r_v37/v13'
G=os.environ.get("PV_PY_GEOMCHK", sys.executable)
ENV=dict(os.environ,NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',DD82_REC=REC)
D=os.path.dirname(os.path.abspath(OUT)); os.makedirs(D,exist_ok=True); os.makedirs(REC,exist_ok=True)
PTS=f'{P}/_staging/{K}/materials/points.npz'
def run(x,t=1500,env=ENV):
    try: r=subprocess.run(x,capture_output=True,text=True,timeout=t,env=env,errors='replace'); return r.returncode,r.stdout,r.stderr
    except subprocess.TimeoutExpired: return 124,'','timeout'
def jl(f): return [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []
def ask(sc,fn,ids,q):
    f=REC+'/'+fn
    if not os.path.exists(f) and ids:
        run([G,'-W','ignore',N8+'/vlm_tree.py',sc,K,f+'.tmp','--ids',','.join(ids),'--q',q],1500)
        if os.path.exists(f+'.tmp'): os.replace(f+'.tmp',f)
    return jl(f)
def det(sc,only):
    rc,so,se=run([G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only',only],600)
    try: return json.loads(so.strip().split('\n')[-1])[only]
    except Exception: return {}
rep=dict(key=K,steps=[]); cur=D+'/s0.json'; shutil.copy(IN,cur)
def m_v37(op,ids,n):
    global cur
    o=f'{D}/s{n}_{op}.json'
    if not ids: rep['steps'].append(dict(op=op,ids=[],act='none')); return
    rc,so,se=run([G,'-W','ignore',N8+'/m_v37.py',op,cur,o,K,'points='+PTS,'vlm='+REC+'/vlm.jsonl','ids='+','.join(ids)],900)
    ok=rc==0 and os.path.exists(o); rep['steps'].append(dict(op=op,ids=ids,rc=rc,act='applied' if ok else 'fail',log=(so+se)[-1500:]))
    if ok: cur=o
# 1 slanted trunks
tt=sorted({i['id'] for i in det(cur,'t').get('items',[])}); m_v37('tree_upright',tt,1)
# 2 fake panels (vehicles): ask struct on the structure candidates first
cand=det(cur,'k'); ask(cur,'vlm_struct.jsonl',cand.get('struct') or [],'struct')
S0={o.get('id'):str(o.get('category','')).lower() for o in json.load(open(cur))['objects']}
ph=[a['id'] for a in jl(REC+'/vlm_struct.jsonl') if a.get('ans')=='vehicle' and a['id'] in S0 and not any(t in S0[a['id']] for t in('bridge','canopy','deck','girder','beam','roof','tunnel','gantry'))]
m_v37('struct_phantom_clear',ph,2)
# 3 wall trimming: topvis (needs the struct/vegetation candidates of reproj_start.json)
ft=REC+'/vlm_topvis.jsonl'
if not os.path.exists(ft):
    run([G,'-W','ignore',N8+'/reproj.py',cur,K,'--frames','40','--out',REC+'/reproj_start.json'],1200,dict(ENV,HG_TORCH_GPUS=str(GPU),CUDA_VISIBLE_DEVICES=str(GPU)))
    rj=json.load(open(REC+'/reproj_start.json')) if os.path.exists(REC+'/reproj_start.json') else {}
    S0c={o.get('id'):str(o.get('category','')).lower() for o in json.load(open(cur))['objects']}
    ids=[] if rj.get('low_conf') else [i['id'] for i in rj.get('items',[]) if i['grp']=='struct' and i['photo'] in('vegetation','sky') and any(t in S0c.get(i['id'],'') for t in('build','wall','fence','house'))][:20]
    ask(cur,'vlm_topvis.jsonl',ids,'topvis')
low=[a['id'] for a in jl(ft) if a.get('ans')=='low']
if low:
    o=D+'/s3_wall_trim.json'
    rc,so,se=run([G,'-W','ignore',N8+'/m_structveg.py','struct_veg_fix',cur,o,K,'ids='+','.join(low),'topvis='+ft,'dbg='+D+'/wall_trim_dbg.json'],1500,dict(ENV,HG_TORCH_GPUS=str(GPU),CUDA_VISIBLE_DEVICES=str(GPU)))
    try: r_=json.loads(so.strip().split('\n')[-1]).get('rep',[])
    except Exception: r_=[]
    ok=rc==0 and os.path.exists(o); rep['steps'].append(dict(op='wall_trim',ids=low,rc=rc,act='applied' if ok else 'fail',rep=r_,log=se[-800:]))
    if ok: cur=o
else: rep['steps'].append(dict(op='wall_trim',ids=[],act='none'))
# 4 road vegetation blocks -> delete / pole / sign (without cached answers ask roadveg now with the same candidates as dd_agent)
if not os.path.exists(REC+'/vlm_roadveg.jsonl'):
    ask(cur,'vlm_roadveg.jsonl',[i['id'] for i in det(cur,'r').get('items',[])][:60],'roadveg')
rv=[a['id'] for a in jl(REC+'/vlm_roadveg.jsonl') if a.get('ans') in('pole','nothing','sign')]
m_v37('road_veg_clear',rv,4)
# 5 patterns on walls / tunnel linings turned into trees (vlm_wall answered wall_pattern/wall_plants; the tool re-checks the answer itself)
if not os.path.exists(REC+'/vlm_wall.jsonl'):
    ids=[i['id'] for i in det(cur,'h').get('items',[])][:80]
    try: sup=[i['id'] for i in json.load(open(REC+'/reproj_start.json'))['items'] if i['grp']=='veg' and i['photo'] in('wall','building','road','fence')][:60]
    except Exception: sup=[]
    ids=list(dict.fromkeys(ids+sup))[:120]
    if ids:
        run([G,'-W','ignore',N8+'/vlm_tree.py',cur,K,REC+'/vlm_wall.jsonl.tmp','--ids',','.join(ids),'--q','wall','--support',','.join(sup)],1500)
        if os.path.exists(REC+'/vlm_wall.jsonl.tmp'): os.replace(REC+'/vlm_wall.jsonl.tmp',REC+'/vlm_wall.jsonl')
wp=[a['id'] for a in jl(REC+'/vlm_wall.jsonl') if a.get('ans') in('wall_pattern','wall_plants')]
# v2 validation (n67685e89 night scene): Qwen also answered street lamps as wall patterns and 20 trees were deleted in one night segment -> only vegetation classes are deleted; night scenes (lighting=night in KEYS) get no photo-based deletions
VEGC=('tree','shrub','hedge','bush','vegetation','plant')
NIGHT=False
for kf in (P+'/r_v37/batch400/KEYS.txt',P+'/r_v37/b1500/KEYS.txt'):
    try:
        for l in open(kf):
            x=l.split()
            if x and x[0]==K and len(x)>2 and x[2]=='night': NIGHT=True
    except Exception: pass
rep['night']=NIGHT
S5={o.get('id'):str(o.get('category','')).lower() for o in json.load(open(cur))['objects']}
if NIGHT: rep['steps'].append(dict(op='tree_wall_delete',ids=[],act='skip_night'))
else: m_v37('tree_wall_delete',[i for i in wp if i in S5 and any(t in S5[i] for t in VEGC)],5)
# ---- v2 (first visual check of 50 segments: wrong tree species 11, trees placed where there are none 11, fake tall walls 11 -> fix directly after the Qwen decision)
# 6 tree species: vlm.jsonl (Qwen "what is this tree in the photo") answered bare/bare_narrow/conifer/tall_pine/palm and differs from the current shape -> matching template (the tool re-checks the answer; no bare-tree template when the whole segment is leafy)
if not os.path.exists(REC+'/vlm.jsonl'):
    run([G,'-W','ignore',N8+'/vlm_tree.py',cur,K,REC+'/vlm.jsonl.tmp','--max','80','--dist','40'],1800)
    if os.path.exists(REC+'/vlm.jsonl.tmp'): os.replace(REC+'/vlm.jsonl.tmp',REC+'/vlm.jsonl')
if not os.path.exists(REC+'/vlm_frames.json'):
    run([G,'-W','ignore',N8+'/vlm_tree.py',cur,K,'/dev/null','--max','0','--frames',REC+'/vlm_frames.json'],900)
VA={a['id']:a.get('ans') for a in jl(REC+'/vlm.jsonl')}
def shape(o):
    sh={p.get('shape') for p in o.get('parts',[])}; return 'bare' if 'ell' not in sh and 'cone' not in sh else 'conifer' if 'cone' in sh else 'leafy'
S6={o.get('id'):o for o in json.load(open(cur))['objects'] if 'tree' in str(o.get('category','')).lower()}
for op,ans in (('tree_bare',('bare','bare_narrow')),('tree_pine',('tall_pine',)),('tree_palm',('palm',)),('tree_conifer',('conifer',))):
    ids=[] if NIGHT else [i for i,a in VA.items() if a in ans and i in S6 and shape(S6[i])!=('bare' if op=='tree_bare' else 'conifer' if op=='tree_conifer' else 'x')][:40]
    if ids:
        b=json.load(open(cur)); m_v37(op,ids,6)
        if op=='tree_conifer' and rep['steps'][-1]['act']=='applied':
            # the conifer template must not shrink a tree below half its original width (same as the dd gate); shrunk ones fall back to the original
            a_={o.get('id'):o for o in b['objects']}; c_=json.load(open(cur)); bad=[]
            for o in c_['objects']:
                i=o.get('id')
                if i in ids and i in a_:
                    try:
                        w0=max(a_[i]['boxes'][0]['size'][:2]); w1=max(o['boxes'][0]['size'][:2])
                        if w1<.5*w0: bad.append(i)
                    except Exception: pass
            if bad:
                c_['objects']=[a_[o.get('id')] if o.get('id') in bad else o for o in c_['objects']]; json.dump(c_,open(cur,'w')); rep['steps'][-1]['reverted_shrink']=bad
    else: rep['steps'].append(dict(op=op,ids=[],act='none'))
# 7 trees placed where there are none: Qwen answered not_tree and few LiDAR points (< 40) inside the crown box -> delete (those with LiDAR support are left for DeepSeek to judge as pole/sign/wall)
import numpy as np
PT=np.load(PTS)['P'] if os.path.exists(PTS) else None
c7=json.load(open(cur)); dele=[]
for o in c7['objects']:
    i=o.get('id')
    if NIGHT or VA.get(i)!='not_tree' or 'tree' not in str(o.get('category','')).lower() or PT is None: continue
    try:
        bx=o['boxes'][0]; c=np.asarray(bx['center'],float); s=np.asarray(bx['size'],float)/2
        n=int((np.abs(PT[:,:3]-c)<s).all(1).sum())
    except Exception: continue
    if n<40: dele.append((i,n))
if dele:
    ids_=[i for i,_ in dele]; c7['objects']=[o for o in c7['objects'] if o.get('id') not in ids_]
    o7=D+'/s7_not_tree_delete.json'; json.dump(c7,open(o7,'w')); cur=o7
    rep['steps'].append(dict(op='not_tree_delete',ids=ids_,act='applied',lidar_pts=dict(dele)))
else: rep['steps'].append(dict(op='not_tree_delete',ids=[],act='none'))
shutil.copy(cur,OUT); rep['out']=OUT; json.dump(rep,open(D+'/detfix_rep.json','w'),indent=1)
print('DETFIX',K,[(s['op'],len(s.get('ids',[])),s['act']) for s in rep['steps']])
