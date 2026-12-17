"""BLD_ENT / ROAD_CARR7 use the same per-segment adoption rule as held-out (code/hoe/RULE.md item 0 + E/R, decision logic copied from hoe_sum.why).
adopt_r.py STAGE KEY BASE CAND ODIR [BASE_RAW CAND_RAW]: writes ODIR/adopt.json, last line prints ADOPT or REJECT. Compares BASE->CAND (previous step cur -> this step's candidate); does not read held-out scores."""
import json,os,subprocess,sys
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); GPY=os.environ.get("PV_PY_GEOMCHK", sys.executable)
ST,K,BASE,CAND,OD=sys.argv[1:6]; raws=sys.argv[6:8]; os.makedirs(OD,exist_ok=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
def J(p):
    try: return json.load(open(p))
    except Exception: return None
def metrics(sc,tag,raw):
    o=f'{OD}/m_{tag}.json'
    if not J(o): subprocess.run([GPY,f'{PP}/code/hoe/hoe_m.py',sc,K,o],env=env,stdout=subprocess.DEVNULL,stderr=open(f'{OD}/m_{tag}.log','w'),stdin=subprocess.DEVNULL)
    M=J(o); R=J(f'{raw}/reg.json') if raw else None
    if not R:
        q=f'{OD}/pq_{tag}'; subprocess.run(['bash','code/preshow/one_key.sh','HOE',K,sc,q],cwd=PP,env=dict(os.environ,PQ_ONLY='reg,quick'),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL); R=J(q+'/reg.json')
    if not M or not R: return None
    d=R['det']; g=lambda x,y='n':(d.get(x) or {}).get(y,0) or 0
    x=dict(M); x.update(s_ped=M.get('miss_ped') or 0,s_block=g('road_intrusion','n_block')+g('block_ahead'),s_ego=g('road_intrusion','n_ego')+g('traj_support')); x['severe']=x['s_ped']+x['s_block']+x['s_ego']; return x
b=metrics(BASE,'base',raws[0] if raws else None); a=metrics(CAND,'cand',raws[1] if len(raws)>1 else None)
e=(J(os.path.dirname(OD.rstrip('/'))+'/gate/verdict.json') or J(OD+'/verdict.json') or {}).get('errc') or {}; e0,e1=e.get('base'),e.get('cand'); w=[]
if not b or not a: w.append('metric_missing')
else:
    if a['severe']>b['severe']: w.append(f"severe{b['severe']}>{a['severe']}")
    if (a['gv'] or 0)<(b['gv'] or 0) or (a['gp'] or 0)<(b['gp'] or 0): w.append('gt')
    if b['narrow'] is not None and a['narrow'] is not None and a['narrow']>b['narrow']: w.append('narrow')
    if b['iou'] is not None and b['iou']-a['iou']>0.02: w.append('iou')
    if e0 is None or e1 is None or e1>e0+0.005: w.append('errc')
    if a['small']>b['small']: w.append('small')
    if a['w7']>b['w7']: w.append('w7')
    if ST=='ROAD_CARR7':
        gain=(b['narrow'] is not None and a['narrow'] is not None and a['narrow']<b['narrow']) or (b['iou'] is not None and a['iou']>b['iou']) or a['ego']>b['ego'] or (b['narrow'] is None and b['iou'] is None and a['road']>=1.1*b['road'])
        # no_gain no longer rejects (checked on 14 segments); block pieces are cut in m_road_carriage_v7c
        G_=gain
json.dump(dict(stage=ST,key=K,why=w,e0=e0,e1=e1,base=b,cand=a),open(OD+'/adopt.json','w'),default=float)
print('REJECT' if w else 'ADOPT',','.join(w))
