
import csv,json,os,subprocess,sys,multiprocessing as mp
PP=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); H=PP+'/../harness_gold_v3/ds/runs'; sys.path.insert(0,PP+'/code/gate9b'); import scene_metrics as SM, metrics2 as M2
MOD=(__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'); sys.path.insert(0,MOD); cwd=os.getcwd(); os.chdir(MOD); import m_thin_bld as T; os.chdir(cwd); sys.path.insert(0,cwd)
import tree_audit as TA, numpy as np
OPY=((__import__("os").environ.get("PV_PY_MAIN") or "python")); from shapely.geometry import LineString
def ego(S,R):
    c=np.array([np.array(f['c2w'])[:3,3] for f in S['frames']])[:,:2]; L=LineString(c); return round(L.intersection(R).length/max(L.length,1e-3),3)
def ms(sc,k,G,V):
    S=json.load(open(sc)); A,r=SM.metrics(S); m=M2.m2(sc,k); os.chdir(MOD); w=len(T.detect(S,dict(key=k))); t=TA.stat(S,V)
    return dict(road=A['road_m2'],iou=SM.iou(r,G) if G is not None else None,narrow=m.get('narrow'),ego=ego(S,r),ent=A['bld_ent'],parts=A['bld_parts'],small=A['bld_small'],w7=w,trees=t['n'],inch=t['inchain'],maxch=t['maxchain'],noev=t['noev'],gv=m.get('gt_veh_cov'),gp=m.get('gt_ped_cov'),nv=m.get('gt_veh'),np_=m.get('gt_ped'),ovh=m.get('ovh_m2'))
def job(t):
    i,(run,k)=t; live=open(f'{H}/{run}/{k}/cur.txt').read().strip(); g=f'{PP}/gold/hfinal/{k}/scene.json'; G=SM.road_poly(json.load(open(g))) if os.path.exists(g) else None
    z=np.load(f'{PP}/a6/pts/{k}.npz'); V=z['X'][z['L']==8].astype(np.float64); L=ms(live,k,G,V); res=dict(run=run,key=k,live=L,live_scene=live,cands={})
    for arm in ('_A10G','_A10F','_A10L'):
        d=f'{H}/{run.replace("_A9",arm)}/{k}'
        if not os.path.exists(d+'/cur.txt'): continue
        s=open(d+'/cur.txt').read().strip(); ch=[l.split('\t') for l in open(d+'/chain.tsv')]
        M=ms(s,k,G,V); e0=e1=None; o=d+'/cmp_errc.json'
        subprocess.run([OPY,PP+'/code/a5/errc_a5.py','--key',k,'--base',live,'--new',s,'--out',o],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str([1,2,5,7][i%4])),cwd=PP)
        try: sc=json.load(open(o))['score']['final_test']; e0,e1=sc['base']['err_c'],sc['new']['err_c']
        except Exception: pass
        why=[]
        if (M['gv'] or 0)<(L['gv'] or 0) or (M['gp'] or 0)<(L['gp'] or 0): why.append('gt')
        if L['narrow'] is not None and M['narrow'] is not None and M['narrow']>L['narrow']: why.append('narrow')
        if L['iou'] is not None and L['iou']-M['iou']>0.02: why.append('iou')
        if e0 is None or e1>e0+0.005: why.append('errc')
        if M['small']>L['small']: why.append('small')
        if M['w7']>L['w7']: why.append('w7')
        res['cands'][arm]=dict(M=M,why=why,e0=e0,e1=e1,scene=s,stages={c[1]:c[2] for c in ch})
    best=None
    for arm in ('_A10G','_A10F','_A10L'):
        c=res['cands'].get(arm)
        if c and not c['why']:
            if best is None or (c['M']['narrow'] or 0)<(res['cands'][best]['M']['narrow'] or 0) or (c['M']['iou'] or 0)>(res['cands'][best]['M']['iou'] or 0)+0.02: best=arm
    res['pick']=best
    return res
if __name__=='__main__':
    T_=[(r['run'],r['key']) for r in csv.DictReader(open(PP+'/code/a9/cmp_a9b.tsv'),delimiter='\t')]
    with mp.Pool(10) as p: R=p.map(job,list(enumerate(T_)),1)
    json.dump(R,open('cmp_final.json','w'),indent=0); from collections import Counter; print(Counter(r['pick'] for r in R))
    for r in R:
        L=r['live']; p=r['pick']; c=r['cands'].get(p) if p else None; M=c['M'] if c else L; e=(round(c['e0'],3),round(c['e1'],3)) if c else ''
        print(r['key'][7:],p or 'KEEP','N',L['narrow'],M['narrow'],'iou',L['iou'],M['iou'],'rd',round(L['road']),round(M['road']),'ego',L['ego'],M['ego'],'ent',L['ent'],M['ent'],'sm',L['small'],M['small'],'w7',L['w7'],M['w7'],'tr',L['trees'],M['trees'],'ch',L['inch'],M['inch'],e,'' if c else {a:x['why'] for a,x in r['cands'].items()})
