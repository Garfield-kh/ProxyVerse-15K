#!/usr/bin/env python3
"""Local CPU-only sweep, development checks, visual review artifacts."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,time,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import m_ground_rebuild_b as M
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
DEV=['nuscenes_scene-0031','nuscenes_scene-0284','nuscenes_scene-0405','nuscenes_scene-0456','nuscenes_scene-0919']

def detect_key(key):
    scene=json.load(open(ROOT/'data'/key/'scene.json'));mp=ROOT/'maps'/'gt_footprints_nullfixed'/f'{key}.json'
    mapping=json.load(open(mp)) if mp.exists() else {}
    skip=not mapping.get('regions',{}).get('drivable_area')
    hits=[] if skip else M.detect(scene,mapping)
    return dict(key=key,n_hits=len(hits),hits=hits,skipped=skip)

def build_key(args):
    key,outroot,checks=args;out=Path(outroot)/key
    if (out/'scene.json').exists():
        return json.load(open(out/(M.MODULE+'_log.json')))
    before,mapping,region,field=M.load_inputs(ROOT/'data'/key/'scene.json',key,ROOT/'staging')
    t=time.time();hits=[] if field is None else M.detect(before,mapping,field,region)
    if field is None:new,log=before,dict(changes=[],skipped='Waymo / no polygonal road map')
    else:new,log=M.rebuild(before,mapping,field,region)
    after=[] if field is None else M.detect(new,mapping,field,region)
    log.update(key=key,module=M.MODULE,frozen=key in (ROOT/'keys16.txt').read_text().split(),detect_before=len(hits),detect_after=len(after),hits_after=after)
    if checks and field is not None:
        log['selfcheck']=dict(base=M.selfcheck(before,mapping,field,region),ours=M.selfcheck(new,mapping,field,region))
    log['seconds']=round(time.time()-t,3);out.mkdir(parents=True,exist_ok=True)
    with (out/'scene.json').open('x') as f:json.dump(new,f,separators=(',',':'),allow_nan=False)
    with (out/(M.MODULE+'_log.json')).open('x') as f:json.dump(log,f,indent=1,allow_nan=False)
    return log

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['detect','dev','all']);ap.add_argument('--jobs',type=int,default=8);ap.add_argument('--outroot',default=str(HERE/'out'));ap.add_argument('--keys',nargs='*');a=ap.parse_args()
    keys=sorted(p.parent.name for p in (ROOT/'data').glob('*/scene.json'))
    if a.phase=='dev':keys=a.keys or DEV
    if a.phase=='detect':
        rows=[]
        with ProcessPoolExecutor(max_workers=min(a.jobs,16)) as pool:
            futures={pool.submit(detect_key,k):k for k in keys}
            for fut in as_completed(futures):
                row=fut.result();rows.append(row);print(json.dumps(dict(key=row['key'],n_hits=row['n_hits'])),flush=True)
        rows.sort(key=lambda r:r['key']);path=HERE/'sweep.jsonl'
        if path.exists():path.rename(path.with_name(path.name+'.'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'.bak'))
        with path.open('w') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        summary=dict(keys=len(rows),scenes_hit=sum(r['n_hits']>0 for r in rows),total_hits=sum(r['n_hits'] for r in rows),skipped=sum(r['skipped'] for r in rows))
        target=HERE/'sweep_summary.json'
        if target.exists():target.rename(target.with_name(target.name+'.'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'.bak'))
        target.write_text(json.dumps(summary,indent=2));print(summary,flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(a.jobs,16)) as pool:
            futures={pool.submit(build_key,(k,a.outroot,k in DEV)):k for k in keys}
            for fut in as_completed(futures):
                key=futures[fut]
                try:
                    log=fut.result();print(json.dumps(dict(key=key,before=log['detect_before'],after=log['detect_after'],seconds=log['seconds'],checks=log.get('selfcheck',{}).get('ours',{}).get('counts'))),flush=True)
                except Exception as e:print(json.dumps(dict(key=key,error=str(e),trace=traceback.format_exc())),flush=True)
if __name__=='__main__':main()
