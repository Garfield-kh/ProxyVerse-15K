"""fc_step.py D KEY: on final_check FAIL, do not roll back directly; first apply local fixes (final_fix2 snaps to ground/deletes new buildings by id + final_fix3 deletes added road-covering small blocks by position), then gate_r + final_bld. If all pass: replace cur with the fixed result, append FC_FIX PASS to chain.tsv, print PASS; else print FAIL and let the chain roll back."""
import json,os,subprocess,sys
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); CD=PP+'/code/r_v34'; GPY=os.environ.get("PV_PY_GEOMCHK", sys.executable); OPY=os.environ.get("PV_PY_MAIN", sys.executable)
D,K=sys.argv[1:3]; O=D+'/FC_FIX'; os.makedirs(O,exist_ok=True); s=O+'/scene.json'; old=json.load(open(D+'/final_bld/final_bld.json')); seed,cand=old['seed'],old['cand']
base=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMPY_MADVISE_HUGEPAGE='0',OPENCV_FOR_THREADS_NUM='2',R_DEFER='0'); r={}
x=subprocess.run([OPY,CD+'/final_fix2.py',K,seed,cand,s],env=dict(base,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,stdin=subprocess.DEVNULL); r['fix2']=x.stdout.strip()[-300:]
if not os.path.exists(s): print('FAIL fix2 '+x.stderr[-200:].replace('\n',' ')); sys.exit(0)
x=subprocess.run([OPY,CD+'/final_fix3.py',K,seed,s,s+'.f3'],env=dict(base,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,stdin=subprocess.DEVNULL); r['fix3']=x.stdout.strip()[-300:]
if os.path.exists(s+'.f3'): os.replace(s+'.f3',s)
g=O+'/g'; E=dict(ONLY='reg,sky',OWN='reg.w7_thin.n',GUARD='reg.float_parts.n,reg.road_intrusion.n_block,reg.road_intrusion.n_ego,reg.road_intrusion.n_bld,sky.sky_below_horizon.n')
gpu=subprocess.check_output(['python3',CD+'/gpu_pick.py','0','9000']).decode().strip()
subprocess.run([GPY,CD+'/gate_r.py',K,s,cand,g,'--stage','BLD_ENT','--only',E['ONLY'],'--owned',E['OWN'],'--guard',E['GUARD'],'--base_raw','','--noinc',''],env=dict(base,PHYSAI_ERRC_GPU=gpu),stdout=open(g+'.log','w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
try: v=json.load(open(g+'/verdict.json'))['decision']
except Exception as e: v='ERR'
sr=os.path.dirname(os.path.dirname(seed))+'/gate/raw_cand'
q=subprocess.run([GPY,CD+'/final_bld.py',K,seed,s,O+'/final',sr,g+'/raw_cand'],env=dict(base,FINAL_POL='w7rel'),capture_output=True,text=True,stdin=subprocess.DEVNULL); f=q.stdout.strip().split('\n')[-1]
r.update(gate=v,final=f); json.dump(r,open(O+'/res.json','w'),indent=0)
if v=='PASS' and f.startswith('PASS'):
    open(D+'/cur.txt','w').write(s+'\n'); open(D+'/cur_raw.txt','w').write(g+'/raw_cand\n'); open(D+'/chain.tsv','a').write(f'{K}\tFC_FIX\tPASS\t0s\t-\t{s}\n'); print('PASS fc_fix')
else: print(f'FAIL fc_fix gate={v} final={f}')
