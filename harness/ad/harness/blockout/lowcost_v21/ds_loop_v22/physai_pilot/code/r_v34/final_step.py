"""final_step.py D KEY check|rollback: check runs final_bld (seed = line before WALL_FILL, candidate = current cur); rollback truncates chain to before WALL_FILL (backup chain.tsv.defer_fail)."""
import os,subprocess,sys,time
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); GPY=os.environ.get("PV_PY_GEOMCHK", sys.executable)
D,K,M=sys.argv[1:4]; L=[l for l in open(D+"/chain.tsv").read().split("\n") if l.strip()]; R=[l.split("\t") for l in L]; I=[i for i,r in enumerate(R) if r[1]=="WALL_FILL"]; i=I[0]; seed=R[i-1][5]
if M=="check":
    cur=open(D+"/cur.txt").read().strip(); raw=os.path.dirname(os.path.dirname(cur))+"/gate/raw_cand"; sr=os.path.dirname(os.path.dirname(seed))+"/gate/raw_cand"
    r=subprocess.run([GPY,PP+"/code/r_v34/final_bld.py",K,seed,cur,D+"/final_bld",sr,raw],capture_output=True,text=True,stdin=subprocess.DEVNULL,env=dict(os.environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2"))
    a=r.stdout.strip().split("\n"); print(a[-1] if a and a[-1] else "FAIL err "+r.stderr[-200:].replace("\n"," "))
else:
    os.replace(D+"/chain.tsv",D+"/chain.tsv.defer_fail"); open(D+"/chain.tsv","w").write("\n".join(L[:i])+"\n"); open(D+"/cur.txt","w").write(seed+"\n"); sr=os.path.dirname(os.path.dirname(seed))+"/gate/raw_cand"; open(D+"/cur_raw.txt","w").write((sr if os.path.isdir(sr) else "/nonexistent")+"\n")
