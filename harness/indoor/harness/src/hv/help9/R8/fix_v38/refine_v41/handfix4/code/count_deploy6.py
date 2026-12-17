"""handfix4 count_deploy6.py OUT.tsv (= count_deploy.py + exact_B3.tsv (stat4 remainder), windows deduped)
handfix4 count_deploy.py OUT.tsv : deployable range for method A.
B-type ("hand present but frames missing"): exact_B/B2 windows with 0<final<0.5*seed;  A-type (no hand at all, seed>=1): exact_A seed>=1.
cover = fraction of window frames inside the wearer XSens take (needs wearer_body.npz; -1 = not aligned yet). deployable = cover>=0.5."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,os,json,numpy as np
sys.path.insert(0,(V2B_HV + "/help9/R8/fix_v38/refine_v41/handfix3/code")); from xlib import seq_of,NG,PP
R=(V2B_HV + "/help9/R8/fix_v38/refine_v41")
rd=lambda p:[l.split("\t") for l in open(p).read().splitlines()[1:]] if os.path.exists(p) else []
W=[(r[0],"A") for r in rd(R+"/handfix2/exact_A.tsv") if int(r[1])>=1]
W+=[(r[0],"B") for p in (R+"/handfix2/exact_B.tsv",R+"/handfix4/exact_B2.tsv",R+"/handfix4/exact_B3.tsv") for r in rd(p) if 0<int(r[3])<0.5*int(r[1])]
seen=set(); W=[x for x in W if not (x[0] in seen or seen.add(x[0]))]
T={}; o=open(sys.argv[1],"w"); o.write("win\ttype\tseq\tcover\n"); C={}
for w,t in W:
    s=seq_of(w); cv=-1.
    if s and os.path.exists(f"{NG}/{s}/wearer_body.npz"):
        if s not in T:
            try: T[s]=np.load(f"{NG}/{s}/wearer_body.npz")["t"]
            except Exception: T[s]=None
        if T[s] is None: cv=-1.
        else:
          ts=np.array([f["t_device_s"] for f in json.load(open(f"{PP}/{w}/cameras.json"))["frames"]]); cv=float(((ts>T[s][0])&(ts<T[s][-1])).mean())
    o.write(f"{w}\t{t}\t{s}\t{cv:.3f}\n"); k=(t,"pending" if cv<0 else ("deploy" if cv>=.5 else "nocover")); C[k]=C.get(k,0)+1
print(json.dumps({f"{a}_{b}":v for (a,b),v in sorted(C.items())}))
