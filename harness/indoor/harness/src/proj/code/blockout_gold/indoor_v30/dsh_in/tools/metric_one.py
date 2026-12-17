"""metric_one.py SID SCENE : err_c_approx / hole / med_rel of SCENE vs the referee depth (chk_in.Metric = the lanes' gate metric). main env, GPU."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json
sys.path.insert(0, os.environ.get("DSH_SNAP") or (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/p1snap/lib"))
from tcommon import pkg, jload
import chk_in as CK
sid, sp = sys.argv[1:3]; pk = CK.Pkg(pkg(sid)); M = CK.Metric(pk)
print(json.dumps(M(jload(sp), os.path.dirname(os.path.abspath(sp)))))
