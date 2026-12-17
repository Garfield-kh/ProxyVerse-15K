#!/usr/bin/env python
"""phfix.py IN OUT KEY...: drop wearer_phone runs the photo does not support. Reads d21/ph2/IN_KEY.json. Rule: run has >=3 SAM-checked frames and sup/n < .3 (jump is logged, not needed). Other windows copied unchanged."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys,json,glob,re,os,shutil
os.chdir((V2B_HV + "/help9")); A,B=sys.argv[1:3]
for k in sys.argv[3:]:
    R=[r for r in json.load(open(f"d21/ph2/{A}_{k}.json")) if (r["seen"]>=3 and r["sup"]/max(r["n"],1)<.3) or (r["n"]<=8 and r["sup"]<=1)]; n=0
    for d in glob.glob(f"pp10/{k}_*_*"):
        m=re.search(rf"{k}_(\d+)_(\d+)$",d)
        if not m or not os.path.exists(f"{d}/{A}"): continue
        assert not os.path.exists(f"{d}/{B}"),d
        rr=[r for r in R if r["win"]==os.path.basename(d)]
        if not rr: shutil.copy(f"{d}/{A}",f"{d}/{B}"); continue
        s=json.load(open(f"{d}/{A}")); a=int(m[1])
        for o in s["objects"]:
            if o.get("id")=="wearer_phone":
                b0=len(o["boxes"]); o["boxes"]=[b for b in o["boxes"] if not any(r["t0"]-.01<=a+int(b["frame"])/15<=r["t1"]+.01 for r in rr)]; n+=b0-len(o["boxes"])
        s["objects"]=[o for o in s["objects"] if not (o.get("id")=="wearer_phone" and not o.get("boxes"))]
        json.dump(s,open(f"{d}/{B}","w"))
    print(k[4:],"runs",len(R),"boxes dropped",n,flush=True)
