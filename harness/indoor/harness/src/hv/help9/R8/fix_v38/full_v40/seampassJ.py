"""seampass.py LIST  (v7): seamfix (fb_v40/seamfix.py) per recording, after every window of LIST has a complete chain.
Per recording: the windows of LIST give their pre-seam scene (last 'changed' chain output other than seamfix, else n6f) through an
override dir; windows of the recording that are not in LIST stay at n6f (small test: neighbours outside the exam are the original
scenes -- production runs every window of the recording through the chain first).  Changed exam windows: generic chain check, then a
'seamfix' record in chain.jsonl and final.json = seam output (old seamfix records replaced; unchanged content keeps final.json's mtime)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, os, json, glob, shutil, subprocess, time, importlib.util
sp = importlib.util.spec_from_file_location("chain", (V2B_HV + "/help9/R8/fix_v38/full_v40/chainJ.py")); C = importlib.util.module_from_spec(sp); sp.loader.exec_module(C)
W = [l.split()[0] for l in open(sys.argv[1]) if l.strip()]; recs = {}
for w in W: recs.setdefault(w.rsplit("_", 2)[0], []).append(w)
def setfinal(D, src):
    f = D + "/final.json"
    if os.path.exists(f) and open(f, "rb").read() == open(src, "rb").read(): return
    tmp = f + ".tmp"; shutil.copy(src, tmp); os.replace(tmp, f)
for rec, ws in sorted(recs.items()):
    pre = {}; ok = True
    for w in ws:
        D = f"{C.RUN}/{w}"; CJ = D + "/chain.jsonl"
        R = [json.loads(l) for l in open(CJ)] if os.path.exists(CJ) else []
        if not os.path.exists(D + "/final.json") or not any(r["step"] == "hand" for r in R) or any(r["status"] == "need_gpu" for r in R):
            print(rec, w, "chain not complete -> skip recording"); ok = False; break
        p = f"{C.N6}/{w}/scene.json"
        for r in R:
            if r["status"] == "changed" and r["step"] != "seamfix": p = r["out"]
        pre[w] = p
    if not ok: continue
    SD = f"{C.O}/seam/{rec}"; shutil.rmtree(SD, ignore_errors=True); os.makedirs(SD + "/in"); os.makedirs(SD + "/out")
    for w, p in pre.items(): os.symlink(p, f"{SD}/in/{w}.json")
    r = subprocess.run([C.PY, C.F + "/fb_v40/seamfix.py", rec, SD + "/out", SD + "/in"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600)
    open(SD + "/seamfix.out", "w").write(r.stdout + r.stderr)
    for w in ws:
        D = f"{C.RUN}/{w}"; CJ = D + "/chain.jsonl"; R = [json.loads(l) for l in open(CJ) if json.loads(l)["step"] != "seamfix"]
        o = f"{SD}/out/{w}.json"; rec_ = dict(step="seamfix", inp=pre[w], sec=0, extra=dict(rc=r.returncode), time=(time.strftime("%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
        if r.returncode == 0 and os.path.exists(o):
            d, why = C.check(pre[w], o); rec_["diff"] = d
            if why: rec_.update(status="reverted", reason=why)
            elif not (d["added"] or d["removed"] or d["modified"]): rec_["status"] = "nochange"
            else:
                keep = f"{D}/{len(C.STEPS):02d}_seamfix.json"; shutil.copy(o, keep); rec_.update(status="changed", out=keep)
        else: rec_["status"] = "nochange" if r.returncode == 0 else "reverted"
        R.append(rec_)
        with open(CJ, "w") as f:
            for x in R: f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        setfinal(D, rec_["out"] if rec_["status"] == "changed" else pre[w])
        print(rec, w, rec_["status"], {k: (len(v) if isinstance(v, list) else v) for k, v in (rec_.get("diff") or {}).items()})
