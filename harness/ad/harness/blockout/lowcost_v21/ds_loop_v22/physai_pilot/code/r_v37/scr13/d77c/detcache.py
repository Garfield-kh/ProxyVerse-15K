"""D77: detector result cache (only active when D77_CACHE=1). Key = segment name + detector name + scene file sha256 + detector code fingerprint.
fill(o, scene, key, only): before one_key.sh runs, copy cached detector outputs into o (copied mtime newer than scene; one_key.sh fresh() skips these detectors, others computed as usual).
store(o, scene, key, only): after the run, store detector outputs newly computed in this run without errors into the cache (write temp directory then rename, concurrency-safe).
Basis: in the historical 19 A5-A9 segments the same scene was detected 871 times; after removing timing/path fields all outputs are identical and all gate values are identical (r_v37/scr13/d77c/detdet.out)."""
import os, json, hashlib, shutil, glob, sys, uuid
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
ROOT = os.environ.get("D77_CACHE_DIR", PP + "/r_v37/scr13/d77c/detcache")
_FP = None
def _fp():  # teacher: fingerprint = one_key.sh + all detector scripts it calls + all .py under registry_eval3 / preshow / treecrown / qa_fr directories (changing any detection code changes the cache directory)
    global _FP
    if _FP: return _FP
    D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22'); HG = D + "/harness_gold_v3"
    fs = [PP + "/code/preshow/one_key.sh", HG + "/ds/veh/veh_chk2.py", HG + "/ds/signsup/m_sign_support_ds.py", D + "/g4/bldrb/det_rb.py",
          (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks/check_all.py')]
    for d in (HG + "/gate/registry_eval3", PP + "/code/preshow", D + "/g4/treecrown", D + "/g4/full/qa_fr", HG + "/gate/C7"):
        fs += sorted(glob.glob(d + "/*.py"))
    h = hashlib.sha256()
    for f in fs:
        h.update(f.encode())
        try: h.update(open(f, "rb").read())
        except OSError: h.update(b"<missing>")
    _FP = h.hexdigest()[:12]; return _FP
on = lambda: os.environ.get("D77_CACHE") == "1"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def _files(t, o):
    if t == "ca": return [o + "/ca"] if os.path.isdir(o + "/ca") else []
    return [x for x in (f"{o}/{t}.json", f"{o}/{t}.log") if os.path.exists(x)]
def _ok(t, o, key):
    sys.path.insert(0, PP + "/code/preshow"); import preshow_qa as PQ
    if t == "ca":
        if not glob.glob(f"{o}/ca/A5G/{key}.json"): return False
    elif not os.path.exists(f"{o}/{t}.json") or os.path.getsize(f"{o}/{t}.json") == 0: return False
    M, err = PQ.flat("A5G", key, o)
    if any((k == t or k.startswith(t + ".")) and not DET_ERR(v) for k, v in err.items()): return False
    if t in ("reg", "regsv", "sky"):
        try:
            if any(v.get("error") and not DET_ERR(v["error"]) for v in json.load(open(f"{o}/{t}.json"))["det"].values()): return False
        except Exception: return False
    return True
# deterministic errors can be cached: reg.w3_vlt always gives KeyError: 'physai' for physai (EGO table has no physai); across 404 historical reg re-detections this error is identical. Other errors such as timeout/memory are not cached.
DET_ERR = lambda m: "KeyError: 'physai'" in str(m)
def _dir(key, t, h): return f"{ROOT}/{_fp()}/{key}/{h[:2]}/{h}/{t}"
def fill(o, scene, key, only):
    if not on(): return None
    h = sha(scene); hit = []
    for t in only.split(","):
        c = _dir(key, t, h)
        if os.path.exists(c + "/_ok"):
            for x in os.listdir(c):
                if x == "_ok": continue
                s, d = f"{c}/{x}", f"{o}/{x}"
                if os.path.isdir(s): shutil.copytree(s, d, dirs_exist_ok=True, copy_function=shutil.copy)  # set mtime to current time so one_key.sh fresh() skips it
                else: shutil.copy(s, d)
            hit.append(t)
    json.dump(dict(sha=h, hit=hit, only=only), open(f"{o}/_d77cache.json", "w"))
    return h
def store(o, scene, key, only, h):
    if not on() or not h: return
    try: hit = json.load(open(f"{o}/_d77cache.json"))["hit"]
    except Exception: hit = []
    if sha(scene) != h: return  # scene was modified during detection: do not store
    for t in only.split(","):
        if t in hit or not _ok(t, o, key): continue
        c = _dir(key, t, h)
        if os.path.exists(c + "/_ok"): continue
        tmp = f"{c}.tmp{uuid.uuid4().hex}"; os.makedirs(tmp, exist_ok=True)  # uuid: PIDs may be the same across nodes
        for s in _files(t, o):
            if os.path.isdir(s): shutil.copytree(s, f"{tmp}/{os.path.basename(s)}", dirs_exist_ok=True)
            else: shutil.copy(s, tmp)
        open(tmp + "/_ok", "w").write(o + "\n")
        try: os.rename(tmp, c)
        except OSError: shutil.rmtree(tmp, ignore_errors=True)
