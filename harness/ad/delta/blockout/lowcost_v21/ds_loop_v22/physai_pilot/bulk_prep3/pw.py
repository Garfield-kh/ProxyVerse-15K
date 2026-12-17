#!/usr/bin/env python3
"""bulk_prep3 worker: per-segment preprocessing of physai bulk3/bulk3b up to the chain_r.sh entry (VT ok).
usage: pw.py --tag T --stages cc,inst,seg2,pseudo --gpu 0   |   pw.py --tag T --stages fin,rest,adapter,a0   |   pw.py --tag T --stages vt --gpu 0 --gpu2 1
Stages run in the original prep_k4_rest order; a worker takes the first listed stage that has work (put downstream first to drain).
State: st/<stage>/{claim,ok,fail,tries}/<K>. claim/<K>/who = host pid starttime tag; a dead claimant on this host is released (node restart safe).
Stop: touch STOP (all, after current batch) or stop_w/<tag>. Load cap: LOADMAX.<shorthost> (no new batch above it).
A failed segment is recorded in st/<stage>/fail/<K> with reason and given up; downstream stages skip it. Nothing is deleted (old markers/caches go to _trash)."""
import argparse, ctypes, glob, json, os, re, shlex, shutil, signal, socket, subprocess, sys, time

PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
H = PP + "/bulk_prep3"; TR = H + "/_trash"
RPY, SPY, OPY, GPY = (os.environ.get("PV_PY_" + e.upper(), sys.executable) for e in ("rgbd", "sam3", "main", "geomchk"))
ORDER = ["a0", "pseudo", "seg2", "adapter", "inst", "rest", "cc", "fin", "vt"]
PRE = dict(a0=[], pseudo=["a0"], seg2=["a0"], adapter=["pseudo", "seg2"], inst=["adapter"], rest=["inst"], cc=["rest"], fin=["cc"], vt=["fin"])
BATCH = dict(a0=1, pseudo=4, seg2=4, adapter=1, inst=4, rest=1, cc=4, fin=1, vt=24)
MINFREE = dict(pseudo=28000, seg2=7000, inst=9000, cc=24000)   # MiB free on this card before starting a batch
TIMEOUT = dict(a0=1800, pseudo=3600, seg2=1800, adapter=1800, inst=3600, rest=7200, cc=5400, fin=1200, vt=7200)
TRIES = 3; OOM_TRIES = 8; VTMIN = int(os.environ.get("VTMIN", 16))
PERM = re.compile(r"optical axis row not valid|AssertionError|16:9")   # a0 geometry asserts: bad data, do not retry
OOMRE = re.compile(r"OutOfMemory|out of memory|CUDA_ERROR_OUT_OF_MEMORY|Error in memory profiling|No available memory for the cache blocks|Free memory on device")

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--stages", required=True)
ap.add_argument("--gpu"); ap.add_argument("--gpu2"); ap.add_argument("--keys", default=H + "/keys_all.txt"); ap.add_argument("--once", action="store_true"); ap.add_argument("--floor", type=int, default=0, help="min free MiB on card regardless of stage (low-priority shared cards)"); ap.add_argument("--nice", type=int, default=0); ap.add_argument("--yield_vt", action="store_true", help="no new batch while VT_WANT.<shorthost> exists (card shared with 30B)")
a = ap.parse_args(); STAGES = a.stages.split(","); HOST = socket.gethostname(); SH = os.environ.get("PV_HOST_TAG") or HOST[:12]
PIDST = open(f"/proc/{os.getpid()}/stat").read().split(")")[-1].split()[19]


def now(): return time.strftime("%m-%d_%H:%M:%S", time.localtime())
def p(s, *x): return os.path.join(H, "st", s, *x)
def stopped(): return os.path.exists(H + "/STOP") or os.path.exists(f"{H}/stop_w/{a.tag}")
def log(*x): print(now(), *x, flush=True)
def tlog(st, k, sec, note=""): open(H + "/times.tsv", "a").write(f"{now()}\t{st}\t{k}\t{sec}\t{a.tag}\t{SH}\t{note}\n")
for s in ORDER:
    for d in ("claim", "ok", "fail", "tries"): os.makedirs(p(s, d), exist_ok=True)
os.makedirs(TR, exist_ok=True); os.makedirs(H + "/stop_w", exist_ok=True)
def trash(path, name):
    try: os.rename(path, f"{TR}/{name}_{os.getpid()}_{int(time.time()*1000)}")   # atomic: several workers may race on the same claim
    except OSError: pass


def alive(pid, stt):
    try: return open(f"/proc/{pid}/stat").read().split(")")[-1].split()[19] == stt
    except OSError: return False


def reap():
    for s in ORDER:
        for k in os.listdir(p(s, "claim")):
            f = p(s, "claim", k, "who")
            try: w = open(f).read().split()
            except OSError: continue
            if len(w) >= 3 and w[0] == HOST and not alive(w[1], w[2]):
                trash(p(s, "claim", k), f"reaped_{s}_{k}"); log("reaped", s, k, w[3:] if len(w) > 3 else "")


def gpu_free(g):
    try: return int(subprocess.check_output(["nvidia-smi", "-i", str(g), "--query-gpu=memory.free", "--format=csv,noheader,nounits"], timeout=60).split()[0])
    except Exception: return 0


def load_ok():
    try: m = float(open(f"{H}/LOADMAX.{SH}").read())
    except OSError: m = 85
    return float(open("/proc/loadavg").read().split()[0]) <= m


def keylist():
    r = []
    for l in open(a.keys):
        x = l.split()
        if len(x) >= 2: r.append((x[0], x[1]))
    return r


def _die():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # child dies with the worker


def sh(cmd, logf, env=None, cwd=None, timeout=3600, gpu=None):
    e = dict(os.environ); e.update(env or {})
    if "vt" not in STAGES:   # r11: high host load; cv2/BLAS/numexpr pools ignore OMP_NUM_THREADS (structure had 137 threads with OMP=4). Limits here, not in the layout. An explicit OMP_NUM_THREADS=N in a step command still wins.
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "OPENCV_FOR_THREADS_NUM", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "TBB_NUM_THREADS"): e.setdefault(v, "2")
        e.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    e["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    os.makedirs(os.path.dirname(logf), exist_ok=True)
    with open(logf, "ab") as f:
        f.write(f"\n### {now()} {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n".encode()); f.flush()
        pr = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, cwd=cwd, shell=isinstance(cmd, str), preexec_fn=_die, start_new_session=True)
        try: return pr.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(pr.pid, signal.SIGTERM); time.sleep(5)
            try: os.killpg(pr.pid, signal.SIGKILL)
            except OSError: pass
            pr.wait(); f.write(b"\nPW_TIMEOUT\n"); return 124


def nframes(k):
    try: return json.load(open(f"{PP}/raw/{k}/meta0.json"))["n_frames"]
    except Exception: return 0
def s_of(k): return k.split("_", 1)[1]


# --- verify: returns "" if ok else reason
def v_a0(k, *_): return "" if os.path.getsize(f"{PP}/raw/{k}/meta0.json") > 0 and nframes(k) > 0 else "no meta0"
def v_pseudo(k, *_):
    n = nframes(k); e = n // 40 + (1 if n % 40 >= 8 else 0); g = len(glob.glob(f"{PP}/pseudo_v2/physai/{k}/clip_*.npz"))
    return "" if g >= e and e > 0 and os.path.exists(f"{PP}/pseudo_v2/physai/{k}/DONE") else f"clips {g}/{e}"
def v_seg2(k, *_):
    g = len(glob.glob(f"{PP}/raw/{k}/seg/*.png")); n = nframes(k); return "" if g >= n > 0 else f"seg {g}/{n}"
def v_adapter(k, *_): return "" if os.path.exists(f"{PP}/labels/_seqrun/physai/{s_of(k)}/meta.json") else "no meta.json"
def v_inst(k, *_):
    d = f"{PP}/labels/_seqrun/physai/{s_of(k)}"; g = len(glob.glob(d + "/inst/*.png")); n = nframes(k)
    return "" if g >= n > 0 and os.path.exists(d + "/inst_stats.json") else f"inst {g}/{n}"   # the holdout trap: empty inst layer then reused by seqpack
def v_rest(k, *_):
    f = f"{PP}/{k}/init_scene.json"; return "" if os.path.exists(f) and os.path.getsize(f) > 0 else "no init_scene"
def v_cc(k, *_):
    d = f"{PP}/camcache/{k}"
    if not os.path.exists(d + "/meta.json"): return "no camcache meta"
    return "" if os.path.exists(d + "/treeinst.jsonl") and os.path.getsize(d + "/treeinst.jsonl") > 0 else "no treeinst"
def v_fin(k, *_):
    D_ = os.path.dirname(PP); V2_ = os.environ["V2B_PROJ"] + "/blockout/gold_seqrun_v20/v2far"; GI_ = D_ + "/g4/g12/mods/ground_inputs"
    miss = [x for x in (f"{PP}/inputs/{k}", f"{PP}/ground_inputs/map/{k}.json", f"{PP}/ground_inputs/gr2/{k}.json",   # physai_inputs.py outputs
                        f"{V2_}/_staging/{k}", f"{V2_}/_adref/{k}", f"{GI_}/map/{k}.json", f"{GI_}/gr2/{k}.json",   # add_shared.sh links
                        f"{D_}/g4/full/inputs/{k}", f"{D_}/g4/full/mvcache/physai") if not os.path.exists(x)]
    return "missing " + ",".join(os.path.relpath(m, D_) for m in miss) if miss else ""
def v_vt(k, rc=0, *_):
    if rc: return f"vt batch rc={rc}"
    if not os.path.exists(p("vt", "done", k)): return "no done marker"   # full run passed (code/vt_cache_bp3.sh); head+mpv alone let segments through with cls/conv/v4 missing
    return "" if os.path.exists(f"{PP}/vtcache/vlm_head/{k}.json") and os.path.exists(f"{PP}/vtcache/vlm_mpv/{k}.json") else "no vlm"
V = dict(a0=v_a0, pseudo=v_pseudo, seg2=v_seg2, adapter=v_adapter, inst=v_inst, rest=v_rest, cc=v_cc, fin=v_fin, vt=v_vt)


# --- run: one batch; logf per batch
def r_a0(ks, us, L, g):
    return sh([RPY, H + "/code/physai_a0_b3.py", ks[0], us[0]], L, dict(OMP_NUM_THREADS="3"), PP, TIMEOUT["a0"])
def r_pseudo(ks, us, L, g):
    for k in ks: trash(f"{PP}/pseudo_v2/physai/{k}/DONE", f"pseudo_done_{k}")
    return sh([RPY, "code/physai_pseudo.py"] + ks, L, dict(OMP_NUM_THREADS="2"), PP, TIMEOUT["pseudo"], g)
def r_seg2(ks, us, L, g):
    return sh([RPY, "code/physai_seg.py"] + ks, L, dict(OMP_NUM_THREADS="2"), PP, TIMEOUT["seg2"], g)
def r_adapter(ks, us, L, g):
    return sh([RPY, "code/physai_adapter.py", ks[0]], L, dict(OMP_NUM_THREADS="2"), PP, TIMEOUT["adapter"])
def r_inst(ks, us, L, g):
    j = L + ".jobs"; os.makedirs(os.path.dirname(j), exist_ok=True); open(j, "w").write("".join(f"physai {s_of(k)}\n" for k in ks))
    return sh([SPY, "code/inst_seq_physai.py", "--jobs", j], L, dict(SEQRUN_OUT=PP + "/labels/_seqrun", OMP_NUM_THREADS="4"), PP, TIMEOUT["inst"], g)
def r_rest(ks, us, L, g):
    k, s, u = ks[0], s_of(ks[0]), us[0]
    t = int(time.time())   # a retry must not reuse a _vseq built before (holdout fix8 trap)
    for path, nm in ((f"{PP}/_vseq/{k}", "vseq"), (f"{PP}/_staging/{k}", "staging"), (f"{PP}/{k}/init_far", "init_far")):
        trash(path, f"rest_{nm}_{k}")
    env = dict(SEQRUN_OUT=PP + "/labels/_seqrun")
    CAMH = os.environ.get("PV_CAM_HEIGHT") or sys.exit("set PV_CAM_HEIGHT (camera-height JSON filled by this step, see ad/README.md)")
    q = shlex.quote   # values go in as argv, never into the code text
    ch = f"""( flock 9; {RPY} -c "
import json,os,sys,pandas as pd
p,s,u,t=sys.argv[1:5]; d=json.load(open(p)) if os.path.exists(p) else {{}}; m=json.load(open('labels/_seqrun/physai/'+s+'/meta.json'))
e=pd.read_parquet(m['src']+'/calibration/sensor_extrinsics.offline.parquet').xs(u,level=0); d[s]=float(e.loc['camera_front_wide_120fov','z']); json.dump(d,open(p+'.tmp'+t,'w')); os.replace(p+'.tmp'+t,p)" {q(CAMH)} {q(s)} {q(u)} {t} ) 9>{q(CAMH + '.lock')}"""
    steps = [("cam_height", ch, None), ("struct", f"OMP_NUM_THREADS=4 {RPY} {H}/code/structure_physai_b3.py {s}", None),
             ("fin", f"FINALIZE_POINTS_WORKERS=4 {RPY} code/finalize_seq_physai.py physai {s}", None),
             ("farbld", f"{RPY} code/farbld_sem_physai.py --ds physai --seq {s} --workers 4", None),
             ("pack", f"OMP_NUM_THREADS=2 {OPY} -u seqpack3.py {k}", PP + "/code/pk"),
             ("adref", f"OMP_NUM_THREADS=2 {OPY} -u code/adref3_physai.py --key {k}", None),
             ("init", f"nice -n 10 {OPY} -u code/init3_physai.py --key {k} --pipe far --install", None)]
    for n, c, cwd in steps:
        t0 = time.time(); rc = sh(c, L, env, cwd or PP, TIMEOUT["rest"]); tlog("rest." + n, k, int(time.time() - t0), f"rc={rc}")
        if rc and n not in ("farbld",): open(L, "a").write(f"\nPW_STEP_FAIL {n} rc={rc}\n"); return rc
    return 0
def r_cc(ks, us, L, g):
    env = dict(PYTHONPATH=(os.environ["PV_EXT"] + '/ext_rgbd/gitclone/Depth-Anything-3/src'), CC_THREADS="4", HF_HOME=(os.environ.get("PV_LOCAL_DIR") or "/tmp") + "/hf_cc", TORCH_HOME=(os.environ.get("PV_LOCAL_DIR") or "/tmp") + "/torch_cc")
    for k in ks:
        for sub in ("_claim", "_claim_tree"): trash(f"{PP}/camcache/{sub}/{k}", f"cc{sub}_{k}")
    rc = sh([RPY, "-u", "camcache.py", "--worker", a.tag, "--gpu", "0", "--keys", ",".join(ks)], L, env, PP + "/code/cc", TIMEOUT["cc"], g)
    good = [k for k in ks if os.path.exists(f"{PP}/camcache/{k}/meta.json")]   # tree waits forever on a key without meta.json (bulk_prep2 cc_watch trap)
    for k in ks:
        if k not in good: trash(f"{PP}/camcache/_claim/{k}", f"cc_claim_{k}")
    if good: rc = sh([SPY, "-u", "camcache_tree.py", "--worker", a.tag, "--keys", ",".join(good), "--mem_gb", "9"], L, env, PP + "/code/cc", TIMEOUT["cc"], g) or rc
    return rc
def r_fin(ks, us, L, g):
    k, s = ks[0], s_of(ks[0])
    rc = sh([GPY, "code/physai_inputs.py", s], L, None, PP, TIMEOUT["fin"])
    return sh(["bash", "code/add_shared.sh", s], L, None, PP, TIMEOUT["fin"]) or rc
def r_vt(ks, us, L, g):
    B = os.path.dirname(L); os.makedirs(B, exist_ok=True); open(B + "/keys.txt", "w").write("\n".join(ks) + "\n")
    env = dict(VT_W=PP + "/vtcache", VT_R3=f"{PP}/vt_r3/v169_bp3_{os.path.basename(B)}", VT30_UTIL="0.88", VT_DONE=p("vt", "done"), LD_LIBRARY_PATH=(os.environ["PV_CUDA_COMPAT"] + ":" if os.environ.get("PV_CUDA_COMPAT") else "") + os.environ.get("LD_LIBRARY_PATH", ""))
    rc = sh(["bash", H + "/code/vt_cache_bp3.sh", B + "/keys.txt", PP + "/{k}/init_scene.json", str(a.gpu), str(a.gpu2), B], L, env, PP, TIMEOUT["vt"])
    return rc
R = dict(a0=r_a0, pseudo=r_pseudo, seg2=r_seg2, adapter=r_adapter, inst=r_inst, rest=r_rest, cc=r_cc, fin=r_fin, vt=r_vt)


def claim(s, k):
    d = p(s, "claim", k)
    try: os.mkdir(d)
    except OSError: return False
    open(d + "/who", "w").write(f"{HOST} {os.getpid()} {PIDST} {a.tag}\n"); return True


_vt = [0.0]
def vt_go(fin, me, cl, fail):
    """start a VT batch only with >=VTMIN segments waiting (30B start-up is ~1 min), or after 40 min waiting."""
    w = len(fin - me - cl - fail)
    if w >= VTMIN: _vt[0] = 0.0; return True
    if not _vt[0]: _vt[0] = time.time()
    if time.time() - _vt[0] > 2400: _vt[0] = 0.0; return True
    return False


def pick(s):
    """returns ([keys],[uuids],left) — left: this stage still has unfinished, not-given-up keys."""
    ok = {x: set(os.listdir(p(x, "ok"))) for x in PRE[s]}; me_ok = set(os.listdir(p(s, "ok"))); fail = {x for x in ORDER for x in os.listdir(p(x, "fail"))}
    cl = set(os.listdir(p(s, "claim"))); ks, us = [], []; left = False
    a0wait = len(set(os.listdir(p("a0", "ok"))) - set(os.listdir(p("pseudo", "ok"))) - set(os.listdir(p("pseudo", "claim")))) if s == "a0" else 0
    for k, u in keylist():
        if k in me_ok or k in fail: continue
        left = True
        if k in cl or not all(k in ok[x] for x in PRE[s]): continue
        if s == "a0" and a0wait > 60: break   # keep a0 at most 60 ahead of pseudo
        if claim(s, k):
            ks.append(k); us.append(u)
            if len(ks) >= BATCH[s]: break
    return ks, us, left


def finish(s, ks, rc, L, sec):
    txt = ""
    try:
        with open(L, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 200000)); txt = f.read().decode("utf8", "ignore")
    except OSError: pass
    if s == "vt":   # r11: vLLM errors land in vlm_*.log of the batch dir, not run.log, so OOM batches were counted as ordinary failures
        for vf in glob.glob(os.path.dirname(L) + "/vlm_*.log"):
            try:
                with open(vf, "rb") as f:
                    f.seek(0, 2); f.seek(max(0, f.tell() - 200000)); txt += f.read().decode("utf8", "ignore")
            except OSError: pass
    for k in ks:
        try: why = V[s](k, rc)
        except Exception as e: why = repr(e)[:100]
        if not why:
            if s == "pseudo": open(f"{PP}/pseudo_v2/physai/{k}/READY_BULK", "a").close()
            if s == "vt": os.makedirs(PP + "/logs/vt", exist_ok=True); open(PP + "/logs/vt/done.txt", "a").write(f"{k} ok\n")
            open(p(s, "ok", k), "a").close(); tlog(s, k, sec, f"rc={rc}")
            continue
        oom = bool(OOMRE.search(txt)); perm = s == "a0" and bool(PERM.search(txt))
        tf = p(s, "tries", k); t = (int(open(tf).read()) if os.path.exists(tf) else 0) + 1; open(tf, "w").write(str(t))
        lim = 1 if perm else (OOM_TRIES if oom else TRIES)
        if t >= lim:
            last = [l for l in txt.splitlines() if re.search(r"Error|Exception|FAILED|PW_", l)][-1:] or [""]
            open(p(s, "fail", k), "w").write(f"{why} rc={rc} tries={t} oom={oom} {last[0][:200]} log={L}\n"); tlog(s + "_FAIL", k, sec, why)
        else:
            tlog(s + "_RETRY", k, sec, f"{why} try={t} oom={oom}"); trash(p(s, "claim", k), f"claim_{s}_{k}")


if a.nice: os.nice(a.nice)
VTW = f"{H}/VT_WANT.{SH}"
import fcntl
_lk = open(f"{(os.environ.get('PV_LOCAL_DIR') or '/tmp')}/pw_{a.tag}.lock", "w")
try: fcntl.flock(_lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: sys.exit("tag already running here")
os.chdir(PP); log("start", a.tag, HOST, SH, STAGES, a.gpu, a.gpu2); reap(); tr = time.time(); n = 0
while not stopped():
    if time.time() - tr > 300: reap(); tr = time.time()
    did = False; anyleft = False
    for s in STAGES:
        if s in MINFREE and gpu_free(a.gpu) < max(MINFREE[s], a.floor): anyleft = True; continue
        if not load_ok(): anyleft = True; continue
        if a.yield_vt and os.path.exists(VTW): anyleft = True; continue
        if s == "vt":
            kk = {x for x, _ in keylist()}; fi = set(os.listdir(p("fin", "ok"))) & kk; me = set(os.listdir(p("vt", "ok")))
            fl = {x for y in ORDER for x in os.listdir(p(y, "fail"))}; cl = set(os.listdir(p("vt", "claim")))
            if not vt_go(fi, me, cl, fl):
                anyleft = anyleft or bool(kk - me - fl); continue
            open(VTW, "a").close()
            if gpu_free(a.gpu2) < 73000 or gpu_free(a.gpu) < 16000: anyleft = True; continue   # 30B VT30_UTIL=0.88 needs the whole card
            time.sleep(30)   # r11: re-check, a card that is still filling or draining makes vLLM startup fail and costs a 6-9 min batch
            if gpu_free(a.gpu2) < 73000 or gpu_free(a.gpu) < 16000: anyleft = True; continue
        ks, us, left = pick(s); anyleft = anyleft or left
        if not ks:
            if s == "vt" and os.path.exists(VTW): os.remove(VTW)
            continue
        n += 1; t0 = time.time()
        L = f"{H}/logs/{s}/{a.tag}_{os.getpid()}_{n}/run.log" if s == "vt" else f"{H}/logs/{s}/{a.tag}_{os.getpid()}_{n}.log"
        log(s, "batch", len(ks), ks[:2])
        try: rc = R[s](ks, us, L, a.gpu)
        except Exception as e: rc = 99; open(L, "a").write(f"\nPW_EXC {e!r}\n")
        finish(s, ks, rc, L, int((time.time() - t0) / len(ks))); did = True
        if s == "vt" and os.path.exists(VTW): os.remove(VTW)
        break
    if not anyleft: break
    if not did:
        if a.once: break
        time.sleep(30)
log("WORKER_DONE", a.tag)
