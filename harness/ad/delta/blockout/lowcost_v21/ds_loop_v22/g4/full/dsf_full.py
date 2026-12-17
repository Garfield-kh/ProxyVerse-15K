#!/usr/bin/env python
"""dsf_full.py: Waymo / nuScenes scene building (DeepSeek sample) for one key, called by full_sample.sh. Same driver as
physai_pilot/code/r_v37/add605_v41/dsf_a6.py (input pack from ds_trial/ds/packs/runs/src-*/KEY, built by pack_dry.py) with:
outputs in $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/<ARM>/KEY (ARM FULL1 = the input of g4/full/k2g_one_v4.sh) and the live
tool server code/blockout_gold/gold_seqrun_v20/v2far/blk_srv_far.py (Waymo / nuScenes packs). Earlier docstring follows.
 r12c_run_r12b.py = run_r12b.py with harness ds_agent_r12c (name ends with run_r12b.py so that sched_r12b counts its endpoint load).
run_r12b.py = run_r12.py with harness ds_agent_r12b.
run_r12.py (G3) = run_r8b.py with harness ds_agent_r12. run_r8b.py docstring follows.
run_r8b.py = run_r8.py with harness ds_agent_r8b (LC_TMPL=1 -> `tmpl` tool). run_r8.py docstring follows.
run_r8.py (ds_loop round 8 R8V) = copy of run_r6.py with: harness ds_agent_r8; with LC_WINEV=1 the photo SAM3 window cache of the
key (meta.json + <g>.npz, photo segmentation only) is copied into work/sam_windows/ for v8/win_evidence.py (none -> nothing copied, the tool
prints NO_WINDOW_EVIDENCE). run_r6.py docstring follows.
run_r6.py (ds_loop round 6) = copy of run_r5.py with ONE change: harness ds_agent_r6 (r6 switches LC_ISOLATE / LC_EVIDENCE_CHECKS /
LC_QUALIFIED / LC_ROUND_FOCUS / LC_BLK_RESERVE / LC_SWEEP_HYPO / LC_CHECK_DEDUP / LC_PARALLEL, see its docstring). run_r5.py stays untouched.
run_r5.py docstring follows.
run_r5.py (ds_loop round 5) = copy of run_loop.py with ONE change: harness ds_agent_r5 (staged mode via LC_STAGED=1;
best-of-N replicas are just different ARM names, e.g. R5X_s1). run_loop.py stays untouched for the round-4 runs. Original docstring follows.
ds_loop_v22: DeepSeek-flash-only blockout loop. Copy of ds_v3/run_v3x.py (host version), generalised:
  - any driving key: inputs pre-seeded from the teacher direct run dual/runs_b30|b40|b50/<acct>/<key> (sha256 manifest), init = its state.json init,
    prompt = its std/prompt_std1.txt verbatim (gate numbers asserted equal to the driver-built prompt);
  - tool server = the one that teacher run used (b30/b40 -> srv_am_v21 snapshot, b50 -> live blk_srv_far.py);
  - arm = --arm (e.g. L1a / L1b = round 1 rep a/b); harness ds_agent_loop (METHOD via LC_METHOD); outputs ds_loop_v22/<arm>/<key>/;
  - tool files copied into the work dir: every file listed in LOOP_TOOLS (default shape_tools.py).
  python run_loop.py --key K --gpu N --arm L1a [--dry]
ORIGINAL docstring of run_v3x.py follows.
ds_v3 extra12: copy of run_v3.py for 12 NEW driving scenes (batch40 / batch50 teacher direct runs), arms dsv3x (rep 1) / dsv3xr2 (rep 2).
Changes vs run_v3.py ONLY:
  - inputs: pre-seeded from the teacher direct run dual/runs_b40|runs_b50/<acct>/<key> (inputs_manifest + work, sha256 checked; scene.json reset to
    scene_auto.json); init = that run's state.json init; prompt = that run's std/prompt_std1.txt verbatim (gate numbers asserted equal to the
    driver-built prompt).
  - tool server: the same one the teacher run used: batch40 -> srv_am_v21 snapshot (as run_v3); batch50 -> live
    v2far/blk_srv_far.py (AD (g)/(t), which the b50 prompt asks for).
  - GPUs 0,1 only. DS side (ds_agent_v3, METHOD_v3, SNIPPETS_v3, shape_tools, anti-sweep, LC_MAX_CNY) unchanged.
ORIGINAL docstring of run_v3.py follows.
ds_v3_v22: copy of ds_v2/run_v2.py; only changes: harness ds_agent_v3 (DeepSeek endpoint, METHOD_v3),
arm names dsv3 / dsv3r2 / dsv3r3, outputs ds_v3_v22.
ORIGINAL: ds_v2_v22: DeepSeek flash (API deepseek-flash = V4.1-Flash) with a NEW method (METHOD_v2.md +
harness ds_agent_v2.py) on 4 driving scenes, through the UNCHANGED teacher driver dual/run_b30.py std mode, monkeypatched like
lowcost/run_ds.py and relay/run_rl.py --exp dsself.  Conditions kept identical to the lowcost arms:
  - start: the same init as the DeepSeek arm (its state.json 'init', = v2far), work dir pre-seeded with the DeepSeek arm's
    input files (sha256 inputs_manifest; FORMAT.md = earlier version); the driver writes its own manifest again (checked after the run)
  - prompt: teacher's own prompt_std1.txt of the scene, verbatim (gate numbers asserted equal)
  - tool server: the snapshot relay_v21/srv_am_v21/blk_srv_far_am.py (no AD (g)/(t), old tree colours), as relay_v21 used
  - blk budget 200 (Daemon), gate_eval / final_free / compare5 unchanged; eval = eval_v2.py (= eval_lc / eval_rl scoring code)
Only change vs: tool server + cluster I/O on the local machine, GPUs 0-2 (srvconn_host: kills an older server
with the same --out first). Outputs: $P/blockout/lowcost_v21/ds_v2_v22/<arm>/<key>/ (cluster), ds_v2/runs/b30/<arm>/<key>/ (local).
  python run_v2.py --key K --gpu N [--rep 1|2] [--dry]"""
import argparse, glob, json, os, re, shutil, subprocess as _sp, sys
from pathlib import Path
HERE = Path((os.environ["PV_WORK"] + '/ext/pv_src/v2b_dsloop/code_seqrun_v20/lowcost/ds_loop')); LCD = HERE.parent; ROOT = LCD.parent
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--gpu", required=True)
ap.add_argument("--arm", required=True); ap.add_argument("--dry", action="store_true")
A = ap.parse_args(); key = A.key; ds = key.split("_")[0]
assert ds in ("waymo", "nuscenes", "physai"), "ds_v2 is driving only"
for d in ("dual", "v2far", "step2", "indoor", ""):
    sys.path.insert(0, str(ROOT / d))
sys.path.insert(0, str(HERE))
import ds_agent_r12c as DA
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41')); import a6_dspatch; a6_dspatch.install(DA)   # [add605] DeepSeek empty-response null check + 3 backoff retries; otherwise same as dsf_np.py
import run_dual as RD
import srvconn_host
srvconn_host.PY = "nice -n 15 " + srvconn_host.PY if not srvconn_host.PY.startswith("nice") else srvconn_host.PY
P = srvconn_host.P; LC = f"{P}/blockout/lowcost_v21"; R = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')

SRV_AM = f"{LC}/relay_v21/srv_am_v21/blk_srv_far_am.py"
DUAL = ROOT / "dual"
_GR = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/packs/runs')); _c = [("gold_physai", a.name, str(a / key)) for a in sorted(_GR.glob("src-*")) if (a / key / "inputs_manifest.txt").exists()]
assert _c, ("no Expert direct run with inputs for", key)
ASRC = _c[0]   # (batch, acct, run dir)
if True:   # Waymo / nuScenes packs: built like b50 (live blk_srv_far.py)
    SRV_AM = None   # live blk_srv_far.py
    if os.environ.get("BLK_SELF") == "1":
        # blk host = this machine (ssh to self): srvconn_host kill_old pgrep also matches the LOCAL ssh client cmdline
        # ("python -u blk_srv_far.py --key K ... --out O ") and kills it -> BrokenPipe at ready. Same live file via absolute path => no match.
        SRV_AM = f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/blk_srv_far.py"
BLK_HOST = os.environ.get("BLK_HOST", "selfloop")   # ssh alias of the blk tool-server host (selfloop = this machine)
HOST = BLK_HOST


def _kill_remote(out):
    _sp.run(["ssh", HOST, f'for p in $(pgrep -f -- "blk_srv.*--out {out}$"); do kill $p; done; true'], stdin=_sp.DEVNULL, capture_output=True, timeout=120)


_S = srvconn_host.SafeSrv
_init0, _call0, _close0 = _S.__init__, _S.call, _S.close
def __init__(self, *a, **kw):
    if kw.get("script") == "blk_srv_far.py" and SRV_AM:
        kw["script"] = SRV_AM            # server snapshot; srvconn_host cds into v2far and execs this absolute path
    _init0(self, *a, **kw)
def call(self, tool, args=None):
    try:
        return self.s.call(tool, args)
    except Exception:
        _kill_remote(self.a[2])
        return _call0(self, tool, args)
def close(self):
    try:
        _close0(self)
    finally:
        _kill_remote(self.a[2])
_S.__init__, _S.call, _S.close = __init__, call, close

ARM = A.arm
RD.PLAN[ARM] = 0; RD.agent_runner = DA.ds_runner
_q = RD.quota
RD.quota = lambda acct: None if acct == ARM else _q(acct)

import run_b30 as M
M.SafeSrv = _S; M.CPU_HOST = HOST
M.B30 = R; M.G = R; M.RUNS = Path(os.environ.get("LC_RUNS", str(HERE / "runs"))) / "b30"   # runs dir (keep it outside the home directory so the sandbox can see it)
M.RUNS.mkdir(parents=True, exist_ok=True)

# ---- pre-seed the work dir with the teacher direct run's inputs (sha256 manifest)
import hashlib
base_run = M.RUNS / ARM / key; work = base_run / "work"
src = Path(ASRC[2])
if not (work / "points.npz").exists():
    rows = [l.split("  ") for l in (src / "inputs_manifest.txt").read_text().splitlines() if l.count("  ") >= 2]
    bad = []
    for sha, _sz, f in rows:
        if f == "scene.json":   # G12: never copy the teacher-edited scene.json (it was overwritten by scene_auto.json right after anyway)
            continue
        (work / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src / "work" / f, work / f)
        if f not in ("scene.json", "TASK.md") and hashlib.sha256((work / f).read_bytes()).hexdigest() != sha:
            bad.append(f)
    assert not bad, ("Expert work files changed after its manifest", bad[:10])
    shutil.copy2(work / "scene_auto.json", work / "scene.json")
    print(f"[v3x] preseeded {len(rows)} input files from {src} (sha256 ok)", flush=True)
for _t in os.environ.get("LOOP_TOOLS", "shape_tools.py").split(","):   # ds_loop: tool files (not input layers)
    if _t and (HERE / _t).is_dir():   # a directory (e.g. a library package) is copied as a package into the work dir
        shutil.copytree(HERE / _t, work / Path(_t).name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif _t:
        shutil.copy2(HERE / _t, work / Path(_t).name)
if os.environ.get("LC_WINEV") == "1":   # r8: photo SAM3 window masks for win_evidence.py (cache of the key, if any)
    _GB = f"{P}/blockout/gold_seqrun_v20/gold_v2_bld"
    _sd = next((d for d in (f"{_GB}/v3_all121/{key}/detail/sam", f"{_GB}/{key}/sam") if os.path.isfile(f"{d}/meta.json")), None)
    if _sd and not (work / "sam_windows" / "meta.json").exists():
        (work / "sam_windows").mkdir(exist_ok=True)
        for _f in glob.glob(f"{_sd}/*.npz") + [f"{_sd}/meta.json"]:
            shutil.copy2(_f, work / "sam_windows" / os.path.basename(_f))
    print("[r8] SAM3 window cache:", _sd or "none (win_evidence.py -> NO_WINDOW_EVIDENCE)", flush=True)
st = json.load(open(src / "state.json")); INIT = st.get("init", "v2far")
_EXPERT_PROMPT = (src / "std" / "prompt_std1.txt").read_text()
print("[v3x] src", ASRC, "init", INIT, "server", SRV_AM or "live blk_srv_far.py", flush=True)


def _targets(p):
    return float(re.search(r"-> target <= ([0-9]+\.[0-9]+)", p).group(1)), float(re.search(r"b\. hole <= ([0-9]+\.[0-9]+)", p).group(1))


def _wrap(fn):
    def f(*a, **k):
        prompt, nums = fn(*a, **k)
        if prompt != _EXPERT_PROMPT:
            assert _targets(prompt) == _targets(_EXPERT_PROMPT), ("gate numbers differ", _targets(prompt), _targets(_EXPERT_PROMPT))
        return _EXPERT_PROMPT, nums
    return f
M.std4_prompt = _wrap(M.std4_prompt)
sys.argv = [sys.argv[0], "--key", key, "--gpu", A.gpu, "--acct", ARM, "--host", HOST, "--init", INIT] + (["--dry"] if A.dry else [])
print("[v3] argv", sys.argv, "method", DA.METHOD, "staged", DA.STAGED, DA.STAGES_FILE.name if DA.STAGED else "", "scale", DA.STAGE_SCALE, flush=True)
M.main()
# after the run: the driver's own manifest must equal the teacher direct run's (same inputs)
if (base_run / "inputs_manifest.txt").exists():
    a_ = RD.sort_manifest((base_run / "inputs_manifest.txt").read_text()); b_ = RD.sort_manifest((src / "inputs_manifest.txt").read_text())
    print("[v3x] inputs_manifest identical to the direct run:", a_ == b_, flush=True)
    if a_ != b_:
        print("[v3x] manifest diff:", sorted(set(a_.splitlines()) ^ set(b_.splitlines()))[:12], flush=True)
