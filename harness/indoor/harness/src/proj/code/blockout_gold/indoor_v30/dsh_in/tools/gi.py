#!/usr/bin/env python3
"""gi -- indoor tool CLI for the deepseek-harness-indoor (dsh_in).  Thin wrappers around the indoor P1 / gold modules.

Every command works on ONE segment (env DSH_SID or --sid) and writes ONLY into the dsh workspace
    $DSH_OUT/<sid>/            (default P/data/indoor_v30/dsh_in/ws/<sid>)
P1 code is never run in place: the wrappers call the snapshot copy dsh_in/p1snap/lib (sync_p1.sh copies local_p1/lib and redirects
OUT / _st to $DSH_OUT), so nothing here can overwrite P1 outputs.  Gold of the segment is never read (eval-only commands
are refused inside a DS session: env DSH_SESSION=1).

    gi help                      this list (+ TOOLS.md has use / input / output / time / when)
    gi base [--rebuild]          L0+L1 perception base (snapshot of the P1 base when it exists, else built; GPU for the panoptic pass)
    gi insts [--cls RE] [--top N] [--min_vox N]   table of L1 3-D instances (label, voxels, frames, centre, extent)
    gi inspect IID[,IID] [--scene S]              evidence pack: 3 photos with the instance voxels + top/side slice  -> g_out/inspect_*.jpg
    gi slice X0 Y0 X1 Y1 [Z0 Z1] [--scene S]       base points of a region, top + 2 side views, by instance  -> g_out/slice_*.jpg
    gi gt                        which layers of this dataset are ground truth (GT layer table, auto-select)
    gi shell [--cand shell|planes|both]           L2 room shell candidates -> l2_shell.json (st_fit closed shell) / l2_planes.json (mesh planes)
    gi objects [--n 8]           L3 static objects (ADT: GT poses; others: L1 instances + qwen3.8 & 30B class vote, point-fit pose) -> l3_objects.json
    gi humans SHELL              L4 people: truth layer if any (ADT skeleton / EgoBody SMPL-X), else repaired PromptHMR; feet on SHELL floor -> l4_humans.json
    gi assemble SHELL OUT        L7 shell + objects + people -> scene.json (gold blk format, fragment hygiene)
    gi chain                     the whole deterministic start: base -> shell -> objects -> humans -> assemble -> L6 lanes + gates -> start.json
    gi chk SCENE [--fix] [--only W203,...]        gold harness W200-W207 (+W207 coverage unless --no_cov); --fix = detect->fix->recheck under the depth gate
    gi detect SCENE [--only W221,...]             P1 detectors W216-W225 (detect only, JSON)
    gi lane WXXX SCENE OUT       one P1 repair lane (detect -> fix -> gate) on SCENE; writes OUT only if adopted; prints IN/OUT/NOOP/FLAG
    gi regen SCENE ID[,ID] OUT   W225 repair as a tool: regenerate estimated object(s) from their L1 voxels (split, refit) -> OUT
    gi errrank SCENE             where err_c comes from: share per layer and the top ids (front = occluder, behind = missing surface)
    gi holes SCENE               where the referee-depth holes are (top view png + per-frame share)
    gi cmp F1,F2 NAME=SCENE ...  photo | render | depth error (red > 10 %) per scene, for chosen frames -> g_out/cmp_*.jpg
    gi orbit SCENE               6 oblique top-down views (38 deg, ceilings off, near walls cut away) with object ids -> g_out/orbit_*.jpg
    gi metrics SCENE             err_c_approx / hole / med_rel against the referee depth (same metric as the lanes' gate)
    gi wallfix SCENE OUT         W257 wall fragmentation self-fix (merge coplanar wall pieces)
  eval only (refused when DSH_SESSION=1):
    gi match SCENE               object matching vs this segment's gold (recall, class, centre distance, IoU)
    gi score SCENE               full eval row vs gold (chk + match + people) like p1_eval
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import os, sys, json, subprocess, shutil, glob, time
if os.environ.get("GHS_SEAL") == "1":
    sys.exit("GHS_SEAL=1 selects the held-out test lanes (dsh_in/ghs/), which are not part of this release; unset GHS_SEAL")

P = (V2B_PROJ)
DI = f"{P}/code/blockout_gold/indoor_v30/dsh_in"
SNAP = os.environ.get("DSH_SNAP") or f"{DI}/p1snap/lib"   # DSH_SNAP selects another snapshot (p1snap_g = ADT g round)
TOOLS = f"{DI}/tools"
P1O = f"{P}/data/indoor_v30/local_p1"
GOLD = f"{P}/data/indoor_v30/gold"
E = (V2B_CONDA + "/envs")
PYR, PYO = f"{E}/rgbd/bin/python", f"{E}/main/bin/python"
WS = os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws")
EVAL_ONLY = {"match", "score"}


def die(msg, rc=2):
    print("gi:", msg, file=sys.stderr); sys.exit(rc)


def env(gpu=True):
    e = dict(os.environ, DSH_OUT=WS, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    if gpu and "CUDA_VISIBLE_DEVICES" in e:
        e["HG_TORCH_GPUS"] = e["CUDA_VISIBLE_DEVICES"]          # blk_srv / gpu_render children only honour HG_TORCH_GPUS
    if not gpu:
        e["CUDA_VISIBLE_DEVICES"] = ""
    return e


def run(py, script, args, gpu=False, cwd=SNAP, log=None, check=True):
    t0 = time.time(); cmd = [py, script] + [str(a) for a in args]
    r = subprocess.run(cmd, cwd=cwd, env=env(gpu), capture_output=True, text=True)
    out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr[-4000:]) if r.returncode and r.stderr else "")
    if log:
        os.makedirs(os.path.dirname(log), exist_ok=True); open(log, "w").write(r.stdout + "\n" + r.stderr)
    if check and r.returncode:
        print(out[-6000:]); die(f"{os.path.basename(script)} failed rc={r.returncode} ({time.time() - t0:.0f} s)", r.returncode)
    return r, out, time.time() - t0


def sid_of(argv):
    if "--sid" in argv:
        i = argv.index("--sid"); s = argv[i + 1]; del argv[i:i + 2]; return s
    s = os.environ.get("DSH_SID")
    if not s: die("no segment: set DSH_SID or pass --sid KEY")
    return s


def opt(argv, name, default=None, flag=False):
    if name not in argv: return default
    i = argv.index(name)
    if flag: del argv[i]; return True
    v = argv[i + 1]; del argv[i:i + 2]; return v


def wd(sid):
    d = f"{WS}/{sid}"; os.makedirs(f"{d}/g_out", exist_ok=True); os.makedirs(f"{d}/logs", exist_ok=True); return d


def need_base(sid):
    if not os.path.exists(f"{WS}/{sid}/base/instances.json"): die("no perception base yet: run `gi base` first")


def absp(p):
    return os.path.abspath(p)


# ------------------------------------------------------------------ commands
def c_base(sid, a):
    d = wd(sid); b = f"{d}/base"; src = os.environ.get("DSH_BASE_SRC", P1O) + f"/{sid}/base"
    if os.path.exists(f"{b}/instances.json") and not opt(a, "--rebuild", flag=True):
        pass
    elif os.path.exists(f"{src}/instances.json") and not opt(a, "--rebuild", flag=True):
        # snapshot: copy small files, keep symlinks (frames, mesh_crop -> package), symlink obj_work (panoptic + mesh depth, write-once)
        os.makedirs(b, exist_ok=True)
        for f in os.listdir(src):
            s, t = f"{src}/{f}", f"{b}/{f}"
            if os.path.lexists(t): continue
            if os.path.islink(s): os.symlink(os.readlink(s), t)
            elif f == "obj_work": os.symlink(s, t)
            elif os.path.isdir(s): shutil.copytree(s, t, symlinks=True)
            else: shutil.copy2(s, t)
        open(f"{b}/SNAPSHOT_FROM", "w").write(f"{src} {time.strftime('%m-%d %H:%M')}\n")
    else:
        for step, py, gpu in (("p1_l0.py", PYR, False), ("structure_mesh.py", PYR, False), ("seg_gpu.py", PYR, True), ("p1_l1.py", PYR, False)):
            if step == "structure_mesh.py" and os.path.exists(f"{b}/structure.json"): continue
            if step == "seg_gpu.py" and os.path.exists(f"{b}/obj_work/mesh_depth.npz"): continue
            r, out, dt = run(py, step, [sid], gpu=gpu, log=f"{d}/logs/base_{step[:-3]}.log"); print(f"  {step} {dt:.0f} s")
    print(run(PYR, f"{TOOLS}/base_summary.py", [sid], cwd=TOOLS)[1])


def c_insts(sid, a):
    need_base(sid); print(run(PYR, f"{TOOLS}/base_summary.py", [sid, "--table"] + a, cwd=TOOLS)[1])


def c_inspect(sid, a):
    need_base(sid); sc = opt(a, "--scene")
    if not a: die("usage: gi inspect IID[,IID] [--scene S]")
    print(run(PYR, f"{TOOLS}/inspect_in.py", [sid, "inspect", a[0]] + (["--scene", absp(sc)] if sc else []), cwd=TOOLS)[1])


def c_slice(sid, a):
    need_base(sid); sc = opt(a, "--scene")
    if len(a) not in (4, 6): die("usage: gi slice X0 Y0 X1 Y1 [Z0 Z1] [--scene S]")
    print(run(PYR, f"{TOOLS}/inspect_in.py", [sid, "slice"] + a + (["--scene", absp(sc)] if sc else []), cwd=TOOLS)[1])


def c_gt(sid, a):
    t = json.load(open(f"{DI}/gt_layers_in.json")); ds = {"adt": "adt", "ego": "egobody", "lamar": "lamar", "nym": "nymeria"}[sid.split("_")[0]]
    print(f"{sid}: dataset {ds}"); [print(f"  {k:8s} {v['src']:10s} {v['use']}") for k, v in t["datasets"][ds].items()]


def c_shell(sid, a):
    need_base(sid); d = wd(sid); cand = opt(a, "--cand", "both")
    if cand in ("shell", "both"):
        try:
            run(PYR, "p1_l2prep.py", [sid], log=f"{d}/logs/l2prep.log")
            fz = "" if sid.startswith("nym") else str(json.load(open(f"{d}/base/floor_candidates.json"))["floor_z"])
            os.environ["ST_FLOOR_Z"] = fz
            run(PYR, "st_fit.py", [sid], log=f"{d}/logs/st_fit.log")
            D = f"{WS}/_st/struct/{sid}"
            run(PYR, "st_vis.py", [sid, f"{D}/structure_fix.json", f"{D}/structure_fix.json"], log=f"{d}/logs/st_vis.log", check=False)
            run(PYR, "st_passfix.py", [sid, f"{D}/structure_fix.json"], log=f"{d}/logs/st_passfix.log", check=False)
            run(PYR, f"{TOOLS}/wallfrag_self.py", [f"{D}/structure_fix.json"], log=f"{d}/logs/wallfrag.log", check=False)
            shutil.copy(f"{D}/structure_fix.json", f"{d}/l2_shell.json"); print("shell candidate A (st_fit closed shell) ->", f"{d}/l2_shell.json")
        except SystemExit:
            print("st_fit failed (e.g. EgoBody scan cut at 2.6 m -> 0 rooms): use candidate B")
    if cand in ("planes", "both"):
        run(PYR, "p1_shell_legacy.py", [sid], log=f"{d}/logs/l2b.log"); print("shell candidate B (mesh planes; closure = W200 lane) ->", f"{d}/l2_planes.json")
    print(run(PYR, f"{TOOLS}/base_summary.py", [sid, "--shells"], cwd=TOOLS)[1])


def c_objects(sid, a):
    need_base(sid); d = wd(sid); n = opt(a, "--n", "8")
    lock = f"{P1O}/_vlm.lock"     # same lock as P1: VLM concurrency stays within the indoor share
    r = subprocess.run(["flock", lock, PYR, "p1_l3.py", sid, n], cwd=SNAP, env=env(False), capture_output=True, text=True)
    open(f"{d}/logs/l3.log", "w").write(r.stdout + r.stderr)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); die("L3 failed")
    print(r.stdout[-2500:]); print("->", f"{d}/l3_objects.json  (VLM votes: l3_vlm.json, crops: l3_crops/)")


def c_humans(sid, a):
    need_base(sid); d = wd(sid)
    if not a: die("usage: gi humans SHELL.json")
    r, out, dt = run(PYR, "p1_l4.py", [sid, absp(a[0])], log=f"{d}/logs/l4.log"); print(out[-2500:]); print("->", f"{d}/l4_humans.json", f"({dt:.0f} s)")


def c_assemble(sid, a):
    need_base(sid); d = wd(sid)
    if len(a) < 2: die("usage: gi assemble SHELL.json OUT.json")
    r, out, dt = run(PYR, "p1_l7.py", [sid, absp(a[0]), absp(a[1])], log=f"{d}/logs/l7.log"); print(out[-2000:]); print("->", a[1])


def c_chain(sid, a):
    """the deterministic start (= P1 chain, run inside the workspace)"""
    d = wd(sid); t0 = time.time()
    c_base(sid, []); c_shell(sid, []); c_objects(sid, [])
    for S in ("shell", "planes"):
        f = f"{d}/l2_{S}.json"
        if not os.path.exists(f): continue
        c_humans(sid, [f]); c_assemble(sid, [f, f"{d}/cand_{S}/scene.json"])
    run(PYO, "p1_l6.py", [sid], gpu=True, log=f"{d}/logs/l6.log")
    shutil.copy(f"{d}/scene.json", f"{d}/start.json")
    print(open(f"{d}/chain.tsv").read()); print("start ->", f"{d}/start.json", f"({time.time() - t0:.0f} s)")


def c_chk(sid, a):
    if not a: die("usage: gi chk SCENE [--fix] [--only ...] [--start S] [--decisions D] [--no_cov]")
    d = wd(sid); sc = absp(a.pop(0)); st = opt(a, "--start") or (f"{d}/start.json" if os.path.exists(f"{d}/start.json") else sc)
    dec = opt(a, "--decisions") or (os.path.join(os.path.dirname(sc), "decisions.jsonl"))
    tag = time.strftime("%H%M%S"); out = f"{d}/g_out/chk_{tag}"
    args = ["--scene", sc, "--start", absp(st), "--pkg", f"{GOLD}/_pkgs/{sid}", "--out", out, "--key", f"{sid}_dsh"] + (["--decisions", dec] if os.path.exists(dec) else []) + a
    r, o, dt = run(PYO, "chk_in.py", args, gpu=True, log=f"{d}/logs/chk_{tag}.log")
    print(run(PYR, f"{TOOLS}/chk_summary.py", [f"{out}/chk_in.json"], cwd=TOOLS)[1]); print("->", out, f"({dt:.0f} s)")


def c_detect(sid, a):
    if not a: die("usage: gi detect SCENE [--only W221,...]")
    need_base(sid); d = wd(sid); only = opt(a, "--only")
    e = env(True)
    if only: e["P1_ONLY"] = only
    r = subprocess.run([PYO, "p1_l6.py", sid, "--detect", absp(a[0])], cwd=SNAP, env=e, capture_output=True, text=True)
    open(f"{d}/logs/detect.log", "w").write(r.stdout + r.stderr)
    if r.returncode: print(r.stderr[-3000:]); die("detect failed")
    res = json.loads(r.stdout.strip().splitlines()[-1]); f = f"{d}/g_out/detect_{time.strftime('%H%M%S')}.json"; json.dump(res, open(f, "w"), indent=1, default=str)
    print("counts", res["counts"]);
    for k, v in res["items"].items():
        for it in v[:8]: print(f"  {k} {json.dumps(it, default=str)[:220]}")
    print("->", f)


def c_lane(sid, a):
    if len(a) < 3: die("usage: gi lane WXXX SCENE OUT   (W216 W217 W218 W219 W220 W221 W222 W223 W224 W225)")
    need_base(sid); d = wd(sid)
    r, o, dt = run(PYO, f"{TOOLS}/lane_one.py", [sid, a[0], absp(a[1]), absp(a[2])], gpu=True, cwd=SNAP, log=f"{d}/logs/lane_{a[0]}.log")
    print(o.strip().splitlines()[-1] if o.strip() else "(no output)", f"({dt:.0f} s)")


def c_regen(sid, a):
    if len(a) < 3: die("usage: gi regen SCENE ID[,ID] OUT")
    need_base(sid); d = wd(sid)
    r, o, dt = run(PYO, f"{TOOLS}/lane_one.py", [sid, "REGEN:" + a[1], absp(a[0]), absp(a[2])], gpu=True, cwd=SNAP, log=f"{d}/logs/regen.log")
    print(o.strip()[-1500:], f"({dt:.0f} s)")


def c_errrank(sid, a):
    if not a: die("usage: gi errrank SCENE")
    d = wd(sid); f = f"{d}/g_out/errrank_{time.strftime('%H%M%S')}.json"
    r, o, dt = run(PYO, f"{DI}/ghs/errrank_seal.py" if os.environ.get("GHS_SEAL") == "1" else "errrank_in.py", [sid, absp(a[0]), "--json", f], gpu=True, log=f"{d}/logs/errrank.log"); print(o[-3000:]); print("->", f, f"({dt:.0f} s)")


def c_holes(sid, a):
    if not a: die("usage: gi holes SCENE")
    d = wd(sid); p = f"{d}/g_out/holes_{time.strftime('%H%M%S')}"
    r, o, dt = run(PYO, f"{DI}/ghs/hole_diag_seal.py" if os.environ.get("GHS_SEAL") == "1" else "hole_diag.py", [absp(a[0]), f"{GOLD}/_pkgs/{sid}", p], gpu=True, log=f"{d}/logs/holes.log"); print(o[-2500:]); print("->", p + ".png")


def c_cmp(sid, a):
    if len(a) < 2: die("usage: gi cmp F1,F2 NAME=SCENE [NAME=SCENE ...]")
    d = wd(sid); f = f"{d}/g_out/cmp_{time.strftime('%H%M%S')}.jpg"
    sc = [x.split("=", 1)[0] + "=" + absp(x.split("=", 1)[1]) for x in a[1:]]
    script = "cmp_render.py"
    if os.environ.get("GHS_SEAL") == "1":   # ghs test lanes only: no held-out frames, error map against the visible sensor depth
        sys.path.insert(0, f"{DI}/ghs"); import seal
        H = seal.held(sid); fr = [int(x) for x in a[0].split(",")]; ok = [x for x in fr if x not in H]; bad = [x for x in fr if x in H]
        if bad: print(f"frames {bad} are held out for scoring (no photo here); use the next frame number")
        if not ok: die("no frame left")
        a = [",".join(map(str, ok))] + a[1:]; script = f"{DI}/ghs/cmp_render_seal.py"
    r, o, dt = run(PYO, script, [sid, f, a[0]] + sc, gpu=True, log=f"{d}/logs/cmp.log"); print(o[-1200:]); print("->", f)


def c_orbit(sid, a):
    if not a: die("usage: gi orbit SCENE")
    d = wd(sid); f = f"{d}/g_out/orbit_{time.strftime('%H%M%S')}.jpg"
    r, o, dt = run(PYO, f"{TOOLS}/orbit_in.py", [absp(a[0]), f], gpu=True, cwd=TOOLS, log=f"{d}/logs/orbit.log"); print(o[-800:]); print("->", f, f"({dt:.0f} s)")


def c_metrics(sid, a):
    if not a: die("usage: gi metrics SCENE")
    r, o, dt = run(PYO, f"{TOOLS}/metric_one.py", [sid, absp(a[0])], gpu=True, cwd=SNAP); print(o.strip(), f"({dt:.0f} s)")


def c_wallfix(sid, a):
    if len(a) < 2: die("usage: gi wallfix SCENE OUT")
    r, o, dt = run(PYR, "det_wallfrag.py", [absp(a[0]), "--fix", absp(a[1])]); print(o[-1500:])


def c_match(sid, a):
    d = wd(sid); g = run(PYR, "-c", [f"import sys; sys.path.insert(0,'{SNAP}'); from tcommon import gold_scene; print(gold_scene('{sid}'))"], cwd=SNAP)[1].strip()
    f = f"{d}/g_out/match_{time.strftime('%H%M%S')}.json"
    r, o, dt = run(PYO, "match_gold.py", ["--gold", g, "--out", f, f"cand={absp(a[0])}"]); print(o[-1500:]); print("->", f)


def c_score(sid, a):
    print("score = chk (no fix) + match vs gold; use dsh_in/eval/ev_in.sh for the full three-way row (EVAL_PLAN_IN.md)")
    c_chk(sid, [a[0], "--start", a[0]]); c_match(sid, a)


CMDS = {k[2:]: v for k, v in globals().items() if k.startswith("c_")}

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(__doc__); sys.exit(0)
    cmd = argv.pop(0)
    if cmd not in CMDS: die(f"unknown command {cmd}; gi help")
    if cmd in EVAL_ONLY and os.environ.get("DSH_SESSION") == "1": die(f"`{cmd}` reads the gold of this segment: eval only, not available in a DS session")
    sid = sid_of(argv)
    if "P1_ESTFILL" not in os.environ and os.path.exists(f"{WS}/{sid}/base/estfill.npz"):
        os.environ["P1_ESTFILL"] = "1"      # P1 built this base with the estimated-depth cubes appended to the mesh (tri ids index past the scan mesh)
    try:
        CMDS[cmd](sid, argv)
    finally:
        if os.environ.get("GHS_SEAL") == "1":   # ghs test lanes only: coverage debug images are photo overlays, drop those of held-out frames
            sys.path.insert(0, f"{DI}/ghs"); import seal; seal.clean_outputs(f"{WS}/{sid}", sid)
