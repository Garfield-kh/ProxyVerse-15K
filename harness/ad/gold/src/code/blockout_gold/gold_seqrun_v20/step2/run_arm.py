                     








import argparse, json, os, shutil, subprocess, sys, time
P = os.environ["V2B_PROJ"]
O = f"{P}/blockout/init_seq_vs_clip_v20"
PY = os.environ.get("PV_PY_MAIN", sys.executable)
PIPE = f"{P}/blockout/gold/expert_teacher"
CONV = f"{P}/code/blockout_gold/blk_v17/conv_v03_old.py"
OUTDOOR = {"waymo": 1, "nuscenes": 1, "ca1m": 0, "scannetpp": 0}
BC = ("objects_boxcheck_v16.json", "objects_boxcheck_dyn_v16.json")


def view(M, L, strip):
    os.makedirs(L, exist_ok=True)
    for n in os.listdir(M):
        if n in ("frames", "frames_all"):
            continue
        if n == "labels" and strip:
            os.makedirs(f"{L}/labels", exist_ok=True)
            for m in os.listdir(f"{M}/labels"):
                s = f"{M}/labels/{m}"; d = f"{L}/labels/{m}"
                if m == "objects_merged.json":
                    J = json.load(open(s))
                    for o in J["objects"]:
                        o.pop("boxcheck", None); o.pop("boxcheck_dyn", None)
                    J["note_v20"] = "boxcheck / boxcheck_dyn removed (arm a_nb)"
                    json.dump(J, open(d, "w"))
                elif os.path.isdir(s) and os.path.exists(f"{s}/meta.json"):                         
                    os.makedirs(d, exist_ok=True)
                    for f in os.listdir(s):
                        if f not in BC:
                            os.symlink(f"{s}/{f}", f"{d}/{f}")
                else:
                    os.symlink(s, d)
        else:
            os.symlink(f"{M}/{n}", f"{L}/{n}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", required=True, choices=["a", "a_nb", "b", "b_tuned", "a_tuned"])
    ap.add_argument("--pipe", default=None, help="pipeline dir override (only for the separately-labelled tuned reference run)")
    a = ap.parse_args(); key, arm = a.key, a.arm; ds = key.split("_")[0]
    st = f"{O}/staging/{'b' if arm.startswith('b') else 'a'}/{key}"; M = f"{st}/materials"
    R = f"{O}/runs/{key}/{arm}"
    if os.path.exists(f"{R}/run.json"):
        print("done already", key, arm); return
    if os.path.exists(R):
        shutil.move(R, f"{R}.stale_{int(time.time())}")
    os.makedirs(R); L = f"{R}/labelpack"
    t0 = time.time(); view(M, L, arm == "a_nb"); t_view = time.time() - t0
    pipe = a.pipe or f"{PIPE}/{ds}/pipeline"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    t1 = time.time()
    r = subprocess.run([PY, "-B", f"{pipe}/run_pipeline.py", L, f"{R}/scene_v03.json"], cwd=R, env=env,
                       stdout=open(f"{R}/pipe_stdout.txt", "w"), stderr=open(f"{R}/pipe_stderr.txt", "w"))
    t_pipe = time.time() - t1
    if r.returncode != 0:
        json.dump(dict(key=key, arm=arm, ok=False, stage="pipeline", rc=r.returncode), open(f"{R}/FAILED.json", "w")); sys.exit(2)
    t2 = time.time()
    r = subprocess.run([PY, "-B", CONV, "--replay", f"{R}/scene_v03.json", "--frames", f"{st}/referee/frames.json", "--images", f"{M}/frames_all",
                        "--outdoor", str(OUTDOOR[ds]), "--out", f"{R}/init_old.json"], cwd=R, env=env,
                       stdout=open(f"{R}/conv_stdout.txt", "w"), stderr=open(f"{R}/conv_stderr.txt", "w"))
    t_conv = time.time() - t2
    if r.returncode != 0:
        json.dump(dict(key=key, arm=arm, ok=False, stage="conv", rc=r.returncode), open(f"{R}/FAILED.json", "w")); sys.exit(3)
    sc = json.load(open(f"{R}/scene_v03.json"))
    json.dump(dict(key=key, arm=arm, ok=True, package=st, pipeline=pipe, n_entities_v03=len(sc.get("entities", [])),
                   secs=dict(view=round(t_view, 2), pipeline=round(t_pipe, 2), conv=round(t_conv, 2)),
                   env="main python, OMP/BLAS threads 1, nice 19, CPU only", when=(time.strftime("%F %T") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)), open(f"{R}/run.json", "w"), indent=1)
    print("ok", key, arm, round(t_pipe, 1), round(t_conv, 1), flush=True)


if __name__ == "__main__":
    main()
