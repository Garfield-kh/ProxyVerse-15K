

import argparse, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "step2"))
import run_arm as RA
P = RA.P; V2 = f"{P}/blockout/gold_seqrun_v20/v2far"; S2 = f"{P}/blockout/gold_seqrun_v20/step2"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--pipe", default="far", choices=["far", "old"])
    ap.add_argument("--far", default="1"); ap.add_argument("--tag"); ap.add_argument("--pkg"); ap.add_argument("--install", action="store_true"); a = ap.parse_args()
    key = a.key; ds = key.split("_")[0]; tag = a.tag or a.pipe
    st = a.pkg or f"{V2}/_staging/{key}"; M = f"{st}/materials"; R = f"{V2}/{key}/init_{tag}"
    if a.pipe == "far":
        pdir = f"{HERE}/pipe_far/{ds}"
    else:
        pdir = f"{P}/code/blockout_gold/gold_seqrun_v20/step2/pipe_mf/nuscenes" if ds == "nuscenes" else f"{RA.PIPE}/{ds}/pipeline"
    if os.path.exists(f"{R}/run.json"):
        print("done already", R)
    else:
        if os.path.exists(R):
            shutil.move(R, f"{R}.stale_{int(time.time())}")
        os.makedirs(R); L = f"{R}/labelpack"
        t0 = time.time(); RA.view(M, L, False); t_view = time.time() - t0
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                   V2B_MAX_FACADES="3", V2B_FAR=a.far)
        t1 = time.time()
        r = subprocess.run([RA.PY, "-B", f"{pdir}/run_pipeline.py", L, f"{R}/scene_v03.json"], cwd=R, env=env,
                           stdout=open(f"{R}/pipe_stdout.txt", "w"), stderr=open(f"{R}/pipe_stderr.txt", "w"))
        t_pipe = time.time() - t1
        if r.returncode != 0:
            json.dump(dict(key=key, ok=False, stage="pipeline", rc=r.returncode), open(f"{R}/FAILED.json", "w")); sys.exit(2)
        t2 = time.time()
        r = subprocess.run([RA.PY, "-B", RA.CONV, "--replay", f"{R}/scene_v03.json", "--frames", f"{st}/referee/frames.json", "--images", f"{M}/frames_all",
                            "--outdoor", str(RA.OUTDOOR[ds]), "--out", f"{R}/init_old.json"], cwd=R, env=env,
                           stdout=open(f"{R}/conv_stdout.txt", "w"), stderr=open(f"{R}/conv_stderr.txt", "w"))
        t_conv = time.time() - t2
        if r.returncode != 0:
            json.dump(dict(key=key, ok=False, stage="conv", rc=r.returncode), open(f"{R}/FAILED.json", "w")); sys.exit(3)

        t3 = time.time()
        r = subprocess.run([RA.PY, "-B", f"{HERE}/hd/humans_v2.py", "--key", key, "--pkg", st, "--scene", f"{R}/init_old.json", "--tag", "init3"], cwd=R, env=env,
                           stdout=open(f"{R}/humans_stdout.txt", "w"), stderr=open(f"{R}/humans_stderr.txt", "w"))
        t_hum = time.time() - t3
        if r.returncode != 0:
            json.dump(dict(key=key, ok=False, stage="humans", rc=r.returncode), open(f"{R}/FAILED.json", "w")); sys.exit(5)
        sc = json.load(open(f"{R}/scene_v03.json")); E = sc.get("entities", [])
        nfar = sum(1 for e in E if e.get("far_v2")); src = {}
        for e in E:
            if e.get("far_v2"):
                s = (e.get("fit") or {}).get("far_source"); src[s] = src.get(s, 0) + 1
        json.dump(dict(key=key, ok=True, package=st, pipeline=pdir, pipe=a.pipe, V2B_FAR=a.far, n_entities_v03=len(E), n_far_facades=nfar, far_sources=src,
                       n_extra_facades=sum(1 for e in E if "#face" in str(e.get("id", ""))), secs=dict(view=round(t_view, 2), pipeline=round(t_pipe, 2), conv=round(t_conv, 2), humans=round(t_hum, 2)),
                       humans=open(f"{R}/humans_stdout.txt").read().strip()[-400:],
                       env="opendm python, OMP/BLAS threads 1, nice 19, CPU only", when=time.strftime("%F %T")), open(f"{R}/run.json", "w"), indent=1)
        print("ok", key, a.pipe, "far", a.far, round(t_pipe, 1), round(t_conv, 1), "far facades", nfar, src, flush=True)
    if a.install:
        assert a.pipe == "far" and a.far == "1"
        dst = f"{V2}/{key}/init_scene.json"
        if os.path.exists(dst):
            shutil.copy2(dst, f"{dst}.bak_{int(time.time())}")
        shutil.copy2(f"{R}/init_old.json", dst)
        if os.path.exists(f"{R}/poses.json"):
            pd = f"{V2}/{key}/poses.json"
            if os.path.exists(pd):
                shutil.copy2(pd, f"{pd}.bak_{int(time.time())}")
            shutil.copy2(f"{R}/poses.json", pd)
        print("installed", dst, flush=True)

if __name__ == "__main__":
    main()
