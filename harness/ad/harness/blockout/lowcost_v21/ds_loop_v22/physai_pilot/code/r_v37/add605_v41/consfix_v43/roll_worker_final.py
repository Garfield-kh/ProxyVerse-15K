#!/usr/bin/env python3
"""roll_worker_final.py: FINAL unified consistency rollout worker (training + gold use the same rules).
Rules = consfix_final.py (consfix.py d,a,b,c + e out-of-frame hole interpolation; merges by mapped category, vehicle<->car allowed)
with the per-segment no-regression fallback (every stats.py consistency metric must not get worse; fewer rules otherwise; none = original).
Per seg (claim = mkdir OUT/.claim_f/<seg>, done marker OUT/<seg>/DONE_F, stop = OUT/STOP_F or OUT/STOP_F_<TAG>):
  scene_v2f.json (final scene, always written) + fix_log_f.json + metrics_f.json
  changed = final scene differs from the original scene in any box (cons_fix flags ignored)
    not changed -> result 'same' (table keeps the original scene + clip)
    changed and an old consfix render exists (OUT/<seg>/clean_v2.json + DONE, rendered from scene_v2.json) and no --render_all
               -> result 'reuse_v2' (clip = clean_v2.mp4, render_scene = scene_v2.json; checked by the 20-seg sample re-render)
    otherwise  -> render clean_v2f.mp4 from scene_v2f.json, frame count must equal input frames -> result 'render'
  sidecar OUT/<seg>/clean_v2f.json: result, clean_mp4, nframes, render_scene_json, render_scene_sha1, scene_json, scene_sha1 (final), src.
  one line per seg in OUT/done_f.tsv; failures in OUT/fail_f.tsv.
python roll_worker_final.py --gpu G --list FILE --tag HOST_TAG [--out DIR] [--table TSV] [--minfree 20000] [--render_all]"""
import argparse, csv, hashlib, itertools, json, os, subprocess, sys, time
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
A = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41')
HERE = os.path.dirname(os.path.abspath(__file__))
FP = os.environ.get("FFPROBE", "ffprobe")
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", required=True); ap.add_argument("--list", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--out", default=A + "/export/consfix_v43"); ap.add_argument("--table", default=A + "/export/pairs_all_v43_v6.tsv")
ap.add_argument("--minfree", type=int, default=20000); ap.add_argument("--render_all", action="store_true")
a = ap.parse_args(); E = a.out
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu; os.environ["HG_TORCH_GPUS"] = a.gpu
sys.path.insert(0, A + "/export/dist_v43"); import stats as ST
sys.path.insert(0, A.replace("/r_v37/add605_v41", "/code/r_v37/add605_v41") + "/clean_fpv"); import render_clean_fpv as RC
rows = {r["seg"]: r for r in csv.DictReader(open(a.table), delimiter="\t")}
KEYS = ["popin_veh", "popin_ped", "popout_veh", "popout_ped", "hole_tracks_veh", "hole_frames_veh", "hole_tracks_ped", "idsw_veh", "idsw_ped",
        "jump_pos_veh", "jump_yaw_veh", "jump_pos_ped", "jump_tracks_veh", "jump_tracks_ped", "static_popinout"]
ORDER = ["d," + ",".join(c) for n in (4, 3, 2, 1) for c in itertools.combinations("aebc", n)] + ["d"]
now = lambda: time.strftime("%m-%d_%H:%M:%S", time.localtime())
for d in ("/.claim_f", "/log", "/_trash/claim_f"): os.makedirs(E + d, exist_ok=True)
LOG = open(f"{E}/log/rollf_{a.tag}g{a.gpu}_{os.getpid()}.log", "a")
STOPS = [E + "/STOP_F", E + "/STOP_F_" + a.tag.upper()]
stopped = lambda: any(os.path.exists(x) for x in STOPS)
def log(s): LOG.write(f"{now()} {s}\n"); LOG.flush()
sha1 = lambda p: hashlib.sha1(open(p, "rb").read()).hexdigest()


def met(scene):
    m = ST.scan_one({"seg": "x", "scene": scene, "input_frames_dir": ""}).get("cons", {}); return {k: int(m.get(k, 0)) for k in KEYS}


def canon(p):
    d = json.load(open(p)); d.pop("cons_fix_1114", None)
    for o in d.get("objects", []):
        o.pop("cons_fix", None)
        bx = o.get("boxes")
        if bx:
            for b in bx: b.pop("cons_fix", None)
            o["boxes"] = sorted(bx, key=lambda b: b.get("frame", -1))
    return json.dumps(d, sort_keys=True)


def nframes(p):
    r = subprocess.run([FP, "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", p],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try: return int(r.stdout.strip())
    except Exception: return -1


def free_mb():
    r = subprocess.run(["nvidia-smi", "-i", a.gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try: return int(r.stdout.strip())
    except Exception: return 0


raster = None
for seg in [l.strip() for l in open(a.list) if l.strip()]:
    if stopped(): log("STOP"); break
    od = f"{E}/{seg}"
    if os.path.exists(od + "/DONE_F"): continue
    try: os.mkdir(f"{E}/.claim_f/{seg}")
    except FileExistsError: continue
    t0 = time.time(); r = rows[seg]; src = r["scene_json"]
    try:
        os.makedirs(od, exist_ok=True)
        mb = met(src); tried = []; fx = ""
        for f in ORDER:
            p = subprocess.run([sys.executable, HERE + "/consfix_final.py", "--scene", src, "--seg", seg, "--out", E, "--fixes", f],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if p.returncode: raise RuntimeError("consfix_final: " + p.stderr[-300:])
            ma = met(od + "/scene_v2f.json"); worse = {k: [mb[k], ma[k]] for k in KEYS if ma[k] > mb[k]}
            tried.append({"fixes": f, "worse": worse})
            if not worse: fx = f; break
        if not fx:  # nothing safe -> final scene = original
            json.dump(json.load(open(src)), open(od + "/scene_v2f.json", "w")); ma = dict(mb)
            json.dump({"seg": seg, "fixes": [], "merge": [], "yaw": [], "backfill": [], "teleport": [], "mask": [], "holefill": []}, open(od + "/fix_log_f.json", "w"))
        L = json.load(open(od + "/fix_log_f.json")); L["safe"] = {"chosen": fx, "tried": tried, "before": mb, "after": ma}
        json.dump(L, open(od + "/fix_log_f.json", "w"), indent=1)
        json.dump({"before": mb, "after": ma, "fixes": fx}, open(od + "/metrics_f.json", "w"), indent=1)
        changed = canon(od + "/scene_v2f.json") != canon(src)
        fsha = sha1(od + "/scene_v2f.json")
        car = {"seg": seg, "scene_json": od + "/scene_v2f.json", "scene_sha1": fsha, "src_scene_json": (src if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(src)), "src_scene_sha1": sha1(src),
               "fixes": fx, "consfix": (HERE + "/consfix_final.py" if os.environ.get("PV_PROVENANCE_HOST") == "1" else "consfix_final.py"), "worker": (os.path.abspath(__file__) if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(__file__)), "time": (now() if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)}
        nf = ""; old = od + "/clean_v2.json"
        if not changed:
            car.update(result="same", clean_mp4=r.get("clean_mp4", ""), render_scene_json=(src if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(src)), render_scene_sha1=car["src_scene_sha1"])
        elif os.path.exists(old) and os.path.exists(od + "/clean_v2.mp4") and not a.render_all:
            j = json.load(open(old)); rs = sha1(j["scene_json"])
            if rs != j["scene_sha1"]: raise RuntimeError("old sidecar sha1 mismatch")
            car.update(result="reuse_v2", clean_mp4=j["clean_mp4"], nframes=j.get("nframes"), render_scene_json=j["scene_json"], render_scene_sha1=rs)
            nf = j.get("nframes", "")
        else:
            waited = 0
            while free_mb() < a.minfree:
                if stopped(): raise RuntimeError("STOP while waiting")
                if waited and waited % 900 == 0: open(E + "/WAITING_F.txt", "a").write(f"{now()} {a.tag}g{a.gpu} waited {waited}s for {a.minfree}MB\n")
                time.sleep(30); waited += 30
            if raster is None: raster = RC.RG.GR.Raster("cuda")
            tmp = od + "/clean_v2f.tmp.mp4"
            RC.clean(seg, od + "/scene_v2f.json", tmp, raster=raster)
            nin = len([f for f in os.listdir(r["input_frames_dir"]) if not f.startswith(".")])
            nf = nframes(tmp)
            if nf != nin: raise RuntimeError(f"frames={nf} input={nin}")
            os.replace(tmp, od + "/clean_v2f.mp4")
            if sha1(od + "/scene_v2f.json") != fsha: raise RuntimeError("scene_v2f changed during render")
            car.update(result="render", clean_mp4=od + "/clean_v2f.mp4", nframes=nf, render_scene_json=od + "/scene_v2f.json", render_scene_sha1=fsha)
        json.dump(car, open(od + "/clean_v2f.json", "w"), indent=1)
        open(od + "/DONE_F", "w").write(now() if os.environ.get("PV_STAMP_OUTPUTS") == "1" else "done")
        nhf = L.get("n_holefill_frames", 0)
        open(E + "/done_f.tsv", "a").write("\t".join(map(str, [seg, car["result"], fx, L.get("n_merge", 0), L.get("n_yaw", 0), L.get("n_backfill", 0),
                                                                 L.get("n_teleport_tracks", 0), nhf, len(L.get("mask", [])), nf, round(time.time() - t0, 1),
                                                                 f"{a.tag}g{a.gpu}", now()])) + "\n")
        log(f"{seg} {car['result']} nf={nf} {time.time()-t0:.0f}s")
    except Exception as x:
        log(f"{seg} FAIL {repr(x)[:300]}")
        open(E + "/fail_f.tsv", "a").write(f"{seg}\t{repr(x)[:300]}\t{a.tag}g{a.gpu}\t{now()}\n")
        raster = None
    finally:
        try: os.rename(f"{E}/.claim_f/{seg}", f"{E}/_trash/claim_f/{seg}.{int(time.time())}")
        except Exception: pass
log("exit")
