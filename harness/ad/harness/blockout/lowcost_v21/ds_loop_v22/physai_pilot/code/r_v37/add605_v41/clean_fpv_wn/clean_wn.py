#!/usr/bin/env python
"""clean_wn.py (fix #2, new file; render_clean_fpv.py / val64 render_nup.py untouched).
Clean first-person blockout video for Waymo / nuScenes (training pairs), spec = PhysicalAI clean_mp4:
  - no label / watermark / text (render_nup's RG.namebox is not called; nothing else draws text in GR.passes)
  - camera per frame = v2far _staging/<k>/materials/cameras.json (same K/c2w as frames_all/<i>.jpg; Waymo frames are
    undistorted pinhole (adapter_waymo cv2.initUndistortRectifyMap newK=K), nuScenes CAM_FRONT keyframes+sweeps, pinhole)
  - resolution = cameras.json width x height (= input frame size, native, no rescale); frame i <-> frames_all/<i:05d>.jpg
  - fps = (n-1)/(t_last-t_first) from cameras.json t (per segment); sidecar <k>.frames.json lists t + source file per frame
  - accepted only if mp4 packet count == number of files in frames_all, and scene frames == cameras frames with matching c2w
  - renderer = render_gn (gpu_render passes shade=True, people/hd patches) + tape_render + render_mk marking colours (= v7 cell look)
Worker: python clean_wn.py --gpu G --jobs JOBS.tsv --out E   (JOBS lines: key<TAB>scene.json<TAB>sub (nongold|gold))
  claim E/.claim/<sub>__<k>; output E/<sub>/<k>.mp4 (+ .frames.json); E/done.tsv; stop: E/STOP or E/STOP_<host20> (exits after current segment)."""
import argparse, json, os, socket, subprocess, sys, time
GN = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/gold_new')
sys.path.insert(0, GN); sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/tape_v36'))
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", required=True); ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--crf", type=int, default=18); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--chunk", type=int, default=16); ap.add_argument("--tag", default="")
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu; os.environ["HG_TORCH_GPUS"] = a.gpu
import numpy as np, cv2, torch
import render_gn as RG, tape_render
tape_render.install(RG.GR); GR = RG.GR
_sm0 = GR.surface_meshes; PAINT = ("marking", "crosswalk", "road_marking")
def _sm_paint(o, cache):
    r = _sm0(o, cache); c = o.get("color")
    if o.get("category") in PAINT and isinstance(c, (list, tuple)) and len(c) >= 3 and all(isinstance(v, (int, float)) for v in c[:3]):
        return [(V, F, tuple(float(v) for v in c[:3])) for V, F, _ in r]
    return r
GR.surface_meshes = _sm_paint
V2 = RG.V2; E = a.out; FF = os.environ.get("FFMPEG", "ffmpeg"); FP = os.environ.get("FFPROBE", "ffprobe")
HOST = a.tag or socket.gethostname()[:20]   # tag (hosts): hostnames share a 20-char prefix
now = lambda: time.strftime("%m-%d_%H:%M:%S", time.localtime())
os.makedirs(f"{E}/log", exist_ok=True); os.makedirs(f"{E}/.claim", exist_ok=True); os.makedirs(f"{E}/_trash/claim", exist_ok=True)
L = open(f"{E}/log/{HOST}.g{a.gpu}.{os.getpid()}.log", "a")
def log(s): L.write(f"{now()} {s}\n"); L.flush()
def nframes(p):
    r = subprocess.run([FP, "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets,width,height", "-of", "csv=p=0", p],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try: w, h, n = r.stdout.strip().split(","); return int(n), int(w), int(h)
    except Exception: return -1, -1, -1

PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
def cams(k):
    """camera source + input frame dir. waymo/nuscenes: v2far _staging cameras.json + materials/frames_all (native size).
    physai: aspect169/<k>/cams169.json + aspect169/<k>/frames (same as PhysicalAI clean_mp4 / render_clean_fpv.py)."""
    if k.startswith("physai_"):
        C = json.load(open(f"{PP}/aspect169/{k}/cams169.json")); return C, f"{PP}/aspect169/{k}/frames"
    st = f"{V2}/_staging/{k}"; return json.load(open(f"{st}/materials/cameras.json")), f"{st}/materials/frames_all"

def one(k, scene, sub, raster):
    t0 = time.time(); C, fa = cams(k); CF = C["frames"]; n = len(CF)
    files = sorted(f for f in os.listdir(fa) if not f.startswith("."))
    assert len(files) == n, ("input frames", len(files), n)
    W, H = int(C["width"]), int(C["height"])
    im0 = cv2.imread(f"{fa}/{files[0]}"); assert im0.shape[:2] == (H, W), ("input size", im0.shape, W, H)
    # H.264 yuv420p needs even sizes: pad (never rescale) one replicated row/col at bottom/right if odd; K unchanged, pixel grid identical.
    PH, PW = H % 2, W % 2; VW, VH = W + PW, H + PH
    t = [float(f["t"]) for f in CF]; fps = (n - 1) / (t[-1] - t[0])
    sc = json.load(open(scene)); sd = os.path.dirname(scene)
    assert len(sc["frames"]) == n, ("scene frames", len(sc["frames"]), n)
    for i, fr in enumerate(sc["frames"]):
        assert np.allclose(np.array(fr["c2w"], float)[:3, 3], np.array(CF[i]["c2w"], float)[:3, 3], atol=1e-3), ("c2w", i)
        fr["K"] = CF[i]["K"]; fr["c2w"] = CF[i]["c2w"]
    sc["width"], sc["height"] = W, H
    os.makedirs(f"{E}/{sub}", exist_ok=True); out = f"{E}/{sub}/{k}.mp4"; tmp = f"{E}/.claim/{sub}__{k}/{k}.mp4"
    enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{VH}", "-r", f"{fps:.6f}", "-i", "-",
                            "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                            "-threads", str(a.threads), tmp], stdin=subprocess.PIPE)
    torch.cuda.reset_peak_memory_stats(); tr = 0.0
    for s in range(0, n, a.chunk):
        ch = list(range(s, min(n, s + a.chunk))); t1 = time.time()
        res = GR.passes(json.loads(json.dumps(sc)), ch, 1.0, raster=raster, scene_dir=sd, shade=True); tr += time.time() - t1
        for g in ch:
            im = res[g][2]; im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
            im = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR)
            if im.shape[:2] != (H, W): raise RuntimeError(f"render size {im.shape} != {W}x{H}")
            if PH or PW: im = np.pad(im, ((0, PH), (0, PW), (0, 0)), mode="edge")
            enc.stdin.write(np.ascontiguousarray(im).tobytes())
        del res
    enc.stdin.close(); assert enc.wait() == 0
    peak = torch.cuda.max_memory_reserved() / 2**20; torch.cuda.empty_cache()
    nf, vw, vh = nframes(tmp)
    if (nf, vw, vh) != (n, VW, VH): raise RuntimeError(f"check frames={nf} input={n} size={vw}x{vh} want {VW}x{VH}")
    json.dump(dict(key=k, n_frames=n, width=VW, height=VH, input_width=W, input_height=H, pad_bottom=PH, pad_right=PW, fps=fps, input_frames_dir=fa, scene=scene,
                   frames=[dict(i=i, file=files[i], t=t[i], K=CF[i]["K"]) for i in range(n)]), open(f"{E}/{sub}/{k}.frames.json.tmp", "w"))
    os.replace(f"{E}/{sub}/{k}.frames.json.tmp", f"{E}/{sub}/{k}.frames.json"); os.replace(tmp, out)
    return n, VW, VH, fps, time.time() - t0, tr, peak

raster = None; jobs = [l.rstrip("\n").split("\t") for l in open(a.jobs) if l.strip()]
log(f"start gpu{a.gpu} jobs={len(jobs)}")
for k, scene, sub in jobs:
    if os.path.exists(f"{E}/STOP") or os.path.exists(f"{E}/STOP_{HOST}"): log("STOP seen"); break
    if os.path.exists(f"{E}/{sub}/{k}.mp4"): continue
    c = f"{E}/.claim/{sub}__{k}"
    try: os.mkdir(c); open(f"{c}/who", "w").write(f"{HOST} {os.getpid()} gpu{a.gpu} {now()}\n")
    except FileExistsError: continue
    try:
        if raster is None: raster = GR.Raster("cuda")
        n, W, H, fps, dt, tr, peak = one(k, scene, sub, raster)
        with open(f"{E}/done.tsv", "a") as f: f.write(f"{k}\t{sub}\t{n}\t{W}x{H}\t{fps:.4f}\t{dt:.1f}\t{tr:.1f}\t{peak:.0f}\tg{a.gpu}\t{HOST}\t{now()}\t{scene}\n")
        os.rename(c, f"{E}/_trash/claim/{sub}__{k}.done.{int(time.time())}"); log(f"{k} OK n={n} {W}x{H} fps={fps:.3f} {dt:.0f}s render={tr:.0f}s peak={peak:.0f}MiB")
    except Exception as x:
        log(f"{k} FAIL {repr(x)[:300]}")
        with open(f"{E}/fail.tsv", "a") as f: f.write(f"{k}\t{sub}\t{repr(x)[:200]}\t{HOST}\t{now()}\n")
        try: os.rename(c, f"{E}/_trash/claim/{sub}__{k}.fail.{int(time.time())}")
        except Exception: pass
        raster = None; torch.cuda.empty_cache()
log("exit")
