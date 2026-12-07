#!/usr/bin/env python
"""Single-segment first-person render of a scene json with the AD scene renderer of the release (render_gn -> gpu_render passes(shade=True)
+ people_patch + hd_patch, tape_render.install, paint colours for markings); libx264 crf 18 -g 10 yuv420p preset medium, 3 threads,
-r fps from the camera t. Cameras / real frames of the segment come from EXT_CAMS / EXT_FRAMES (prep.py output).
env: EXT_CAMS=<W>/v2p_in/cams, EXT_FRAMES=<W>/data/<key>/frames (required); FFMPEG / FFPROBE (default on PATH);
     PV_RENDER_GN_DIR (directory of render_gn.py), PV_TAPE_DIR (directory of tape_render.py) and PV_RENDER_PATH (further directories of the
     renderer modules, separated by os.pathsep). The renderer is in harness/ad/gold/ (see harness/README.md).
  python pipeline/edit_render.py --key K --scene S.json --out OUT.mp4 [--device cpu|cuda --gpu <id>] [--chunk 16] [--png_frames 0,50] [--max_frames N]"""
import argparse, json, os, subprocess, sys, time, hashlib
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu"); ap.add_argument("--gpu", default=""); ap.add_argument("--crf", type=int, default=18)
ap.add_argument("--threads", type=int, default=3); ap.add_argument("--chunk", type=int, default=16); ap.add_argument("--png_frames", default="")
ap.add_argument("--max_frames", type=int, default=0)
a = ap.parse_args()
if a.device == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""
else: os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu; os.environ["HG_TORCH_GPUS"] = a.gpu
GN = os.environ.get("PV_RENDER_GN_DIR"); TP = os.environ.get("PV_TAPE_DIR")
if not GN or not TP:
    sys.exit("set PV_RENDER_GN_DIR and PV_TAPE_DIR (and PV_RENDER_PATH for the other renderer modules); the renderer is in harness/ad/gold/, see harness/README.md")
sys.path.insert(0, GN); sys.path.insert(0, TP)
# other renderer modules: gpu_render + prim_shapes, people_patch, hd_patch, pp_tape2, pp_tape, person_tape
for _d in [d for d in os.environ.get("PV_RENDER_PATH", "").split(os.pathsep) if d]:
    sys.path.append(_d)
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
FF = os.environ.get("FFMPEG", "ffmpeg"); FP = os.environ.get("FFPROBE") or (FF[:-6] + "ffprobe" if FF.endswith("ffmpeg") else "ffprobe")
def cams(k):
    return json.load(open(os.path.join(os.environ["EXT_CAMS"], k + ".json"))), os.environ["EXT_FRAMES"]
def nframes(p):
    r = subprocess.run([FP, "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets,width,height", "-of", "csv=p=0", p],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try: w, h, n = r.stdout.strip().split(","); return int(n), int(w), int(h)
    except Exception: return -1, -1, -1

k, scene = a.key, a.scene
t0 = time.time(); C, fa = cams(k); CF = C["frames"]; n = len(CF)
files = sorted(f for f in os.listdir(fa) if not f.startswith("."))
assert len(files) == n, ("input frames", len(files), n)
W, H = int(C["width"]), int(C["height"])
PH, PW = H % 2, W % 2; VW, VH = W + PW, H + PH
t = [float(f["t"]) for f in CF]; fps = (n - 1) / (t[-1] - t[0])
_raw = open(scene, "rb").read(); ssha = hashlib.sha1(_raw).hexdigest(); sc = json.loads(_raw); sd = os.path.dirname(scene)
assert len(sc["frames"]) == n, ("scene frames", len(sc["frames"]), n)
dev = 0.0; cam_override = bool(sc.get("_edit_camera_override"))
for i, fr in enumerate(sc["frames"]):
    dv = float(np.abs(np.array(fr["c2w"], float)[:3, 3] - np.array(CF[i]["c2w"], float)[:3, 3]).max()); dev = max(dev, dv)
    if cam_override:   # the scene carries its own per-frame c2w (to_ctl_scene.py: fixground-shifted cameras); K from cam file
        fr["K"] = CF[i]["K"]
    else:
        assert dv < 0.05, ("c2w", i, dv)
        fr["K"] = CF[i]["K"]; fr["c2w"] = CF[i]["c2w"]
sc["width"], sc["height"] = W, H
NR = a.max_frames or n
tmp = a.out + ".part.mp4"
enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{VH}", "-r", f"{fps:.6f}", "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                        "-threads", str(a.threads), tmp], stdin=subprocess.PIPE)
raster = GR.Raster(a.device); tr = 0.0
if a.device != "cpu": print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), torch.cuda.get_device_name(0), flush=True)
pngs = set(int(x) for x in a.png_frames.split(",") if x != "")
for s in range(0, NR, a.chunk):
    ch = list(range(s, min(NR, s + a.chunk))); t1 = time.time()
    res = GR.passes(json.loads(json.dumps(sc)), ch, 1.0, raster=raster, scene_dir=sd, shade=True); tr += time.time() - t1
    for g in ch:
        im = res[g][2]; im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
        im = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR)
        if im.shape[:2] != (H, W): raise RuntimeError(f"render size {im.shape} != {W}x{H}")
        if PH or PW: im = np.pad(im, ((0, PH), (0, PW), (0, 0)), mode="edge")
        if g in pngs: cv2.imwrite(f"{a.out}.raw{g:05d}.png", im)
        enc.stdin.write(np.ascontiguousarray(im).tobytes())
    del res
    print(f"chunk {s} done {time.time()-t0:.0f}s", flush=True)
enc.stdin.close(); assert enc.wait() == 0
if hashlib.sha1(open(scene, "rb").read()).hexdigest() != ssha: raise RuntimeError("scene changed during render")
nf, vw, vh = nframes(tmp)
if (nf, vw, vh) != (NR, VW, VH): raise RuntimeError(f"check frames={nf} want={NR} size={vw}x{vh} want {VW}x{VH}")
json.dump(dict(key=k, n_frames=NR, width=VW, height=VH, input_width=W, input_height=H, pad_bottom=PH, pad_right=PW, fps=fps, cam_dev_m=dev,
               cam_override=cam_override, input_frames_dir=fa, scene=scene, scene_sha1=ssha, device=a.device, render_s=tr,
               renderer="edit_render.py (render_gn/gpu_render passes shade=True + people/hd patch + tape_render + paint)"),
          open(a.out + ".frames.json", "w"), indent=1)
peak = torch.cuda.max_memory_reserved() / 2**20 if a.device != "cpu" else 0
os.replace(tmp, a.out); print(f"peak_MiB={peak:.0f}", "OK", k, NR, VW, VH, f"{fps:.4f}", f"{time.time()-t0:.0f}s")
