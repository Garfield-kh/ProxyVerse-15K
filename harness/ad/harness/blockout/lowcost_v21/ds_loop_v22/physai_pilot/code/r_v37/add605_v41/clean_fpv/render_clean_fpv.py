#!/usr/bin/env python
"""render_clean_fpv.py (p18, for blockout-to-video training): clean first-person blockout video. = single-scene version of aspect169/render_nup169.py:
  Replace camera per frame with aspect169/<K>/cams169.json (aligned per frame with aspect169/<K>/frames), output only first-person view, no photo grid, no text labels, default 1024x576, frame rate from t in cams169 (10fps), 200 frames.
  python render_clean_fpv.py --key K --scene S.json --out FILE.mp4 [--w 1024] [--crf 18] [--threads 3]
  Can also be imported by other render pipelines and call clean(key, scene_dict_or_path, out, raster=...) to reuse an already built raster ("write clean clip in the same render pass").
  Original render_nup169.py unchanged."""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/gold_new'))
import render_gn as RG
import numpy as np, cv2
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
FF = os.environ.get("FFMPEG", "ffmpeg")

def clean(key, scene, out, w=1024, crf=18, threads=3, raster=None):
    t0 = time.time(); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    C = json.load(open(f"{PP}/aspect169/{key}/cams169.json")); n = len(C["frames"]); t = [float(f["t"]) for f in C["frames"]]
    fps = (n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 10.0
    h = int(round(w * C["height"] / C["width"] / 2)) * 2
    sd = os.path.dirname(scene) if isinstance(scene, str) else "."
    sc = json.load(open(scene)) if isinstance(scene, str) else json.loads(json.dumps(scene))
    assert len(sc["frames"]) == n, (key, len(sc["frames"]), n)
    for i, fr in enumerate(sc["frames"]):
        assert np.allclose(np.array(fr["c2w"])[:3, 3], np.array(C["frames"][i]["c2w"])[:3, 3], atol=1e-3), (key, i)
        fr["K"] = C["frames"][i]["K"]
    sc["width"], sc["height"] = C["width"], C["height"]
    raster = raster or RG.GR.Raster("cuda")
    pan = RG.render_all(sc, list(range(n)), w * 1.0 / sc["width"], raster, sd)
    tmp = out + ".tmp.mp4"
    enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6g}", "-i", "-",
                            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                            "-threads", str(threads), tmp], stdin=subprocess.PIPE)
    for f in range(n):
        im = pan[f]
        if im.shape[:2] != (h, w): im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        enc.stdin.write(np.ascontiguousarray(im).tobytes())
    enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, out)
    return n, w, h, fps, time.time() - t0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=1024); ap.add_argument("--crf", type=int, default=18); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    n, w, h, fps, dt = clean(a.key, a.scene, a.out, a.w, a.crf, a.threads)
    print("done", a.key, n, "frames", f"{w}x{h}", f"{fps:.3g}fps", round(dt, 1), "s", flush=True)
