

import argparse, json, os, subprocess, sys, time
import numpy as np, cv2
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd")
import torch
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
FF = os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or __import__("sys").exit("ffmpeg not found: set FFMPEG to the ffmpeg binary (see README) or put ffmpeg on PATH")
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"
K = 2

def namebox(im, name):
    im[:26 * K, :] = 0
    cv2.putText(im, name, (6 * K, 19 * K), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * K, (0, 255, 255), K, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time(); st = f"{V2}/_staging/{a.key}"; os.makedirs(a.out, exist_ok=True)
    FT = json.load(open(f"{st}/referee/frames.json")); n = len(FT["frames"])
    t = [float(f.get("t", 0)) for f in FT["frames"]]
    fps = (n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 10.0
    w_ = 384 * K; h_ = int(round(w_ * FT["height"] / FT["width"] / 2)) * 2
    sd = os.path.dirname(a.base)
    specs = [("base", "original (delivered pick)", a.base), ("new", "+ temporal SMPL on GT boxes (ad_smpl)", a.new)]
    raster = GR.Raster("cuda"); pan = {}
    for tag, name, p in specs:
        sc = json.load(open(p)); assert len(sc["frames"]) == n, (p, len(sc["frames"]), n)
        scale = w_ * 1.0 / sc["width"]; d = {}
        for k in range(0, n, 16):
            ch = list(range(k, min(n, k + 16))); res = GR.passes(json.loads(json.dumps(sc)), ch, scale, raster=raster, scene_dir=sd, shade=True)
            for g in ch:
                d[g] = cv2.cvtColor(res[g][2], cv2.COLOR_RGB2BGR)
        pan[tag] = d; torch.cuda.empty_cache(); print(a.key, tag, "rendered", round(time.time() - t0), "s", flush=True)

    def fit(im):
        return cv2.resize(im, (w_, h_), interpolation=cv2.INTER_AREA) if im.shape[:2] != (h_, w_) else im.copy()

    W, H = 3 * w_, h_; tmp = f"{a.out}/row.tmp.mp4"
    enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6g}", "-i", "-",
                            "-c:v", "libx264", "-crf", "19", "-g", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", "-threads", "8", tmp], stdin=subprocess.PIPE)
    pick = set(list(range(n))[:: max(1, n // 4)][:4]); strip = []
    for f in range(n):
        ph = fit(cv2.imread(f"{st}/materials/frames_all/{f:05d}.jpg")); namebox(ph, f"photo  frame {f}")
        cells = [ph]
        for tag, name, p in specs:
            im = fit(pan[tag][f]); namebox(im, name); cells.append(im)
        row = np.ascontiguousarray(np.hstack(cells)); enc.stdin.write(row.tobytes())
        if f in pick:
            strip.append(row)
    enc.stdin.close(); assert enc.wait() == 0
    os.replace(tmp, f"{a.out}/row.mp4")
    cv2.imwrite(f"{a.out}/strip.jpg", cv2.resize(np.vstack(strip), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(dict(key=a.key, fps=fps, frames=n, size=[W, H], cell=[w_, h_], names=["photo"] + [s[1] for s in specs], scenes={s[0]: s[2] for s in specs},
                   renderer="gpu_render.passes(shade=True) + people_patch + hd_patch (= v2far/hd/render_hd.py)", crf=19, gop=2,
                   bytes=os.path.getsize(f"{a.out}/row.mp4"), sec=round(time.time() - t0)), open(f"{a.out}/row.json", "w"), indent=1)
    print("done", a.key, W, H, n, round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    main()
