

import argparse, json, os, subprocess, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FF = "ffmpeg"
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("gpu"); ap.add_argument("--auto", default=""); ap.add_argument("--auto_name", default="automation")
ap.add_argument("--post", default=(__import__('os').environ['V2B_PROJ'] + "/data/indoor_v30/gold/post")); a = ap.parse_args()
O = f"{a.post}/{a.key}"; rj = json.load(open(f"{O}/row.json")); W, H = rj["size"]; cw = W // 5
cells = [f"init={rj['start']}"] + ([f"auto={a.auto}"] if a.auto else [])
need = [c for c in cells for t in ("view", "orb") if not os.path.exists(f"{O}/{t}_{c.split('=')[0]}.mp4")]
if need:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, HG_TORCH_GPUS=a.gpu, OMP_NUM_THREADS="2")
    cmd = [sys.executable, f"{HERE}/render_in.py", "--start", rj["start"], "--std", rj["std"], "--out", O, "--tag", a.key, "--cw", str(cw), "--fps", str(rj["fps"]), "--extra_cells", ",".join(dict.fromkeys(need))]
    if "maxf" in rj: cmd += ["--maxf", str(rj["maxf"])]
    subprocess.check_call(cmd, cwd=HERE, env=env)
ver = "fb" if rj.get("fb") and os.path.exists(rj["fb"]) else "std"
try: ver = json.load(open(f"{O}/accepted.json"))["version"]
except Exception: pass
gold_col = 3 if rj.get("fb") and os.path.exists(rj["fb"]) else 2
row = cv2.VideoCapture(f"{O}/row.mp4"); caps = {t: cv2.VideoCapture(f"{O}/{t}.mp4") for t in ["view_init", "orb_init"] + (["view_auto", "orb_auto"] if a.auto else [])}
def grey(msg):
    g = np.full((H, cw, 3), 60, np.uint8); cv2.putText(g, msg, (cw // 2 - 4 * len(msg), H // 2), 0, 0.5, (210, 210, 210), 1, cv2.LINE_AA); return g
def nb(x, s):
    x[:22] = 0; cv2.putText(x, s, (6, 16), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA); return x
tmp = f"{O}/show_quad.tmp.mp4"
enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{4 * cw}x{2 * H}", "-r", str(rj["fps"]), "-i", "-", "-c:v", "libx264", "-crf", "20", "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp], stdin=subprocess.PIPE)
n = 0
while True:
    ok, im = row.read()
    if not ok: break
    c = [im[:, i * cw:(i + 1) * cw].copy() for i in range(5)]; rd = {}
    for t, v in caps.items():
        ok2, x = v.read(); assert ok2, (t, n); rd[t] = x
    top = [nb(c[0], "input"), nb(c[gold_col], f"gold ({ver})"), nb(rd["view_auto"], a.auto_name) if a.auto else nb(grey("automation not run yet"), "automation"), nb(rd["view_init"], "init")]
    bot = [nb(grey("input has no orbit"), "-"), nb(c[4], "gold orbit"), nb(rd["orb_auto"], a.auto_name + " orbit") if a.auto else nb(grey("automation not run yet"), "automation orbit"), nb(rd["orb_init"], "init orbit")]
    enc.stdin.write(np.vstack([np.hstack(top), np.hstack(bot)]).tobytes()); n += 1
enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{O}/show_quad.mp4"); print(a.key, n, "frames", 4 * cw, 2 * H)
