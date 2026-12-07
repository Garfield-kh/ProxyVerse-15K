#!/usr/bin/env python
"""gold_new review videos for the new AD gold (buildings + vehicle templates + object templates, merge_gold3).
  --mode quad : photo | old gold | new gold | new gold by category (inferred building parts pink)  -> DIR/quad.mp4
  --mode orbit: new gold, oblique top-down orbit (50 deg down, 120 frames around the drive)       -> DIR/orbit.mp4
Renderer = render_ot.py / v2far render_hd (gpu_render.passes(shade=True) + people_patch + hd_patch); libx264 crf 20 -g 2, faststart.
Category colours are render-only (scene files untouched).
  CUDA_VISIBLE_DEVICES=N python render_gn.py --mode quad|orbit --key K --old OLD.json --new NEW.json --out DIR [--new_name ...]"""
import argparse, copy, json, math, os, subprocess, sys, time
import numpy as np, cv2
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd")
import torch
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
FF = next((p for p in (os.environ.get("FFMPEG", "ffmpeg"), os.environ.get("FFMPEG", "ffmpeg"), "/usr/bin/ffmpeg") if os.path.exists(p)), "ffmpeg")
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"

# ---- category palette (render only)
PINK = (0.96, 0.40, 0.75); WIN = (0.25, 0.45, 0.95); WINF = (0.85, 0.10, 0.55); GREY = (0.80, 0.80, 0.80)
PAL = [("building", GREY), ("vehicle", (0.98, 0.62, 0.12)), ("vegetation", (0.20, 0.72, 0.25)), ("sign", (0.98, 0.90, 0.10)),
       ("light", (0.10, 0.85, 0.90)), ("pole", (0.45, 0.30, 0.85)), ("person", (0.92, 0.15, 0.15)), ("other", (0.70, 0.55, 0.38))]
GRP = {"building": ("building", "wall", "house", "canopy"), "vehicle": ("car", "truck", "bus", "trailer", "van", "vehicle", "motorcycle", "bicycle",
       "construction_vehicle", "emergency_vehicle"), "vegetation": ("tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"),
       "sign": ("sign", "board", "traffic sign"), "light": ("traffic light", "housing", "traffic_light"),
       "pole": ("pole", "street light", "street lamp", "lamp"), "person": ("person", "pedestrian", "rider", "human")}
COL = dict(PAL)


def grp(o):
    c = str(o.get("category", "")).lower()
    if o.get("kind") == "human":
        return "person"
    return next((g for g, cs in GRP.items() if c in cs), "other")


def catcolor(sc):
    """building / wall parts: inferred -> pink, window panels blue (inferred magenta), else grey; every other object one colour per class."""
    sc = copy.deepcopy(sc)
    for o in sc["objects"]:
        if o.get("kind") == "stuff" and "poly" in o and grp(o) != "building":
            continue                                                   # ground / road / markings keep their shades
        g = grp(o)
        if o.get("parts") and g == "building":
            for p in o["parts"]:
                inf = "infer" in str(p.get("provenance", "")).lower()
                p["rgb"] = list((WINF if inf else WIN) if p.get("sub") == "window_panel" else (PINK if inf else GREY))
                p.pop("_role_rgb", None)
            o["_cc_keep"] = True
        else:
            o["_cc"] = COL[g]
    return sc


_oi = GR.object_instances


def _oi_cc(o, f, outdoor, L0, cache):
    r = _oi(o, f, outdoor, L0, cache)
    c = o.get("_cc")
    if c is None or o.get("_cc_keep"):
        return r
    return [(m, M, tuple(c)) for m, M, _ in r]


GR.object_instances = _oi_cc
_sm = GR.surface_meshes


def _sm_cc(o, cache):
    r = _sm(o, cache)
    if o.get("_cc") is None:
        return r
    return [(V, F, tuple(o["_cc"])) for V, F, _ in r]


GR.surface_meshes = _sm_cc


def namebox(im, name, K):
    im[:26 * K, :] = 0
    cv2.putText(im, name, (6 * K, 19 * K), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * K, (0, 255, 255), K, cv2.LINE_AA)


def legend(im, K):
    x = 6 * K; y = im.shape[0] - 8 * K
    for name, c in [("inferred", PINK)] + PAL:
        bgr = tuple(int(255 * v) for v in c[::-1])
        cv2.rectangle(im, (x, y - 11 * K), (x + 11 * K, y), bgr, -1)
        cv2.putText(im, name, (x + 14 * K, y - 1 * K), cv2.FONT_HERSHEY_SIMPLEX, 0.32 * K, (255, 255, 255), K, cv2.LINE_AA)
        x += (14 + 6 * len(name) + 8) * K


def render_all(sc, frames, scale, raster, sd):
    d = {}
    for k in range(0, len(frames), 16):
        ch = frames[k:k + 16]; res = GR.passes(json.loads(json.dumps(sc)), ch, scale, raster=raster, scene_dir=sd, shade=True)
        for g in ch:
            im = res[g][2]; im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
            d[g] = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR)
    torch.cuda.empty_cache(); return d


def encoder(path, W, H, fps, crf=20):
    return subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6g}", "-i", "-",
                             "-c:v", "libx264", "-crf", str(crf), "-g", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", "-threads", "8", path], stdin=subprocess.PIPE)


def quad(a):
    K = 2; t0 = time.time(); st = f"{V2}/_staging/{a.key}"
    FT = json.load(open(f"{st}/referee/frames.json")); n = len(FT["frames"])
    t = [float(f.get("t", 0)) for f in FT["frames"]]
    fps = (n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 10.0
    w_ = 384 * K; h_ = int(round(w_ * FT["height"] / FT["width"] / 2)) * 2
    old = json.load(open(a.old)); new = json.load(open(a.new))
    specs = [("old", a.old_name, old, a.old), ("new", a.new_name, new, a.new), ("cat", "new gold by category (pink = inferred)", catcolor(new), a.new)]
    raster = GR.Raster("cuda"); pan = {}
    for tag, name, sc, p in specs:
        assert len(sc["frames"]) == n, (p, len(sc["frames"]), n)
        pan[tag] = render_all(sc, list(range(n)), w_ * 1.0 / sc["width"], raster, os.path.dirname(p)); print(a.key, tag, round(time.time() - t0), "s", flush=True)

    def fit(im):
        return cv2.resize(im, (w_, h_), interpolation=cv2.INTER_AREA) if im.shape[:2] != (h_, w_) else im.copy()
    W, H = 4 * w_, h_; tmp = f"{a.out}/quad.tmp.mp4"; enc = encoder(tmp, W, H, fps)
    for f in range(n):
        ph = fit(cv2.imread(f"{st}/materials/frames_all/{f:05d}.jpg")); namebox(ph, f"photo  frame {f}", K); cells = [ph]
        for tag, name, sc, p in specs:
            im = fit(pan[tag][f]); namebox(im, name, K)
            if tag == "cat":
                legend(im, K)
            cells.append(im)
        enc.stdin.write(np.ascontiguousarray(np.hstack(cells)).tobytes())
    enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{a.out}/quad.mp4")
    return dict(fps=fps, frames=n, size=[W, H], names=["photo"] + [s[1] for s in specs], scenes=dict(old=a.old, new=a.new), sec=round(time.time() - t0))


def look_at(C, T):
    f = T - C; f /= np.linalg.norm(f); up = np.array([0, 0, 1.0])
    x = np.cross(f, up); x /= np.linalg.norm(x); y = np.cross(f, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, f, C; return M


def staticize(sc):
    """orbit has synthetic frames: humans dropped; moving objects frozen at the box nearest the middle of their track."""
    out = []
    for o in sc["objects"]:
        if o.get("kind") == "human":
            continue
        bs = o.get("boxes") or []
        if bs and not (len(bs) == 1 and bs[0].get("frame") == -1):
            fs = [b["frame"] for b in bs]; mid = (min(fs) + max(fs)) / 2
            b = min(bs, key=lambda b: abs(b["frame"] - mid)); o = dict(o, boxes=[dict(b, frame=-1)], kind="static" if o.get("kind") == "dynamic" else o.get("kind"))
            o.pop("poses", None)
        out.append(o)
    return dict(sc, objects=out)


def orbit(a):
    t0 = time.time(); new = json.load(open(a.new)); mpu = float(new.get("metres_per_unit") or 1.0)
    cams = np.array([np.asarray(f["c2w"])[:3, 3] for f in new["frames"]])
    lo, hi = cams.min(0), cams.max(0); ctr = (lo + hi) / 2; ctr[2] = float(np.median(cams[:, 2])) - 1.5 / mpu
    rad = 0.5 * np.linalg.norm(hi[:2] - lo[:2]) + 25.0 / mpu
    W, H = 1280, 720; fx = 0.5 * W / math.tan(math.radians(30)); dist = rad / math.tan(math.radians(30)) * 1.25
    el = math.radians(a.elev); frames = []
    for i in range(a.n):
        az = 2 * math.pi * i / a.n
        C = ctr + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        frames.append(dict(frame=i, t=float(i), K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], c2w=look_at(C, ctr).tolist()))
    sc = staticize(new); sc = dict(sc, frames=frames, width=W, height=H)
    raster = GR.Raster("cuda"); d = render_all(sc, list(range(a.n)), 1.0, raster, os.path.dirname(a.new))
    tmp = f"{a.out}/orbit.tmp.mp4"; enc = encoder(tmp, W, H, 12, 21)
    for i in range(a.n):
        im = d[i].copy(); cv2.rectangle(im, (0, 0), (W, 30), (0, 0, 0), -1)
        cv2.putText(im, f"{a.new_name} - oblique orbit (people hidden, moving objects frozen mid-track)", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        enc.stdin.write(np.ascontiguousarray(im).tobytes())
    enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{a.out}/orbit.mp4")
    return dict(n=a.n, elev=a.elev, centre=ctr.tolist(), dist=dist, scene=a.new, sec=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["quad", "orbit"]); ap.add_argument("--key", required=True)
    ap.add_argument("--old", default=""); ap.add_argument("--new", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--old_name", default="old gold"); ap.add_argument("--new_name", default="new gold (buildings + vehicles + objects)")
    ap.add_argument("--n", type=int, default=120); ap.add_argument("--elev", type=float, default=50.0); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = quad(a) if a.mode == "quad" else orbit(a)
    info.update(key=a.key, mode=a.mode, renderer="gpu_render.passes(shade=True)+people_patch+hd_patch")
    json.dump(info, open(f"{a.out}/{a.mode}.json", "w"), indent=1); print("done", a.key, a.mode, info["sec"], "s", flush=True)


if __name__ == "__main__":
    main()
