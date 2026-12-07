

import argparse, json, os, sys, subprocess, time, math
import numpy as np, cv2
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"); sys.path.insert(0, f"{P}/data/_scout/sekai_v2b_trial/code/init_other")
import gpu_render as GR, people_patch, hd_patch, other_palette
people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
FF = "ffmpeg"
ap = argparse.ArgumentParser(); ap.add_argument("--start", required=True); ap.add_argument("--std", required=True); ap.add_argument("--fb", default="")
ap.add_argument("--out", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--fps", type=float, default=5.0)
ap.add_argument("--extra_cells", default="", help="name=scene[,name=scene]: only write OUT/view_NAME.mp4 and OUT/orb_NAME.mp4 on the --std frames (used by mk_quad.py)"); ap.add_argument("--orbit_only", action="store_true", help="re-render only the orbit cell of an existing row.mp4"); ap.add_argument("--cw", type=int, default=384); ap.add_argument("--maxf", type=int, default=400)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
jl = lambda p: json.load(open(p))
G = jl(a.std); W0, H0 = G["width"], G["height"]; w_ = a.cw; h_ = int(round(w_ * H0 / W0 / 2)) * 2; scale = w_ / W0
frs = G["frames"]; step = max(1, int(np.ceil(len(frs) / a.maxf))); frs = frs[::step]; fr = [f["frame"] for f in frs]
raster = GR.Raster("cuda")

def to_bgr(im):
    im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
    return cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR)

def render(path):
    if not path or not os.path.exists(path):
        return None
    sc = jl(path); sc["frames"] = json.loads(json.dumps(G["frames"])); sc["width"], sc["height"] = W0, H0
    d = {}
    for k in range(0, len(fr), 16):
        ch = fr[k:k + 16]; res = GR.passes(json.loads(json.dumps(sc)), ch, scale, raster=raster, scene_dir=os.path.dirname(path), shade=True)
        for g in ch:
            d[g] = cv2.resize(to_bgr(res[g][2]), (w_, h_))
    return d

def look_at(C, T):
    f = T - C; f /= np.linalg.norm(f); up = np.array([0, 0, 1.0])
    x = np.cross(f, up); x /= np.linalg.norm(x); y = np.cross(f, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, f, C; return M

def is_ceiling(o):
    c = str(o.get("category", "")).lower(); i = str(o.get("id", "")).lower()
    return "ceiling" in c or "ceiling" in i or c in ("roof",)

STRUCT_CATS = ("wall", "window", "door", "glass", "glazing", "partition", "column", "pillar", "railing", "balustrade", "curtain", "facade")

def is_struct(o):
    c = str(o.get("category", "")).lower(); i = str(o.get("id", "")).lower()
    return any(t in c for t in STRUCT_CATS) or any(t in i for t in ("wall", "glazing", "perimeter", "window", "partition"))

def obj_xy(o):
    cs = [np.asarray(b["center"], float)[:2] for b in (o.get("parts") or o.get("boxes") or []) if "center" in b]
    return np.mean(cs, 0) if cs else None

def orbit(path, n):

    sc = jl(path)
    objs = [o for o in sc["objects"] if o.get("kind") not in ("dynamic", "human") and not is_ceiling(o)]
    pts = []
    for o in objs:
        for b in o.get("boxes") or []:
            try:
                cc = np.asarray(b["center"], float); sz = np.abs(np.asarray(b["size"], float)); R = np.asarray(b.get("R", np.eye(3)), float)
                pts += [cc + R @ (sz * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
            except Exception:
                pass
    cams = np.array([np.asarray(f["c2w"] if not isinstance(f["c2w"], str) else json.loads(f["c2w"]), float)[:3, 3] for f in G["frames"]])
    Pp = np.array(pts) if pts else cams
    lo, hi = np.quantile(Pp, 0.03, axis=0), np.quantile(Pp, 0.97, axis=0)
    lo[:2] = np.minimum(lo[:2], cams[:, :2].min(0)); hi[:2] = np.maximum(hi[:2], cams[:, :2].max(0))
    ctr = (lo + hi) / 2; ctr[2] = lo[2] + 0.8; rad = 0.5 * np.linalg.norm(hi[:2] - lo[:2])
    W, H = w_ * 2, h_ * 2; fx = 0.5 * W / math.tan(math.radians(30)); dist = rad / math.tan(math.radians(30)) + rad * 0.3
    el = math.radians(38.0)
    st_xy = {id(o): obj_xy(o) for o in objs if is_struct(o)}
    d = {}; groups = []
    for i in range(n):
        az = 2 * math.pi * i / n; u = np.array([math.cos(az), math.sin(az)])
        hid = frozenset(k for k, xy in st_xy.items() if xy is not None and float((xy - ctr[:2]) @ u) > 0.15 * rad)
        C = ctr + dist * np.array([math.cos(el) * u[0], math.cos(el) * u[1], math.sin(el)])
        fr_ = dict(frame=i, t=float(i), K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], c2w=look_at(C, ctr).tolist())
        if groups and groups[-1][0] == hid and len(groups[-1][1]) < 16:
            groups[-1][1].append(fr_)
        else:
            groups.append((hid, [fr_]))
    allf = [f for _, g_ in groups for f in g_]
    for hid, frs_ in groups:
        sc_ = dict(sc, frames=allf, width=W, height=H, objects=[o for o in objs if id(o) not in hid])
        ch = [f["frame"] for f in frs_]
        res = GR.passes(json.loads(json.dumps(sc_)), ch, 1.0, raster=raster, scene_dir=os.path.dirname(path), shade=True)
        for g in ch:
            d[g] = cv2.resize(to_bgr(res[g][2]), (w_, h_), interpolation=cv2.INTER_AREA)
    return d

def namebox(im, name):
    im[:22, :] = 0; cv2.putText(im, name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

if a.extra_cells:
    for item in a.extra_cells.split(","):
        nm, sp = item.split("=", 1)
        for tag, D in (("view", render(sp)), ("orb", orbit(sp, len(fr)))):
            tmp = f"{a.out}/{tag}_{nm}.tmp.mp4"
            enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w_}x{h_}", "-r", f"{a.fps}", "-i", "-",
                                    "-c:v", "libx264", "-crf", "18", "-g", "1", "-pix_fmt", "yuv420p", "-an", tmp], stdin=subprocess.PIPE)
            for i, g in enumerate(fr):
                enc.stdin.write(np.ascontiguousarray(D[g if tag == "view" else i]).tobytes())
            enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{a.out}/{tag}_{nm}.mp4")
    print("extra_cells done", a.out, round(time.time() - t0, 1), "s"); sys.exit(0)
if a.orbit_only:
    latest = a.fb if a.fb and os.path.exists(a.fb) else a.std
    OB = orbit(latest, len(fr)); cap = cv2.VideoCapture(f"{a.out}/row.mp4"); cw = 5 * w_; tmp = f"{a.out}/row.tmp.mp4"
    enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cw}x{h_}", "-r", f"{a.fps}", "-i", "-",
                            "-c:v", "libx264", "-crf", "18", "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp], stdin=subprocess.PIPE)
    for i in range(len(fr)):
        ok, im = cap.read(); assert ok and im.shape[1] == cw and im.shape[0] == h_, ("row.mp4 mismatch", i, None if not ok else im.shape)
        c5 = OB[i].copy(); namebox(c5, "orbit (" + ("fb" if latest == a.fb else "std") + ", 38deg, cutaway)"); im[:, 4 * w_:] = c5
        enc.stdin.write(np.ascontiguousarray(im).tobytes())
    enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{a.out}/row.mp4"); print("orbit_only done", a.out, round(time.time() - t0, 1), "s"); sys.exit(0)
R = {"start": render(a.start), "std": render(a.std), "fb": render(a.fb)}
latest = a.fb if a.fb and os.path.exists(a.fb) else a.std
OB = orbit(latest, len(fr))
names = ["photo", "start (auto)", "gold std", "gold fb", "orbit (" + ("fb" if latest == a.fb else "std") + ", 38deg, cutaway)"]
cw = 5 * w_; tmp = f"{a.out}/row.tmp.mp4"
enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cw}x{h_}", "-r", f"{a.fps}", "-i", "-",
                        "-c:v", "libx264", "-crf", "18", "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp], stdin=subprocess.PIPE)
gdir = os.path.dirname(os.path.abspath(a.std)); grey = np.full((h_, w_, 3), 60, np.uint8)
for i, f in enumerate(frs):
    im = f["image"]; im = im if os.path.isabs(im) else os.path.join(gdir, im)
    ph = cv2.resize(cv2.imread(im), (w_, h_), interpolation=cv2.INTER_AREA)
    cells = [ph] + [(R[k][f["frame"]].copy() if R[k] is not None else grey.copy()) for k in ("start", "std", "fb")] + [OB[i].copy()]
    for c_, n in zip(cells, names):
        namebox(c_, n)
    if R["fb"] is None:
        cv2.putText(cells[3], "fb pending", (w_ // 3, h_ // 2), 0, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(cells[0], f"{a.tag} f{f['frame']} t={float(f.get('t', 0)):.1f}s", (5, h_ - 8), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    enc.stdin.write(np.ascontiguousarray(np.hstack(cells)).tobytes())
enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{a.out}/row.mp4")
json.dump(dict(start=a.start, std=a.std, fb=a.fb, orbit_of=latest, frames=len(fr), step=step, fps=a.fps, size=[cw, h_], gop=1,
               sec=round(time.time() - t0, 1)), open(f"{a.out}/row.json", "w"))
print("done", a.out, round(time.time() - t0, 1), "s")
