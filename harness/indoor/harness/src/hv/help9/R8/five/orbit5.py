"""orbit5.py SCENE OUT.mp4 --cams now1.json,now2.json,... [--n 450 --cw 640 --fps 15 --name NAME]
five-cell film: one dollhouse orbit revolution of the final per-recording scene, the same orbit as d17/render_person_sw.py (38 deg, ceilings
removed, structure on the camera side cut away), with the same renderer patches (the head of render_person_sw.py is exec'd, so palette / patches stay
identical). Extent = scene boxes + camera path of ALL windows of the recording. People / dynamic objects are left out; hide_frames / show_frames
(phys_fix cam step, per window frame numbers) are dropped so they do not blink on orbit frame numbers. Output: n frames, crf 18, GOP 15."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, os, json, math, time, subprocess, argparse
SRC = (V2B_HV + "/help9/d17/render_person_sw.py")
_s = open(SRC).read(); exec(compile(_s[:_s.index('\nFF = ')], SRC, "exec"))
FF = (__import__("os").environ.get("FFMPEG") or (V2B_CONDA + "/envs/magick/bin/ffmpeg"))
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--cams", required=True)
ap.add_argument("--n", type=int, default=450); ap.add_argument("--cw", type=int, default=640); ap.add_argument("--fps", type=float, default=15.0); ap.add_argument("--name", default="orbit")
a = ap.parse_args(); t0 = time.time(); jl = lambda p: json.load(open(p))
refs = [jl(p) for p in a.cams.split(",") if p]; W0, H0 = refs[0]["width"], refs[0]["height"]
w_ = a.cw; h_ = int(round(w_ * H0 / W0 / 2)) * 2
cams = np.array([np.asarray(f["c2w"] if not isinstance(f["c2w"], str) else json.loads(f["c2w"]), float)[:3, 3] for G in refs for f in G["frames"]])
raster = GR.Raster("cuda")
def to_bgr(im):
    im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
    return cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR)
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
sc = jl(a.scene)
objs = [o for o in sc["objects"] if o.get("kind") not in ("dynamic", "human") and not is_ceiling(o)]
for o in objs: o.pop("hide_frames", None); o.pop("show_frames", None)
pts = []
for o in objs:
    for b in o.get("boxes") or []:
        try:
            cc = np.asarray(b["center"], float); sz = np.abs(np.asarray(b["size"], float)); R = np.asarray(b.get("R", np.eye(3)), float)
            pts += [cc + R @ (sz * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        except Exception:
            pass
Pp = np.array(pts) if pts else cams
lo, hi = np.quantile(Pp, 0.03, axis=0), np.quantile(Pp, 0.97, axis=0)
lo[:2] = np.minimum(lo[:2], cams[:, :2].min(0)); hi[:2] = np.maximum(hi[:2], cams[:, :2].max(0))
ctr = (lo + hi) / 2; ctr[2] = lo[2] + 0.8; rad = 0.5 * np.linalg.norm(hi[:2] - lo[:2])
W, H = w_ * 2, h_ * 2; fx = 0.5 * W / math.tan(math.radians(30)); dist = rad / math.tan(math.radians(30)) + rad * 0.3; el = math.radians(38.0)
st_xy = {id(o): obj_xy(o) for o in objs if is_struct(o)}; n = a.n; groups = []
for i in range(n):
    az = 2 * math.pi * i / n; u = np.array([math.cos(az), math.sin(az)])
    hid = frozenset(k for k, xy in st_xy.items() if xy is not None and float((xy - ctr[:2]) @ u) > 0.15 * rad)
    C = ctr + dist * np.array([math.cos(el) * u[0], math.cos(el) * u[1], math.sin(el)])
    fr_ = dict(frame=i, t=float(i), K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], c2w=look_at(C, ctr).tolist())
    if groups and groups[-1][0] == hid and len(groups[-1][1]) < 16: groups[-1][1].append(fr_)
    else: groups.append((hid, [fr_]))
allf = [f for _, g_ in groups for f in g_]; tmp = a.out + ".tmp.mp4"
enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w_}x{h_}", "-r", f"{a.fps}", "-i", "-",
                        "-c:v", "libx264", "-crf", "18", "-g", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp], stdin=subprocess.PIPE)
for hid, frs_ in groups:
    sc_ = dict(sc, frames=allf, width=W, height=H, objects=[o for o in objs if id(o) not in hid])
    ch = [f["frame"] for f in frs_]
    res = GR.passes(json.loads(json.dumps(sc_)), ch, 1.0, raster=raster, scene_dir=os.path.dirname(os.path.abspath(a.scene)), shade=True)
    for g in ch:
        im = cv2.resize(to_bgr(res[g][2]), (w_, h_), interpolation=cv2.INTER_AREA)
        im[:22, :] = 0; cv2.putText(im, a.name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        enc.stdin.write(np.ascontiguousarray(im).tobytes())
enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, a.out)
print("orbit done", a.out, n, "frames", round(time.time() - t0, 1), "s", flush=True)
