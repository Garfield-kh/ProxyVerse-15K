"""dsh_in A/B page row video = indoor gold render_in.py (same renderer: gpu_render shade + people_patch + hd_patch + other_palette,
same orbit: 38 deg, ceilings removed, near walls cut away), cells configurable:
  photo | NAME1 | NAME2 | ... | orbit (of --orbit)        frame-synced, GOP 1 (scrubbable). Missing scene -> grey cell "pending".
  CUDA_VISIBLE_DEVICES=g HG_TORCH_GPUS=g python render_dsh.py --cell gold=S --cell P1=S --cell A=S --cell B1=S --orbit S --orbit_name B1 --ref S --out DIR --tag KEY"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import argparse, json, os, sys, subprocess, time, math
sys.path.insert(0, (V2B_PROJ + '/code/blockout_gold/indoor_v30/dsh_in/eval'))
import numpy as np, cv2
P = (V2B_PROJ)
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"); sys.path.insert(0, f"{P}/data/_scout/sekai_v2b_trial/code/init_other")
import gpu_render as GR, people_patch, hd_patch, other_palette
_oc = other_palette.colour
def _inv(p, lam=.85):  # photo sRGB -> albedo through the shade tone curve, so #222222 shows dark and not mid grey (render copy only)
    return min(max(-math.log(max(1 - min(p, .985) ** 1.6, 1e-3)) / (1.9 * lam), .025), 2.5)
def _colour(cat, oid, GR_, leg=False):
    c = str(cat or "")
    if False:
        h = c.split("__#")[1][:6]; v = tuple(_inv(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4))
        return tuple(x * (.85 if leg else 1.) for x in v)
    return _oc(c.split("__#")[0], oid, GR_, leg)
other_palette.colour = _colour
people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
_pp0 = GR.posed_person_parts  # pp_cloth: photo clothes colours, render copy only
def _pp_cloth(o, f):
    P = _pp0(o, f); c = None
    if not c or not P: return P
    n = len(P); return [(s_, M_, tuple(c["legs"]) if (k_ < 6 and "legs" in c) else tuple(c["shirt"]) if (k_ < n - 1 and k_ >= 6 and "shirt" in c) else tuple(c["head"]) if (k_ == n - 1 and "head" in c) else col_) for k_, (s_, M_, col_) in enumerate(P)]
GR.posed_person_parts = _pp_cloth
if os.environ.get("PP_LAYER"):
    sys.path.insert(0, (V2B_HV + "/pp_v35/code")); import pp_noshadow; pp_noshadow.install(GR)
    _oi0 = GR.object_instances
    def _oi(o, f, outdoor, L0, cache):
        r = _oi0(o, f, outdoor, L0, cache); c = None
        return [(m, M, tuple(c)) for m, M, _ in r] if c else r
    GR.object_instances = _oi
TAPE = os.environ.get("PP_TAPE") == "1"  # person direction tape switch, default off. Off = byte-for-byte the same picture as render_dg_c.py
if TAPE:
    sys.path.insert(0, (V2B_HV + "/help9/d8")); sys.path.insert(0, (V2B_HV + "/help9/mv7")); import importlib; pp_tape = importlib.import_module(os.environ.get("PP_TAPE_MOD", "pp_tape")); print("TAPE MODULE", pp_tape.__name__, flush=True); pp_tape.install(GR)
# physfix hook: per-frame hide_frames / show_frames on static objects (phys_fix.py cam step). Objects without the keys are untouched.
_prep0 = GR._prep
def _prep_hs(sc, mode, min_size, scene_dir):
    L0, outdoor, objs = _prep0(sc, mode, min_size, scene_dir)
    return L0, outdoor, [(i, ("dyn" if k == "stat" and (o.get("hide_frames") or o.get("show_frames") is not None) else k), o) for i, k, o in objs]
GR._prep = _prep_hs
_oi_hs0 = GR.object_instances
def _oi_hs(o, f, outdoor, L0, cache):
    hf = o.get("hide_frames"); sf = o.get("show_frames")
    if hf and f in cache.setdefault(("hf", id(o)), set(hf)): return []
    if sf is not None and f not in cache.setdefault(("sf", id(o)), set(sf)): return []
    return _oi_hs0(o, f, outdoor, L0, cache)
GR.object_instances = _oi_hs
FF = (__import__("os").environ.get("FFMPEG") or (V2B_CONDA + "/envs/magick/bin/ffmpeg"))
ap = argparse.ArgumentParser(); ap.add_argument("--cell", action="append", default=[]); ap.add_argument("--orbit", default=""); ap.add_argument("--orbit_name", default="")
ap.add_argument("--ref", required=True, help="scene whose frames / camera / image size are used (any of the cells)")
ap.add_argument("--out", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--fps", type=float, default=5.0)
ap.add_argument("--cw", type=int, default=384); ap.add_argument("--maxf", type=int, default=400)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
jl = lambda p: json.load(open(p))
G = jl(a.ref); W0, H0 = G["width"], G["height"]; w_ = a.cw; h_ = int(round(w_ * H0 / W0 / 2)) * 2; scale = w_ / W0
frs = G["frames"]; step = max(1, int(np.ceil(len(frs) / a.maxf))); frs = frs[::step]; fr = [f["frame"] for f in frs]
raster = GR.Raster("cuda")
def to_bgr(im):
    im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
    return cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR)


def render(path):
    if not path or not os.path.exists(path):
        return None
    sc = jl(path); sc["frames"] = json.loads(json.dumps(G["frames"])); sc["width"], sc["height"] = W0, H0
    if TAPE:
        sc, _rp = pp_tape.add(sc); print("TAPE", json.dumps(_rp, ensure_ascii=False))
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
    """dollhouse orbit = target the room centre, 38 deg down, radius from the scene extent, ceilings removed and
    structure (walls / glazing / doors ...) on the camera side of the centre hidden per frame, so the layout inside stays visible."""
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


cells = [c.split("=", 1) for c in a.cell]
R = {n: render(p) for n, p in cells}
OB = orbit(a.orbit, len(fr)) if a.orbit and os.path.exists(a.orbit) else None
names = ["photo"] + [n for n, _ in cells] + ([f"orbit {a.orbit_name} (38deg, cutaway)"] if OB is not None else [])
cw = len(names) * w_; tmp = f"{a.out}/row.tmp.mp4"
enc = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cw}x{h_}", "-r", f"{a.fps}", "-i", "-",
                        "-c:v", "libx264", "-crf", "18", "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp], stdin=subprocess.PIPE)
gdir = os.path.dirname(os.path.abspath(a.ref)); grey = np.full((h_, w_, 3), 60, np.uint8)
for i, f in enumerate(frs):
    im = f["image"]; im = im if os.path.isabs(im) else os.path.join(gdir, im)
    ph = cv2.resize(cv2.imread(im), (w_, h_), interpolation=cv2.INTER_AREA)
    cl = [ph] + [(R[n][f["frame"]].copy() if R[n] is not None and f["frame"] in R[n] else grey.copy()) for n, _ in cells] + ([OB[i].copy()] if OB is not None else [])
    if os.environ.get("V2B_RENDER_LABELS", "0") == "1":   # harness: labels on every cell only when asked (page composition)
        for c_, n in zip(cl, names):
            namebox(c_, n)
    else:   # default: only the photo cell keeps its label; scene cells are clean full frames (masters for training tables)
        namebox(cl[0], names[0])
    for j, (n, _) in enumerate(cells):
        if R[n] is None:
            cv2.putText(cl[j + 1], "pending", (w_ // 3, h_ // 2), 0, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(cl[0], f"{a.tag} f{f['frame']} t={float(f.get('t', 0)):.1f}s", (5, h_ - 8), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    enc.stdin.write(np.ascontiguousarray(np.hstack(cl)).tobytes())
enc.stdin.close(); assert enc.wait() == 0; os.replace(tmp, f"{a.out}/row.mp4")
json.dump(dict(cells=dict(cells), orbit=a.orbit, orbit_name=a.orbit_name, names=names, frames=len(fr), step=step, fps=a.fps, size=[cw, h_], gop=1,
               sec=round(time.time() - t0, 1)), open(f"{a.out}/row.json", "w"))
print("done", a.out, round(time.time() - t0, 1), "s")
