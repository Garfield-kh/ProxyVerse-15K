"""orbit_in.py SCENE OUT.jpg [--n 6] [--w 640] : oblique top-down "dollhouse" views of an indoor blockout (main env, GPU).
Copied from local_p1/lib/render_in.py orbit(): target = room centre, 38 deg down, radius from the scene extent, ceilings
removed, structure on the camera side of the centre hidden per view, people / dynamic objects dropped. Adds object ids (largest 30 in view)
so a DS agent can name what it sees. Renderer = gpu_render.passes(shade) + people_patch + hd_patch + other_palette (same as the row videos)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, math, numpy as np, cv2
P = (V2B_PROJ)
for p in (f"{P}/code/common/scripts", f"{P}/code/blockout_gold/blk_v17", f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd", f"{P}/data/_scout/sekai_v2b_trial/code/init_other"):
    sys.path.insert(0, p)
import gpu_render as GR, people_patch, hd_patch, other_palette
people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
a = sys.argv[1:]; sp, outf = a[0], a[1]
n = int(a[a.index("--n") + 1]) if "--n" in a else 6; w_ = int(a[a.index("--w") + 1]) if "--w" in a else 640
sc = json.load(open(sp)); W0, H0 = sc["width"], sc["height"]; h_ = int(round(w_ * H0 / W0 / 2)) * 2
raster = GR.Raster("cuda")
STRUCT = ("wall", "window", "door", "glass", "glazing", "partition", "column", "pillar", "railing", "balustrade", "curtain", "facade")


def is_ceiling(o):
    c = str(o.get("category", "")).lower(); i = str(o.get("id", "")).lower(); return "ceiling" in c or "ceiling" in i or c == "roof"


def is_struct(o):
    c = str(o.get("category", "")).lower(); i = str(o.get("id", "")).lower()
    return any(t in c for t in STRUCT) or any(t in i for t in ("wall", "glazing", "perimeter", "window", "partition"))


def corners(o):
    pts = []
    for bx in o.get("boxes") or o.get("parts") or []:
        try:
            cc = np.asarray(bx["center"], float); sz = np.abs(np.asarray(bx["size"], float)); R = np.asarray(bx.get("R", np.eye(3)), float)
            pts += [cc + R @ (sz * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        except Exception:
            pass
    return np.array(pts)


def look_at(C, T):
    f = T - C; f /= np.linalg.norm(f); up = np.array([0, 0, 1.0]); x = np.cross(f, up); x /= np.linalg.norm(x); y = np.cross(f, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, f, C; return M


objs = [o for o in sc["objects"] if o.get("kind") not in ("dynamic", "human") and not is_ceiling(o)]
cs = {o["id"]: corners(o) for o in objs}
pts = np.vstack([c for c in cs.values() if len(c)]) if any(len(c) for c in cs.values()) else np.zeros((1, 3))
cams = np.array([np.asarray(f["c2w"] if not isinstance(f["c2w"], str) else json.loads(f["c2w"]), float)[:3, 3] for f in sc["frames"]])
lo, hi = np.quantile(pts, 0.03, axis=0), np.quantile(pts, 0.97, axis=0)
lo[:2] = np.minimum(lo[:2], cams[:, :2].min(0)); hi[:2] = np.maximum(hi[:2], cams[:, :2].max(0))
ctr = (lo + hi) / 2; ctr[2] = lo[2] + 0.8; rad = 0.5 * np.linalg.norm(hi[:2] - lo[:2])
W, H = w_ * 2, h_ * 2; fx = 0.5 * W / math.tan(math.radians(30)); dist = rad / math.tan(math.radians(30)) + rad * 0.3; el = math.radians(38.0)
st_xy = {o["id"]: cs[o["id"]][:, :2].mean(0) for o in objs if is_struct(o) and len(cs[o["id"]])}
tiles = []
for i in range(n):
    az = 2 * math.pi * i / n; u = np.array([math.cos(az), math.sin(az)])
    hid = {k for k, xy in st_xy.items() if float((xy - ctr[:2]) @ u) > 0.15 * rad}
    C = ctr + dist * np.array([math.cos(el) * u[0], math.cos(el) * u[1], math.sin(el)]); M = look_at(C, ctr)
    K = [[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]]
    keep = [o for o in objs if o["id"] not in hid]
    s2 = dict(sc, frames=[dict(frame=0, t=0.0, K=K, c2w=M.tolist())], width=W, height=H, objects=keep)
    res = GR.passes(json.loads(json.dumps(s2)), [0], 1.0, raster=raster, scene_dir=os.path.dirname(os.path.abspath(sp)), shade=True)
    im = res[0][2]; im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
    im = cv2.resize(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR), (w_, h_), interpolation=cv2.INTER_AREA)
    w2c = np.linalg.inv(M); lab = []
    for o in keep:
        c = cs[o["id"]]
        if not len(c) or is_struct(o) or str(o.get("category", "")).lower() in ("floor", "ground"): continue
        v = np.prod(np.ptp(c, 0) + 1e-3); X = c.mean(0); Xc = w2c[:3, :3] @ X + w2c[:3, 3]
        if Xc[2] <= 0.1: continue
        px, py = (fx * Xc[0] / Xc[2] + W / 2) * w_ / W, (fx * Xc[1] / Xc[2] + H / 2) * h_ / H
        if 0 <= px < w_ and 0 <= py < h_: lab.append((v, int(px), int(py), o["id"]))
    for v, px, py, oid in sorted(lab, reverse=True)[:30]:
        cv2.putText(im, oid[:22], (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(im, oid[:22], (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(im, f"az {int(math.degrees(az))} deg, 38 deg down, ceilings off, near walls cut", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(im)
rows = [np.hstack(tiles[k:k + 2] + ([np.zeros_like(tiles[0])] if len(tiles[k:k + 2]) < 2 else [])) for k in range(0, len(tiles), 2)]
cv2.imwrite(outf, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print("orbit", n, "views ->", outf)
