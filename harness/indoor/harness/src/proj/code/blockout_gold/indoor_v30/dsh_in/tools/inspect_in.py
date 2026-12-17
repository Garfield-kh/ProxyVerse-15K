"""inspect_in.py SID inspect IID[,IID] [--scene S]     evidence pack for L1 instance(s)
   inspect_in.py SID slice X0 Y0 X1 Y1 [Z0 Z1] [--scene S]
(rgbd env; dsh_in, analysis view only -- blk / gi metrics stay the referee)
inspect: 3 photos (most visible voxels / most different viewing direction / third) with the instance voxels projected (green, depth-tested
  against the mesh depth when obj_work/mesh_depth.npz has the frame), scene objects whose envelope is within 0.5 m drawn as orange
  boxes with ids (--scene), + top view and side view of the base points within the instance box + 1 m (instance = green, others by label),
  1 m grid.  Prints label, voxels, frames, centre, extent, neighbours (instances within 0.3 m), and the scene objects near it.
slice: base points in the box, top + front (x-z) + side (y-z) views coloured by instance, scene object outlines (--scene)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, numpy as np, cv2
if os.environ.get("GHS_SEAL") == "1":
    sys.exit("GHS_SEAL=1 selects the held-out test lanes (dsh_in/ghs/), which are not part of this release; unset GHS_SEAL")
P = (V2B_PROJ)
WS = os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws")
a = sys.argv[1:]; sid = a.pop(0); mode = a.pop(0)
scp = None
if "--scene" in a: i = a.index("--scene"); scp = a[i + 1]; del a[i:i + 2]
d = f"{WS}/{sid}"; b = f"{d}/base"; go = f"{d}/g_out"; os.makedirs(go, exist_ok=True)
z = np.load(f"{b}/points_inst.npz"); X = z["xyz"].astype(float); L = z["inst"]; LB = z["label"]
I = {r["iid"]: r for r in json.load(open(f"{b}/instances.json"))["instances"]}
_HELD = set()
if os.environ.get("GHS_SEAL") == "1":   # ghs test lanes only: no held-out photos in the evidence pack
    sys.path.insert(0, (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/ghs")); import seal as _SL; _HELD = _SL.held(sys.argv[1])
cm = json.load(open(f"{b}/cameras.json")); CAM = {int(f["frame"]): (np.array(f["K"], float), np.array(f["c2w"], float)) for f in cm["frames"]}
W, H = cm["width"], cm["height"]
SC = json.load(open(scp)) if scp else None


def col(k):
    return tuple(int(c) for c in np.random.default_rng(int(k) + 7).integers(60, 255, 3))


def boxes_of(o):
    out = []
    for p in (o.get("parts") or o.get("boxes") or []):
        if "center" in p and "size" in p:
            out.append((np.array(p["center"], float), np.array(p.get("R", np.eye(3)), float), np.abs(np.array(p["size"], float))))
    if not out and "poly" in o:
        q = np.array(o["poly"], float); h = float(o.get("height", o.get("thickness", 0.05)))
        lo = np.r_[q[:, :2].min(0), q[:, 2].min()]; hi = np.r_[q[:, :2].max(0), q[:, 2].max() + h]
        out.append(((lo + hi) / 2, np.eye(3), hi - lo))
    return out


def corners(c, R, s):
    return np.array([c + R @ (s * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


def env(o):
    cs = [corners(*bx) for bx in boxes_of(o)]
    if not cs: return None
    C = np.vstack(cs); return C.min(0), C.max(0)


def proj(f, Xw):
    K, c2w = CAM[f]; w2c = np.linalg.inv(c2w); Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]; zc = Xc[:, 2]
    zs = np.maximum(zc, 1e-6); u = K[0, 0] * Xc[:, 0] / zs + K[0, 2]; v = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    return u, v, zc


def frame_img(f):
    im = cv2.imread(f"{b}/frames/{f:05d}.jpg")
    return im if im is not None else np.zeros((H, W, 3), np.uint8)


EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_box(im, f, C, color, label=None):
    u, v, zc = proj(f, C)
    if (zc <= 0.05).all(): return
    for i, j in EDGES:
        if zc[i] > 0.05 and zc[j] > 0.05:
            cv2.line(im, (int(u[i]), int(v[i])), (int(u[j]), int(v[j])), color, 1, cv2.LINE_AA)
    if label:
        k = int(np.argmin(v + (zc <= 0.05) * 1e9)); cv2.putText(im, label[:28], (int(u[k]), max(12, int(v[k]) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def plane_view(Xs, cols, axes, lo, hi, px=0.025, title="", outlines=()):
    """orthographic view on axes (i, j); outlines: list of (xy corners (n,2), colour, label)"""
    i, j = axes; sz = np.maximum(((hi - lo)[[i, j]] / px).astype(int) + 1, 8); sz = np.minimum(sz, 900)
    sc = min(900 / max(sz), 1.0) if max(sz) > 900 else 1.0; pxe = px / sc if sc < 1 else px
    sz = ((hi - lo)[[i, j]] / pxe).astype(int) + 1
    im = np.full((sz[1] + 1, sz[0] + 1, 3), 30, np.uint8)
    for g in np.arange(np.ceil(lo[i]), hi[i], 1.0): x = int((g - lo[i]) / pxe); cv2.line(im, (x, 0), (x, sz[1]), (70, 70, 70), 1)
    for g in np.arange(np.ceil(lo[j]), hi[j], 1.0): y = int((hi[j] - g) / pxe); cv2.line(im, (0, y), (sz[0], y), (70, 70, 70), 1)
    if len(Xs):
        uu = ((Xs[:, i] - lo[i]) / pxe).astype(int); vv = ((hi[j] - Xs[:, j]) / pxe).astype(int)
        ok = (uu >= 0) & (uu <= sz[0]) & (vv >= 0) & (vv <= sz[1])
        for u_, v_, c_ in zip(uu[ok], vv[ok], cols[ok]): cv2.rectangle(im, (u_, v_), (u_ + 1, v_ + 1), tuple(int(x) for x in c_), -1)
    for q, c_, lb in outlines:
        pts = np.stack([((q[:, 0] - lo[i]) / pxe), ((hi[j] - q[:, 1]) / pxe)], 1).astype(np.int32)
        cv2.polylines(im, [pts], True, c_, 1, cv2.LINE_AA)
        if lb: cv2.putText(im, lb[:24], tuple(pts.min(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c_, 1, cv2.LINE_AA)
    cv2.putText(im, f"{title}  grid 1 m", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def outlines_for(lo, hi, axes):
    out = []
    if not SC: return out
    for o in SC["objects"]:
        e = env(o)
        if e is None or o.get("kind") in ("human", "dynamic"): continue
        if any(t in str(o.get("category", "")).lower() for t in ("floor", "ceiling", "ground", "wall", "roof")): continue
        if (e[1] < lo).any() or (e[0] > hi).any(): continue
        for c, R, s in boxes_of(o):
            C = corners(c, R, s)[:, list(axes)]
            from scipy.spatial import ConvexHull
            try: q = C[ConvexHull(C).vertices]
            except Exception: q = C[[0, 1, 3, 2]]
            out.append((q, (0, 165, 255), o["id"]))
            break
    return out


def stack(ims, width=None):
    width = width or max(i.shape[1] for i in ims)
    ims = [cv2.resize(i, (width, int(i.shape[0] * width / i.shape[1]))) for i in ims]; return np.vstack(ims)


if mode == "inspect":
    ids = [int(x) for x in a[0].split(",")]; m = np.isin(L, ids); Xi = X[m]
    if not len(Xi): sys.exit(f"instance(s) {ids} have no voxels")
    lo_i, hi_i = Xi.min(0), Xi.max(0)
    # frames: count in-view, in-front voxels; first = most, second = most different view direction among frames with >= 30 % of max
    cnt, vd = {}, {}
    for f in sorted(CAM):
        if f in _HELD: continue
        u, v, zc = proj(f, Xi); ok = (zc > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H); cnt[f] = int(ok.sum())
        vd[f] = (Xi.mean(0) - CAM[f][1][:3, 3]); vd[f] /= np.linalg.norm(vd[f]) + 1e-9
    fs = sorted(cnt, key=lambda f: -cnt[f]); f1 = fs[0]; good = [f for f in fs if cnt[f] >= 0.3 * cnt[f1]]
    f2 = min(good, key=lambda f: vd[f] @ vd[f1]) if len(good) > 1 else f1
    rest = [f for f in good if abs(f - f1) > 10 and abs(f - f2) > 10]; f3 = rest[len(rest) // 2] if rest else fs[min(2, len(fs) - 1)]
    near = []
    if SC:
        for o in SC["objects"]:
            e = env(o)
            if e is None: continue
            if (e[1] >= lo_i - 0.5).all() and (e[0] <= hi_i + 0.5).all(): near.append(o)
    photos = []
    for f in (f1, f2, f3):
        im = frame_img(f); u, v, zc = proj(f, Xi); ok = (zc > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ov = im.copy()
        for uu, vv in zip(u[ok].astype(int), v[ok].astype(int)): cv2.circle(ov, (uu, vv), 2, (0, 255, 0), -1)
        im = cv2.addWeighted(ov, 0.55, im, 0.45, 0)
        for o in near:
            if o.get("kind") == "human" or any(t in str(o.get("category", "")).lower() for t in ("floor", "ceiling", "ground")): continue
            for c, R, s in boxes_of(o)[:3]: draw_box(im, f, corners(c, R, s), (0, 165, 255), o["id"])
        cv2.putText(im, f"f{f}  inst {a[0]}  vox in view {cnt[f]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        photos.append(im)
    lo, hi = lo_i - 1.0, hi_i + 1.0; mb = ((X >= lo) & (X <= hi)).all(1); Xs = X[mb]
    cols = np.array([(0, 255, 0) if l in ids else col(lb) for l, lb in zip(L[mb], LB[mb])], np.uint8)
    top = plane_view(Xs, cols, (0, 1), lo, hi, title="top x-y", outlines=outlines_for(lo, hi, (0, 1)))
    side = plane_view(Xs, cols, (0, 2), lo, hi, title="side x-z", outlines=outlines_for(lo, hi, (0, 2)))
    side2 = plane_view(Xs, cols, (1, 2), lo, hi, title="side y-z", outlines=outlines_for(lo, hi, (1, 2)))
    views = stack([top, side, side2], width=W)
    if views.shape[0] > 3 * H:
        k = 3 * H / views.shape[0]; views = cv2.resize(views, (int(W * k), 3 * H)); views = np.hstack([views, np.zeros((3 * H, W - views.shape[1], 3), np.uint8)])
    else:
        views = np.vstack([views, np.zeros((3 * H - views.shape[0], W, 3), np.uint8)])
    out = np.hstack([stack(photos, W), views])
    f = f"{go}/inspect_{a[0].replace(',', '_')}.jpg"; cv2.imwrite(f, out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    for iid in ids:
        r = I.get(iid, {}); print(f"inst {iid}: label {r.get('label')} vox {r.get('n_vox')} votes {r.get('votes')} vis_frames {r.get('max_vis_frames')} frames {r.get('frames')} "
                                 f"centre {np.round(r.get('center', [0, 0, 0]), 2).tolist()} extent {np.round(r.get('ext', [0, 0, 0]), 2).tolist()} split {r.get('split')}")
    print(f"voxel box lo {np.round(lo_i, 2).tolist()} hi {np.round(hi_i, 2).tolist()}  (bottom above floor: see gi base)")
    nb = sorted(set(L[((X >= lo_i - 0.3) & (X <= hi_i + 0.3)).all(1)].tolist()) - set(ids) - {-1})
    print("neighbour instances (<= 0.3 m):", [(k, I[k]["label"], I[k]["n_vox"]) for k in nb[:15] if k in I])
    if SC: print("scene objects within 0.5 m:", [(o["id"], o.get("category")) for o in near][:20])
    print("photos f", f1, f2, f3, "->", f)
elif mode == "slice":
    v = [float(x) for x in a]; lo = np.array([min(v[0], v[2]), min(v[1], v[3]), v[4] if len(v) > 4 else -1e9]); hi = np.array([max(v[0], v[2]), max(v[1], v[3]), v[5] if len(v) > 4 else 1e9])
    mb = ((X >= lo) & (X <= hi)).all(1); Xs = X[mb]
    if not len(Xs): sys.exit("no base points in this box")
    lo[2], hi[2] = max(lo[2], Xs[:, 2].min()), min(hi[2], Xs[:, 2].max())
    cols = np.array([col(l) if l >= 0 else (120, 120, 120) for l in L[mb]], np.uint8)
    ims = [plane_view(Xs, cols, ax, lo, hi, title=t, outlines=outlines_for(lo, hi, ax)) for ax, t in (((0, 1), "top x-y"), ((0, 2), "front x-z"), ((1, 2), "side y-z"))]
    f = f"{go}/slice_{'_'.join(str(round(x, 1)) for x in v)}.jpg"; cv2.imwrite(f, stack(ims, 900), [cv2.IMWRITE_JPEG_QUALITY, 85])
    ins = {int(k): int(n) for k, n in zip(*np.unique(L[mb], return_counts=True)) if k >= 0}
    top = sorted(ins, key=lambda k: -ins[k])[:15]
    print(f"{mb.sum()} points; instances (by voxels):", [(k, I[k]["label"], ins[k]) for k in top if k in I]); print("->", f)
