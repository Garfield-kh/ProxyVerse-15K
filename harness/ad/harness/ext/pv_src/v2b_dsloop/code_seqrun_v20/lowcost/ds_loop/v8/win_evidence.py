#!/usr/bin/env python
"""win_evidence.py (ds_loop v8, R8V2): WINDOW EVIDENCE for a text-only model - the photo SAM3 'window' masks projected onto YOUR
building faces, summarised per face as observed rows x columns.

Input: scene.json (your buildings), cameras.json (OpenCV c2w, K in the 1024-wide space) and the cached SAM3 photo segmentation
(per sampled frame g: <g:05d>.npz with 'window__m' = bit-packed instance masks at 1/ds resolution, 'window__s' scores; meta.json
{image_hw, ds, rows, thr}).  These are PHOTO masks only (no reference geometry).  Search order: --sam DIR, ./sam_windows/,
$WINEV_SAM, then the per-key cache folders.  No cache -> prints NO_WINDOW_EVIDENCE and exits 0.

Method (no default sizes, no storey height, no extrapolation):
  1. faces = every poly edge (>= 1 m) of every building prism (category regex as bld_vol_check; window objects ignored), outward
     normal, s along the edge from vertex i (= astra_lib.building.building_faces / window_panels convention);
  2. every window mask of every frame: its pixels are cast as camera rays (evenly subsampled) against ALL building faces; a pixel
     belongs to the nearest front-facing face it hits inside the face rectangle (other buildings occlude); the mask is assigned to
     the face holding the majority of its hits, and only when the majority of its pixels hit a building at all; its rectangle on
     that face = the extent (s, z) of those hits;
  3. per face, rectangles of different frames are the same window when each one's centre lies inside the other; a window is
     OBSERVED when seen in >= 2 frames (one view cannot confirm the wall it lies on); window = median rectangle;
  4. rows = windows whose height intervals overlap by more than half of the smaller height (row = median z0 / z1 of members),
     columns = the same along s; a face lists only the (row, col) cells that hold an observed window (FULL when every cell does).
  python win_evidence.py [scene.json] [--sam DIR] [--cams cameras.json] [--min_frames 2]
  python win_evidence.py --verify [scene.json]     panels in scene.json NOT backed by a fresh evidence run (other face / cell, freehand
                                                   window objects, or any panel when there is no evidence); LAST line `WIN_UNBACKED N`
Writes win_evidence.json (faces: building, face, rows, cols, cells, frames, footprint_sig) for astra_lib.building.apply_window_evidence.
LAST line: `WINDOW_FACES n PANELS m` (or `NO_WINDOW_EVIDENCE`).  Re-run after every building edit (faces are YOUR buildings)."""
import glob, hashlib, json, os, re, sys
import numpy as np

BLD = re.compile(r"build|facade|wall|farbld|tower|skyscraper|house|skyline", re.I)
NOT_BLD = re.compile(r"fence|barrier|guard|rail|curb|retaining_low", re.I)
FACE_MIN_LEN = 1.0
MAX_RAYS = 400          # rays per mask (even subsample; speed only)
GB = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_v2_bld')


def _key():
    w = os.path.abspath(".")
    b = os.path.basename(w)
    return os.path.basename(os.path.dirname(w)) if b == "work" else b


def find_sam(arg=None):
    k = _key()
    for d in [arg, "sam_windows", os.environ.get("WINEV_SAM"), f"{GB}/v3_all121/{k}/detail/sam", f"{GB}/{k}/sam"]:
        if d and os.path.isfile(os.path.join(d, "meta.json")):
            return d
    return None


def footprint_sig(o):
    if o.get("poly") is not None:
        s = repr(np.round(np.asarray(o["poly"], float), 2).tolist()) + repr(round(float(o.get("height") or 0), 2))
    else:
        s = repr([(np.round(b.get("center", []), 2).tolist(), np.round(b.get("size", []), 2).tolist()) for b in (o.get("parts") or o.get("boxes") or [])
                  if b.get("sub") != "window_panel"])
    return hashlib.md5(s.encode()).hexdigest()[:10]


def building_faces(o):
    """identical to astra_lib.building.building_faces (v8)."""
    if o.get("poly") is not None:
        Q = np.asarray(o["poly"], float); xy = Q[:, :2]; zb = float(Q[:, 2].min()); top = zb + float(o.get("height") or 0)
    else:
        bs = o.get("parts") or o.get("boxes") or []
        bs = [b for b in bs if b.get("sub") != "window_panel" and "size" in b]
        if len(bs) != 1:
            return []
        b = bs[0]; c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
        xy = np.array([c[:2] + (R @ np.array([x * s[0], y * s[1], 0.0]))[:2] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        zb = float(c[2] - (np.abs(R) @ s)[2]); top = float(c[2] + (np.abs(R) @ s)[2])
    A = 0.5 * float(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))
    F = []
    for i in range(len(xy)):
        a, b = xy[i], xy[(i + 1) % len(xy)]; L = float(np.linalg.norm(b - a))
        if L < FACE_MIN_LEN:
            continue
        t = (b - a) / L; nrm = np.array([t[1], -t[0]]) if A > 0 else np.array([-t[1], t[0]])
        F.append(dict(face=i, p0=a, t=t, nrm=nrm, L=L, zb=zb, top=top))
    return F


def all_faces(scene):
    F = []
    for o in scene.get("objects", []):
        cat = str(o.get("category", ""))
        if not BLD.search(cat) or NOT_BLD.search(cat) or o.get("kind") in ("dynamic", "human") or o.get("role") == "window_panels":
            continue
        for f in building_faces(o):
            f["bid"] = str(o.get("id")); f["sig"] = footprint_sig(o); F.append(f)
    return F


def cast(o, D, F):
    """rays o (3,) + l * D (N,3) against faces -> (face index or -1, s, z) per ray (nearest front-facing hit)."""
    p0 = np.array([f["p0"] for f in F]); t = np.array([f["t"] for f in F]); nr = np.array([f["nrm"] for f in F])
    L = np.array([f["L"] for f in F]); zb = np.array([f["zb"] for f in F]); top = np.array([f["top"] for f in F])
    front = ((o[:2] - p0) * nr).sum(1) > 0                              # camera on the outer side of the face
    den = D[:, :2] @ nr.T                                               # (N, F)
    num = ((p0 - o[:2]) * nr).sum(1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = num / den
    hx = o[0] + lam * D[:, :1]; hy = o[1] + lam * D[:, 1:2]; hz = o[2] + lam * D[:, 2:3]
    s = (hx - p0[None, :, 0]) * t[None, :, 0] + (hy - p0[None, :, 1]) * t[None, :, 1]
    ok = front[None, :] & (den < 0) & (lam > 0.5) & (s >= 0) & (s <= L[None, :]) & (hz >= zb[None, :]) & (hz <= top[None, :])
    lam = np.where(ok, lam, np.inf)
    j = lam.argmin(1); hit = np.isfinite(lam[np.arange(len(D)), j])
    r = np.arange(len(D))
    return np.where(hit, j, -1), s[r, j], hz[r, j]


def observations(scene, cams, sam):
    meta = json.load(open(os.path.join(sam, "meta.json")))
    hs, ws = meta["image_hw"][0] // meta["ds"], meta["image_hw"][1] // meta["ds"]
    W, H = float(cams["width"]), float(cams["height"])
    fr = {int(c["frame"]): c for c in cams["frames"]}
    F = all_faces(scene)
    obs = []; stats = dict(frames=0, masks=0, masks_no_building=0, masks_assigned=0)
    if not F:
        return F, obs, stats
    for fz in sorted(glob.glob(os.path.join(sam, "*.npz"))):
        g = int(re.findall(r"(\d+)", os.path.basename(fz))[-1])
        if g not in fr:
            continue
        z = np.load(fz)
        if "window__m" not in z.files or len(z["window__m"]) == 0:
            continue
        stats["frames"] += 1
        M = np.unpackbits(z["window__m"], axis=1)[:, :hs * ws].reshape(-1, hs, ws)
        c = fr[g]; K = np.array(c["K"], float); T = np.array(c["c2w"], float); Ki = np.linalg.inv(K)
        for mi in range(len(M)):
            v, u = np.nonzero(M[mi])
            if len(u) == 0:
                continue
            stats["masks"] += 1
            if len(u) > MAX_RAYS:
                sel = np.linspace(0, len(u) - 1, MAX_RAYS).astype(int); u, v = u[sel], v[sel]
            px = np.c_[(u + 0.5) * W / ws, (v + 0.5) * H / hs, np.ones(len(u))]
            D = (px @ Ki.T) @ T[:3, :3].T
            j, s, zz = cast(T[:3, 3], D, F)
            hit = j >= 0
            if hit.sum() * 2 <= len(j):
                stats["masks_no_building"] += 1; continue
            jj = np.bincount(j[hit]).argmax()
            k = j == jj
            if k.sum() * 2 <= hit.sum():
                stats["masks_no_building"] += 1; continue
            stats["masks_assigned"] += 1
            obs.append(dict(fi=int(jj), frame=g, s0=float(s[k].min()), s1=float(s[k].max()), z0=float(zz[k].min()), z1=float(zz[k].max())))
    return F, obs, stats


def _inside(a, b):
    cs, cz = (a["s0"] + a["s1"]) / 2, (a["z0"] + a["z1"]) / 2
    return b["s0"] <= cs <= b["s1"] and b["z0"] <= cz <= b["z1"]


def _groups(items, same):
    par = list(range(len(items)))
    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if same(items[i], items[j]):
                par[fd(i)] = fd(j)
    out = {}
    for i in range(len(items)):
        out.setdefault(fd(i), []).append(i)
    return list(out.values())


def _ov(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0) > 0.5 * min(a1 - a0, b1 - b0)


def face_grids(F, obs, min_frames=2):
    per = {}
    for o in obs:
        per.setdefault(o["fi"], []).append(o)
    out = []
    for fi, O in sorted(per.items()):
        G = _groups(O, lambda a, b: _inside(a, b) and _inside(b, a))
        win = []
        for g in G:
            fr = {O[i]["frame"] for i in g}
            if len(fr) < min_frames:
                continue
            win.append(dict(s0=float(np.median([O[i]["s0"] for i in g])), s1=float(np.median([O[i]["s1"] for i in g])),
                            z0=float(np.median([O[i]["z0"] for i in g])), z1=float(np.median([O[i]["z1"] for i in g])), frames=len(fr)))
        # merge windows that still coincide after taking medians
        G2 = _groups(win, lambda a, b: _inside(a, b) and _inside(b, a))
        win = [max((win[i] for i in g), key=lambda w: w["frames"]) for g in G2]
        if not win:
            continue
        rg = _groups(win, lambda a, b: _ov(a["z0"], a["z1"], b["z0"], b["z1"]))
        cg = _groups(win, lambda a, b: _ov(a["s0"], a["s1"], b["s0"], b["s1"]))
        rows = sorted([(float(np.median([win[i]["z0"] for i in g])), float(np.median([win[i]["z1"] for i in g])), g) for g in rg], key=lambda r: r[0])
        cols = sorted([(float(np.median([win[i]["s0"] for i in g])), float(np.median([win[i]["s1"] for i in g])), g) for g in cg], key=lambda c: c[0])
        rid = {i: r for r, (_, _, g) in enumerate(rows) for i in g}; cid = {i: c for c, (_, _, g) in enumerate(cols) for i in g}
        cells = {}
        for i, w in enumerate(win):
            cells[(rid[i], cid[i])] = max(cells.get((rid[i], cid[i]), 0), w["frames"])
        f = F[fi]
        out.append(dict(building=f["bid"], face=f["face"], footprint_sig=f["sig"], frontage=round(f["L"], 2), normal=np.round(f["nrm"], 3).tolist(),
                        rows=[[round(a, 2), round(b, 2)] for a, b, _ in rows], cols=[[round(a, 2), round(b, 2)] for a, b, _ in cols],
                        cells=[[r, c] for (r, c) in sorted(cells)], frames=[cells[k] for k in sorted(cells)],
                        full=len(cells) == len(rows) * len(cols), n_obs=len(O)))
    return out


def window_parts(scene):
    """(object id, window_of, face, row, col) of every window panel / window object in the scene."""
    out = []
    for o in scene.get("objects", []):
        cat = str(o.get("category", "")).lower()
        if o.get("role") == "window_panels":
            for p in o.get("parts") or []:
                out.append((str(o.get("id")), str(o.get("window_of")), o.get("face"), p.get("row"), p.get("col")))
        elif "window" in cat:
            out.append((str(o.get("id")), None, None, None, None))
        else:
            for p in o.get("parts") or []:
                if p.get("sub") == "window_panel":
                    out.append((str(o.get("id")), None, None, None, None))
    return out


def do_verify(path, sd, camp, mf):
    scene = json.load(open(path)); W = window_parts(scene)
    ok = set()
    if sd is not None:
        F, obs, st = observations(scene, json.load(open(camp)), sd)
        for fe in face_grids(F, obs, mf):
            for r, c in fe["cells"]:
                ok.add((str(fe["building"]), fe["face"], r, c))
    bad = [w for w in W if (w[1], w[2], w[3], w[4]) not in ok]
    print(f"win_evidence --verify: {len(W)} window panels in the scene, {len(W) - len(bad)} backed by observed cells"
          + ("" if sd is not None else " (NO_WINDOW_EVIDENCE: no panel is backed)"))
    by = {}
    for w in bad:
        by.setdefault(w[0], 0); by[w[0]] += 1
    for k, n in sorted(by.items())[:30]:
        print(f"  unbacked: {k} {n} panels (not an observed cell of a face of your CURRENT buildings - delete them, or re-run "
              "win_evidence.py after the last building edit and rebuild the panels with window_panels / apply_window_evidence)")
    print(f"WIN_UNBACKED {len(bad)}")
    return 0


def main(argv):
    def opt(name, d=None):
        if name in argv:
            k = argv.index(name); v = argv[k + 1]; del argv[k:k + 2]; return v
        return d
    sam = opt("--sam"); camp = opt("--cams", "cameras.json"); mf = int(opt("--min_frames", "2"))
    path = argv[0] if argv else "scene.json"
    verify = "--verify" in argv
    argv = [a for a in argv if a != "--verify"]
    sd = find_sam(sam)
    if verify:
        return do_verify(argv[0] if argv else "scene.json", sd, camp, mf)
    if sd is None:
        print(f"win_evidence: no SAM3 window cache for {_key()} (looked in --sam, ./sam_windows, $WINEV_SAM, the per-key cache) - "
              "build NO window panels")
        print("NO_WINDOW_EVIDENCE"); return 0
    scene = json.load(open(path)); cams = json.load(open(camp))
    F, obs, st = observations(scene, cams, sd)
    faces = face_grids(F, obs, mf)
    json.dump(dict(scene=os.path.abspath(path), sam=os.path.abspath(sd), stats=st, min_frames=mf, faces=faces), open("win_evidence.json", "w"), indent=1)
    print(f"win_evidence: SAM3 cache {sd}: {st['frames']} frames with window masks, {st['masks']} masks, {st['masks_assigned']} on one of your "
          f"{len(F)} building faces, {st['masks_no_building']} not on a modelled building (no panels for those)")
    npan = 0
    for fe in faces:
        npan += len(fe["cells"])
        print(f"  {fe['building']} face {fe['face']} (frontage {fe['frontage']} m, normal {fe['normal']}): {len(fe['rows'])} rows x {len(fe['cols'])} cols, "
              f"{len(fe['cells'])} observed cells" + (" FULL" if fe["full"] else " (NOT full: pass cells, do not fill the gaps)"))
        print(f"    rows z {fe['rows']}")
        print(f"    cols s {fe['cols']}")
        print(f"    AL.building.window_panels(obj, face={fe['face']}, rows={fe['rows']}, cols={fe['cols']}, cells={fe['cells']})")
    if not faces:
        print(f"  no face has a window seen in >= {mf} frames - build NO window panels")
    print("  all faces at once: wins, log = AL.building.apply_window_evidence(objects, 'win_evidence.json')  (only observed cells)")
    print(f"WINDOW_FACES {len(faces)} PANELS {npan}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
