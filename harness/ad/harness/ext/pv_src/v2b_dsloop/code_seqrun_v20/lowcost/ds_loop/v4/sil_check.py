#!/usr/bin/env python
"""sil_check.py (ds_loop): SILHOUETTE check against the photo segmentation - what the laser metrics cannot see.
Projects every static solid of scene.json into the frames (no renderer needed: hull of points sampled on each box / prism;
tree-like boxes as the template crown ellipsoid + trunk) and compares the union with the photo seg (newlabels/labels/seg):
  over_sky  = your geometry where the photo shows SKY              (too tall / too wide crowns, towers, slabs in the sky)
  missing   = photo building / wall / pole / sign / vegetation ABOVE eye level where your scene shows nothing
              (deleted skyline, missing lamp arms / signal mast arms, crowns too low)
  python sil_check.py check [scene.json] [frames]      per-frame table + objects that cover photo sky + biggest missing areas
  python sil_check.py diff before.json after.json [frames]  what an edit ADDED on photo sky / REMOVED on photo structure
  python sil_check.py frag [scene.json]                fragments as the referee counts them (static box objects whose extent is < 5 cm
                                                       in some axis or whose volume is < 1 L) + tilted big solids (non-vertical R)
It is a locator (seg is a pseudo label; objects are drawn as hulls, a bit fatter than the renderer): confirm with ./blk view.
Night clips (dark photos): seg is unreliable, the tool says so - use the photos instead."""
import json, os, sys, glob, re
import numpy as np, cv2

CAM = json.load(open("cameras.json")); W0, H0 = CAM["width"], CAM["height"]
FR = {c["frame"]: c for c in CAM["frames"]}
SC = 0.25; W, H = int(W0 * SC), int(H0 * SC)
SKY = 10; STRUCT = {2, 3, 4, 5, 6, 7, 8}; CLSN = {2: "building", 3: "wall", 4: "fence", 5: "pole", 6: "light", 7: "sign", 8: "vegetation"}
KEYF = sorted(int(re.findall(r"(\d+)", os.path.basename(p))[-1]) for p in glob.glob("frames/*.jpg")) or sorted(FR)[::12]
GROUND = re.compile(r"road|sidewalk|terrain|ground|curb|marking|crosswalk|lane|paint|grass|parking|driveway|water", re.I)
TREE = re.compile(r"(?<!s)tree|palm|vegetation|crown|foliage|bush|shrub|hedge", re.I)
SKIP = re.compile(r"person|human|pedestrian|car$|vehicle|truck|bus$|bicycle|motorcycle|trailer|rider", re.I)


def seg(f):
    s = cv2.imread(f"newlabels/labels/seg/{f:05d}.png", cv2.IMREAD_UNCHANGED)
    return None if s is None else cv2.resize(s, (W, H), interpolation=cv2.INTER_NEAREST)


def photo_dark(f):
    for p in (f"newlabels/frames/{f:05d}.jpg", f"frames/frame_{f:04d}.jpg"):
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is not None:
            return float(im.mean()) < 60
    return False


def solids(scene):
    out = []
    for o in scene["objects"]:
        cat = str(o.get("category", "")); kind = o.get("kind")
        if kind in ("dynamic", "human") or SKIP.search(cat) or GROUND.search(cat):
            continue
        tree = bool(TREE.search(cat)) and "trunk" not in str(o.get("role", ""))
        for b in o.get("boxes") or []:
            if b.get("frame", -1) not in (-1, None):
                continue
            c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
            if tree and s[2] > 1.0:   # template: crown ellipsoid on the upper ~60 %, thin trunk below
                th, ph = np.meshgrid(np.linspace(0, np.pi, 7), np.linspace(0, 2 * np.pi, 12))
                ch = s[2] * 0.6; cc = np.array([0, 0, s[2] - ch])
                E = np.c_[(np.sin(th) * np.cos(ph)).ravel() * s[0], (np.sin(th) * np.sin(ph)).ravel() * s[1], np.cos(th).ravel() * ch] + cc
                tr = np.array([[x, y, z] for x in (-.15, .15) for y in (-.15, .15) for z in (-s[2], s[2] - 2 * ch)])
                out.append((o.get("id"), cat, E @ R.T + c)); out.append((o.get("id"), cat, tr @ R.T + c))
            else:
                g = np.linspace(-1, 1, 3); X = np.array([[x, y, z] for x in g for y in g for z in g]) * s
                out.append((o.get("id"), cat, X @ R.T + c))
        if o.get("poly") is not None and o.get("height") is not None:
            p = np.array(o["poly"], float)[:, :3]
            if len(p) >= 2:
                hh = float(o["height"]); ts = np.linspace(0, 1, 3)
                pts = [p + [0, 0, hh * t] for t in ts]
                for a, b_ in zip(p, np.roll(p, -1, 0)):
                    for t in np.linspace(0, 1, 4)[1:-1]:
                        q = a + t * (b_ - a); pts.append(np.array([q, q + [0, 0, hh]]))
                out.append((o.get("id"), cat, np.concatenate(pts)))
    return out


def project(f, X):
    c = FR[f]; M = np.linalg.inv(np.array(c["c2w"], float))
    Xc = X @ M[:3, :3].T + M[:3, 3]; K = np.array(c["K"], float) * [[SC], [SC], [1]]
    ok = Xc[:, 2] > 0.3
    uv = (Xc[ok] @ K.T); return uv[:, :2] / uv[:, 2:3], Xc[ok, 2], ok.mean()


def masks(f, sol):
    full = np.zeros((H, W), np.uint8); per = []
    for oid, cat, X in sol:
        uv, z, frac = project(f, X)
        if len(uv) < 3 or frac < 0.5:
            continue
        if (uv[:, 0].max() < 0) or (uv[:, 0].min() > W) or (uv[:, 1].max() < 0) or (uv[:, 1].min() > H):
            continue
        hull = cv2.convexHull(np.clip(uv, -4 * W, 4 * W).astype(np.float32)).astype(np.int32)
        m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, hull, 1)
        if m.any():
            full |= m; per.append((oid, cat, m))
    return full, per


def horizon(f):
    """mask of pixels whose viewing ray points above eye level (+1 deg): there the photo shows sky / tall things only"""
    c = FR[f]; Rm = np.array(c["c2w"], float)[:3, :3]; K = np.array(c["K"], float) * [[SC], [SC], [1]]
    u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    d = np.linalg.solve(K, np.stack([u.ravel(), v.ravel(), np.ones(u.size)]))
    d = (Rm @ d).T; d /= np.linalg.norm(d, axis=1, keepdims=True)
    return (d[:, 2] > np.sin(np.radians(1.0))).reshape(H, W)


def frame_stats(f, sol, want_obj=True):
    s = seg(f)
    if s is None:
        return None
    full, per = masks(f, sol); sky = s == SKY; st = np.isin(s, list(STRUCT)); up = horizon(f)
    over = (full > 0) & sky; miss = (full == 0) & st & up
    n = float(H * W); r = dict(frame=f, over_sky=100 * over.sum() / n, missing=100 * miss.sum() / n,
                              sky_iou=float(((full == 0) & sky & up).sum() / max(1, (((full == 0) & up) | sky).sum())), dark=photo_dark(f))
    if want_obj:
        r["objs"] = sorted([(oid, cat, 100 * float((m & sky).sum()) / n) for oid, cat, m in per if (m & sky).any()], key=lambda t: -t[2])[:6]
        nl, lab, stt, cen = cv2.connectedComponentsWithStats(miss.astype(np.uint8), 8)
        comps = []
        for i in range(1, nl):
            if stt[i, 4] < 6:
                continue
            cls = np.bincount(s[lab == i].ravel(), minlength=20); cl = int(cls.argmax())
            x, y, w, h = stt[i, :4]
            comps.append(dict(area=round(100 * stt[i, 4] / n, 2), cls=CLSN.get(cl, cl), px_box=[int(x / SC), int(y / SC), int((x + w) / SC), int((y + h) / SC)]))
        r["miss"] = sorted(comps, key=lambda c: -c["area"])[:5]
    return r, full, s


def frames_arg(a):
    return [int(x) for x in a.split(",")] if a else [f for f in KEYF if f in FR]


def check(scene_fn, fr):
    sc = json.load(open(scene_fn)); sol = solids(sc); tot = {}; rows = []
    for f in fr:
        x = frame_stats(f, sol)
        if x is None:
            continue
        r = x[0]; rows.append(r)
        for oid, cat, a in r["objs"]:
            t = tot.setdefault(oid, [cat, 0.0, 0]); t[1] += a; t[2] += 1
    if not rows:
        print("no seg found"); return
    if sum(r["dark"] for r in rows) > len(rows) / 2:
        print("NIGHT / DARK CLIP: the photo segmentation is unreliable here - do not act on this table, look at the photos.")
    print(f"{'frame':>5} {'sky_iou':>7} {'over_sky%':>9} {'missing%':>8}  top sky-covering objects (% of frame)   | biggest missing areas (photo class, px box)")
    for r in rows:
        ob = ", ".join(f"{o}:{a:.1f}" for o, c, a in r["objs"][:3]); ms = ", ".join(f"{m['cls']} {m['area']}% {m['px_box']}" for m in r["miss"][:2])
        print(f"{r['frame']:>5} {r['sky_iou']:7.3f} {r['over_sky']:9.2f} {r['missing']:8.2f}  {ob:40s} | {ms}")
    print(f"MEAN  sky_iou {np.mean([r['sky_iou'] for r in rows]):.3f}  over_sky {np.mean([r['over_sky'] for r in rows]):.2f}%  missing {np.mean([r['missing'] for r in rows]):.2f}%")
    top = sorted(tot.items(), key=lambda t: -t[1][1])[:10]
    print("objects covering photo SKY most (sum of % over frames, frames): " + "; ".join(f"{k} ({v[0]}) {v[1]:.1f}/{v[2]}f" for k, v in top))


def diff(a_fn, b_fn, fr):
    A = solids(json.load(open(a_fn))); B = solids(json.load(open(b_fn))); n = float(H * W); rows = []
    for f in fr:
        s = seg(f)
        if s is None:
            continue
        ma, _ = masks(f, A); mb, _ = masks(f, B); sky = s == SKY; st = np.isin(s, list(STRUCT)); up = horizon(f)
        add_sky = 100 * ((mb > 0) & (ma == 0) & sky).sum() / n; rem_st = 100 * ((ma > 0) & (mb == 0) & st & up).sum() / n
        add_st = 100 * ((mb > 0) & (ma == 0) & st & up).sum() / n; rem_sky = 100 * ((ma > 0) & (mb == 0) & sky).sum() / n
        rows.append((f, add_sky, rem_sky, add_st, rem_st))
    print(f"{'frame':>5} {'+on_sky%':>8} {'-on_sky%':>8} {'+on_struct%':>11} {'-on_struct%':>11}   (+ = added by the edit, - = removed; good edits: -on_sky, +on_struct)")
    for r in rows:
        print(f"{r[0]:>5} {r[1]:8.2f} {r[2]:8.2f} {r[3]:11.2f} {r[4]:11.2f}" + ("   <- REMOVED geometry where the photo shows building/pole/vegetation" if r[4] > 0.5 else "")
              + ("   <- ADDED geometry on photo sky" if r[1] > 0.5 else ""))
    m = np.mean(np.array([r[1:] for r in rows]), 0)
    print(f"MEAN +on_sky {m[0]:.2f}%  -on_sky {m[1]:.2f}%  +on_struct {m[2]:.2f}%  -on_struct {m[3]:.2f}%")


def _ref_boxes(o):
    """EXACTLY the referee's rendered boxes (fc_eval.counts -> hg_core.obj_boxes): the PARTS if the object has parts, else boxes[0]."""
    if o.get("parts"):
        return o["parts"]
    return [o["boxes"][0]] if o.get("boxes") else []


def _ref_aabb(o):
    C = []
    for b in _ref_boxes(o):
        R = np.array(b["R"], float); h = np.array(b["size"], float) / 2   # referee: KeyError (no R) -> object skipped
        g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h; C.append(g @ R.T + np.array(b["center"], float))
    C = np.concatenate(C); return C.min(0), C.max(0)


def frag(fn):
    """r4: fragment count IDENTICAL to the referee (fc_eval.counts frag_obj_5cm_1L): every object with boxes that is not a poly and not
    dynamic / human; its geometry = parts if present (else boxes[0]); fragment if the world AABB's smallest extent < 0.05 m or its volume
    < 0.001 m^3. Thin facade strips (< 5 cm) and tiny parts-objects are the usual cases."""
    sc = json.load(open(fn)); bad = []; tilt = []
    for o in sc["objects"]:
        if o.get("poly") is not None and o.get("height") is not None and not GROUND.search(str(o.get("category", ""))):
            p = np.array(o["poly"], float)
            if p.ndim == 2 and p.shape[1] >= 3 and np.ptp(p[:, 2]) > 1.0:
                tilt.append((o.get("id"), o.get("category"), f"sloped footprint: base z spans {np.ptp(p[:, 2]):.1f} m", f"height {float(o['height']):.1f}"))
        if "poly" in o or not o.get("boxes") or o.get("kind") in ("dynamic", "human"):
            continue
        for b in o["boxes"]:
            try:
                s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
            except Exception:
                continue
            if np.prod(2 * s) > 10 and abs(R[2, 2]) < 0.985 and not re.search(r"beam|arm|branch|boom|brace", str(o.get("category", "")) + str(o.get("role", "")), re.I):
                tilt.append((o.get("id"), o.get("category"), round(float(np.degrees(np.arccos(min(1, abs(R[2, 2]))))), 1), [round(float(x), 2) for x in 2 * s]))
        try:
            lo, hi = _ref_aabb(o)
        except Exception:
            continue
        e = np.sort(hi - lo)
        if e[0] < 0.05 or np.prod(e) < 0.001:
            src = f"{len(o['parts'])} parts" if o.get("parts") else "box"
            why = f"thinnest extent {100 * e[0]:.1f} cm < 5 cm" if e[0] < 0.05 else f"volume {1000 * np.prod(e):.2f} L < 1 L"
            bad.append((o.get("id"), o.get("category"), src, why, "extent_m", [round(float(x), 3) for x in e]))
    print(f"fragments (referee definition - AABB of parts-or-box, extent < 0.05 m or volume < 0.001 m^3): {len(bad)}")
    for b in bad[:60]:
        print("  FRAG", *b)
    if bad:
        print("  fix: thicken to >= 0.10 m (walls / boards) or merge into the parent object or delete it (not paint: paint is a poly surface)."
              " Objects WITH parts are measured over their parts only - a tiny part-only object is a fragment even if its box is big.")
    print(f"tilted solids > 10 m^3 (box not upright by > 10 deg; slabs / roofs / facades must be upright): {len(tilt)}")
    for t in tilt[:20]:
        print("  TILT", *t)


if __name__ == "__main__":
    a = sys.argv[1:] or ["check"]
    if a[0] == "check":
        check(a[1] if len(a) > 1 else "scene.json", frames_arg(a[2] if len(a) > 2 else ""))
    elif a[0] == "frag":
        frag(a[1] if len(a) > 1 else "scene.json")
    elif a[0] == "diff":
        diff(a[1], a[2], frames_arg(a[3] if len(a) > 3 else ""))
    else:
        print(__doc__)
