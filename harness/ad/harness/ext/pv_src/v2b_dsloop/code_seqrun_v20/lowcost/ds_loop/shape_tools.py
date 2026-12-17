#!/usr/bin/env python
"""shape_tools.py (ds_v3, METHOD_v3 1.8): photo-based shape checks that do NOT need the laser.
The laser (err_c / hole) does not see lamp arms, palm crowns or far roof lines; this tool reads the photo segmentation
(newlabels/labels/seg, Cityscapes ids) and cameras.json and measures, per object, the height the PHOTO shows.

  python shape_tools.py audit [scene.json]        -> table of poles / lamps / trees / far buildings whose top differs from the photo
  python shape_tools.py top X Y Z0 CLASS [frames] -> photo top height of the object standing at (X, Y) with base Z0
                                                     CLASS = pole | veg | building   (frames: comma list, default = key frames)
Library use:  import shape_tools as ST;  ST.photo_top((x, y), z0, ST.CLS['pole'])  -> (z_top or None, details)

Method: project the object's base + 1 m into every frame where it is in view, walk UP the image column (+-2 px) while the
seg class stays in the target set (gaps <= 4 px allowed), take the top row, and intersect that pixel's ray with the vertical
line through (X, Y). Median over frames; frames where the run touches the image top give only a lower bound (flag 'clipped').
It is a LOCATOR (seg is pseudo): confirm with ./blk view on 2 frames before changing geometry."""
import json, os, sys, glob
import numpy as np, cv2

CAM = json.load(open("cameras.json")); W0, H0 = CAM["width"], CAM["height"]
FR = {c["frame"]: c for c in CAM["frames"]}
CID = dict(road=0, sidewalk=1, building=2, wall=3, fence=4, pole=5, light=6, sign=7, veg=8, terrain=9, sky=10)
CLS = dict(pole={5, 6, 7}, veg={8, 5}, building={2, 3}, tree={8, 5})
KEYF = sorted(int(os.path.basename(p).split("_")[-1].split(".")[0]) for p in glob.glob("frames/*.jpg")) or sorted(FR)[::12]
ALLF = sorted(FR)[::3]                       # default sample: every 3rd frame (seg exists for all frames)
_SEG = {}; _DEP = {}


def depth(f):
    """merged label depth (m) at full image size; 0 = no value (sky / unknown)"""
    if f not in _DEP:
        d = cv2.imread(f"newlabels/labels/depth/{f:05d}.png", cv2.IMREAD_UNCHANGED)
        _DEP[f] = None if d is None else cv2.resize(d, (W0, H0), interpolation=cv2.INTER_NEAREST).astype(np.float32) * 0.004
    return _DEP[f]


def seg(f):
    if f not in _SEG:
        s = cv2.imread(f"newlabels/labels/seg/{f:05d}.png", cv2.IMREAD_UNCHANGED)
        _SEG[f] = None if s is None else cv2.resize(s, (W0, H0), interpolation=cv2.INTER_NEAREST)
    return _SEG[f]


def proj(f, X):
    """world (N,3) -> pixels (N,2), camera depth (N,)"""
    c = FR[f]; M = np.linalg.inv(np.array(c["c2w"], float)); X = np.atleast_2d(np.asarray(X, float))
    Xc = X @ M[:3, :3].T + M[:3, 3]; uv = Xc @ np.array(c["K"], float).T
    return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6), Xc[:, 2]


def ray(f, u, v):
    c = FR[f]; M = np.array(c["c2w"], float); d = M[:3, :3] @ np.linalg.solve(np.array(c["K"], float), [u, v, 1.0])
    return M[:3, 3], d / np.linalg.norm(d)


def z_at_xy(f, u, v, xy):
    """height where the ray of pixel (u, v) passes the vertical line through xy"""
    o, d = ray(f, u, v); hd = np.hypot(d[0], d[1])
    if hd < 1e-6:
        return None
    t = np.dot(np.asarray(xy, float) - o[:2], d[:2] / hd) / hd
    return float(o[2] + t * d[2]) if t > 0 else None


def photo_top(xy, z0, classes, frames=None, gap=4, max_dist=120.0, dtol=0.35, q=0.7):
    """photo top height of the object standing at xy with base z0. For every frame: search the columns within
    +-max(3 px, 0.3 m) of the projected axis for the longest run of `classes` going UP from the base, stopping where the
    label depth (when present) differs from the object's distance by > dtol (= background tree / building behind it).
    Returns (q-quantile of the per-frame tops over unclipped frames, per-frame details). Occlusion only shortens runs,
    so the 0.7 quantile is used rather than the median."""
    res = []
    for f in (frames or ALLF):
        s = seg(f)
        if s is None or f not in FR:
            continue
        D = depth(f)
        (uv,), (dep,) = proj(f, [[xy[0], xy[1], z0 + 0.6]])
        u0, v = int(round(uv[0])), int(round(uv[1]))
        if dep < 1.5 or dep > max_dist or not (0 <= v < H0) or not (0 <= u0 < W0):
            continue
        fx = FR[f]["K"][0][0]; hw = max(3, int(0.3 * fx / dep))
        best = None
        for u in range(max(0, u0 - hw), min(W0, u0 + hw + 1)):
            col = np.isin(s[:, u], list(classes))
            if D is not None:
                dc = D[:, u]; ok = (dc <= 0) | (np.abs(dc - dep) <= dtol * dep)
                col &= ok
            if not col[max(0, v - 8):v + 1].any():
                continue
            r = v; miss = 0
            while r > 0:
                r -= 1
                if col[r]:
                    miss = 0
                else:
                    miss += 1
                    if miss > gap:
                        r += miss; break
            if best is None or r < best[1]:
                best = (u, r)
        if best is None:
            continue
        u, r = best; z = z_at_xy(f, u, r, xy)
        if z is not None:
            res.append(dict(f=f, u=u, v_base=v, v_top=int(r), z_top=round(z, 2), dist=round(float(dep), 1), clipped=bool(r <= 1)))
    good = [x["z_top"] for x in res if not x["clipped"]]
    if len(good) < 2:
        return None, res
    return float(np.quantile(good, q)), res


def arm_seen(xy, z_top, frames=None, half=3):
    """does the photo show a sideways arm / head at the pole top?  ratio of the widest pole-class run near the top
    to the shaft width at mid height (> 3 = arm / head visible)"""
    out = []
    for f in (frames or ALLF):
        s = seg(f)
        if s is None:
            continue
        (uv,), (dep,) = proj(f, [[xy[0], xy[1], z_top]]); (uvm,), _ = proj(f, [[xy[0], xy[1], z_top * 0.5]])
        u, v, vm = int(round(uv[0])), int(round(uv[1])), int(round(uvm[1]))
        if dep < 1.5 or not (20 <= u < W0 - 20) or not (8 <= v < H0 - 8) or not (0 <= vm < H0):
            continue
        def run(row):
            p = np.isin(s[row], list(CLS["pole"])); a = b = u
            if not p[u - half:u + half + 1].any():
                return 0
            while a > 0 and p[a - 1]: a -= 1
            while b < W0 - 1 and p[b + 1]: b += 1
            return b - a + 1
        shaft = max(1, run(vm)); top = max(run(r) for r in range(max(0, v - 8), min(H0, v + 8)))
        out.append(top / shaft)
    return (float(np.median(out)) if out else None), out


def _top(o):
    b = o["boxes"][0]; return b["center"][2] + b["size"][2] / 2, b["center"][2] - b["size"][2] / 2


def audit(path="scene.json", tol_abs=1.5, tol_rel=0.15):
    S = json.load(open(path)); O = S["objects"]
    cam = np.array([np.array(FR[f]["c2w"])[:3, 3] for f in sorted(FR)])
    rows = []
    kids = {}
    for o in O:
        p = o.get("parent_id") or o.get("parent")
        if p:
            kids.setdefault(p, []).append(o)
    for o in O:
        if o.get("kind") in ("dynamic", "human") or not o.get("boxes"):
            continue
        cat = str(o.get("category")).lower(); b = o["boxes"][0]; xy = b["center"][:2]
        if o.get("role") in ("lamp arm", "lamp head", "palm_crown"):
            continue
        if o.get("role") == "tree_trunk":
            cl = "tree"
        elif cat in ("pole", "street lamp", "lamp", "street light") or "lamp" in cat:
            cl = "pole"
        elif cat in ("tree", "palm"):
            cl = "tree"
        elif cat == "building" and np.min(np.hypot(*(cam[:, :2] - np.array(xy)).T)) > 60:
            cl = "building"
        else:
            continue
        top, bot = _top(o)
        kt = max([top] + [_top(k)[0] for k in kids.get(o["id"], [])])
        zp, det = photo_top(xy, bot, CLS[cl], max_dist=250 if cl == "building" else 120)
        if zp is None:
            continue
        d = zp - kt; flag = abs(d) > max(tol_abs, tol_rel * max(kt - bot, 1))
        r = dict(id=o["id"], cls=cl, cat=cat, xy=[round(xy[0], 1), round(xy[1], 1)], base=round(bot, 2), top_scene=round(kt, 2),
                 top_photo=round(zp, 2), diff=round(d, 2), n_frames=len([x for x in det if not x["clipped"]]),
                 frames=[x["f"] for x in det if not x["clipped"]][:8], flag=bool(flag))
        if cl == "pole":
            r["has_arm_entity"] = any(k.get("role") == "lamp arm" or str(k.get("category")) in ("beam", "pole_arm") for k in kids.get(o["id"], []))
            ar, _ = arm_seen(xy, zp); r["photo_arm_ratio"] = None if ar is None else round(ar, 1)
        rows.append(r)
    return rows


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "audit":
        rows = audit(sys.argv[2] if len(sys.argv) > 2 else "scene.json")
        fl = [r for r in rows if r["flag"]]
        print(f"shape audit: {len(rows)} objects measured in the photos, {len(fl)} differ by > max(1.5 m, 15 %)")
        for cl in ("pole", "tree", "building"):
            sub = sorted([r for r in fl if r["cls"] == cl], key=lambda r: -abs(r["diff"]))
            if sub:
                print(f"-- {cl}: {len(sub)} flagged (diff = photo top - scene top; + = scene too LOW)")
                for r in sub[:25]:
                    ex = f" arm_entity={r['has_arm_entity']} photo_arm_ratio={r['photo_arm_ratio']}" if cl == "pole" else ""
                    print(f"   {r['id']:<28} xy {r['xy']} base {r['base']:.1f} scene top {r['top_scene']:.1f} photo top {r['top_photo']:.1f} "
                          f"diff {r['diff']:+.1f} m  frames {r['frames']}{ex}")
        json.dump(rows, open("shape_audit.json", "w"), indent=1)
        print("full table -> shape_audit.json")
    elif len(sys.argv) >= 6 and sys.argv[1] == "top":
        x, y, z0 = map(float, sys.argv[2:5]); fr = [int(t) for t in sys.argv[6].split(",")] if len(sys.argv) > 6 else None
        z, det = photo_top((x, y), z0, CLS[sys.argv[5]], fr)
        print("photo top", z); [print(" ", d) for d in det]
    else:
        print(__doc__)
