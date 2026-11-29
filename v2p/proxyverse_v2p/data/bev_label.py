#!/usr/bin/env python3
"""Single-owner raster (tall wins, reliable over imagined), strict split (split= required), preflight, optional edge ignore band (valid_occ).
BEV labels of head D (large structures) for the joint training: per-segment structure table -> clip raster on the fly.
Self-contained (numpy / cv2; torch only in collate). Rules: load_structs / raster / seen_map / clip_labels
+ occlusion by non-structure boxes (vehicles / furniture / people / bushes / tree trunks) merged into `valid`.

    lab = bev_label(key, fidx, flip=False)          # one clip; fidx = 8 indices into the `frames` array of the label npz (NOT image file numbers)
    batch = collate([lab, ...])                     # -> torch dict [B,...] that feeds bevhead_r37.bev_loss(out, batch, dom) as is

lab (numpy; grid row i <- x forward, col j <- y left, of the clip common frame = traj_head.common_T(c2w[fidx], len(fidx)//2)):
  occ [3,H,W] bool (building, wall, fence-like; valid-instance positives), valid [H,W] bool (seen by some clip frame, not hidden behind an
  occluder box, not inside an imagined instance), bnd [H,W] bool, zb / zt [H,W] float32 (common-frame z, metres, 0 where none), zt_ok [H,W] bool,
  camh float32 (camera height above ground, metres, clip mean), T [N,4,4] float32 camera->common, dom, key,
  valid_noocc [H,W] bool (= r37 rule without occluder boxes; reference only).
Per-segment files: <path>{train,val}/<key>.pkl (written by the data pipeline). Only split train / val_holdout exist; anything with
"test" in its split raises."""
import json, os, sys, math, pickle, collections
sys.dont_write_bytecode = True
import numpy as np, cv2
LAB_ROOT = os.environ.get("PV_BEV_LABELS", "")          # default BEV label root (normally passed explicitly)
SCLS = ["building", "wall", "fence"]
CMAP = {"building": 0, "wall": 1, "retaining_wall": 1, "fence": 2, "guardrail": 2, "railing": 2, "handrail": 2, "rail": 2, "hedge": 2}
I3 = np.eye(3)
GRIDS = {"ad": dict(x0=0.0, x1=64.0, y0=-32.0, y1=32.0, res=0.5), "outdoor": dict(x0=0.0, x1=48.0, y0=-24.0, y1=24.0, res=0.25),
         "indoor": dict(x0=-1.6, x1=11.2, y0=-6.4, y1=6.4, res=0.1)}
PEN = {"ad": 2.0, "outdoor": 2.0, "indoor": 0.3}            # metres of structure a sight ray may cross (facade strip depth)
PEN_O = {"ad": 0.5, "outdoor": 0.5, "indoor": 0.2}          # metres of occluder box a ray may cross before empty cells behind count as hidden
ABUT = {"ad": 0.0, "outdoor": 0.0, "indoor": 0.8}          # occluders closer than this in front of a structure cell do not hide it (furniture standing against a wall is itself the cue for the wall)
OCC_FULL = {"vehicle", "person", "two_wheeler", "barrier", "bush", "storage", "seat", "table", "bed", "appliance", "sanitary", "plant"}
OCC_TRUNK = {"tree"}; TRUNK_W = 0.8                          # tree boxes include the crown -> only a trunk-wide square at the box centre blocks
ALLOWED_SPLITS = ("train", "val_holdout", "test_holdout")


def check_split(s):
    if s not in ALLOWED_SPLITS: raise RuntimeError("r38: split %r is not allowed (train / val_holdout only)" % (s,))


def dom_of(meta): return meta.get("domain") or "ad"


# ---------------------------------------------------------------- copied from bevlib_r37 (unchanged logic)
def common_T(c2w, mid):
    o = c2w[mid, :3, 3]; f = c2w[mid, :3, 2].copy(); f[2] = 0; f /= max(np.linalg.norm(f), 1e-9)
    Rm = np.stack([f, np.cross([0, 0, 1.0], f), [0, 0, 1.0]], 1)
    Tw2m = np.eye(4); Tw2m[:3, :3] = Rm.T; Tw2m[:3, 3] = -Rm.T @ o
    return Tw2m[None] @ c2w, Tw2m


def corners(c, s, R):
    u = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    return (u * s) @ np.asarray(R, float).T + c


def hull2(P): return cv2.convexHull(P[:, :2].astype(np.float32)).reshape(-1, 2).astype(float)


def rect2(P, minw=0.05):
    (cx, cy), (w, h), ang = cv2.minAreaRect(P[:, :2].astype(np.float32))
    return cv2.boxPoints(((cx, cy), (max(w, minw), max(h, minw)), ang)).astype(float), max(w, h), min(w, h)


def parea(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def load_structs(meta, sc=None, stats=None):
    """-> list of dict(cls, cat, oid, polys [list of [k,2] world xy, metres], z0, z1, unrel (bool), ...), mpu"""
    check_split(meta["split"])
    if sc is None: sc = json.load(open(meta["scene"]))
    dom = dom_of(meta); mpu = 1.0
    if dom == "outdoor":
        mpu = float(sc["scale_ref"]["metres_per_unit"]); assert abs(mpu - float(meta["metres_per_unit"])) < 1e-3 * mpu
    st = stats if stats is not None else {}
    def cnt(k, n=1): st[k] = st.get(k, 0) + n
    out = []
    for o in sc["objects"]:
        cat = o.get("category"); oid = str(o.get("id"))
        if cat not in CMAP: continue
        if o.get("provenance") == "tape_core" or o.get("carried_by") is not None or oid.startswith("wearer_") or o.get("wearer"): continue
        cls = CMAP[cat]
        poly = np.array(o["poly"], float) * mpu if o.get("poly") else None
        height = float(o.get("height") or 0.0) * mpu; thick = float(o.get("thickness") or 0.0) * mpu
        boxes = o.get("boxes") or []; parts = [p for p in (o.get("parts") or []) if all(k in p for k in ("center", "size", "R"))]
        imagined = isinstance(o.get("extent"), dict) and o["extent"].get("scope") == "imagined"
        unrel = imagined
        flags = [k for k in ("top_unseen", "depth_unknown") if o.get(k)] + (["imagined"] if imagined else [])
        if o.get("show_frames") is not None or o.get("hide_frames") is not None: cnt("skip_showhide"); continue
        polys = []; how = None
        if poly is not None and not boxes:
            if len(poly) < 3: cnt("poly_lt3"); continue
            zr = poly[:, 2].max() - poly[:, 2].min()
            if height > 0 and zr < 0.5 * height + 0.3:
                polys = [poly[:, :2]]; z0 = poly[:, 2].min(); z1 = poly[:, 2].max() + height; how = "poly+height"
            else:
                r, _, _ = rect2(poly, max(thick, 0.05)); polys = [r]; z0 = poly[:, 2].min(); z1 = poly[:, 2].max() + height
                how = "poly_vertical" if zr > 0.5 else "poly_flat_noheight"
        elif boxes and all(int(b.get("frame", -1)) == -1 for b in boxes):
            b = boxes[0]; Cb = corners(np.array(b["center"], float) * mpu, np.array(b["size"], float) * mpu, b.get("R", I3))
            if parts:
                Cp = [corners(np.array(p["center"], float) * mpu, np.array(p["size"], float) * mpu, p["R"]) for p in parts]
                allp = np.vstack(Cp); z0 = allp[:, 2].min(); z1 = allp[:, 2].max()
                if cls == 2:
                    r, lg, sh = rect2(allp)
                    if sh < 1.0 or len(parts) == 1: polys = [r]; how = "parts_rect"
                    else: polys = [hull2(c) for c in Cp]; how = "parts_union_fence"
                else: polys = [hull2(c) for c in Cp]; how = "parts_union" if len(parts) > 1 else "part1"
            else:
                polys = [hull2(Cb)]; z0 = Cb[:, 2].min(); z1 = Cb[:, 2].max(); how = "box"
        else:
            cnt("no_static_geometry"); continue
        allxy = np.vstack(polys); _, lg, sh = rect2(allxy)
        area = sum(parea(p) for p in polys)
        out.append(dict(cls=cls, cat=cat, oid=oid, polys=polys, z0=float(z0), z1=float(z1), unrel=unrel, flags=flags, top_ok=not bool(o.get("top_unseen")), how=how, area=float(area), long=float(lg), short=float(sh),
                        height=float(z1 - z0)))
        cnt("%s|%s|%s" % (SCLS[cls], cat, how))
        for f in flags: cnt("flag_%s|%s" % (SCLS[cls], f))
    return out, mpu


class Grid:
    def __init__(self, x0, x1, y0, y1, res):
        self.x0, self.x1, self.y0, self.y1, self.res = x0, x1, y0, y1, res
        self.H = int(round((x1 - x0) / res)); self.W = int(round((y1 - y0) / res))      # row i <- x (forward), col j <- y (left)

    def ij(self, xy): return (xy[..., 0] - self.x0) / self.res, (xy[..., 1] - self.y0) / self.res


def _pts(q, g, SH=4):
    i, j = g.ij(q); return np.clip(np.round(np.stack([j - 0.5, i - 0.5], 1) * (1 << SH)), -(1 << 20), 1 << 20).astype(np.int32)


def raster(structs, Tw2m, g, zband=None):
    """r37 raster. occ [3,H,W] uint8 (1 valid, 2 imagined), inst [H,W] int32, zb, zt, ztv (nan where top unseen / none)"""
    occ = np.zeros((3, g.H, g.W), np.uint8); inst = np.zeros((g.H, g.W), np.int32)
    zb = np.full((g.H, g.W), np.nan, np.float32); zt = np.full((g.H, g.W), np.nan, np.float32); ztv = zt.copy()
    Rm = Tw2m[:2, :2]; t = Tw2m[:2, 3]; dz = Tw2m[2, 3]
    order = sorted(range(len(structs)), key=lambda k: (not structs[k]["unrel"], structs[k]["z1"], structs[k]["z0"], structs[k]["cls"], structs[k].get("area", 0.0), str(structs[k].get("oid", ""))))      # unreliable first, then reliable; low -> high (the tall one is written last and owns the cell); ties independent of the input order
    m = np.zeros((g.H, g.W), np.uint8)
    for rk, k in enumerate(order):
        s = structs[k]; z0 = s["z0"] + dz; z1 = s["z1"] + dz
        if zband is not None and not (z1 > zband[0] and z0 < zband[1]): continue
        hit = False; lo = [g.H, g.W]; hi = [0, 0]
        for p in s["polys"]:
            q = p @ Rm.T + t
            if q[:, 0].max() < g.x0 or q[:, 0].min() > g.x1 or q[:, 1].max() < g.y0 or q[:, 1].min() > g.y1: continue
            if not hit: m[:] = 0
            cv2.fillPoly(m, [_pts(q, g)], 1, lineType=cv2.LINE_8, shift=4); hit = True
        if not hit: continue
        mb = m > 0
        if not mb.any(): continue
        occ[:, mb] = 0; occ[s["cls"]][mb] = 2 if s["unrel"] else 1; inst[mb] = rk + 1; zb[mb] = z0; zt[mb] = z1; ztv[mb] = z1 if s["top_ok"] else np.nan
    return occ, inst, zb, zt, ztv


def cam_list(T, K, Wm):
    out = []
    for n in range(len(T)):
        f = T[n, :3, 2]; yaw = math.atan2(f[1], f[0]); hf = math.atan2(0.5 * Wm, K[n][0, 0])
        out.append((float(T[n, 0, 3]), float(T[n, 1, 3]), yaw, hf))
    return out


def boundary_of(inst):
    b = np.zeros(inst.shape, bool)
    for ax in (0, 1):
        a = np.swapaxes(inst, 0, ax); d = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0); bb = np.swapaxes(b, 0, ax); bb[1:] |= d; bb[:-1] |= d
    return b


# ---------------------------------------------------------------- sight with occluder boxes
def seen_maps(block, cams, g, pen, struct=None, zt_all=None, otop=None, camz=None, pen_o=0.5, abut=0.0):
    """BEV ray casting (ray set identical to bevlib_r37.seen_map). -> (seen_r37 [H,W] bool, seen_occl [H,W] bool).
    seen_r37: reached having crossed <= pen metres of blocking structure cells (r37 rule, no occluder boxes).
    seen_occl = seen_r37 and not hidden by occluder boxes. otop = list (one per camera) of [H,W] float32 top z (common frame) of the occluder
    boxes that this camera's frame has (-inf none). Empty cell: hidden once the ray crossed > pen_o metres of occluders whose top is above
    (camera z - 0.2). Structure cell: hidden if an occluder on the ray (up to and including the cell) rises to at least the elevation angle of
    the structure top (a building seen over a car stays seen); occluders within `abut` metres in front of the structure cell are not counted."""
    seen = np.zeros((g.H, g.W), bool); seen2 = np.zeros((g.H, g.W), bool); step = g.res * 0.5
    rmax = math.hypot(max(abs(g.x0), abs(g.x1)), max(abs(g.y0), abs(g.y1))) + 4.0
    r = np.arange(step, rmax, step); lag = int(round(abut / step))
    for n, (cx, cy, yaw, hf) in enumerate(cams):
        na = max(8, int(2 * hf * rmax / (0.7 * g.res)))
        a = yaw + np.linspace(-hf, hf, na)
        X = cx + np.cos(a)[:, None] * r[None]; Y = cy + np.sin(a)[:, None] * r[None]
        i = np.floor((X - g.x0) / g.res).astype(np.int64); j = np.floor((Y - g.y0) / g.res).astype(np.int64)
        ok = (i >= 0) & (i < g.H) & (j >= 0) & (j < g.W)
        lin = np.where(ok, i * g.W + j, 0)
        b = block.ravel()[lin] & ok
        vis = ok & (np.cumsum(b, 1) * step <= pen + 1e-9)
        seen.ravel()[lin[vis]] = True
        if otop is None: continue
        ot = otop[n].ravel()[lin]; ot[~ok] = -np.inf; cz = camz[n]
        has = np.isfinite(ot)
        if not has.any(): seen2.ravel()[lin[vis]] = True; continue
        tall = has & (ot > cz - 0.2)
        hid_empty = np.cumsum(tall, 1) * step > pen_o + 1e-9
        slope = np.where(has, (ot - cz) / r[None], -np.inf); cm = np.maximum.accumulate(slope, 1)
        if lag > 0: cm = np.concatenate([np.full((cm.shape[0], lag), -np.inf), cm[:, :-lag]], 1)
        st = struct.ravel()[lin] & ok; zt = zt_all.ravel()[lin]
        hid_struct = cm >= (zt - cz) / r[None]
        vis2 = vis & ~np.where(st, hid_struct, hid_empty)
        seen2.ravel()[lin[vis2]] = True
    return seen, (seen2 if otop is not None else seen.copy())


def occ_top_maps(rec, fidx, Tw2m, g):
    """per clip frame: [H,W] float32 top z (common frame) of the occluder boxes (static ones + the dynamic ones of that frame), -inf none"""
    Rm = Tw2m[:2, :2]; t = Tw2m[:2, 3]; dz = Tw2m[2, 3]
    def paint(m, rects, ztop):
        if len(rects) == 0: return
        q = rects @ Rm.T + t                                     # [M,4,2]
        inb = (q[..., 0].max(1) >= g.x0) & (q[..., 0].min(1) <= g.x1) & (q[..., 1].max(1) >= g.y0) & (q[..., 1].min(1) <= g.y1)
        for k in np.nonzero(inb)[0][np.argsort(ztop[inb], kind="stable")]:                              # low first, tall wins
            cv2.fillPoly(m, [_pts(q[k], g)], float(ztop[k] + dz), lineType=cv2.LINE_8, shift=4)
    base = np.full((g.H, g.W), -np.inf, np.float32); paint(base, rec["occ_s_rect"], rec["occ_s_ztop"]); out = []
    dfi = rec["occ_d_fi"]
    for fi in fidx:
        a, b = np.searchsorted(dfi, [fi, fi + 1])
        if b > a:
            m = np.full((g.H, g.W), -np.inf, np.float32); paint(m, rec["occ_d_rect"][a:b], rec["occ_d_ztop"][a:b]); out.append(np.maximum(base, m))
        else: out.append(base)
    return out


def edge_band(S, r):
    """cells within r cells of the structure / background contour, on both sides, minus the cells that keep thin structures alive (eroded core + distance-transform ridge)."""
    if r <= 0 or not S.any(): return np.zeros(S.shape, bool)
    Su = S.astype(np.uint8); k = np.ones((2 * r + 1, 2 * r + 1), np.uint8); dil = cv2.dilate(Su, k) > 0; core = cv2.erode(Su, k) > 0
    dist = cv2.distanceTransform(Su, cv2.DIST_L2, 3); ridge = S & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6)
    return (dil & ~S) | (S & ~(core | ridge))


def clip_labels(rec, fidx, occluders=True, full=False, edge=0.0):
    dom = rec["dom"]; g = Grid(**GRIDS[dom]); fidx = np.asarray(fidx, int)
    T, Tw2m = common_T(np.asarray(rec["c2w"], float)[fidx], len(fidx) // 2)
    zband = (-2.2, 0.9) if dom == "indoor" else None
    occ, inst, zb, zt, ztv = raster(rec["structs"], Tw2m, g, zband)
    camz = float(np.mean(T[:, 2, 3]))
    struct = occ.max(0) > 0
    block = struct & (np.nan_to_num(zt, nan=-1e9) > camz - 0.2)
    cams = cam_list(T, np.asarray(rec["K"])[fidx], rec["model_wh"][0])
    otop = occ_top_maps(rec, fidx, Tw2m, g) if occluders else None
    seen, seen2 = seen_maps(block, cams, g, PEN[dom], struct, np.nan_to_num(zt, nan=-1e9), otop, T[:, 2, 3], PEN_O[dom], ABUT[dom])
    ign = (occ == 2).any(0)
    lab = dict(occ=(occ == 1), valid=seen2 & ~ign, valid_noocc=seen & ~ign, bnd=boundary_of(inst), zb=np.nan_to_num(zb, nan=0.0), zt=np.nan_to_num(ztv, nan=0.0),
               zt_ok=np.isfinite(ztv), camh=np.float32(np.nanmean(rec["camh"][fidx])), T=T.astype(np.float32), dom=dom, key=rec["key"])
    em = float(edge.get(dom, 0.0) if isinstance(edge, dict) else edge); er = int(round(em / g.res)) if em > 0 else 0          # edge ignore band for the occupancy loss (0 = off)
    lab["valid_occ"] = (lab["valid"] & ~edge_band(struct, er)) if er > 0 else lab["valid"]
    if full: lab.update(inst=inst, zt_all=zt, block=block, seen=seen, otop=otop, Tw2m=Tw2m, occ_raw=occ)
    return lab


# ---------------------------------------------------------------- loader interface
_CACHE = collections.OrderedDict(); CACHE_N = int(os.environ.get("BEV_R38_CACHE", "48"))


SPLIT_OF = {"train": "train", "val": "val_holdout", "test": "test_holdout"}          # directory -> split string every record in it must carry


def seg_path(key, root=None, split=None):
    root = root or LAB_ROOT
    if split not in SPLIT_OF: raise RuntimeError("r41: split must be 'train' or 'val' (got %r); the entry point decides which directory may be read" % (split,))
    p = os.path.join(root, split, key + ".pkl")
    if os.path.isfile(p): return p
    raise FileNotFoundError("r41: no BEV structure file for key %r under %s/%s (only this split directory is searched)" % (key, root, split))


def check_rec(rec, key, split):
    check_split(rec["split"])
    if rec["key"] != key or rec["split"] != SPLIT_OF[split]: raise RuntimeError("r41: BEV record mismatch: asked key %r split dir %r, record has key %r split %r" % (key, split, rec["key"], rec["split"]))


def preflight(pairs, root, split):
    """pairs = [(key, n_frames or None)]: every record of the list is opened once (not cached) and checked: key, split, frame count. -> number checked"""
    for key, nf in pairs:
        with open(seg_path(key, root, split), "rb") as f: rec = pickle.load(f)
        check_rec(rec, key, split)
        if nf is not None and len(rec["frames"]) != int(nf): raise RuntimeError("r41: BEV record %r has %d frames, the label segment %d" % (key, len(rec["frames"]), int(nf)))
    return len(pairs)


def load_seg(key, root=None, split=None):
    k = (root or LAB_ROOT, split, key)
    if k in _CACHE: _CACHE.move_to_end(k); return _CACHE[k]
    with open(seg_path(key, root, split), "rb") as f: rec = pickle.load(f)
    check_rec(rec, key, split)
    _CACHE[k] = rec
    while len(_CACHE) > CACHE_N: _CACHE.popitem(last=False)
    return rec


def bev_label(key, fidx, flip=False, root=None, occluders=True, split=None, edge=0.0):
    """key = label key (as in the frozen train lists / val dirs); fidx = clip frame indices into the label npz `frames` array (any start / gap,
    usually 8 frames, gap 3). flip=True = left-right mirrored clip (y -> -y; grid columns reversed; T is NOT changed)."""
    cv2.setNumThreads(1)
    rec = load_seg(key, root, split); fidx = np.asarray(fidx, int); assert fidx.min() >= 0 and fidx.max() < len(rec["frames"]), (key, fidx, len(rec["frames"]))
    lab = clip_labels(rec, fidx, occluders, edge=edge)
    if flip:
        for k in ("occ", "valid", "valid_noocc", "bnd", "zb", "zt", "zt_ok", "valid_occ"): lab[k] = np.ascontiguousarray(lab[k][..., ::-1])
    return lab


def n_frames(key, root=None, split=None): return len(load_seg(key, root, split)["frames"])


def collate(labs):
    """list of bev_label() results of ONE domain -> dict of torch tensors [B,...] for bevhead_r37.bev_loss (occ, valid, bnd, zb, zt, zt_ok, camh)"""
    import torch
    assert len({l["dom"] for l in labs}) == 1
    out = {k: torch.from_numpy(np.stack([l[k] for l in labs])) for k in ("occ", "valid", "bnd", "zb", "zt", "zt_ok", "valid_noocc", "valid_occ")}
    out["camh"] = torch.tensor([float(l["camh"]) for l in labs], dtype=torch.float32); out["dom"] = labs[0]["dom"]; out["keys"] = [l["key"] for l in labs]
    return out
