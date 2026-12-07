"""Laser-depth driven shape refinement for CA-1M GT blockouts (used by conv_ca1m.py).

Two jobs, both driven by the GT laser depth (gt/depth.png, rendered from the Faro scan at every camera pose):

1. Room shell (cell_filter): per 0.2 m cell of a fitted structure plane, drop the cell if
   - camera rays pass through it and end behind it (free-space test, per cell instead of per rect), or
   - it is weakly supported by laser points (closing fill / sparse fringe) and lies within 12 cm of a solid
     furniture/stair GT box that lies mostly behind the plane (the plane is then grown over the front of that
     object: stair steps, cabinet). Wall-mounted things (frames, outlets, baseboards, windows) never trigger this.
2. Object parts (shape_objects): voxel free-space carving inside each GT box (voxel free = seen through by >= 2
   views, more often free than on a surface; unobserved = occupied, so carving is conservative). Voxels inside
   another, smaller GT box belong to that box (resolves inter-penetrating amodal boxes). From the carved grid:
   - support (cabinet / counter / island): top slab at the box top with measured thickness + base recessed to
     where the occupied volume is (leaves the counter overhang empty)
   - seat (stool / chair): seat at measured height + 4 legs (+ stretchers for stools, backrest on the side the
     points are)
   - staircase outer box / big generic box: height field (steps fall out of the carving)
   - any other box swallowing a smaller one: trimmed on the side(s) the carving shows empty
   The result is written as an optional o["parts"] list of world boxes {center, size, R, m} (m = material role);
   o["boxes"] stays the untouched annotation. Renderer (render_scene.py, indoor) draws parts when present.
"""
import json
import numpy as np
from PIL import Image


def jl(p):
    return json.load(open(p))


def load_views(frames, step=4):
    V = []
    for t in frames[::step]:
        d = np.asarray(Image.open(f"{t}.gt/depth.png"), dtype=np.float32) / 1000.0
        V.append((d, np.array(jl(f"{t}.gt/depth/K.json")), np.array(jl(f"{t}.gt/RT.json"))))
    return V


# ------------------------------------------------------------------ free-space carving
TOL = 0.04   # depth tolerance of the evidence (CA-1M rendered laser depth); conv_arkitscenes widens it


def carve(X, views, tol=None):
    """X (N,3) world points -> (n_free, n_surface) observation counts."""
    tol = TOL if tol is None else tol
    nf = np.zeros(len(X), np.int32); ns = np.zeros(len(X), np.int32)
    for d, K, RT in views:
        Xc = (X - RT[:3, 3]) @ RT[:3, :3]
        z = Xc[:, 2]; ok = z > 0.1; zz = np.where(ok, z, 1.0)
        u = np.rint(K[0, 0] * Xc[:, 0] / zz + K[0, 2]).astype(np.int64)
        v = np.rint(K[1, 1] * Xc[:, 1] / zz + K[1, 2]).astype(np.int64)
        ok &= (u >= 0) & (u < d.shape[1]) & (v >= 0) & (v < d.shape[0])
        g = np.zeros(len(X), np.float32); g[ok] = d[v[ok], u[ok]]
        ok &= g > 0
        nf += ok & (z < g - tol); ns += ok & (np.abs(z - g) <= tol)
    return nf, ns


def see_through_views(objs, views, pix=4, margin=0.10):
    """conv_ca1m.see_through on in-memory views [(depth, K, c2w)]: per box, fraction of depth rays that hit the
    box but end beyond its far side (+margin)."""
    hit = np.zeros(len(objs)); thru = np.zeros(len(objs))
    for d, K, RT in views:
        v, u = np.mgrid[0:d.shape[0]:pix, 0:d.shape[1]:pix]
        z = d[v, u].ravel(); ok = z > 0
        rc = np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(z.size)])
        dirs = (RT[:3, :3] @ rc)[:, ok]; o = RT[:3, 3]; z = z[ok]
        for k, ob in enumerate(objs):
            b = ob["boxes"][0]; R = np.array(b["R"]); h = np.array(b["size"]) / 2
            lo_ = R.T @ (o - np.array(b["center"])); ld = R.T @ dirs
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h[:, None] - lo_[:, None]) / ld; t2 = (h[:, None] - lo_[:, None]) / ld
            tn = np.nanmax(np.minimum(t1, t2), 0); tf = np.nanmin(np.maximum(t1, t2), 0)
            m = tf > np.maximum(tn, 0)
            if m.any():
                hit[k] += m.sum(); thru[k] += (z[m] > tf[m] + margin).sum()
    return np.where(hit > 0, thru / np.maximum(hit, 1), 0), hit


def box_inside(P, b, pad=0.0):
    l = (P - np.array(b["center"])) @ np.array(b["R"])
    return np.all(np.abs(l) <= np.array(b["size"]) / 2 + pad, 1)


class Grid:
    """Voxel grid in a box frame, axes reordered to (h0, h1, up) with up pointing to +z world."""

    def __init__(self, b, vox):
        R = np.array(b["R"]); size = np.array(b["size"], float)
        up = int(np.argmax(np.abs(R[2])))
        hz = [i for i in range(3) if i != up]
        sg = 1.0 if R[2, up] >= 0 else -1.0
        self.A = np.stack([R[:, hz[0]], R[:, hz[1]], R[:, up] * sg], 1)      # columns = local axes (world)
        self.ext = np.array([size[hz[0]], size[hz[1]], size[up]])
        self.c = np.array(b["center"], float)
        self.n = np.maximum(1, np.round(self.ext / vox).astype(int))
        self.vox = self.ext / self.n
        g = [(np.arange(k) + 0.5) * s - e / 2 for k, s, e in zip(self.n, self.vox, self.ext)]
        L = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        self.X = self.c + L @ self.A.T

    def part(self, lo, hi, m):
        """Local axis-aligned box [lo, hi] (metres, box-centred local frame) -> world part dict."""
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        return dict(center=(self.c + self.A @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(),
                    R=self.A.tolist(), m=m)


def _runs_empty(prof, frac, face=0.5):
    """Empty layers before the first 'face' layer (occupancy >= face) from each end; the skipped layers must be
    clearly emptier than the face (mean < frac, max < 1.5 frac), else 0."""
    def one(p):
        k = 0
        while k < len(p) and p[k] < face:
            k += 1
        if k == 0 or k == len(p) or p[:k].mean() >= frac or p[:k].max() >= 1.5 * frac:
            return 0
        return k
    return one(prof), one(prof[::-1])


def side_recess(O, band, frac=0.3):
    """Number of near-empty voxel layers from each horizontal side (-x, +x, -y, +y) within z-layers `band`."""
    B = O[:, :, band]
    if B.size == 0:
        return [0, 0, 0, 0]
    rx = _runs_empty(B.mean((1, 2)), frac); ry = _runs_empty(B.mean((0, 2)), frac)
    return [rx[0], rx[1], ry[0], ry[1]]


SUPPORT = ("cabinet", "counter", "island", "dresser", "sideboard", "kitchen", "drawer", "nightstand", "vanity")
SEAT = ("stool", "chair")
STAIR = ("stair", "step")
SEETHRU = ("window", "glass", "mirror", "curtain", "blind", "door", "frame", "partition", "railing", "handrail")
WALL_MOUNTED = SEETHRU + ("radiator", "baseboard", "base board", "molding", "moulding", "artwork", "poster",
                         "picture", "photo", "painting", "outlet", "switch", "light", "towel", "shelf", "television", "tv")
FURNITURE = STAIR + SUPPORT + ("shelf", "wardrobe", "closet", "bookcase", "fridge", "refrigerator", "oven", "washing",
                              "dishwasher", "bed", "sofa", "couch", "table", "desk", "stove", "chair", "stool", "toilet", "tub")
TEMPLATE = ("table", "desk", "bed", "plant", "shelf")      # left to render_scene templates


def has(c, keys):
    return any(k in c for k in keys)


def shape_objects(objs, views, log=print):
    """Adds o['parts'] (list of world boxes) where the carving changes the shape. Returns stats dict."""
    stat = dict(support=0, seat=0, heightfield=0, trim=0)
    real = [o for o in objs if o["kind"] != "stuff"]
    vol = {id(o): float(np.prod(o["boxes"][0]["size"])) for o in real}
    for o in real:
        b = o["boxes"][0]; c = o["category"].lower(); V = vol[id(o)]
        size = np.array(b["size"])
        if V < 0.01 or size.min() < 0.05:
            continue
        seat = has(c, SEAT) and "high chair" not in c
        support = has(c, SUPPORT) and not seat
        stair = has(c, STAIR) and "stairwell" not in c
        # smaller boxes overlapping this one (their voxels are theirs)
        others = [q for q in real if q is not o and vol[id(q)] < V and _overlap(b, q["boxes"][0])]
        big_generic = False   # height field on unnamed "object" boxes tried: lamps/radiators turn into steps
        if has(c, SEETHRU):
            continue
        if V < 0.05:
            others = []
        if not (seat or support or (stair and size.max() > 0.4 and np.sort(size)[1] > 0.35) or big_generic or others):
            continue
        if has(c, TEMPLATE):
            continue
        vox = float(np.clip(size.max() / 40, 0.025, 0.06))
        G = Grid(b, vox)
        nf, ns = carve(G.X, views)
        free = (nf >= 2) & (nf >= 2 * ns)
        ex = np.zeros(len(G.X), bool)
        for q in others:
            ex |= box_inside(G.X, q["boxes"][0], 0.02)
        O = (~free).reshape(G.n); Oo = (~free & ~ex).reshape(G.n)
        S = ((ns >= 2) & (ns >= nf)).reshape(G.n)          # observed surface
        nx, ny, nz = G.n; vx, vy, vz = G.vox; ex_ = G.ext / 2
        parts = None
        if seat:
            parts = _seat(G, S, "stool" in c); stat["seat"] += 1
        elif support:
            parts = _support(G, Oo)
            if parts:
                stat["support"] += 1
        else:
            parts = _heightfield(G, Oo) if (stair or big_generic) else None
            if parts:
                stat["heightfield"] += 1
            elif others:
                parts = _trim(G, Oo, others)
                if parts:
                    stat["trim"] += 1
        if parts:
            o["parts"] = parts
            log(f"  parts {o['category']:<14} {np.round(size, 2)} -> {len(parts)} parts ({parts[0]['m']})")
    return stat


def _overlap(a, q, frac=0.1, ns=400):
    rng = np.random.default_rng(1)
    s = np.array(q["size"]); u = rng.uniform(-.5, .5, (ns, 3)) * s
    P = u @ np.array(q["R"]).T + np.array(q["center"])
    return box_inside(P, a).mean() > frac


def _support(G, O):
    """Top slab + recessed base; None when no side is recessed by >= 6 cm."""
    nx, ny, nz = G.n; vx, vy, vz = G.vox; e = G.ext / 2
    z_lo = int(np.ceil(0.08 / vz)); z_hi = max(z_lo + 1, int(nz * 0.55))
    r = side_recess(O, slice(z_lo, z_hi))
    rm = np.array([r[0] * vx, r[1] * vx, r[2] * vy, r[3] * vy])
    if rm.max() < 0.06:
        return None
    if (r[0] + r[1]) > 0.7 * nx or (r[2] + r[3]) > 0.7 * ny:   # nothing below: table-like, not a cabinet
        return None
    rm = np.where(rm >= 0.04, rm, 0.0)
    # top thickness: occupancy of the outer two layers on the recessed sides, from the top down
    ring = np.zeros((nx, ny), bool)
    if rm[0]: ring[:min(2, r[0])] = True
    if rm[1]: ring[nx - min(2, r[1]):] = True
    if rm[2]: ring[:, :min(2, r[2])] = True
    if rm[3]: ring[:, ny - min(2, r[3]):] = True
    th = 0
    for k in range(nz - 1, -1, -1):
        if O[:, :, k][ring].mean() >= 0.5:
            th += 1
        else:
            break
    th = float(np.clip(th * vz, 0.03, 0.12)) if th else 0.05
    top = G.part([-e[0], -e[1], e[2] - th], [e[0], e[1], e[2]], "top")
    base = G.part([-e[0] + rm[0], -e[1] + rm[2], -e[2]], [e[0] - rm[1], e[1] - rm[3], e[2] - th], "base")
    return [top, base]


def _seat(G, S, stool):
    nx, ny, nz = G.n; vx, vy, vz = G.vox; e = G.ext / 2; H = G.ext[2]
    zc = (np.arange(nz) + 0.5) * vz                       # height above box bottom
    area = S.reshape(nx * ny, nz).sum(0)
    if stool:
        sh = H
    else:
        cand = (zc > 0.3 * H) & (zc < 0.75 * H)
        sh = float(zc[cand][np.argmax(area[cand])] + vz / 2) if cand.any() and area[cand].max() > 3 else min(0.47, 0.55 * H)
    th = 0.05 if stool else 0.045
    lg = 0.035; ins = 0.02 if stool else 0.0
    P = [G.part([-e[0], -e[1], -e[2] + sh - th], [e[0], e[1], -e[2] + sh], "seat")]
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx = sx * (e[0] - lg / 2 - ins); cy = sy * (e[1] - lg / 2 - ins)
            P.append(G.part([cx - lg / 2, cy - lg / 2, -e[2]], [cx + lg / 2, cy + lg / 2, -e[2] + sh - th], "leg"))
    if stool:   # stretchers at 1/3 height, all four sides
        z = -e[2] + 0.33 * sh; s = 0.025
        for sy in (-1, 1):
            cy = sy * (e[1] - lg / 2 - ins)
            P.append(G.part([-e[0] + ins, cy - s / 2, z - s / 2], [e[0] - ins, cy + s / 2, z + s / 2], "leg"))
        for sx in (-1, 1):
            cx = sx * (e[0] - lg / 2 - ins)
            P.append(G.part([cx - s / 2, -e[1] + ins, z - s / 2], [cx + s / 2, e[1] - ins, z + s / 2], "leg"))
    elif H - sh > 0.15:
        # backrest on the side where the observed surface above the seat is
        up = S[:, :, zc > sh + 0.08]
        side = 0
        if up.sum() >= 3:
            ii, jj = np.nonzero(up.any(2))
            mx = ((ii + 0.5) / nx - 0.5); my = ((jj + 0.5) / ny - 0.5)
            cand = [(-mx.mean(), 0), (mx.mean(), 1), (-my.mean(), 2), (my.mean(), 3)]
            side = max(cand)[1]
        bt = 0.04
        lo = [-e[0], -e[1], -e[2] + sh]; hi = [e[0], e[1], e[2]]
        if side == 0: hi[0] = -e[0] + bt
        if side == 1: lo[0] = e[0] - bt
        if side == 2: hi[1] = -e[1] + bt
        if side == 3: lo[1] = e[1] - bt
        P.append(G.part(lo, hi, "seat"))
    return P


def _rects(lab):
    """Greedy rectangles of equal labels (>0) on a 2-D int grid."""
    rects, used = [], np.zeros(lab.shape, bool)
    for i in range(lab.shape[0]):
        j = 0
        while j < lab.shape[1]:
            v = lab[i, j]
            if v <= 0 or used[i, j]:
                j += 1; continue
            j2 = j
            while j2 < lab.shape[1] and lab[i, j2] == v and not used[i, j2]:
                j2 += 1
            i2 = i + 1
            while i2 < lab.shape[0] and (lab[i2, j:j2] == v).all() and not used[i2, j:j2].any():
                i2 += 1
            used[i:i2, j:j2] = True; rects.append((i, i2, j, j2, v)); j = j2
    return rects


def _heightfield(G, O, min_gain=0.2, q=0.05):
    """Columns from the box bottom up to the highest occupied voxel; None if < min_gain of the volume goes."""
    nx, ny, nz = G.n; vz = G.vox[2]; e = G.ext / 2
    occ_k = np.where(O.any(2), nz - np.argmax(O[:, :, ::-1], axis=2), 0)     # top occupied layer + 1
    h = occ_k * vz
    if 1 - h.sum() / (nx * ny * G.ext[2]) < min_gain:
        return None
    hq = np.round(h / q).astype(int)
    from scipy import ndimage
    hq = ndimage.median_filter(hq, 3, mode="nearest")
    P = []
    for (i, i2, j, j2, v) in _rects(hq):
        P.append(G.part([-e[0] + i * G.vox[0], -e[1] + j * G.vox[1], -e[2]],
                        [-e[0] + i2 * G.vox[0], -e[1] + j2 * G.vox[1], min(-e[2] + v * q, e[2])], "step"))
    return P if 0 < len(P) <= 60 else None


def _trim(G, O, others, min_cut=0.05):
    """Shrink the box on sides whose full-height layers are empty once the smaller boxes' voxels are removed."""
    nx, ny, nz = G.n; e = G.ext / 2
    r = side_recess(O, slice(0, nz), frac=0.15)
    rm = [r[0] * G.vox[0], r[1] * G.vox[0], r[2] * G.vox[1], r[3] * G.vox[1]]
    if max(rm) < min_cut or r[0] + r[1] > 0.6 * nx or r[2] + r[3] > 0.6 * ny:
        return None
    rm = [x if x >= min_cut else 0.0 for x in rm]
    return [G.part([-e[0] + rm[0], -e[1] + rm[2], -e[2]], [e[0] - rm[1], e[1] - rm[3], e[2]], "box")]


# ------------------------------------------------------------------ room shell
def cell_filter(occ, c, u, v, nrm, lo, cell, cam_sign, views, boxes, cnt=None, margin=0.15, pad=0.12, behind=0.10):
    """Returns (keep mask over occ, n_dropped_through, n_dropped_box)."""
    keep = occ.copy()
    # (a) GT boxes this plane is the front of
    ii, jj = np.nonzero(occ)
    X = c + (lo[0] + (ii + 0.5) * cell)[:, None] * u + (lo[1] + (jj + 0.5) * cell)[:, None] * v
    back = -cam_sign * nrm                                  # unit vector pointing away from the cameras
    drop_b = np.zeros(len(ii), bool)
    for b in boxes:
        R = np.array(b["R"]); h = np.array(b["size"]) / 2
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h @ R.T + b["center"]
        if any(k in b.get("cat", "") for k in WALL_MOUNTED) or not any(k in b.get("cat", "") for k in FURNITURE):
            continue
        sd = (corners - c) @ back
        # the plane must be this box's front: box reaches > `behind` past it and lies mostly behind it
        if (sd.max() <= behind or (np.array(b["center"]) - c) @ back < 0.25 * (sd.max() - sd.min())
                or sd.max() - sd.min() < 0.25 or min(b["size"]) < 0.15):     # solid boxes only (no sills, rugs)
            continue
        drop_b |= box_inside(X, b, pad)
    # (b) rays through the cell that end behind it
    thru = np.zeros(occ.shape, np.int32); hit = np.zeros(occ.shape, np.int32)
    for d, K, RT in views:
        vv, uu = np.mgrid[0:d.shape[0]:4, 0:d.shape[1]:4]
        z = d[vv, uu].ravel(); ok = z > 0
        rc = np.stack([(uu.ravel()[ok] - K[0, 2]) / K[0, 0], (vv.ravel()[ok] - K[1, 2]) / K[1, 1], np.ones(ok.sum())])
        dirs = (RT[:3, :3] @ rc).T; o = RT[:3, 3]; z = z[ok]
        den = dirs @ nrm
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((c - o) @ nrm) / den
        m = np.isfinite(t) & (t > 0.1)
        p = o + t[m, None] * dirs[m]
        ci = np.floor(((p - c) @ u - lo[0]) / cell).astype(int); cj = np.floor(((p - c) @ v - lo[1]) / cell).astype(int)
        inb = (ci >= 0) & (ci < occ.shape[0]) & (cj >= 0) & (cj < occ.shape[1])
        ci, cj, tz, zz = ci[inb], cj[inb], t[m][inb], z[m][inb]
        np.add.at(thru, (ci[zz > tz + margin], cj[zz > tz + margin]), 1)
        np.add.at(hit, (ci[np.abs(zz - tz) < 0.08], cj[np.abs(zz - tz) < 0.08]), 1)
    drop_t = occ & (thru >= 5) & (thru > 0.6 * (thru + hit))
    if cnt is not None:   # box test only removes weakly supported cells (closing fill, sparse fringe)
        weak = cnt < max(3.0, 0.3 * np.median(cnt[cnt > 0]))
        drop_b &= weak[ii, jj]
    keep &= ~drop_t
    keep[ii[drop_b], jj[drop_b]] = False
    return keep, int(drop_t.sum()), int(drop_b.sum())


# ------------------------------------------------------------------ unannotated geometry
def residual_fill(P, objs, floor_z, views, vox=0.1, min_pts=3, min_vox=40, max_parts=800, floor_margin=0.06):
    """Laser points explained by neither a GT box nor a structure rect nor the floor -> 'clutter' stuff objects.

    Points are voxelised (vox m, grid aligned with the dominant wall direction); voxels with >= min_pts points
    form 26-connected components; components >= min_vox voxels become one object whose parts are vertical
    runs of occupied voxels per column (gaps <= 2 voxels bridged), merged into rectangles. Voxels the GT depth sees through are
    dropped first. Covers unannotated tall units, upper stair flights, missing ceiling patches ...
    """
    from scipy import ndimage
    walls = [o for o in objs if o.get("category") == "wall" and str(o["id"]).startswith("struct")]
    yaw = 0.0
    if walls:
        w = max(walls, key=lambda o: np.prod(o["boxes"][0]["size"][:2]))
        n = np.array(w["boxes"][0]["R"])[:, 2]; yaw = float(np.arctan2(n[1], n[0]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    A = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])           # columns: grid axes in world
    keep = P[:, 2] > floor_z + floor_margin
    for o in objs:
        if o.get("id") == "floor":
            continue
        b = o["boxes"][0]; l = (P - np.array(b["center"])) @ np.array(b["R"]); h = np.array(b["size"]) / 2
        pad = np.array([0.06, 0.06, 0.08]) if str(o["id"]).startswith("struct") else 0.05
        keep &= ~np.all(np.abs(l) <= h + pad, 1)
    Q = P[keep] @ A
    lo = Q.min(0); ijk = np.floor((Q - lo) / vox).astype(int)
    shape = ijk.max(0) + 1
    cnt = np.zeros(shape, np.int32); np.add.at(cnt, tuple(ijk.T), 1)
    occ = cnt >= min_pts
    # free-space check on occupied voxel centres
    idx = np.argwhere(occ)
    Xc = (lo + (idx + 0.5) * vox) @ A.T
    nf, ns = carve(Xc, views, tol=vox * 0.7)
    bad = (nf >= 3) & (nf > 2 * ns)
    occ[tuple(idx[bad].T)] = False
    lab, n = ndimage.label(occ, np.ones((3, 3, 3)))
    sizes = ndimage.sum(occ, lab, range(1, n + 1))
    out, total = [], 0
    for k in np.argsort(-sizes):
        if sizes[k] < min_vox or total >= max_parts:
            break
        m = lab == k + 1
        sl = ndimage.find_objects(m.astype(int))[0]; mm = m[sl]
        # vertical runs of occupied voxels per column (gaps <= 2 voxels bridged), run r of every column -> layer r
        mmc = ndimage.binary_closing(mm, np.ones((1, 1, 3))) | mm
        d = np.diff(np.concatenate([np.zeros(mm.shape[:2] + (1,), bool), mmc, np.zeros(mm.shape[:2] + (1,), bool)], 2).astype(np.int8), axis=2)
        starts = [[[] for _ in range(mm.shape[1])] for _ in range(mm.shape[0])]
        for i, j, z in zip(*np.nonzero(d == 1)):
            starts[i][j].append(z)
        ends = [[[] for _ in range(mm.shape[1])] for _ in range(mm.shape[0])]
        for i, j, z in zip(*np.nonzero(d == -1)):
            ends[i][j].append(z)
        nr = max((len(starts[i][j]) for i in range(mm.shape[0]) for j in range(mm.shape[1])), default=0)
        parts = []
        for r in range(nr):
            labv = np.zeros(mm.shape[:2], np.int64)
            for i in range(mm.shape[0]):
                for j in range(mm.shape[1]):
                    if len(starts[i][j]) > r:
                        labv[i, j] = starts[i][j][r] * 1000 + ends[i][j][r] + 1
            for (i, i2, j, j2, v) in _rects(labv):
                v -= 1; z0, z1 = v // 1000, v % 1000
                a0 = lo + (np.array([i + sl[0].start, j + sl[1].start, z0 + sl[2].start])) * vox
                a1 = lo + (np.array([i2 + sl[0].start, j2 + sl[1].start, z1 + sl[2].start])) * vox
                parts.append(dict(center=(A @ ((a0 + a1) / 2)).tolist(), size=(a1 - a0).tolist(), R=A.tolist(), m="clutter"))
        total += len(parts)
        b0 = lo + np.array([s.start for s in sl]) * vox; b1 = lo + np.array([s.stop for s in sl]) * vox
        out.append(dict(id=f"clutter{len(out)}", category="clutter", kind="stuff", fitted="gt_depth",
                        boxes=[dict(frame=-1, center=(A @ ((b0 + b1) / 2)).tolist(), size=(b1 - b0).tolist(),
                                    R=A.tolist())], parts=parts))
    print(f"residual: {keep.sum()} pts, {int(occ.sum())} voxels, {len(out)} clutter objects, {total} parts")
    return out
