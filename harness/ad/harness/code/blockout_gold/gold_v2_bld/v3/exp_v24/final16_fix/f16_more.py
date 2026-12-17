#!/usr/bin/env python
"""final16_fix round 2 steps (notes #32-#37 on the final 16).  Imported by f16_post.py; generic rules, no scene ids.

Step H  ground to the view end (#35, #18): cells within REACH (300 m) of the camera path that no ground slab covers get a ground
        apron: 1 m raster, holes < 50 m2 left to ground_fill, z = nearest existing ground top - 3 cm (hidden under existing slabs
        where they overlap by the 1-cell tuck), category road inside the drive corridor (camera path extended 250 m along the end
        headings, half width = measured drivable half width at the path ends, clamped 3..12 m) or where the nearest existing ground
        within 8 m is drivable, else terrain.  Slabs = 24 m tiles, greedy rectangles of whole cells (>= 1 m2, no slivers).
Step F  static non-building solids yield to GT tracks (#34): a GT dynamic vehicle / rider box (per frame, grown 0.1 m) with >= 2 % of
        its sample points inside a static non-building, non-vehicle solid:
          poly prism (hedge, wall, fence ...): footprint minus the union of the hitting boxes' footprints (frames where the z ranges
            overlap); kept if the largest remaining piece is >= 50 % of the old area and >= 1 m2 (smaller pieces dropped, no
            fragments), else the entity is removed.
          parts / box entities: logged only (trees / poles in a GT lane are a position question, not cut).
Step G  riders (#37): a dynamic rider_vehicle / cyclist / motorcyclist whose lparts are the person glyph (an ellipsoid head) gets the
        GT box size back from the dataset labels (materials/labels/objects_merged.json, track matched by per-frame centre <= 0.5 m;
        bottom kept, label R where present) and a cyclist template: vehicle_templates_v4 bicycle (motorcycle for motorcyclist) in the
        lower part of the box + a seated rider glyph (torso / head / thighs / shins / arms, joined to seat, pedals and handlebar).
        No label match -> unchanged, logged.
Step E  everything that is not a building stands on something (#32 #33 #36; SceneEval SUP): rays straight down from the bottom of
        every non-building entity (vehicles, people, poles, trees, small objects, canopies; static and every frame of dynamic ones):
        support = highest ground top or top of another solid below (bottom + 5 cm).  gap > 0.2 m ->
          dynamic / human: that frame's box (and its pose joints) moves down by the gap (xy and heading unchanged);
          static: trees (trunk part) and pole-like lowest parts (upright, <= 0.8 m wide) extend that part down to the support;
                  other entities translate down by the smallest part gap; a translation that creates a new interpenetration
                  (> 1 % of the moved surface samples inside another solid) is replaced by extending the lowest upright part, else
                  logged as blocked.  Mounted kinds (signs, lights, canopies, boards ...) touching another solid within 5 cm count
                  as supported; a canopy / awning more than 2.5 m above its support is logged, not dropped.
"""
import json, math, os, sys
import numpy as np

P = os.environ["V2B_PROJ"]
GCD = f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks"
VTD = f"{P}/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl"
STG = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
sys.path.insert(0, GCD); sys.path.insert(0, VTD)
import gclib as G                # noqa: E402
import vehicle_templates_v4 as VT    # noqa: E402

BLD = {"building", "house", "facade"}
VEH = {"car", "truck", "bus", "trailer", "van", "vehicle", "motorcycle", "bicycle", "construction_vehicle", "emergency_vehicle",
       "rider_vehicle", "cyclist", "bicyclist", "motorcyclist", "other_vehicle"}
RIDER = {"rider_vehicle", "cyclist", "bicyclist", "motorcyclist", "rider"}
PERSON = {"person", "pedestrian", "human"}
VEG = {"tree", "palm tree", "palm", "vegetation", "shrub", "bush", "hedge", "plant"}
FREESTAND = VEG | VEH | PERSON | {"pole", "street lamp", "street light", "lamp", "bench", "bin", "trash can", "trash_can", "hydrant",
                                  "cone", "traffic_cone", "barrier", "bollard", "cabinet", "box", "planter", "post", "column", "pillar"}
CANOPY = {"canopy", "awning"}
GAP = 0.2
LEGS_L, LEGS_R = (0.11, 0.12, 0.18), (0.17, 0.19, 0.27)


def cat(o):
    return str(o.get("category", "")).lower()


def dyn(o):
    b = o.get("boxes") or []
    return str(o.get("kind", "")).lower() in ("dynamic", "human") or bool(b and not (len(b) == 1 and b[0].get("frame", -1) == -1))


def prims_any(o):
    """solid prims of a static object (stuff prisms with height >= 0.3 included)."""
    return G.prims_of(o, static_only=True)


# ============================================================ solid index + downward support
class Solids:
    def __init__(self, S):
        self.p, self.own = [], []
        for oi, o in enumerate(S["objects"]):
            if dyn(o) or G.is_flat_poly(o):
                continue
            for p in prims_any(o):
                self.p.append(p); self.own.append(oi)
        if self.p:
            V = [G.prim_vertices(p) for p in self.p]
            self.lo = np.array([v.min(0) for v in V]); self.hi = np.array([v.max(0) for v in V])
        else:
            self.lo = self.hi = np.zeros((0, 3))
        self.own = np.array(self.own, int)

    def tops_below(self, xy, zq, excl=None, zfloor=None):
        """per sample: highest z <= zq + 0.05 inside a solid (not owned by excl) on the vertical through xy; -inf if none."""
        out = np.full(len(xy), -np.inf)
        if not len(self.p):
            return out
        m = (self.lo[:, 0] <= xy[:, 0].max()) & (self.hi[:, 0] >= xy[:, 0].min()) & (self.lo[:, 1] <= xy[:, 1].max()) & \
            (self.hi[:, 1] >= xy[:, 1].min()) & (self.lo[:, 2] <= zq + 0.05)
        if excl is not None:
            m &= ~np.isin(self.own, list(excl) if isinstance(excl, (set, list, tuple)) else [excl])
        if zfloor is not None:
            m &= self.hi[:, 2] >= zfloor
        for i in np.where(m)[0]:
            zt = min(zq + 0.05, self.hi[i, 2]); zb = max(self.lo[i, 2], zfloor if zfloor is not None else self.lo[i, 2])
            if zt < zb:
                continue
            n = int(min(400, math.ceil((zt - zb) / 0.05))) + 1
            zs = np.linspace(zt, zb, n)
            X = np.repeat(xy, n, 0); X = np.c_[X, np.tile(zs, len(xy))]
            ins = G.inside(self.p[i], X).reshape(len(xy), n)
            k = np.where(ins.any(1), ins.argmax(1), -1)
            hit = k >= 0
            out[hit] = np.maximum(out[hit], zs[k[hit]])
        return out


def ground_at(R, xy, win=1):
    """ground top under xy; a missing cell falls back to the max of its (2 win + 1)^2 neighbourhood."""
    gz = R.ground_z(xy)
    bad = ~np.isfinite(gz)
    if bad.any() and win:
        i, j = R.ij(xy[bad]); best = np.full(bad.sum(), -np.inf)
        for di in range(-win, win + 1):
            for dj in range(-win, win + 1):
                ii, jj = i + di, j + dj; v = R.valid(ii, jj)
                z = np.full(len(ii), -np.inf); z[v] = R.z[ii[v], jj[v]]
                best = np.maximum(best, z)
        gz[bad] = np.where(np.isfinite(best), best, np.nan)
    return gz


def bottom_samples(p):
    V = G.prim_vertices(p, n=16)
    z0 = V[:, 2].min(); h = V[:, 2].max() - z0
    B = V[V[:, 2] <= z0 + (0.15 * h if p["shape"] == "ell" else max(0.05, 0.02 * h))]
    c = B.mean(0)
    X = np.vstack([c, c + 0.5 * (B - c), c + 0.9 * (B - c)])
    return X[:, :2], float(z0)


def support_gap(R, SOL, xy, z0, excl):
    """gap of a bottom at z0 over samples xy to the highest support below (ground or solid); nan if nothing below."""
    gz = ground_at(R, xy)
    g = np.where(np.isfinite(gz) & (gz <= z0 + 0.05), gz, -np.inf)
    st = SOL.tops_below(xy, z0, excl=excl, zfloor=(np.nanmin(gz) - 0.5) if np.isfinite(gz).any() else z0 - 30.0)
    top = np.maximum(g, st)
    if not np.isfinite(top).any():
        return np.nan, None
    t = float(top[np.isfinite(top)].max())
    return z0 - t, t


# ============================================================ H: ground to the view end
def ground_apron(S, log, reach=300.0, corridor=250.0, res=1.0, min_hole=50.0, sq=6.0):
    from scipy import ndimage
    from scipy.spatial import cKDTree
    R0 = G.Raster(S, res=0.5)
    cams = R0.cams
    if not len(cams):
        return 0
    # densified camera path
    pts = [cams[0, :2]]
    for a, b in zip(cams[:-1, :2], cams[1:, :2]):
        n = int(np.linalg.norm(b - a) // 1.0)
        pts += [a + (b - a) * (k + 1) / (n + 1) for k in range(n)] + [b]
    path = np.array(pts)
    # end headings -> corridor extensions
    def end_dir(seg):
        d = seg[-1] - seg[0]; n = np.linalg.norm(d)
        return d / n if n > 1e-3 else None
    k = min(len(cams), 15)
    ext = []
    for P0, d in ((cams[-1, :2], end_dir(cams[-k:, :2])), (cams[0, :2], end_dir(cams[:k, :2][::-1]))):
        if d is None:
            continue
        ext.append((P0, d))
    # drivable half width at the ends (perpendicular scan of the drivable mask)
    hw = []
    for P0, d in ext:
        nrm = np.array([-d[1], d[0]])
        for s in (-1, 1):
            ts = np.arange(0, 20, 0.25); xy = P0 + s * ts[:, None] * nrm
            i, j = R0.ij(xy); v = R0.valid(i, j); dr = np.zeros(len(ts), bool); dr[v] = R0.drv[i[v], j[v]]
            if dr[0]:
                hw.append(ts[np.argmin(dr)] if (~dr).any() else 20.0)
    half = float(np.clip(np.median(hw) if hw else 6.0, 3.0, 12.0))
    lo = path.min(0) - reach - 5; hi = path.max(0) + reach + 5
    for P0, d in ext:
        lo = np.minimum(lo, P0 + d * corridor - half); hi = np.maximum(hi, P0 + d * corridor + half)
    x0, y0 = np.floor(lo); W = int(math.ceil((hi[0] - x0) / res)); H = int(math.ceil((hi[1] - y0) / res))
    J, I = np.meshgrid(np.arange(W), np.arange(H))
    C = np.c_[(J.ravel() + 0.5) * res + x0, (I.ravel() + 0.5) * res + y0]
    # existing coverage / top z / drivable at 4 sub-points per cell
    cov = np.zeros(len(C), bool); zt = np.full(len(C), -np.inf); drv = np.zeros(len(C), bool)
    for dx in (-0.25, 0.25):
        for dy in (-0.25, 0.25):
            q = C + [dx * res, dy * res]; i, j = R0.ij(q); v = R0.valid(i, j)
            c = np.zeros(len(q), bool); c[v] = R0.cov[i[v], j[v]]; cov |= c
            z = np.full(len(q), -np.inf); z[v] = R0.z[i[v], j[v]]; zt = np.maximum(zt, np.where(c, z, -np.inf))
            d_ = np.zeros(len(q), bool); d_[v] = R0.drv[i[v], j[v]]; drv |= d_
    cov = cov.reshape(H, W); zt = zt.reshape(H, W); drv = drv.reshape(H, W)
    if not cov.any():
        return 0
    dist_path = cKDTree(path).query(C, distance_upper_bound=reach + 1)[0].reshape(H, W)
    inreach = np.isfinite(dist_path) & (dist_path <= reach)
    # corridor
    corr = np.zeros(len(C), bool)
    for P0, d in ext:
        u = (C - P0) @ d; w = np.abs((C - P0) @ np.array([-d[1], d[0]]))
        corr |= (u >= -2) & (u <= corridor) & (w <= half)
    corr = corr.reshape(H, W)
    inreach |= corr
    hole = ~cov & inreach
    lab, n = ndimage.label(hole)
    if n:
        area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * res * res
        keep = np.zeros(n + 1, bool); keep[1:] = area >= min_hole
        hole = keep[lab]
    if not hole.any():
        return 0
    # 6 m vertex grid: a square is apron if any 1 m cell in it is a kept hole.  Vertex z = (lowest existing ground top within 9 m) - 5 cm
    # (>= the square diagonal, so the apron never rises above an existing slab it overlaps), else nearest existing top - 5 cm.
    g = int(round(sq / res))
    Hs, Ws = int(math.ceil(H / g)), int(math.ceil(W / g))
    hp = np.zeros((Hs * g, Ws * g), bool); hp[:H, :W] = hole
    act = hp.reshape(Hs, g, Ws, g).any(axis=(1, 3))
    zc = np.where(cov, zt, np.inf)
    rad = int(math.ceil(9.0 / res))
    zmin = ndimage.minimum_filter(zc, size=2 * rad + 1, mode="nearest")
    _, (ii, jj) = ndimage.distance_transform_edt(~cov, return_indices=True)
    znear = zt[ii, jj]
    dcov = ndimage.distance_transform_edt(~cov) * res
    vi = np.clip(np.arange(Hs + 1) * g, 0, H - 1); vj = np.clip(np.arange(Ws + 1) * g, 0, W - 1)
    VI, VJ = np.meshgrid(vi, vj, indexing="ij")
    zv = np.where(np.isfinite(zmin[VI, VJ]), zmin[VI, VJ], znear[VI, VJ]) - 0.05
    near_drv = drv[ii, jj] & (dcov <= 8.0)
    ci = np.clip(np.arange(Hs) * g + g // 2, 0, H - 1); cj = np.clip(np.arange(Ws) * g + g // 2, 0, W - 1)
    CI, CJ = np.meshgrid(ci, cj, indexing="ij")
    road = act & (corr[CI, CJ] | near_drv[CI, CJ])
    flat = (np.abs(zv[:-1, :-1] - zv[1:, :-1]) < 0.01) & (np.abs(zv[:-1, :-1] - zv[:-1, 1:]) < 0.01) & (np.abs(zv[:-1, :-1] - zv[1:, 1:]) < 0.01)
    objs = []; cnt = {"road": 0, "terrain": 0}; nsq = 0

    def add(name, r0, c0, r1, c1):
        X0, X1 = x0 + c0 * sq, x0 + c1 * sq; Y0, Y1 = y0 + r0 * sq, y0 + r1 * sq
        poly = [[X0, Y0, zv[r0, c0]], [X1, Y0, zv[r0, c1]], [X1, Y1, zv[r1, c1]], [X0, Y1, zv[r1, c0]]]
        oid = f"f16ap_{name}_{cnt[name]:05d}"; cnt[name] += 1
        objs.append(dict(id=oid, category=name, kind="stuff", poly=[[round(float(a), 3), round(float(b), 3), round(float(c), 4)] for a, b, c in poly],
                         thickness=0.1, provenance=dict(geometry="inferred", extent="f16 ground apron: no ground slab within the camera reach / drive corridor",
                                                        height="lowest existing ground top within 9 m (else nearest) - 5 cm")))
    for name, mask in (("road", road), ("terrain", act & ~road)):
        m = mask & flat
        # flat squares: merge equal-z neighbours into rectangles (shared vertices keep the same z -> no cracks)
        used = np.zeros_like(m)
        for r in range(Hs):
            c = 0
            while c < Ws:
                if not m[r, c] or used[r, c]:
                    c += 1; continue
                z = zv[r, c]; c1 = c
                while c1 < Ws and m[r, c1] and not used[r, c1] and abs(zv[r, c1] - z) < 0.01 and abs(zv[r + 1, c1 + 1] - z) < 0.01:
                    c1 += 1
                r1 = r + 1
                while r1 < Hs and all(m[r1, cc] and not used[r1, cc] and abs(zv[r1, cc] - z) < 0.01 and abs(zv[r1 + 1, cc] - z) < 0.01
                                      for cc in range(c, c1)):
                    r1 += 1
                used[r:r1, c:c1] = True; add(name, r, c, r1, c1); nsq += (r1 - r) * (c1 - c); c = c1
        for r, c in zip(*np.where(mask & ~flat)):
            add(name, r, c, r + 1, c + 1); nsq += 1
    S["objects"].extend(objs)
    rec = dict(action="ground_apron", n_road=cnt["road"], n_terrain=cnt["terrain"], squares=int(nsq), square_m=sq, hole_m2=round(float(hole.sum()) * res * res),
               corridor_half_width=round(half, 2), corridor_len=corridor, reach=reach)
    log.append(rec)
    return len(objs)


def _rects(m):
    """greedy cover of a bool mask by axis-aligned rectangles (r0, c0, r1, c1), each cell once."""
    m = m.copy(); out = []
    Hh, Ww = m.shape
    for r in range(Hh):
        c = 0
        while c < Ww:
            if not m[r, c]:
                c += 1; continue
            c1 = c
            while c1 < Ww and m[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < Hh and m[r1, c:c1].all():
                r1 += 1
            m[r:r1, c:c1] = False; out.append((r, c, r1, c1)); c = c1
    return out


# ============================================================ F: static non-building solids yield to GT tracks
_GRID = np.stack(np.meshgrid(*[np.linspace(-.45, .45, 5)] * 3), -1).reshape(-1, 3)


def track_yield(S, log):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    tracks = [o for o in S["objects"] if dyn(o) and cat(o) in VEH and str(o.get("kind")) != "human"]
    boxes = []
    for o in tracks:
        for b in o.get("boxes") or []:
            c = np.asarray(b["center"], float); Rb = np.asarray(b["R"], float); s = np.abs(np.asarray(b["size"], float)) + 0.2
            X = c + (_GRID * s) @ Rb.T
            boxes.append((o["id"], b.get("frame"), X, X.min(0), X.max(0), c, Rb, s))
    if not boxes:
        return 0
    BL = np.array([b[3] for b in boxes]); BH = np.array([b[4] for b in boxes])
    remove = set(); n = 0
    for o in S["objects"]:
        if dyn(o) or cat(o) in BLD or cat(o) in VEH or cat(o) in PERSON or G.is_flat_poly(o):
            continue
        ps = prims_any(o)
        if not ps:
            continue
        hits = []
        for p in ps:
            V = G.prim_vertices(p); lo, hi = V.min(0), V.max(0)
            cand = np.where(np.all(BL <= hi, 1) & np.all(BH >= lo, 1))[0]
            for k in cand:
                share = float(G.inside(p, boxes[k][2]).mean())
                if share >= 0.02:
                    hits.append((k, share))
        if not hits:
            continue
        rec = dict(id=o["id"], category=cat(o), n_box_hits=len(hits), tracks=sorted({boxes[k][0] for k, _ in hits})[:6],
                   max_share=round(max(s for _, s in hits), 2))
        if "poly" in o:
            Pp = np.asarray(o["poly"], float); g = Polygon(Pp[:, :2]).buffer(0)
            U = unary_union([Polygon((boxes[k][5] + (np.array([[x, y, 0] for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]) * boxes[k][7]) @ boxes[k][6].T)[:, :2])
                             for k, _ in hits])
            rest = g.difference(U)
            pieces = sorted(getattr(rest, "geoms", [rest]), key=lambda q: -q.area) if not rest.is_empty else []
            pieces = [q for q in pieces if q.geom_type == "Polygon"]
            if pieces and pieces[0].area >= max(1.0, 0.5 * g.area):
                q = pieces[0].simplify(0.02)
                from scipy.spatial import cKDTree
                kd = cKDTree(Pp[:, :2]); xy = np.asarray(q.exterior.coords)[:-1]
                z = Pp[kd.query(xy)[1], 2]
                o["poly"] = [[round(float(a), 4), round(float(b), 4), round(float(c), 4)] for (a, b), c in zip(xy, z)]
                rec.update(action="poly_cut", area_before=round(g.area, 2), area_after=round(q.area, 2), dropped_pieces=len(pieces) - 1)
            else:
                remove.add(o["id"]); rec.update(action="removed", area_before=round(g.area, 2), area_left=round(pieces[0].area, 2) if pieces else 0.0)
            n += 1
        else:
            rec["action"] = "logged_parts_entity"
        o["f16_track_yield"] = rec; log.append(rec)
    if remove:
        S["objects"] = [o for o in S["objects"] if o["id"] not in remove]
    return n


# ============================================================ G: riders
def _roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _limb(role, a, b, w, d, rgb=None):
    a, b = np.asarray(a, float), np.asarray(b, float); v = b - a; L = float(np.linalg.norm(v))
    th = math.atan2(v[0], v[2]) if L > 1e-6 else 0.0
    p = dict(shape="box", center=((a + b) / 2).tolist(), size=[w, d, L + w * 0.5], R=_roty(th).tolist(), role=role)
    if rgb is not None:
        p["rgb"] = list(rgb)
    return p


def cyclist_parts(L, W, H, oid, moto=False):
    """local box frame (x forward, z up, centred), metres: bike in the lower part of the box + seated rider glyph."""
    Hb = float(min(1.05 if not moto else 1.15, 0.62 * H))
    B = VT._B(); col = VT.body_color(oid)
    (VT._motorcycle if moto else VT._bicycle)(B, L, W, Hb, col)
    dz = -H / 2 + Hb / 2
    # minimum visible size of the bicycle template (seen edge-on from behind a 5 cm tyre is one pixel wide):
    # tyres >= 0.10 m wide, frame / bar tubes >= 0.08 m, so the wheel reads as a wheel at the usual 10-30 m viewing distance
    for p in B.P:
        if p.get("role") == "wheel":
            p["size"][1] = max(p["size"][1], 0.10)
        elif p.get("role") in ("frame", "handlebar", "fork"):
            p["size"] = [max(p["size"][0], 0.08) if p["size"][0] < 0.1 else p["size"][0], max(p["size"][1], 0.08), max(p["size"][2], 0.08) if p["size"][2] < 0.1 else p["size"][2]]
    bike = []
    for p in B.P:
        q = dict(p); c = list(q["center"]); c[2] += dz; q["center"] = c; bike.append(q)
    seat = next(p for p in bike if p["role"] == "seat"); bar = next(p for p in bike if p["role"] == "handlebar")
    wh = [p for p in bike if p["role"] == "wheel"]
    xs, zs = seat["center"][0], seat["center"][2] + seat["size"][2] / 2
    xh, zh = bar["center"][0], bar["center"][2]
    r = wh[0]["size"][2] / 2; zax = -H / 2 + r
    xbb = xs + 0.3 * (np.mean([w["center"][0] for w in wh]) - xs) if not moto else (xs + xh) / 2
    hr = float(np.clip(0.115 * H / 1.75, 0.09, 0.14))
    hip = np.array([xs, 0.0, zs + 0.06])
    head_c = np.array([xs + 0.45 * (xh - xs), 0.0, H / 2 - hr - 0.01])
    sh = head_c - np.array([0.03, 0.0, hr + 0.05])
    torso_w = float(min(0.42, 0.9 * W, 0.42 * H / 1.75 + 0.02))
    P = list(bike)
    P.append(_limb("torso", hip, sh, 0.24, torso_w))
    P.append(dict(shape="ell", center=head_c.tolist(), size=[2 * hr] * 3, R=np.eye(3).tolist(), role="head"))
    yl = min(0.11, 0.3 * W)
    for side, rgb in ((-1, LEGS_L), (1, LEGS_R)):
        h = hip + [0, side * yl, 0]
        knee = np.array([xs + 0.42 * (xh - xs) + 0.12, side * yl, zs + 0.02])
        foot = np.array([xbb + 0.05, side * yl, zax + 0.02])
        P.append(_limb("thigh", h, knee, 0.15, 0.14, rgb)); P.append(_limb("shin", knee, foot, 0.12, 0.11, rgb))
        s_ = sh + [0, side * (torso_w / 2 - 0.04), -0.03]; hand = np.array([xh, side * min(0.24, 0.42 * W), zh])
        P.append(_limb("arm", s_, hand, 0.09, 0.09))
    return P


def load_labels(key):
    f = f"{STG}/{key}/materials/labels/objects_merged.json"
    if not os.path.exists(f):
        return []
    d = json.load(open(f))
    out = []
    for o in d.get("objects", []):
        t = o.get("track") or []
        if not t:
            continue
        out.append(dict(cls=str(o.get("cls_v02")), src=str(o.get("src_cls")), tr={int(b["frame"]): b for b in t}))
    return out


def rider_fix(S, key, log):
    tgt = [o for o in S["objects"] if dyn(o) and cat(o) in RIDER and o.get("lparts") and any(p.get("shape") == "ell" for p in o["lparts"])
           and not o.get("poses")]
    if not tgt:
        return 0
    labs = load_labels(key); n = 0
    for o in tgt:
        bx = o["boxes"]; best = None
        for L in labs:
            common = [b for b in bx if b["frame"] in L["tr"]]
            if len(common) < min(3, len(bx)):
                continue
            d = np.median([np.linalg.norm(np.asarray(b["center"][:2]) - np.asarray(L["tr"][b["frame"]]["center"][:2])) for b in common])
            if d <= 0.5 and (best is None or d < best[0]):
                best = (d, L)
        if best is None:
            rec = dict(id=o["id"], action="rider_no_label_match"); log.append(rec); continue
        L = best[1]; fr = sorted(L["tr"])
        moto = "motor" in (L["src"] + cat(o))
        for b in bx:
            lb = L["tr"].get(b["frame"]) or L["tr"][min(fr, key=lambda f: abs(f - b["frame"]))]
            s_old = np.abs(np.asarray(b["size"], float)); s_new = np.abs(np.asarray(lb["size"], float))
            c = np.asarray(b["center"], float); bot = c[2] - s_old[2] / 2
            c[2] = bot + s_new[2] / 2
            b["center"] = c.tolist(); b["size"] = s_new.tolist()
            if b["frame"] in L["tr"]:
                b["R"] = L["tr"][b["frame"]]["R"]
        ref = np.abs(np.asarray(bx[0]["size"], float))
        o["lparts"] = cyclist_parts(float(ref[0]), float(ref[1]), float(ref[2]), o["id"], moto=moto)
        o["lparts_size"] = ref.tolist()
        o["vehicle_tmpl"] = dict(template="motorcyclist" if moto else "cyclist", how="f16 rider: label box + vehicle_templates_v4 bike + seated glyph",
                                 size_ref=ref.tolist(), version="f16_rider_v24")
        rec = dict(id=o["id"], action="rider_template", template=o["vehicle_tmpl"]["template"], label_match_m=round(float(best[0]), 3),
                   size=[round(float(x), 2) for x in ref], label_src=L["src"])
        o["f16_rider"] = rec; log.append(rec); n += 1
    return n


# ============================================================ E: every non-building entity stands on something
def _trunkish(p):
    if p["shape"] not in ("cyl", "box") or not G.upright(p):
        return False
    s = p["s"]
    return max(s[0], s[1]) <= 0.8 and s[2] >= 1.2 * max(s[0], s[1])


def _shift_obj(o, dz):
    if "poly" in o:
        o["poly"] = [[q[0], q[1], (q[2] if len(q) > 2 else 0.0) + dz] for q in o["poly"]]
    for p in o.get("parts") or []:
        c = list(p["center"]); c[2] += dz; p["center"] = c
    for b in o.get("boxes") or []:
        c = list(b["center"]); c[2] += dz; b["center"] = c


def _extend_part(o, k, ztarget):
    """extend o's k-th prim (index into prims_of order) down to ztarget, top kept."""
    parts = o.get("parts") or []
    if parts:
        idx = [i for i, p in enumerate(parts) if "center" in p and "size" in p]
        p = parts[idx[k]]
        c = np.asarray(p["center"], float); s = np.abs(np.asarray(p["size"], float)); R = np.asarray(p.get("R", np.eye(3)), float)
        ax = int(p.get("axis", 2)) if p.get("shape") == "cyl" else int(np.argmax(np.abs(R[2, :])))
        top = c[2] + s[ax] / 2 * abs(R[2, ax]) + sum(s[i] / 2 * abs(R[2, i]) for i in range(3) if i != ax)
        z0 = c[2] - (top - c[2])
        add = z0 - ztarget
        s[ax] += add / max(abs(R[2, ax]), 1e-6); c[2] -= add / 2
        p["center"] = c.tolist(); p["size"] = s.tolist()
        for b in o.get("boxes") or []:
            if b.get("frame", -1) != -1:
                continue
            bc = list(b["center"]); bs = list(b["size"]); bt = bc[2] + bs[2] / 2; bb = min(bc[2] - bs[2] / 2, ztarget)
            bs[2] = bt - bb; bc[2] = (bt + bb) / 2; b["center"] = bc; b["size"] = bs
        return True
    bx = [b for b in (o.get("boxes") or []) if b.get("frame", -1) == -1]
    if bx:
        b = bx[0]; bc = list(b["center"]); bs = list(b["size"]); bt = bc[2] + bs[2] / 2
        bs[2] = bt - ztarget; bc[2] = (bt + ztarget) / 2; b["center"] = bc; b["size"] = bs
        return True
    if "poly" in o:
        Pp = np.asarray(o["poly"], float); z0 = Pp[:, 2].min(); o["height"] = float(o.get("height") or 0) + (z0 - ztarget)
        Pp[:, 2] = ztarget; o["poly"] = Pp.tolist(); return True
    return False


def _pen(ps, SOL, excl):
    """count of surface samples of prims ps inside other solids."""
    n = tot = 0
    for p in ps:
        X = G.surface_samples(p, spacing=0.1, cap=600); tot += len(X)
        lo, hi = X.min(0), X.max(0)
        m = np.all(SOL.lo <= hi, 1) & np.all(SOL.hi >= lo, 1) & (SOL.own != excl)
        ins = np.zeros(len(X), bool)
        for i in np.where(m)[0]:
            ins |= G.inside(SOL.p[i], X, -0.02)
        n += int(ins.sum())
    return n, max(tot, 1)


def land_all(S, log, gap=GAP):
    R = G.Raster(S, res=0.25); SOL = Solids(S)
    stats = dict(static_extend=0, static_translate=0, static_blocked=0, static_logged=0, dyn_boxes=0, dyn_objects=0, pose_frames=0)
    objs = S["objects"]
    # ---- static
    for oi, o in enumerate(objs):
        c = cat(o)
        if dyn(o) or c in BLD or G.is_flat_poly(o):
            continue
        ps = prims_any(o)
        if not ps:
            continue
        gaps = []
        for p in ps:
            xy, z0 = bottom_samples(p)
            g, t = support_gap(R, SOL, xy, z0, excl=oi)
            gaps.append((g, t, z0))
        fin = [g for g, _, _ in gaps if np.isfinite(g)]
        if not fin or min(fin) <= gap:
            continue
        if c not in FREESTAND:
            att = False
            for p in ps:
                V = G.prim_vertices(p); lo, hi = V.min(0) - 0.05, V.max(0) + 0.05
                m = np.where(np.all(SOL.lo <= hi, 1) & np.all(SOL.hi >= lo, 1) & (SOL.own != oi))[0]
                if any(G.contact(p, SOL.p[i], 0.05) for i in m):
                    att = True; break
            if att:
                continue
        dz = min(fin); k_low = int(np.argmin([z0 for _, _, z0 in gaps]))
        rec = dict(id=o["id"], category=c, gap=round(dz, 2), n_parts=len(ps), measured=str(o.get("provenance"))[:60])
        if c in CANOPY and dz > 2.5:
            rec["action"] = "logged_canopy_high"; stats["static_logged"] += 1; log.append(rec); continue
        low = ps[k_low]; gl, tl, zl = gaps[k_low]
        if (c in VEG or _trunkish(low)) and np.isfinite(gl) and _trunkish(low):
            _extend_part(o, k_low, tl); rec.update(action="extend_lowest_part", part=low.get("name"), to_z=round(tl, 2))
            stats["static_extend"] += 1
        else:
            before = _pen(ps, SOL, oi)[0]
            o2 = json.loads(json.dumps(o)); _shift_obj(o2, -dz)
            after, tot = _pen(prims_any(o2), SOL, oi)
            if after - before <= 0.01 * tot:
                _shift_obj(o, -dz); rec.update(action="translate_down", dz=round(-dz, 2)); stats["static_translate"] += 1
            elif low["shape"] in ("box", "cyl") and G.upright(low) and np.isfinite(gl):
                _extend_part(o, k_low, tl); rec.update(action="extend_lowest_part(translate would interpenetrate)", part=low.get("name"),
                                                       to_z=round(tl, 2), new_pen_samples=after - before); stats["static_extend"] += 1
            else:
                rec.update(action="blocked", new_pen_samples=after - before); stats["static_blocked"] += 1
        o["f16_land"] = rec; log.append(rec)
        # refresh this entity's solids in the index (others may rest on it)
        SOL = Solids(S)
    # ---- dynamic / human, per frame
    gx = np.linspace(-0.45, 0.45, 3)
    for o in objs:
        if not dyn(o):
            continue
        moved = []
        poses = o.get("poses") or {}
        for b in o.get("boxes") or []:
            if b.get("frame", -1) == -1:
                continue
            c = np.asarray(b["center"], float); Rb = np.asarray(b["R"], float); s = np.abs(np.asarray(b["size"], float))
            Lc = np.array([[x * s[0], y * s[1], -s[2] / 2] for x in gx for y in gx])
            X = c + Lc @ Rb.T; z0 = float(X[:, 2].min())
            gz = ground_at(R, X[:, :2])
            if not np.isfinite(gz).any():
                continue
            g0 = z0 - float(np.nanmax(gz))
            if g0 <= gap:
                continue
            g, t = support_gap(R, SOL, X[:, :2], z0, excl=None)
            if not np.isfinite(g) or g <= gap:
                continue
            c[2] -= g; b["center"] = c.tolist(); moved.append((b["frame"], round(g, 2)))
            k = str(b["frame"])
            if k in poses:
                poses[k] = [[q[0], q[1], q[2] - g] for q in poses[k]]; stats["pose_frames"] += 1
        if moved:
            stats["dyn_objects"] += 1; stats["dyn_boxes"] += len(moved)
            rec = dict(id=o["id"], category=cat(o), kind=o.get("kind"), action="frames_down", n_frames=len(moved),
                       max_gap=max(g for _, g in moved), frames=[f for f, _ in moved][:8])
            o["f16_land"] = rec; log.append(rec)
    return stats
