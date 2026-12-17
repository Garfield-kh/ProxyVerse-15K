#!/usr/bin/env python
"""final16_fix step E (unified landing of non-building entities) + step F (cyclist = rider + bicycle).  Imported by f16_post.py.
Generic rules only (no scene ids).

Step E  (t2) every non-building entity (vehicles static and per-frame dynamic, people, poles, trees, small objects, canopies ...):
  support of a bottom sample (x, y, z0) = highest of  ground top (flat slabs, gclib.Raster 0.25 m)  and  top of another static solid
  whose top is <= z0 + 0.05 there.  gap = z0 - support, minimum over the bottom samples of the entity's lowest primitives.
  supported if gap <= 0.2 m, or (mounted categories: lamp / signal head, arm, sign, canopy, awning, billboard, banner, camera, light)
  the entity touches (5 cm) another solid entity.  Floating (gap > 0.2 m):
    static entity -> translated straight down by gap (only z changes).  Afterwards its surface samples may not be inside other entities
                     more than before (2 % / 5 pts); else the higher support of the whole footprint grid is tried; else reverted, logged.
    dynamic / human track -> per frame gap_f; frames with gap_f > 0.02 get z -= gap_f (5-frame median of dz), xy and heading unchanged;
                     SMPL joints (poses) of those frames move by the same dz.  Frames without ground under them are left as they are.
  Entities that touch / are stacked on each other (plan IoU >= 0.8, vertical gap <= 0.5 m, e.g. the rails of one railing) land as one
  cluster.  Gaps > 1.5 m are not landed (hanging fixture with its post missing, or wrong ground: logged float_large_gap_logged /
  ground_suspect_track).  Entities without any ground or solid below are logged (no_ground).
Step F  cyclists (category rider_vehicle / cyclist / bicyclist) drawn as a person glyph only (lparts without wheels):
  the dataset GT track of the same object (materials/labels/*_seq/objects_gt.json, cls cyclist, matched by per-frame centre distance)
  gives the bicycle length / width and the ground under it; a bicycle (vehicle_templates_v4 'bicycle') is added to the lparts in the
  rider's box frame, along the GT heading, wheels on the GT box bottom, handle bar at the rider's hip (0.47 of the rider height).
  No GT match -> logged, unchanged.
"""
import glob, json, math, os, sys
import numpy as np

P = os.environ["V2B_PROJ"]
GCD = f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks"
VTD = f"{P}/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl"
STG = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
sys.path.insert(0, GCD)
import gclib as G  # noqa: E402

GAP = 0.2; TOUCH = 0.02; MOUNT_TOL = 0.05; SUP_ABOVE = 0.05
BLD_TOK = ("building", "house", "facade", "wall")
MOUNTED = ("head", "arm", "bracket", "sign", "signal", "traffic light", "traffic_light", "light", "lamp", "canopy", "awning", "billboard",
           "banner", "camera", "advert", "board", "overhang", "luminaire")
CYCL = {"rider_vehicle", "cyclist", "bicyclist"}


def cat(o):
    return str(o.get("category", "")).lower()


def is_bld(o):
    c = cat(o)
    return any(t in c for t in BLD_TOK)


def mounted(o):
    c = cat(o).replace("_", " ")
    return any(t in c for t in MOUNTED)


def track(o):
    b = o.get("boxes") or []
    return not (len(b) == 1 and b[0].get("frame", -1) == -1) and len(b) > 0


# ------------------------------------------------------------------ support field
class Support:
    def __init__(self, S, res=0.25):
        self.R = G.Raster(S, res=res)
        self.prims = []; self.owner = []
        for o in S["objects"]:
            if G.is_flat_poly(o) or track(o) or str(o.get("kind", "")).lower() == "human":
                continue
            for p in G.prims_of(o, static_only=False):
                self.prims.append(p); self.owner.append(o["id"])
        if self.prims:
            BB = np.array([np.r_[G.prim_vertices(p, 12).min(0), G.prim_vertices(p, 12).max(0)] for p in self.prims])
            self.lo, self.hi = BB[:, :3], BB[:, 3:]
        else:
            self.lo = self.hi = np.zeros((0, 3))

    def solid_top(self, X, z0, skip_ids):
        """top z of other static solids under points X (n,2) whose top <= z0 + SUP_ABOVE (nan where none)."""
        out = np.full(len(X), np.nan)
        if not len(self.prims):
            return out
        m = ((self.lo[:, 0] <= X[:, 0].max()) & (self.hi[:, 0] >= X[:, 0].min()) & (self.lo[:, 1] <= X[:, 1].max()) & (self.hi[:, 1] >= X[:, 1].min())
             & (self.lo[:, 2] <= z0 + SUP_ABOVE))
        for j in np.where(m)[0]:
            if self.owner[j] in skip_ids:
                continue
            p = self.prims[j]; top = min(self.hi[j, 2], z0 + SUP_ABOVE)
            # scan down from min(top, z0+0.05) in 5 cm steps (<= 1 m) for the first inside hit
            for dz in np.arange(0.0, min(1.0, top - self.lo[j, 2]) + 1e-6, 0.05):
                Z = np.c_[X, np.full(len(X), top - dz - 0.01)]
                ins = G.inside(p, Z, 0.0)
                if ins.any():
                    t = top - dz
                    out[ins] = np.where(np.isfinite(out[ins]), np.maximum(out[ins], t), t)
                    break
        return out

    def support(self, X, z0, skip_ids):
        g = self.R.ground_z(X)
        s = self.solid_top(X, z0, skip_ids)
        return np.fmax(g, s)          # nan only where both are nan


def bottom_samples(p):
    V = G.prim_vertices(p)
    z0 = V[:, 2].min(); h = V[:, 2].max() - z0
    B = V[V[:, 2] <= z0 + (0.15 * h if p["shape"] == "ell" else max(0.05, 0.02 * h))]
    c = B.mean(0)
    Sm = np.vstack([c, c + 0.9 * (B - c)])
    return Sm[:, :2], float(z0)


def entity_gap(prims, sup, skip):
    zmin = min(G.prim_zrange(p)[0] for p in prims)
    low = [p for p in prims if G.prim_zrange(p)[0] <= zmin + 0.3]
    best = np.inf; anyfin = False
    for p in low:
        X, z0 = bottom_samples(p)
        s = sup.support(X, z0, skip)
        f = np.isfinite(s)
        if f.any():
            anyfin = True; best = min(best, float(np.min(z0 - s[f])))
    return (best if anyfin else None), zmin


def touches_other(prims, sup, skip):
    for p in prims:
        V = G.prim_vertices(p, 12); lo, hi = V.min(0), V.max(0)
        m = np.all((sup.lo <= hi + MOUNT_TOL) & (sup.hi >= lo - MOUNT_TOL), axis=1) if len(sup.prims) else np.zeros(0, bool)
        for j in np.where(m)[0]:
            if sup.owner[j] in skip:
                continue
            if G.contact(p, sup.prims[j], MOUNT_TOL):
                return sup.owner[j]
    return None


def shift_static(o, dz):
    for p in o.get("parts") or []:
        if "center" in p:
            p["center"] = [p["center"][0], p["center"][1], p["center"][2] - dz]
    for b in o.get("boxes") or []:
        b["center"] = [b["center"][0], b["center"][1], b["center"][2] - dz]
    if "poly" in o:
        P = np.asarray(o["poly"], float)
        if P.shape[1] >= 3:
            P[:, 2] -= dz; o["poly"] = P.tolist()
    if o.get("poses"):
        o["poses"] = {k: (np.asarray(v, float) - [0, 0, dz]).tolist() for k, v in o["poses"].items()}


def pen_count(prims, sup, skip):
    n = 0; tot = 0
    for p in prims:
        X = G.surface_samples(p, spacing=0.1, cap=600) if p["shape"] != "prism" else G.prim_vertices(p)
        tot += len(X)
        lo, hi = X.min(0), X.max(0)
        m = np.all((sup.lo <= hi) & (sup.hi >= lo), axis=1) if len(sup.prims) else np.zeros(0, bool)
        ins = np.zeros(len(X), bool)
        for j in np.where(m)[0]:
            if sup.owner[j] in skip:
                continue
            ins |= G.inside(sup.prims[j], X, -0.03)
        n += int(ins.sum())
    return n, tot


def footprint_support(prims, sup, skip, zmin):
    from shapely.geometry import Point
    fp = None
    for p in prims:
        g = G.footprint(p); fp = g if fp is None else fp.union(g)
    x0, y0, x1, y1 = fp.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1e-6, 0.25), np.arange(y0, y1 + 1e-6, 0.25))
    X = np.c_[xs.ravel(), ys.ravel()]
    from shapely import contains_xy
    X = X[contains_xy(fp.buffer(0.01), X[:, 0], X[:, 1])]
    if not len(X):
        return None
    s = sup.support(X, zmin, skip)
    return float(np.nanmax(s)) if np.isfinite(s).any() else None


# ------------------------------------------------------------------ dynamic tracks
def box_bottom_samples(b):
    R = np.asarray(b["R"], float); s = np.abs(np.asarray(b["size"], float)); c = np.asarray(b["center"], float)
    U = np.array([[x, y, -0.5] for x in (-0.45, 0, 0.45) for y in (-0.45, 0, 0.45)])
    W = (R @ (U * s).T).T + c
    corners = (R @ (np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s).T).T + c
    return W[:, :2], float(corners[:, 2].min())


def lparts_zmin(o):
    """lowest point of the lparts in the box frame, as a fraction of the reference height (None without lparts)"""
    lp = o.get("lparts") or []
    if not lp:
        return None
    ref = np.asarray(o.get("lparts_size") or o["boxes"][0]["size"], float)
    z = []
    for p in lp:
        if "center" not in p:
            continue
        q = dict(shape=p.get("shape", "box"), c=np.asarray(p["center"], float), s=np.abs(np.asarray(p["size"], float)), R=np.asarray(p.get("R", np.eye(3)), float))
        z.append(G.prim_vertices(q, 12)[:, 2].min())
    return (min(z) / ref[2]) if z else None


def land_track(o, sup, log, lgd=None):
    boxes = sorted(o["boxes"], key=lambda b: b.get("frame", 0))
    lz = lparts_zmin(o)            # bottom of the drawn template (wheels / added bicycle) relative to the box, per unit height
    gaps = []
    for b in boxes:
        X, z0 = box_bottom_samples(b)
        if lz is not None:
            z0 = float(b["center"][2] + lz * abs(b["size"][2]) * abs(np.asarray(b["R"], float)[2, 2]))
        g = sup.R.ground_z(X)
        f = np.isfinite(g)
        gaps.append(float(z0 - np.max(g[f])) if f.sum() >= 3 else np.nan)
    gaps = np.array(gaps)
    fin = np.isfinite(gaps)
    if not fin.any():
        return dict(id=o["id"], category=cat(o), kind=o.get("kind"), action="no_ground", frames=len(boxes))
    if np.nanmax(gaps) <= GAP:
        return None
    fl = gaps[fin & (gaps > GAP)]
    if float(np.median(fl)) > MAXDROP:          # the box (GT) hovers > 1.5 m over the slab for most floating frames: the ground there is suspect
        return dict(id=o["id"], category=cat(o), kind=o.get("kind"), action="ground_suspect_track", frames=len(boxes), frames_float=int(len(fl)),
                    median_gap=round(float(np.median(fl)), 3))
    dz = np.where(fin & (gaps > TOUCH), gaps, 0.0)
    nlg = 0
    if lgd is not None:          # frames whose box bottom sits on LiDAR ground (<= 0.3 m): the slab is wrong there, keep the GT z
        for i, b in enumerate(boxes):
            if dz[i] > 0:
                g = lgd.lg(b["center"][:2])
                z0 = gaps[i] + 0  # placeholder for clarity
                X, zb = box_bottom_samples(b)
                if lz is not None:
                    zb = float(b["center"][2] + lz * abs(b["size"][2]) * abs(np.asarray(b["R"], float)[2, 2]))
                if g is not None and zb - g <= LGUARD:
                    dz[i] = 0.0; fin[i] = False; nlg += 1
    # 5-frame median keeps single-frame ground seams from making the track pop; never lift (dz >= 0) and never sink below ground
    # t2: every floating frame lands to contact (the 5-frame median left single floating frames up in the air)
    dzm = np.where(fin, np.clip(dz, 0.0, None), 0.0)
    fr = {}
    for b, d in zip(boxes, dzm):
        if d > 0:
            b["center"] = [b["center"][0], b["center"][1], b["center"][2] - float(d)]; fr[b.get("frame")] = float(d)
    if o.get("poses") and fr:
        newp = {}
        for kf, v in o["poses"].items():
            f = int(kf)
            d = fr.get(f)
            if d is None and fr:
                near = min(fr, key=lambda q: abs(q - f)); d = fr[near] if abs(near - f) <= 2 else 0.0
            newp[kf] = (np.asarray(v, float) - [0, 0, d]).tolist() if d else v
        o["poses"] = newp
    o["f16_land"] = dict(frames_moved=len(fr), max_dz=round(max(fr.values()), 3) if fr else 0)
    return dict(id=o["id"], category=cat(o), kind=o.get("kind"), action="track_landed", frames=len(boxes), frames_float=int(np.sum(gaps > GAP)),
                frames_moved=len(fr), max_gap=round(float(np.nanmax(gaps)), 3), median_dz=round(float(np.median(list(fr.values()))), 3) if fr else 0,
                no_ground_frames=int((~fin).sum()) - nlg, lidar_ground_frames_kept=nlg)


# ------------------------------------------------------------------ LiDAR ground guard (t2)
LG_CLS = ("road", "sidewalk", "terrain", "ground", "parking", "other_ground", "lane_marking", "crosswalk", "curb")


class LidarGround:
    """ground-class points of materials/points_static_sem.npz; lg(xy) = 10th percentile z within 2 m (>= 10 points) else None.
    An entity whose bottom is within 0.3 m of the LiDAR ground is standing on measured ground: if the slab under it is lower, the slab
    is wrong, not the entity -> it is not landed (logged ground_suspect_lidar)."""
    def __init__(self, key):
        self.kd = None
        f = f"{STG}/{key}/materials/points_static_sem.npz"
        if key and os.path.exists(f):
            d = np.load(f); cls = [str(x) for x in d["seg_classes"]]
            ids = [i for i, c in enumerate(cls) if c in LG_CLS]
            m = np.isin(d["sem"], ids)
            if m.sum() > 100:
                from scipy.spatial import cKDTree
                self.X = d["xyz"][m].astype(np.float64); self.kd = cKDTree(self.X[:, :2])

    def lg(self, xy, r=2.0):
        if self.kd is None:
            return None
        idx = self.kd.query_ball_point(np.asarray(xy, float)[:2], r)
        return float(np.percentile(self.X[idx, 2], 10)) if len(idx) >= 10 else None


LGUARD = 0.3


# ------------------------------------------------------------------ step E driver
MAXDROP = 1.5     # a gap larger than this is not "slightly floating": a hanging fixture whose post is missing, or a wrong ground -> logged only


def _static_prims(o):
    if str(o.get("kind", "")).lower() == "human" or (o.get("boxes") and not o.get("parts") and "poly" not in o):
        return [dict(shape="box", c=np.asarray(b["center"], float), s=np.abs(np.asarray(b["size"], float)), R=np.asarray(b.get("R", np.eye(3)), float), name="box")
                for b in o["boxes"][:1]] if not o.get("parts") else G.prims_of(o, static_only=False)
    return G.prims_of(o, static_only=False)


def clusters(items):
    """union of entities that touch (5 cm) or are stacked (plan footprints IoU >= 0.8, vertical gap <= 0.5 m: rails of one railing ...)"""
    n = len(items); par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    BB = np.array([np.r_[np.vstack([G.prim_vertices(p, 12) for p in ps]).min(0), np.vstack([G.prim_vertices(p, 12) for p in ps]).max(0)] for _, ps in items])
    fps = [None] * n
    for a in range(n):
        m = np.where(np.all((BB[a + 1:, :3] <= BB[a, 3:] + 0.5) & (BB[a + 1:, 3:] >= BB[a, :3] - 0.5), axis=1))[0] + a + 1
        for b in m:
            if f(a) == f(b):
                continue
            touch = np.all((BB[b, :3] <= BB[a, 3:] + 0.05) & (BB[b, 3:] >= BB[a, :3] - 0.05)) and any(
                G.contact(p, q, 0.05) for p in items[a][1] for q in items[b][1])
            stack = False
            if not touch:
                for k in (a, b):
                    if fps[k] is None:
                        g = None
                        for p in items[k][1]:
                            h = G.footprint(p); g = h if g is None else g.union(h)
                        fps[k] = g
                try:
                    inter = fps[a].intersection(fps[b]).area; uni = fps[a].union(fps[b]).area
                except Exception:
                    inter, uni = 0.0, 1.0
                vg = max(BB[b, 2] - BB[a, 5], BB[a, 2] - BB[b, 5])
                stack = uni > 0 and inter / uni >= 0.8 and vg <= 0.5
            if touch or stack:
                par[f(a)] = f(b)
    out = {}
    for i in range(n):
        out.setdefault(f(i), []).append(i)
    return list(out.values())


def land_all(S, log, key=""):
    sup = Support(S); lgd = LidarGround(key)
    n = dict(static_landed=0, static_blocked=0, track_landed=0, no_ground=0, mounted_ok=0, large_gap=0, ground_suspect_track=0, ground_suspect_lidar=0, checked=0)
    items = []
    for o in S["objects"]:
        if G.is_flat_poly(o) or is_bld(o) or str(o.get("kind", "")).lower() == "stuff":
            continue
        if track(o):
            n["checked"] += 1
            r = land_track(o, sup, log, lgd)
            if r:
                log.append(r); n[r["action"]] = n.get(r["action"], 0) + 1
            continue
        ps = _static_prims(o)
        if ps:
            items.append((o, ps))
    n["checked"] += len(items)
    for cl in clusters(items):
        mem = [items[i] for i in cl]
        r = _land_cluster(mem, sup, n, lgd)
        if r:
            log.append(r)
    S["objects"] = [o for o in S["objects"] if not o.pop("_f16_rm", False)]
    return n


def slanted_plate(ps):
    """thin (< 0.3 m) box tilted > 10 deg from upright and from flat (a slab standing at an angle)"""
    for p in ps:
        if p["shape"] != "box":
            continue
        k = int(np.argmin(p["s"]))
        if p["s"][k] >= 0.3:
            continue
        nz = abs(np.asarray(p["R"], float)[2, k])          # z component of the thin axis: 1 = flat plate, 0 = upright plate
        if 0.17 < nz < 0.985:
            return True
    return False


def _land_cluster(mem, sup, n, lgd=None):
    skip = {o["id"] for o, _ in mem}
    gaps = []
    for o, ps in mem:
        g, zmin = entity_gap(ps, sup, skip)
        gaps.append((g, zmin))
    fin = [g for g, _ in gaps if g is not None]
    ids = [o["id"] for o, _ in mem]; cats = sorted({cat(o) for o, _ in mem})
    zmin = min(z for _, z in gaps)
    base = dict(id=ids[0], members=ids if len(ids) > 1 else None, category=",".join(cats), bottom_z=round(zmin, 2))
    if not fin:
        n["no_ground"] += 1
        return dict(base, action="no_ground")
    gap = min(fin)
    if gap <= GAP:
        return None
    if len(mem) == 1 and len(mem[0][1]) == 1 and slanted_plate(mem[0][1]) and not mounted(mem[0][0]) and "measured" not in str(mem[0][0].get("provenance", "")).lower():
        mem[0][0]["_f16_rm"] = True                         # a floating plate standing at an angle (seen on segment 7988 / 0469): removed
        n["slanted_plate_removed"] = n.get("slanted_plate_removed", 0) + 1
        return dict(base, action="slanted_plate_removed", gap=round(gap, 3))
    if any(mounted(o) for o, _ in mem):
        allp = [p for _, ps in mem for p in ps]
        if touches_other(allp, sup, skip):
            n["mounted_ok"] += 1
            return None
    if gap > MAXDROP:
        n["large_gap"] += 1
        return dict(base, action="float_large_gap_logged", gap=round(gap, 3))
    prims = [p for _, ps in mem for p in ps]
    if lgd is not None:
        low = [p for p in prims if G.prim_zrange(p)[0] <= zmin + 0.3]
        c = np.vstack([G.prim_vertices(p) for p in low]).mean(0)
        g = lgd.lg(c[:2])
        if g is not None and zmin - g <= LGUARD:
            n["ground_suspect_lidar"] += 1
            return dict(base, action="ground_suspect_lidar", gap=round(gap, 3), lidar_ground=round(g, 2))
    before, tot = pen_count(prims, sup, skip)
    rec = dict(base, gap=round(gap, 3), pen_before=before, samples=tot)
    for how, d in (("ray", gap), ("footprint", None)):
        if d is None:
            fs = footprint_support(prims, sup, skip, zmin)
            if fs is None or zmin - fs <= TOUCH or zmin - fs > MAXDROP:
                continue
            d = zmin - fs
        moved = [dict(p, c=p["c"] - [0, 0, d]) if p["shape"] != "prism" else dict(p, poly=p["poly"] - [0, 0, d]) for p in prims]
        after, _ = pen_count(moved, sup, skip)
        if after <= before + max(5, 0.02 * tot):
            for o, _ in mem:
                shift_static(o, d); o["f16_land"] = dict(dz=round(d, 3), how=how, cluster=len(mem))
            for j, ow in enumerate(sup.owner):        # keep the support field in sync (others may rest on these)
                if ow in skip:
                    p = sup.prims[j]
                    if p["shape"] == "prism":
                        p["poly"] = p["poly"] - [0, 0, d]
                    else:
                        p["c"] = p["c"] - [0, 0, d]
                    sup.lo[j, 2] -= d; sup.hi[j, 2] -= d
            rec.update(action="landed", how=how, dz=round(d, 3), pen_after=after)
            n["static_landed"] += 1
            return rec
        rec[f"pen_after_{how}"] = after
    rec["action"] = "land_blocked"; n["static_blocked"] += 1
    return rec


# ------------------------------------------------------------------ step F cyclists
def _gt_tracks(key):
    out = []
    for f in glob.glob(f"{STG}/{key}/materials/labels/*_seq/objects_gt.json"):
        for g in json.load(open(f)):
            if str(g.get("cls", "")).lower() in ("cyclist", "bicyclist", "rider_vehicle") and g.get("track"):
                out.append({t["f"]: t for t in g["track"]})
    return out


def cyclists(S, key, log):
    sys.path.insert(0, VTD)
    import vehicle_templates_v4 as VT
    gts = None; n = 0
    for o in S["objects"]:
        if cat(o) not in CYCL or not o.get("lparts") or not track(o):
            continue
        if any(str(p.get("role", "")) == "wheel" for p in o["lparts"]):
            continue
        if gts is None:
            gts = _gt_tracks(key)
        bm = {b["frame"]: b for b in o["boxes"]}
        best = None
        for gi, g in enumerate(gts):
            com = sorted(set(bm) & set(g))
            if len(com) < max(3, 0.3 * len(bm)):
                continue
            d = np.median([np.linalg.norm(np.asarray(bm[f]["center"][:2]) - np.asarray(g[f]["center"][:2])) for f in com])
            if best is None or d < best[0]:
                best = (d, gi, com)
        if best is None or best[0] > 1.0:
            log.append(dict(id=o["id"], action="cyclist_no_gt_match", d=None if best is None else round(float(best[0]), 2))); continue
        g = gts[best[1]]; com = best[2]
        ref = np.asarray(o.get("lparts_size") or o["boxes"][0]["size"], float)
        rows = []
        for f in com:
            b = bm[f]; t = g[f]
            Rb = np.asarray(b["R"], float); cb = np.asarray(b["center"], float); sb = np.asarray(b["size"], float)
            Rg = np.asarray(t["R"], float); cg = np.asarray(t["center"], float); sg = np.abs(np.asarray(t["size"], float))
            hdg = Rb.T @ Rg[:, 0]; yaw = math.atan2(hdg[1], hdg[0])
            gb_world = cg[2] - sg[2] / 2                      # GT box bottom (ground under the bicycle)
            loc = Rb.T @ (np.r_[cg[:2], gb_world] - cb) * (ref / np.maximum(sb, 1e-6))
            rows.append((yaw, loc, sg))
        yaw = math.atan2(np.median([math.sin(r[0]) for r in rows]), np.median([math.cos(r[0]) for r in rows]))
        loc = np.median([r[1] for r in rows], 0); sg = np.median([r[2] for r in rows], 0)
        rider_bot = -ref[2] / 2; hip = rider_bot + 0.47 * ref[2]
        Hb = max(hip - loc[2], 0.6)
        L, W = float(sg[0]), float(min(sg[1], 0.7))
        bp = VT.vehicle_parts("bicycle", L, W, Hb, o["id"])
        c, s_ = math.cos(yaw), math.sin(yaw); Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
        org = np.array([loc[0], loc[1], loc[2] + Hb / 2])
        for p in bp:
            q = dict(p); q["center"] = (org + Rz @ np.asarray(p["center"], float)).tolist(); q["R"] = (Rz @ np.asarray(p["R"], float)).tolist()
            q["f16_bicycle"] = True; o["lparts"].append(q)
        o["f16_cyclist"] = dict(gt_match_m=round(float(best[0]), 3), bike_L=round(L, 2), bike_W=round(W, 2), bike_H=round(Hb, 2), yaw_local_deg=round(math.degrees(yaw), 1))
        log.append(dict(id=o["id"], action="cyclist_bicycle_added", **o["f16_cyclist"])); n += 1
    return n


# ------------------------------------------------------------------ step G: ground patches from LiDAR
G_CELL = 1.0; G_R = 20.0; G_SMOOTH = 0.25; G_MIN_PTS = 2; G_RAD = 1.5   # sparse far LiDAR: >= 2 ground points within 1.5 m
G_SEM = {"road": "road", "sidewalk": "sidewalk", "terrain": "terrain", "ground": "terrain", "parking": "road", "other_ground": "terrain",
         "lane_marking": "road", "crosswalk": "road", "curb": "sidewalk"}


def ground_patch(S, key, land_log, log):
    """entities standing on LiDAR ground where the slab is > 0.3 m lower (or missing): grow the LiDAR ground surface (road / ground
    classes, 1 m cells, 10th percentile z, neighbours within 0.25 m = one continuous surface: ramp / terrace) from the entity outward
    (<= 20 m), keep the cells whose slab is missing or > 0.3 m below the LiDAR surface, and add them as ground quads with per-corner z
    (continuous ramp inside a component); the slab reaches down (thickness) to the old ground so a terrace edge is a vertical step."""
    f = f"{STG}/{key}/materials/points_static_sem.npz"
    if not key or not os.path.exists(f):
        return 0
    seeds = []
    O = {o["id"]: o for o in S["objects"]}
    for r in land_log:
        a = r.get("action")
        if a not in ("ground_suspect_lidar", "ground_suspect_track", "float_large_gap_logged", "track_landed", "no_ground"):
            continue
        if a == "track_landed" and not r.get("lidar_ground_frames_kept"):
            continue
        for i in (r.get("members") or [r["id"]]):
            o = O.get(i)
            if o is None:
                continue
            if track(o):
                bs = o["boxes"]; seeds += [(np.asarray(b["center"], float), float(b["center"][2] - abs(b["size"][2]) / 2)) for b in bs[::max(1, len(bs) // 6)]]
            else:
                ps = _static_prims(o)
                if ps:
                    V = np.vstack([G.prim_vertices(p) for p in ps]); seeds.append((V.mean(0), float(V[:, 2].min())))
    if not seeds:
        return 0
    d = np.load(f); cls = [str(x) for x in d["seg_classes"]]
    ids = {i: G_SEM[c] for i, c in enumerate(cls) if c in G_SEM}
    m = np.isin(d["sem"], list(ids)); X = d["xyz"][m].astype(np.float64); sem = d["sem"][m]
    from scipy.spatial import cKDTree
    kd = cKDTree(X[:, :2]); R = G.Raster(S, res=0.25)
    cells = {}          # (i, j) -> (z, semantic)
    def cell(ij):
        if ij in cells:
            return cells[ij]
        c = (np.array(ij, float) + 0.5) * G_CELL
        idx = kd.query_ball_point(c, G_RAD)
        if len(idx) < G_MIN_PTS:
            cells[ij] = None; return None
        z = float(np.percentile(X[idx, 2], 10)); s = np.bincount(sem[idx]).argmax()
        cells[ij] = (z, ids.get(int(s), "terrain")); return cells[ij]
    keep = {}
    for c, zb in seeds:
        ij0 = (int(math.floor(c[0] / G_CELL)), int(math.floor(c[1] / G_CELL)))
        best = None
        for di in range(-2, 3):
            for dj in range(-2, 3):
                v = cell((ij0[0] + di, ij0[1] + dj))
                if v is not None and abs(v[0] - zb) <= LGUARD and (best is None or abs(v[0] - zb) < abs(best[1][0] - zb)):
                    best = ((ij0[0] + di, ij0[1] + dj), v)
        if best is None:
            continue
        q = [best[0]]; seen = {best[0]}
        while q:
            ij = q.pop()
            v = cell(ij)
            cc = (np.array(ij, float) + 0.5) * G_CELL
            gz = R.ground_z(cc[None])[0]
            if np.isfinite(gz) and gz >= v[0] - LGUARD:
                continue                        # existing slab already there: stop growing across it
            keep[ij] = v
            for dij in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n2 = (ij[0] + dij[0], ij[1] + dij[1])
                if n2 in seen:
                    continue
                seen.add(n2)
                w = cell(n2)
                if w is None or abs(w[0] - v[0]) > G_SMOOTH or np.linalg.norm((np.array(n2) + 0.5) * G_CELL - c[:2]) > G_R:
                    continue
                q.append(n2)
    if not keep:
        return 0
    def cz(i, j):           # corner (i, j) = mean of the kept cells touching it
        zs = [keep[k][0] for k in ((i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)) if k in keep]
        return float(np.mean(zs))
    n = 0
    for (i, j), (z, sm) in sorted(keep.items()):
        P = [[i * G_CELL, j * G_CELL, cz(i, j)], [(i + 1) * G_CELL, j * G_CELL, cz(i + 1, j)], [(i + 1) * G_CELL, (j + 1) * G_CELL, cz(i + 1, j + 1)],
             [i * G_CELL, (j + 1) * G_CELL, cz(i, j + 1)]]
        c = np.array([(i + 0.5) * G_CELL, (j + 0.5) * G_CELL])
        gz = R.ground_z(c[None])[0]
        th = float(max(0.1, (z - gz + 0.05) if np.isfinite(gz) else 0.5))
        S["objects"].append(dict(id=f"f16g_{key[-6:]}_{i}_{j}", category=sm, kind="stuff", poly=P, thickness=round(th, 3),
                                 provenance=dict(extent="f16 step G: LiDAR ground-class points (connected, 1 m cells)", height="10th percentile LiDAR z per cell, corners averaged")))
        n += 1
    log.append(dict(action="ground_patch", cells=n, seeds=len(seeds), area_m2=n * G_CELL ** 2,
                    z_range=[round(min(v[0] for v in keep.values()), 2), round(max(v[0] for v in keep.values()), 2)]))
    return n


# ------------------------------------------------------------------ step H: ground apron up to the far entities
H_CELL = 2.0; H_REACH = 400.0
APRON_TRACKS = os.environ.get("F16_APRON_TRACKS", "0") == "1"   # t3: GT-track anchors for the apron (opt-in until a82c accepts it)


def ground_apron(S, log, key=""):
    """the ground must reach every standing entity: region = convex hull of (ground slabs + footprints of all static solid entities)
    within 400 m of the camera path; cells (2 m) of that region without a ground slab and not inside a building footprint are filled
    with terrain quads.  Heights: linear interpolation (scipy griddata, nearest outside the hull of the samples) of the existing ground
    (2 m samples) plus the bottoms of the entities standing outside the ground, so far buildings / trees end on the apron and enclosed
    holes are closed.  Quads take per-corner z (continuous surface), category terrain."""
    from shapely.geometry import MultiPoint, Point
    from shapely import contains_xy
    from scipy.interpolate import griddata
    R = G.Raster(S, res=H_CELL)
    cams = R.cams[:, :2] if len(R.cams) else np.zeros((0, 2))
    if not len(cams):
        return 0
    I, J = np.where(np.isfinite(R.z))
    gxy = np.c_[R.x0 + (J + 0.5) * R.res, R.y0 + (I + 0.5) * R.res]; gz = R.z[I, J].astype(float)
    ent_xy, ent_z, bfp, trk_xy = [], [], [], []; n_trk_anchor = [0]
    from scipy.spatial import cKDTree
    kc = cKDTree(cams)
    cKDTree_g = cKDTree(gxy) if len(gxy) else None
    for o in S["objects"]:
        if G.is_flat_poly(o) or track(o) or str(o.get("kind", "")).lower() == "human":
            continue
        ps = G.prims_of(o, static_only=False)
        if not ps:
            continue
        V = np.vstack([G.prim_vertices(p) for p in ps])
        c = V[:, :2].mean(0)
        if kc.query(c)[0] > H_REACH:
            continue
        low = V[V[:, 2] <= V[:, 2].min() + 0.3]
        g = R.ground_z(low[:, :2])
        if not np.isfinite(g).any() and not mounted(o) and len(gxy):   # standing outside the ground: its bottom is a height sample
            d, i = cKDTree_g.query(c, k=min(50, len(gxy)))
            gn = float(np.median(gz[np.atleast_1d(i)]))
            if abs(V[:, 2].min() - gn) <= 3.0:            # anchors far above / below the nearest ground would raise spikes
                ent_xy.append(low[:, :2]); ent_z.append(np.full(len(low), V[:, 2].min()))
        if is_bld(o):
            for p in ps:
                bfp.append(G.footprint(p))
    if APRON_TRACKS and len(gxy):      # t3 (a parked GT vehicle 74 m off the path drawn over the void): GT tracks
        for o in S["objects"]:         # (vehicles / riders, not humans) standing outside the ground are anchors too, like static entities
            if G.is_flat_poly(o) or not track(o) or str(o.get("kind", "")).lower() == "human" or is_bld(o):
                continue
            bx = sorted(o["boxes"], key=lambda b: b.get("frame", 0)); bx = bx[::max(1, len(bx) // 10)]
            for b in bx:
                if "R" not in b or "size" not in b:
                    continue
                X, z0 = box_bottom_samples(b)
                if kc.query(X.mean(0))[0] > H_REACH or np.isfinite(R.ground_z(X)).any():
                    continue
                d, i = cKDTree_g.query(X.mean(0), k=min(50, len(gxy)))
                if abs(z0 - float(np.median(gz[np.atleast_1d(i)]))) <= 3.0:
                    trk_xy.append(X); n_trk_anchor[0] += 1    # extent only: GT box heights do not reshape the apron (4292 test)
    pts = np.concatenate([gxy] + ent_xy + trk_xy) if (ent_xy or trk_xy) else gxy
    hull = MultiPoint(pts[:, :2]).convex_hull
    # region: hull cells within H_REACH of the cameras, no slab, not in a building
    x0, y0, x1, y1 = hull.bounds
    xs = np.arange(math.floor(x0 / H_CELL), math.ceil(x1 / H_CELL)); ys = np.arange(math.floor(y0 / H_CELL), math.ceil(y1 / H_CELL))
    CX, CY = np.meshgrid((xs + 0.5) * H_CELL, (ys + 0.5) * H_CELL)
    C = np.c_[CX.ravel(), CY.ravel()]
    m = contains_xy(hull, C[:, 0], C[:, 1]) & (kc.query(C)[0] <= H_REACH)
    # covered = any existing slab within the cell (0.5 m raster, sampled at 5 points)
    R5 = G.Raster(S, res=0.5)
    cov = np.ones(len(C), bool)          # covered only when the whole cell is (5 samples); partly covered cells are filled too (no seams)
    for dx, dy in ((0, 0), (-0.9, -0.9), (0.9, -0.9), (-0.9, 0.9), (0.9, 0.9)):
        cov &= np.isfinite(R5.ground_z(C + [dx, dy]))
    m &= ~cov
    if bfp:
        from shapely.ops import unary_union
        B = unary_union([g.buffer(0) for g in bfp if g is not None and not g.is_empty])
        m &= ~contains_xy(B, C[:, 0], C[:, 1])
    if not m.any():
        return 0
    sz = np.concatenate([gz] + ent_z) if ent_z else gz
    sp = np.concatenate([gxy] + ent_xy) if ent_xy else gxy
    if len(sp) > 60000:
        k = np.random.default_rng(0).choice(len(sp), 60000, replace=False); sp, sz = sp[k], sz[k]
    sel = C[m]
    # corner heights
    cor = np.unique(np.round(np.concatenate([sel + [dx, dy] for dx in (-H_CELL / 2, H_CELL / 2) for dy in (-H_CELL / 2, H_CELL / 2)]) / (H_CELL / 2)).astype(int), axis=0)
    cxy = cor * (H_CELL / 2)
    zl = griddata(sp, sz, cxy, method="linear")
    bad = ~np.isfinite(zl)
    if bad.any():
        zl[bad] = griddata(sp, sz, cxy[bad], method="nearest")
    Z = {tuple(k): float(z) for k, z in zip(cor, zl)}
    n = 0
    for c in sel:
        ks = [tuple(np.round((c + [dx, dy]) / (H_CELL / 2)).astype(int)) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        P = [[float(k[0] * H_CELL / 2), float(k[1] * H_CELL / 2), Z[k] - 0.03] for k in ks]   # 3 cm under: existing ground wins where both
        S["objects"].append(dict(id=f"f16a_{int(round(c[0]))}_{int(round(c[1]))}", category="terrain", kind="stuff", poly=P, thickness=0.3,
                                 provenance=dict(extent="f16 step H apron: hull of ground + standing entities, <= 400 m of the camera path",
                                                 height="linear interpolation of existing ground and entity bottoms")))
        n += 1
    log.append(dict(action="ground_apron", cells=n, area_m2=n * H_CELL ** 2, anchors_outside_ground=len(ent_xy), track_anchors=n_trk_anchor[0]))
    return n


# ------------------------------------------------------------------ step K: inferred paper-sheet buildings
def thin_sheets(S, log, w_in=1.5, h_min=4.0):
    """check_all THIN rule (footprint component inscribed width < 1.5 m, height > 4 m) applied as a fix to NON-measured building-like
    entities: no LiDAR / photo evidence says how deep they are, so they cannot be thickened without an invented depth -> the thin
    component's parts are removed (the whole entity when every component is thin).  Measured (fitted / measured) entities: logged."""
    from shapely.ops import unary_union, polylabel
    import f16_post as FP
    rm = set(); n = 0
    for o in S["objects"]:
        c_ = cat(o)
        if not any(t in c_ for t in ("building", "house", "facade")) or G.is_flat_poly(o):     # walls / fences are thin by nature
            continue
        ps = G.prims_of(o, static_only=False)
        if not ps:
            continue
        fps = [G.footprint(p).buffer(0) for p in ps]
        try:
            U = unary_union([f for f in fps if not f.is_empty])
        except Exception:
            continue
        comps = list(getattr(U, "geoms", [U]))
        thin = []
        for g in comps:
            if g.is_empty or g.area <= 0:
                continue
            try:
                w = 2 * polylabel(g, tolerance=0.05).distance(g.exterior)
            except Exception:
                continue
            idx = [i for i, f in enumerate(fps) if f.intersects(g)]
            H = max(G.prim_zrange(ps[i])[1] - G.prim_zrange(ps[i])[0] for i in idx) if idx else 0
            mr = g.minimum_rotated_rectangle; xy = np.asarray(mr.exterior.coords)[:4]
            Lg = max(np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1]))
            if w < w_in and H > h_min and Lg >= max(3.0, 3 * w):          # a sheet, not a column / post (aspect >= 3)
                thin.append((g, idx, w, H))
        if not thin:
            continue
        meas = FP.measured_entity(o)
        rec = dict(id=o["id"], category=cat(o), thin_components=len(thin), components=len(comps), widths=[round(t[2], 2) for t in thin],
                   heights=[round(t[3], 1) for t in thin], measured=meas)
        if meas:
            rec["action"] = "thin_logged_measured"; log.append(rec); continue
        if len(thin) == len([g for g in comps if not g.is_empty and g.area > 0]):
            rm.add(o["id"]); rec["action"] = "thin_entity_removed"
        elif o.get("parts") and "poly" not in o:
            pm = [i for i, p in enumerate(o["parts"]) if "center" in p and "size" in p]
            drop = {pm[i] for t in thin for i in t[1]}
            o["parts"] = [p for i, p in enumerate(o["parts"]) if i not in drop]; rec["action"] = "thin_parts_removed"; rec["parts"] = len(drop)
        else:
            rec["action"] = "thin_logged"
        log.append(rec); n += 1
    if rm:
        S["objects"] = [o for o in S["objects"] if o["id"] not in rm]
    return n
