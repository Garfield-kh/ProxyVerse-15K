#!/usr/bin/env python
"""tree_fix_v21: deterministic tree post-process for delivered v2b outdoor blockouts (no teacher call).
Rules: a tree is ONE entity = one trunk + ONE crown; stacked crown blocks are merged into one ellipsoid that encloses
their extent; the crown sits on the trunk top (no floating), the trunk foot stands on the ground; palm = slender tall trunk + small
crown, broadleaf tree = ellipsoid, shrub = low ellipsoid on the ground (no trunk needed), conifer = cone (only where the photos show a
conical conifer); a canopy sheet that spans several trunks is split by trunk position.

  python tree_fix.py --in IN/scene.json --out OUT/scene.json --key KEY [--classes photo_classes.json] [--report OUT/tree_fix.json]

Independent step: reads any scene.json (delivered teacher version, or the ground_fix_v21 output) and only touches tree / palm / shrub /
bush objects that have parts; template trees (no parts), vegetation / hedge canopy shells, and everything else are copied unchanged.
Ground height under each trunk comes from the scene's OWN ground surfaces (so it follows a ground fix run before it); LiDAR ground
(v2far/_adref/<key>/ground.npz) only where the scene has no ground surface under the trunk.
Sizes come from the input crowns / trunks (teacher fitted them to LiDAR + photos); nothing is enlarged beyond their union.
Classes: photo evidence per scene in photo_classes.json (palm / conifer allowed, frames); a tree is a palm only if the scene's photos
show palms AND its measured shape is palm-like (clear trunk >= 3.5 m, crown narrower than 0.6 x its top height, crown <= 5 m wide).
Without a photo entry for the key nothing becomes palm / cone (all crowns ellipsoids)."""
import argparse, json, math, os, sys
import numpy as np
from shapely.geometry import Polygon, Point, box as sbox
from shapely.strtree import STRtree
from shapely.ops import unary_union
from shapely import affinity

P = os.environ["V2B_PROJ"]
ADREF = f"{P}/blockout/gold_seqrun_v20/v2far/_adref"
HERE = os.path.dirname(os.path.abspath(__file__))
TREE_CATS = ("tree", "palm", "palmtree", "shrub", "bush")
SHRUB_CATS = ("shrub", "bush")
GROUND_CATS = ("road", "drivable_area", "lane", "sidewalk", "walkway", "curb", "terrain", "grass", "ground", "parking", "carpark",
               "path", "crosswalk", "ped_crossing", "marking", "road_marking")
EPS_GROUND = 0.05        # trunk foot / shrub base sunk this much into the ground (no visible gap)


def cat(o):
    return str(o.get("category", "")).lower().replace(" ", "").replace("_", "")


def is_trunk(p):
    s = p["size"]
    return (p.get("shape", "box") == "cyl" and int(p.get("axis", 2) if p.get("axis") is not None else 2) == 2
            and max(s[0], s[1]) <= 1.0 and s[2] >= 1.5 * max(s[0], s[1]))


def yaw_of(R):
    R = np.asarray(R, float); return math.atan2(R[1, 0], R[0, 0])


def Rz(a):
    c, s = math.cos(a), math.sin(a); return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def corners(p):
    c = np.asarray(p["center"], float); s = np.asarray(p["size"], float) / 2; R = np.asarray(p["R"], float)
    g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s
    return g @ R.T + c


def footprint(p):
    """xy footprint polygon + (zlo, zhi) of a crown part."""
    R = np.asarray(p["R"], float); vertical = abs(R[2, 2]) > 0.99
    sh = p.get("shape", "box"); s = p["size"]; c = p["center"]
    if vertical and sh in ("cyl", "ell", "cone") and int(p.get("axis", 2) if p.get("axis") is not None else 2) == 2:
        t = np.linspace(0, 2 * np.pi, 33)[:-1]
        q = np.stack([s[0] / 2 * np.cos(t), s[1] / 2 * np.sin(t)], 1)
    elif vertical:
        q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * [s[0] / 2, s[1] / 2]
    else:
        from shapely.geometry import MultiPoint
        C = corners(p); poly = MultiPoint([tuple(x) for x in C[:, :2]]).convex_hull
        return poly, float(C[:, 2].min()), float(C[:, 2].max())
    a = yaw_of(R); ca, sa = math.cos(a), math.sin(a)
    q = q @ np.array([[ca, sa], [-sa, ca]]) + np.asarray(c[:2], float)
    return Polygon(q).buffer(0), c[2] - s[2] / 2, c[2] + s[2] / 2


# ------------------------------------------------------------------ ground
class Ground:
    def __init__(self, sc, key):
        self.polys, self.planes = [], []
        for o in sc["objects"]:
            if "poly" not in o or cat(o) not in GROUND_CATS:
                continue
            V = np.asarray(o["poly"], float)
            if len(V) < 3 or V.shape[1] < 3:
                continue
            pg = Polygon(V[:, :2]).buffer(0)
            if pg.is_empty or pg.area < 1e-4:
                continue
            A = np.c_[V[:, :2], np.ones(len(V))]
            coef = np.linalg.lstsq(A, V[:, 2], rcond=None)[0]
            self.polys.append(pg); self.planes.append(coef)
        self.tree = STRtree(self.polys) if self.polys else None
        self.G = None
        f = f"{ADREF}/{key}/ground.npz" if key else None
        if f and os.path.exists(f):
            self.G = np.load(f)["G"]

    def z(self, x, y):
        """-> (z, source)."""
        if self.tree is not None:
            pt = Point(x, y); zs = []
            for i in self.tree.query(pt):
                if self.polys[int(i)].covers(pt):
                    a, b, c = self.planes[int(i)]; zs.append(a * x + b * y + c)
            if zs:
                return float(max(zs)), "scene_ground"
        if self.G is not None:
            d = np.hypot(self.G[:, 0] - x, self.G[:, 1] - y)
            for r in (2.0, 4.0, 8.0):
                m = d < r
                if m.sum() >= 5:
                    return float(np.median(self.G[m, 2])), f"lidar_ground_{r:.0f}m"
        return None, "none"


# ------------------------------------------------------------------ tree records
def split_object(o):
    ps = o.get("parts") or []
    tr = [p for p in ps if is_trunk(p)]; cr = [p for p in ps if not is_trunk(p)]
    crowns = []
    for p in cr:
        fp, lo, hi = footprint(p)
        crowns.append(dict(part=p, fp=fp, lo=lo, hi=hi, owner=o["id"]))
    trunks = []
    for p in tr:
        c, s = p["center"], p["size"]
        trunks.append(dict(part=p, x=c[0], y=c[1], r=max(s[0], s[1]) / 2, zb=c[2] - s[2] / 2, zt=c[2] + s[2] / 2, owner=o["id"]))
    return trunks, crowns


def ell_from_poly(pg, lo, hi, yaw_hint):
    """ellipsoid box (center, size, R) enclosing polygon pg in its principal frame (yaw_hint when the outline is ~round)."""
    pg = pg if pg.geom_type == "Polygon" else max(pg.geoms, key=lambda g: g.area)
    X = np.asarray(pg.exterior.coords)[:-1]
    ctr = np.asarray(pg.centroid.coords[0])
    # orientation: minimum rotated rectangle of the outline (only used when the outline is clearly elongated)
    mr = np.asarray(pg.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = mr[1] - mr[0], mr[2] - mr[1]; l0, l1 = np.linalg.norm(e0), np.linalg.norm(e1)
    ratio = max(l0, l1) / max(min(l0, l1), 1e-6); ev = e0 if l0 >= l1 else e1
    yaw = math.atan2(ev[1], ev[0]) if ratio > 1.25 else yaw_hint
    ca, sa = math.cos(yaw), math.sin(yaw)
    L = (X - ctr) @ np.array([[ca, -sa], [sa, ca]])
    lo2, hi2 = L.min(0), L.max(0); mid = (lo2 + hi2) / 2
    cxy = ctr + np.array([[ca, -sa], [sa, ca]]) @ mid
    return [float(cxy[0]), float(cxy[1]), (lo + hi) / 2], [float(hi2[0] - lo2[0]), float(hi2[1] - lo2[1]), hi - lo], Rz(yaw), yaw, ratio


def union_box(crs):
    """single-tree merge: the ellipsoid box = envelope of the crown parts (their common yaw if they share one, else world axes)."""
    yaws = {round(math.degrees(yaw_of(c["part"]["R"])) % 180, 0) for c in crs}
    a = yaw_of(crs[0]["part"]["R"]) if len(yaws) == 1 else 0.0
    ca, sa = math.cos(a), math.sin(a); Rm = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    pts = []
    for c in crs:
        pts.append(np.asarray(c["fp"].exterior.coords)[:, :2] if c["fp"].geom_type == "Polygon"
                   else np.concatenate([np.asarray(g.exterior.coords) for g in c["fp"].geoms]))
    Q = np.concatenate(pts) @ Rm[:2, :2]
    lo2, hi2 = Q.min(0), Q.max(0); mid = Rm[:2, :2] @ ((lo2 + hi2) / 2)
    lo = min(c["lo"] for c in crs); hi = max(c["hi"] for c in crs)
    return [float(mid[0]), float(mid[1]), (lo + hi) / 2], [float(hi2[0] - lo2[0]), float(hi2[1] - lo2[1]), hi - lo], Rm.tolist(), a


def inside_ell(x, y, c, s, yaw):
    ca, sa = math.cos(yaw), math.sin(yaw); dx, dy = x - c[0], y - c[1]
    u = (ca * dx + sa * dy) / max(s[0] / 2, 1e-6); v = (-sa * dx + ca * dy) / max(s[1] / 2, 1e-6)
    return math.hypot(u, v)


def voronoi_cells(pts, region):
    """cells of the trunk points clipped to region (half-plane clipping)."""
    minx, miny, maxx, maxy = region.bounds; big = sbox(minx - 50, miny - 50, maxx + 50, maxy + 50)
    cells = []
    for i, p in enumerate(pts):
        cell = big
        for j, q in enumerate(pts):
            if i == j:
                continue
            m = (p + q) / 2; n = q - p; L = np.linalg.norm(n)
            if L < 1e-6:
                continue
            n = n / L; t = np.array([-n[1], n[0]]) * 1000
            hp = Polygon([m + t, m - t, m - t - n * 1000, m + t - n * 1000])
            cell = cell.intersection(hp)
        cells.append(cell.intersection(region))
    return cells


STAGING = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
SCALE_Q, SCALE_MAX, SCALE_MIN_PTS, ZPAD = float(os.environ.get("TF_Q", 0.70)), 1.30, 40, float(os.environ.get("TF_ZPAD", 0.5))


def crown_points(key):
    """crown evidence points: Waymo = LiDAR points with lidar_seg 15 (vegetation); nuScenes (no lidarseg in the package) = the
    package's static pseudo-depth points whose photo segmentation is 'vegetation'. -> (N x 3, source) or (None, reason)."""
    try:
        if key.startswith("waymo"):
            z = np.load(f"{STAGING}/{key}/materials/points.npz"); m = z["lidar_seg"] == 15
            return z["P"][m].astype(float), "lidar_seg15_vegetation"
        z = np.load(f"{STAGING}/{key}/materials/points_static_sem.npz"); cls = [str(c) for c in z["seg_classes"]]
        m = z["sem"] == cls.index("vegetation")
        return z["xyz"][m].astype(float), "pseudo_depth_sem_vegetation"
    except Exception as e:
        return None, f"no points ({type(e).__name__})"


def lidar_scale(PTS, c, s, yaw, allowed, zmin):
    """one scale factor for the merged crown ellipsoid (inscribed in the union box of the input crowns) so that SCALE_Q of the crown
    points around it lie inside; points come from the box scaled by SCALE_MAX, outside other trees' crowns (allowed), above zmin.
    clipped to [1, SCALE_MAX]; fewer than SCALE_MIN_PTS points -> 1 (box extent kept)."""
    if PTS is None:
        return 1.0, 0
    import shapely
    ca, sa = math.cos(yaw), math.sin(yaw); X = PTS - np.asarray(c, float)
    u = (ca * X[:, 0] + sa * X[:, 1]) / (s[0] / 2); v = (-sa * X[:, 0] + ca * X[:, 1]) / (s[1] / 2); w = X[:, 2] / (s[2] / 2)
    m = (np.abs(u) <= SCALE_MAX) & (np.abs(v) <= SCALE_MAX) & (np.abs(w) <= SCALE_MAX) & (PTS[:, 2] >= zmin)
    if m.sum() and allowed is not None:
        idx = np.nonzero(m)[0]; ok = shapely.contains_xy(allowed, PTS[idx, 0], PTS[idx, 1]); m[idx[~ok]] = False
    n = int(m.sum())
    if n < SCALE_MIN_PTS:
        return 1.0, n
    d = np.sqrt(u[m] ** 2 + v[m] ** 2 + w[m] ** 2)
    return float(np.clip(np.quantile(d, SCALE_Q), 1.0, SCALE_MAX)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--key", default="")
    ap.add_argument("--classes", default=f"{HERE}/photo_classes.json"); ap.add_argument("--report")
    a = ap.parse_args()
    sc = json.load(open(a.inp)); key = a.key
    PC = (json.load(open(a.classes)) if os.path.exists(a.classes) else {}).get(key, {})
    palm_ok = bool(PC.get("palm")); cone_ids = set(PC.get("conifer_ids", [])); force = PC.get("force", {})
    G = Ground(sc, key)
    objs = sc["objects"]
    T = [o for o in objs if cat(o) in TREE_CATS and o.get("parts") and "poly" not in o and o.get("kind") != "human"
         and len(o.get("boxes", [])) == 1 and o["boxes"][0].get("frame", -1) == -1]
    rec = {o["id"]: split_object(o) for o in T}
    byid = {o["id"]: o for o in T}
    rep = dict(key=key, inp=a.inp, n_tree_objects_in=len(T), photo=PC, trees=[], notes=[])
    # crown parts in vertically separate groups (gap > 1 m): the top group is the crown; a group standing at the trunk foot
    # (base within 1 m of the trunk bottom, e.g. the bush around a palm's foot) is its own shrub entity, not part of the crown
    for o in list(T):
        tr, cr = rec[o["id"]]
        if not tr or len(cr) < 2:
            continue
        groups = []
        for c in sorted(cr, key=lambda c: c["lo"]):
            if groups and c["lo"] <= max(x["hi"] for x in groups[-1]) + 1.0:
                groups[-1].append(c)
            else:
                groups.append([c])
        if len(groups) < 2:
            continue
        zb = min(t["zb"] for t in tr)
        base = [g_ for g_ in groups[:-1] if min(c["lo"] for c in g_) - zb < 1.0]
        if not base:
            continue
        keep = [c for g_ in groups if not any(g_ is b for b in base) for c in g_]
        rec[o["id"]] = (tr, keep)
        # one entity per foot part (they are separate bushes / beds, not one crown); a part wider than 8 m is a vegetation mass
        for j, c in enumerate(c for g_ in base for c in g_):
            sid = f"{o['id']}_base{j}"; big_ = max(c["part"]["size"][:2]) > 8.0
            so = dict({k: v for k, v in o.items() if k not in ("parts", "boxes")}, id=sid, category="vegetation" if big_ else "shrub",
                      parts=[c["part"]], boxes=o["boxes"], _base=True)
            c["owner"] = sid
            T.append(so); byid[sid] = so; rec[sid] = ([], [c])
        rep["notes"].append(f"{o['id']}: {sum(len(g_) for g_ in base)} crown part(s) at the trunk foot split off as shrub entity")

    # shrubs = shrub/bush category, or no trunk and crown base near the ground and low top
    def shrubish(oid):
        tr, cr = rec[oid]
        if tr:
            return False
        if cat(byid[oid]) in SHRUB_CATS or byid[oid].get("_base"):
            return True
        if not cr:
            return False
        lo = min(c["lo"] for c in cr); hi = max(c["hi"] for c in cr)
        fp = unary_union([c["fp"] for c in cr]).centroid; g, _ = G.z(fp.x, fp.y)
        return g is not None and lo - g < 0.8 and hi - g < 2.5

    trees = [i for i in rec if not shrubish(i)]; shrubs = [i for i in rec if shrubish(i)]
    # components of overlapping crowns among trees (crown overlap > 15 % of the smaller one, or a crown covering another tree's trunk)
    par = {i: i for i in trees}

    def fd(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    fps = {i: unary_union([c["fp"] for c in rec[i][1]]) if rec[i][1] else None for i in trees}
    idx = [i for i in trees if fps[i] is not None and not fps[i].is_empty]
    if idx:
        st = STRtree([fps[i] for i in idx])
        for k, i in enumerate(idx):
            for j in st.query(fps[i]):
                j = idx[int(j)]
                if j == i:
                    continue
                inter = fps[i].intersection(fps[j]).area
                if inter > 0.15 * min(fps[i].area, fps[j].area):
                    par[fd(i)] = fd(j)
    for i in trees:                       # trunk of i under crown of j
        for t in rec[i][0]:
            for j in idx:
                if j != i and fps[j].covers(Point(t["x"], t["y"])):
                    par[fd(i)] = fd(j)
    comps = {}
    for i in trees:
        comps.setdefault(fd(i), []).append(i)
    PTS, psrc = crown_points(key); rep["crown_points"] = dict(src=psrc, n=0 if PTS is None else int(len(PTS)))
    allfp = {i: unary_union([c["fp"] for c in rec[i][1]]) for i in rec if rec[i][1]}
    big = sbox(-1e5, -1e5, 1e5, 1e5)

    def allowed_for(mem):
        oth = [allfp[j] for j in allfp if j not in mem]
        return big.difference(unary_union(oth)) if oth else big

    scene_r = [t["r"] for i in rec for t in rec[i][0]]
    med_r = float(np.median(scene_r)) if scene_r else None
    new_objs = {}              # first-owner id -> [new objects]
    consumed = set()

    def make(owner, oid, trunk, crown, cls, src, extra, allowed=None):
        """crown = dict(center,size,R,yaw,shape); trunk = dict(x,y,r) or None."""
        o0 = byid[owner]; c = list(crown["center"]); s = list(crown["size"]); note = []
        cxy = (c[0], c[1])
        if trunk is not None:
            g, gsrc = G.z(trunk["x"], trunk["y"])
        else:
            g, gsrc = G.z(*cxy)
        if trunk is None:          # shrub / vegetation mass: lowest ground under its centre and rim, so no part of the base floats
            ca_, sa_ = math.cos(crown["yaw"]), math.sin(crown["yaw"]); zs_ = [g] if g is not None else []
            for t_ in np.linspace(0, 2 * np.pi, 9)[:-1]:
                u_, v_ = 0.7 * s[0] / 2 * math.cos(t_), 0.7 * s[1] / 2 * math.sin(t_)
                z_, _ = G.z(c[0] + ca_ * u_ - sa_ * v_, c[1] + sa_ * u_ + ca_ * v_)
                if z_ is not None:
                    zs_.append(z_)
            if zs_:
                g = min(zs_)
        if g is None:
            g = trunk["zb"] if trunk is not None else c[2] - s[2] / 2; gsrc = "kept_input"
        # the ellipsoid inscribed in the union box under-fills the measured crown: scale it to hold SCALE_Q of the crown points
        zmin = g + 0.15 if cls == "shrub" else max(g + 0.3, c[2] - s[2] / 2 - ZPAD)     # no hedge / undergrowth below the crown
        k_s, n_s = lidar_scale(PTS if max(s[:2]) <= 8.0 or trunk is not None else None, c, s, crown["yaw"], allowed, zmin)
        if k_s > 1.0:
            s = [x * k_s for x in s]; note.append(f"crown x{k_s:.2f} to hold {int(SCALE_Q * 100)} % of {n_s} crown points")
        extra = dict(extra, crown_scale=round(k_s, 3), crown_pts=n_s)
        parts = []
        top = c[2] + s[2] / 2
        if cls not in ("shrub", "palm") and trunk is not None and top - g < 2.5:
            cls = "shrub"; note.append(f"crown top only {top - g:.2f} m above ground -> shrub (trunk dropped)")
        if cls == "shrub":
            lo = g - EPS_GROUND; hi = c[2] + s[2] / 2
            if abs((c[2] - s[2] / 2) - lo) > 0.02:
                note.append(f"base {c[2] - s[2] / 2 - g:+.2f} m off ground -> on ground")
            c[2] = (lo + hi) / 2; s[2] = hi - lo
        else:
            if trunk is None:
                raise RuntimeError("tree without trunk")
            cb = c[2] - s[2] / 2
            if cb - g < 0.6:
                # crown reaches (or is buried below) the ground: crown base clipped at the ground, trunk hidden inside the crown
                if cb < g - EPS_GROUND:
                    note.append(f"crown base {cb - g:+.2f} m below ground -> clipped at ground")
                    cb = g - EPS_GROUND; c[2] = (cb + top) / 2; s[2] = top - cb
            ch = s[2]
            # crown must cover the trunk position (keep the measured crown, move it the least so the trunk is inside 0.85 of it)
            d = inside_ell(trunk["x"], trunk["y"], c, s, crown["yaw"])
            if d > 0.85:
                k = 1 - 0.85 / d; dx, dy = (trunk["x"] - c[0]) * k, (trunk["y"] - c[1]) * k; c[0] += dx; c[1] += dy
                note.append(f"crown shifted {math.hypot(dx, dy):.2f} m to cover trunk")
            zb = g - EPS_GROUND
            zt_in = trunk["zt"]; zt = zt_in
            lo_ok, hi_ok = cb + min(0.3, 0.25 * ch), c[2]
            if cb - g < 0.6:
                zt = c[2]; note.append(f"low crown (base {cb - g:+.2f} m over ground): trunk runs from the ground to the crown centre, hidden")
            elif zt < lo_ok:
                zt = lo_ok; note.append(f"trunk top raised {zt - zt_in:.2f} m into crown (crown base gap {cb - zt_in:.2f} m)")
            elif zt > hi_ok:
                zt = hi_ok; note.append(f"trunk top trimmed {zt_in - zt:.2f} m to crown centre")
            if abs(trunk["zb"] - zb) > 0.1:
                note.append(f"trunk foot {trunk['zb'] - g:+.2f} m off ground -> on ground")
            tp = dict(center=[trunk["x"], trunk["y"], (zb + zt) / 2], size=[2 * trunk["r"], 2 * trunk["r"], zt - zb],
                      R=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], shape="cyl", axis=2)
            parts.append(tp)
        shape = "cone" if crown.get("shape") == "cone" else "ell"
        parts.append(dict(center=c, size=s, R=crown["R"], shape=shape))
        C = np.concatenate([corners(p) for p in parts]); lo3, hi3 = C.min(0), C.max(0)
        o = {k: v for k, v in o0.items() if k not in ("parts", "boxes", "_base")}
        o["id"] = oid
        o["boxes"] = [dict(frame=-1, center=((lo3 + hi3) / 2).tolist(), size=(hi3 - lo3).tolist(), R=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])]
        o["parts"] = parts
        o["tree_fix_v21"] = dict(cls=cls, crown=shape, from_ids=sorted(set(src)), ground_z=round(g, 3), ground_src=gsrc, **extra,
                                  notes=note)
        new_objs.setdefault(owner, []).append(o)
        rep["trees"].append(dict(id=oid, cls=cls, crown=shape, from_ids=sorted(set(src)), ground_src=gsrc,
                                 crown_size=[round(x, 2) for x in s], trunk_h=round(parts[0]["size"][2], 2) if cls != "shrub" else 0,
                                 notes=note, **extra))

    def classify(oid, trunk, crown, g):
        if oid in force:
            return force[oid]
        if trunk is None:
            return "shrub"
        top = crown["center"][2] + crown["size"][2] / 2; cb = crown["center"][2] - crown["size"][2] / 2
        w = max(crown["size"][0], crown["size"][1])
        if palm_ok and g is not None and cb - g >= 3.5 and w <= 5.0 and w < 0.6 * (top - g):
            return "palm"
        return "conifer" if oid in cone_ids else "tree"

    for root, mem in comps.items():
        tks = [t for i in mem for t in rec[i][0]]
        crs = [c for i in mem for c in rec[i][1]]
        # trunks closer than 0.8 m = one tree (keep the thicker)
        keep = []
        for t in sorted(tks, key=lambda t: -t["r"]):
            if all(math.hypot(t["x"] - u["x"], t["y"] - u["y"]) > 0.8 for u in keep):
                keep.append(t)
        if len(keep) < len(tks):
            rep["notes"].append(f"{mem}: {len(tks) - len(keep)} duplicate trunk(s) within 0.8 m dropped")
        tks = keep
        owner = mem[0] if not tks else tks[0]["owner"]
        consumed.update(mem)
        if not crs:
            # trunk-only object: no crown evidence -> keep the object unchanged (reported)
            for i in mem:
                new_objs.setdefault(i, []).append(byid[i])
            rep["notes"].append(f"{mem}: trunk without crown parts, kept unchanged")
            continue
        if not tks:
            # tall crown without trunk: give it a trunk under the crown centroid (radius = scene median measured trunk)
            U = unary_union([c["fp"] for c in crs]); ce = U.centroid
            if med_r is None:
                for i in mem:
                    new_objs.setdefault(i, []).append(byid[i])
                rep["notes"].append(f"{mem}: crown without trunk and no measured trunk in scene, kept unchanged"); continue
            g, _ = G.z(ce.x, ce.y)
            tks = [dict(x=ce.x, y=ce.y, r=med_r, zb=g if g is not None else min(c["lo"] for c in crs), zt=min(c["lo"] for c in crs),
                        owner=owner, inferred=True)]
            rep["notes"].append(f"{mem}: crown without trunk -> trunk inferred at crown centroid, r = scene median {med_r:.2f} m")
        src = list(mem)
        if len(tks) == 1:
            t = tks[0]; c, s, R, yaw = union_box(crs)
            crown = dict(center=c, size=s, R=R, yaw=yaw)
            g, _ = G.z(t["x"], t["y"]); cls = classify(owner, t, crown, g)
            if cls == "conifer":
                crown["shape"] = "cone"
            make(owner, owner, t, crown, cls, src, dict(n_crown_in=len(crs), n_trunk_in=1, split=False,
                                                        trunk_inferred=bool(t.get("inferred"))), allowed=allowed_for(mem))
            continue
        # several trunks under one canopy: split the canopy footprint by trunk (Voronoi), one ellipsoid per trunk
        U = unary_union([c["fp"] for c in crs])
        pts = np.array([[t["x"], t["y"]] for t in tks])
        cells = voronoi_cells(pts, U)
        used = {}
        for k, (t, cell) in enumerate(zip(tks, cells)):
            oid = t["owner"] if t["owner"] not in used else f"{t['owner']}_t{used[t['owner']]}"
            used[t["owner"]] = used.get(t["owner"], 0) + 1
            if cell.is_empty or cell.area < 0.5:
                # trunk outside the canopy: its own crowns, else a crown of the neighbouring canopy size is NOT invented -> trunk kept bare
                own = [c for c in crs if c["owner"] == t["owner"] and c["fp"].distance(Point(t["x"], t["y"])) < 1.0]
                if not own:
                    o = byid[t["owner"]]
                    new_objs.setdefault(t["owner"], []).append(dict({kk: vv for kk, vv in o.items() if kk != "parts"}, id=oid, parts=[t["part"]],
                        boxes=[dict(frame=-1, center=t["part"]["center"], size=t["part"]["size"], R=t["part"]["R"])],
                        tree_fix_v21=dict(cls="trunk_only", notes=["trunk outside every crown; kept bare"])))
                    rep["notes"].append(f"{oid}: trunk outside the canopy, kept bare"); continue
                cell = unary_union([c["fp"] for c in own])
            if cell.geom_type != "Polygon":
                pc = Point(t["x"], t["y"]); cell = min(cell.geoms, key=lambda g_: g_.distance(pc))
            hit = [c for c in crs if c["fp"].intersection(cell).area > 0.1 * cell.area] or crs
            lo = min(c["lo"] for c in hit); hi = max(c["hi"] for c in hit)
            yh = yaw_of(hit[0]["part"]["R"])
            c, s, R, yaw, ratio = ell_from_poly(cell, lo, hi, yh)
            crown = dict(center=c, size=s, R=R, yaw=yaw)
            g, _ = G.z(t["x"], t["y"]); cls = classify(oid, t, crown, g)
            if cls == "conifer":
                crown["shape"] = "cone"
            make(t["owner"], oid, t, crown, cls, src, dict(n_crown_in=len(crs), n_trunk_in=len(tks), split=True,
                                                           cell_area=round(cell.area, 1)), allowed=allowed_for(mem).intersection(cell.buffer(0.5)))
    for i in shrubs:
        tr, cr = rec[i]
        if not cr:
            new_objs.setdefault(i, []).append(byid[i]); continue
        c, s, R, yaw = union_box(cr)
        consumed.add(i)
        make(i, i, None, dict(center=c, size=s, R=R, yaw=yaw), "shrub", [i], dict(n_crown_in=len(cr), n_trunk_in=0, split=False),
             allowed=allowed_for([i]))

    out = []
    for o in objs:
        if o["id"] in consumed or o["id"] in byid:
            out += new_objs.pop(o["id"], [])
        else:
            out.append(o)
    for v in new_objs.values():
        out += v
    ids = [o["id"] for o in out]
    assert len(ids) == len(set(ids)), "duplicate ids"
    sc2 = dict(sc, objects=out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(sc2, open(a.out, "w"))
    from collections import Counter
    rep["n_tree_objects_out"] = sum(1 for o in out if "tree_fix_v21" in o)
    rep["classes"] = dict(Counter(t["cls"] for t in rep["trees"]))
    rep["n_split_trees"] = sum(1 for t in rep["trees"] if t.get("split"))
    rep["n_merged_crowns_in"] = sum(t.get("n_crown_in", 0) for t in rep["trees"] if not t.get("split"))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    print(key, "trees in", len(T), "out", rep["n_tree_objects_out"], rep["classes"], "split", rep["n_split_trees"], "notes", len(rep["notes"]))


if __name__ == "__main__":
    main()
