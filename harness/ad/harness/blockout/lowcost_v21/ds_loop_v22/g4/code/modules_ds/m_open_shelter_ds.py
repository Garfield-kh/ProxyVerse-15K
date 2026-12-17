

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
from _ds_input_policy import default_ds_staging
import argparse
import copy
import itertools
import json
import math
import os
from _class_io_ds import ds_file, materials, label_files, write_entities, tag_changes
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union
from shapely.errors import GEOSException

NAME = "m_open_shelter_ds"
GROUND = {"road", "sidewalk", "terrain", "ground", "parking", "other_ground",
          "lane_marking", "crosswalk", "curb"}
STRUCTURE = {"building", "wall", "fence", "pole", "traffic_sign", "traffic_light"}
BUILDING = {"building", "house", "wall"}

D44_GROUND = {"terrain", "road", "sidewalk", "ground", "drivable_area", "grass",
              "carpark", "parking", "path", "walkway", "lane"}
D44_OVERLAY = {"crosswalk", "marking", "roadmarking", "curb", "ped_crossing", "median", "island"}
DRIVABLE = {"road", "drivable_area", "drivable", "lane", "parking", "carpark", "driveway"}
CELL = 0.5
SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))

def category(o):
    return str(o.get("category", "")).lower()

def protected(o):
    return any(w in category(o) for w in BUILDING)

def hull(xy):
    p = MultiPoint(np.asarray(xy, float)).convex_hull
    return p if p.area > 1e-8 else p.buffer(0.01, cap_style=2)

def vertices(p):
    c, s = np.asarray(p["center"], float), np.asarray(p["size"], float)
    return c + (SIGNS * s / 2) @ np.asarray(p.get("R", np.eye(3)), float).T

def primitives(o):

    if o.get("kind") in ("dynamic", "human"):
        return []
    out = []
    if "poly" in o:
        v = np.asarray(o["poly"], float)
        if v.ndim != 2 or len(v) < 3 or v.shape[1] < 3:
            return []
        h, th = float(o.get("height") or 0), float(o.get("thickness") or 0.05)
        xy = hull(v[:, :2])
        lo, hi = float(v[:, 2].min()), float(v[:, 2].max())
        if h > .3:
            hi += h
        else:
            lo -= th / 2
            hi += th / 2
        sv = np.linalg.svd(v - v.mean(0), full_matrices=False)[2]
        up = abs(float(sv[-1, 2]))
        out.append(dict(path="poly", fp=xy, lo=lo, hi=hi, up=up,
                        horizontal=h <= .3 and up >= .98 and np.ptp(v[:, 2]) <= .3,
                        v=v))
    else:
        field = "parts" if o.get("parts") else "boxes"
        for i, p in enumerate(o.get(field) or []):
            if not all(k in p for k in ("center", "size")):
                continue
            v = vertices(p)
            R = np.asarray(p.get("R", np.eye(3)), float)
            s = np.asarray(p["size"], float)
            a = int(np.argmin(s))
            out.append(dict(path=f"{field}:{i}", fp=hull(v[:, :2]),
                            lo=float(v[:, 2].min()), hi=float(v[:, 2].max()),
                            role=p.get("role", p.get("sub", "")),
                            up=abs(float(R[2, a])),
                            horizontal=s[a] <= .5 and abs(R[2, a]) >= .98,
                            v=v))
    for p in out:
        r = np.asarray(p["fp"].minimum_rotated_rectangle.exterior.coords)[:4]
        sides = np.linalg.norm(np.roll(r, 1, axis=0) - r, axis=1)
        p["width"], p["length"] = float(sides.min()), float(sides.max())
    return out

class Evidence:

    def __init__(self, xyz, sem, classes, tracks=()):
        self.xyz = np.asarray(xyz, float)
        self.sem = np.asarray(sem)
        self.classes = tuple(str(c) for c in classes)
        self.tracks = tracks
        g = self.xyz[self.mask(GROUND)]
        self.ground_points = g
        self.gtree = cKDTree(g[:, :2]) if len(g) else None
        if len(g):
            ij = np.floor(g[:, :2]).astype(np.int64)
            _, inv = np.unique(ij, axis=0, return_inverse=True)
            order = np.lexsort((g[:, 2], inv))
            _, st, ct = np.unique(inv[order], return_index=True, return_counts=True)
            ix = order[st + (ct * .1).astype(int)]
            self.gc = ij[ix] + .5
            self.gz = g[ix, 2]
            self.grid_tree = cKDTree(self.gc)
        else:
            self.grid_tree = None

    def mask(self, names):
        return np.isin(self.sem, [i for i, c in enumerate(self.classes) if c in names])

    def ground(self, xy):
        xy = np.atleast_2d(xy)[:, :2]
        if self.grid_tree is None:
            return np.full(len(xy), np.nan), np.full(len(xy), np.inf)
        d, ix = self.grid_tree.query(xy)
        return self.gz[ix], d

    def foot(self, xy):

        if self.gtree is None:
            return None
        ix = self.gtree.query_ball_point(xy, .7)
        if len(ix) < 3:
            return None
        z = self.ground_points[ix, 2]
        if np.percentile(z, 90) - np.percentile(z, 10) > .4:
            return None
        return float(np.percentile(z, 10))

def load_evidence(staging, key):
    mat = materials(staging, key)
    with np.load(ds_file(mat / "points_static_sem.npz", mat), allow_pickle=False) as d:
        xyz, sem, classes = d["xyz"], d["sem"], d["seg_classes"]
    tracks = []
    for f in label_files(staging, key):
        data = json.loads(f.read_text())
        tracks.extend(data if isinstance(data, list) else data.get("objects", []))
    return Evidence(xyz, sem, classes, tracks)

def polygons(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for x in getattr(g, "geoms", ()) for p in polygons(x)]

def robust_union(parts):

    try:
        return unary_union(parts)
    except GEOSException:
        from shapely import union_all
        return union_all(parts, grid_size=1e-6)

def slab_polygon(o):
    v = np.asarray(o.get("poly", []), float)
    if v.ndim != 2 or len(v) < 3 or v.shape[1] < 2:
        return None
    p = Polygon(v[:, :2])
    return p if p.is_valid else p.buffer(0)

class D44Guard:

    def __init__(self, scene):
        self.building_objects = self.buildings(scene)
        self.surface_objects = self.surfaces(scene)
        self.ground, self.overlay = self.surface_unions(self.surface_objects)
        self.before = self.detect(scene)

    @staticmethod
    def buildings(scene):
        return [o for o in scene["objects"] if any(w in category(o) for w in
                ("building", "wall", "house", "facade"))]

    @staticmethod
    def surfaces(scene):
        return [o for o in scene["objects"] if o.get("kind") == "stuff" and
                "poly" in o and not o.get("height") and category(o) in D44_GROUND | D44_OVERLAY]

    @staticmethod
    def surface_unions(objects):
        ground, overlay = [], []
        for o in objects:
            p = slab_polygon(o)
            if p is not None and not p.is_empty:
                (ground if category(o) in D44_GROUND else overlay).append(p)
        return (robust_union(ground).buffer(.02).buffer(-.02) if ground else None,
                robust_union(overlay).buffer(.02).buffer(-.02) if overlay else None)

    def detect(self, scene):
        surface_objects = self.surfaces(scene)
        U, OV = ((self.ground, self.overlay) if surface_objects == self.surface_objects
                 else self.surface_unions(surface_objects))
        if U is None:
            return []
        bs = []
        for o in scene["objects"]:
            if not any(w in category(o) for w in ("building", "wall", "house", "facade")):
                continue
            if "poly" in o and o.get("kind") == "stuff" and not o.get("height"):
                continue
            if "poly" in o:
                p = slab_polygon(o)
                if p is not None and not p.is_empty:
                    bs.append(p)
            else:
                bs.extend(p["fp"].buffer(0) for p in primitives(o))
        B = robust_union(bs) if bs else None
        near = [b for b in polygons(B) if b.distance(U) <= 2.]
        GB = robust_union([U] + near).buffer(0) if near else U
        bay = GB.buffer(12., quad_segs=4).buffer(-12., quad_segs=4).buffer(0).difference(GB)
        if B is not None:
            bay = bay.difference(B)
        if OV is not None:
            bay = bay.difference(OV)
        hits = [dict(kind="GROUND_BAY", fp=q) for q in polygons(bay) if q.area >= 20.]
        for g in polygons(GB):
            for ring in g.interiors:
                h = Polygon(ring)
                if h.area < 1.:
                    continue
                un = h.difference(B) if B is not None else h
                if OV is not None:
                    un = un.difference(OV)
                if un.area >= 1.:
                    hits.append(dict(kind="GROUND_HOLE", fp=un))
        return hits

    def check(self, scene):
        identical = (self.buildings(scene) == self.building_objects and
                     self.surfaces(scene) == self.surface_objects)
        after = self.before if identical else self.detect(scene)
        new = []
        for kind in ("GROUND_HOLE", "GROUND_BAY"):
            old = [h["fp"] for h in self.before if h["kind"] == kind]
            current = [h for h in after if h["kind"] == kind]
            for h in current:
                if not any(h["fp"].intersection(p).area >= .5 * min(h["fp"].area, p.area)
                           for p in old):
                    new.append(dict(kind=kind, area=float(h["fp"].area),
                                    xy=list(h["fp"].representative_point().coords[0])))
            if len(current) > len(old) and not any(h["kind"] == kind for h in new):
                new.append(dict(kind=kind, why="D44 count increased"))
        return not new, dict(before=len(self.before), after=len(after), new_hits=new,
                             before_by_kind={k:sum(h["kind"] == k for h in self.before)
                                             for k in ("GROUND_HOLE", "GROUND_BAY")},
                             after_by_kind={k:sum(h["kind"] == k for h in after)
                                            for k in ("GROUND_HOLE", "GROUND_BAY")})

def ground_replacements(scene, proposed, bad, ev):

    additions, records = [], []
    ids = {o.get("id") for o in proposed["objects"]}
    def surface_z(q):
        z = ev.foot(q)
        if z is not None:
            return z

        if ev.gtree is None:
            return None
        ix=ev.gtree.query_ball_point(q,2.)
        if len(ix)<8:
            return None
        values=ev.ground_points[ix,2]
        if np.percentile(values,90)-np.percentile(values,10)>.6:
            return None
        return float(np.percentile(values,10))
    for b in bad:
        o = scene["objects"][b["object_index"]]
        if not protected(o):
            continue
        for p in primitives(o):
            if p["path"] != b["path"]:
                continue
            fp = slab_polygon(o) if p["path"] == "poly" else p["fp"]
            if fp is None or fp.geom_type != "Polygon" or fp.interiors or fp.area < .05:
                return None, []
            xy = np.asarray(fp.exterior.coords)[:-1]
            z = [surface_z(q) for q in xy]
            middle = surface_z(np.asarray(fp.representative_point().coords[0]))
            if middle is None or any(v is None for v in z):
                return None, []
            z = np.asarray(z)
            edge = np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
            if np.ptp(np.r_[z,middle]) > .4 or np.any(np.abs(np.roll(z,-1)-z) > .3*np.maximum(edge,.01)):
                return None, []
            n=0
            while f"{NAME}_ground_{n:03d}" in ids:
                n+=1
            oid=f"{NAME}_ground_{n:03d}";ids.add(oid)
            why="LiDAR-grounded intact former shelter-wall footprint; preserve D44 ground coverage during wall absorption"
            new=dict(id=oid,category="terrain",kind="stuff",thickness=.12,
                     poly=np.column_stack([xy,z]).tolist(),src=NAME,provenance=why)
            additions.append(new)
            records.append(dict(id=oid,action="add_ground_support",why=why,
                                evidence=dict(source_id=o.get("id"),path=p["path"],area=float(fp.area),
                                              ground_z=z.tolist(),centre_ground_z=middle)))
    return dict(proposed,objects=proposed["objects"]+additions),records

def roof_layers(scene, ev):

    X = ev.xyz
    g, gd = ev.ground(X[:, :2])
    h = X[:, 2] - g
    good = ev.mask(STRUCTURE) & (h >= 2) & (h <= 6) & (gd <= 3)

    for o in scene["objects"]:
        if category(o) not in ("building", "house"):
            continue
        for p in primitives(o):
            if p["width"] <= .6 or p["horizontal"]:
                continue
            xmin, ymin, xmax, ymax = p["fp"].bounds
            ix = np.flatnonzero(good & (X[:, 0] >= xmin) & (X[:, 0] <= xmax) &
                                (X[:, 1] >= ymin) & (X[:, 1] <= ymax) &
                                (X[:, 2] >= p["lo"] - .1) & (X[:, 2] <= p["hi"] + .1))
            if len(ix):

                q = np.asarray(p["fp"].exterior.coords)[:-1]
                good[ix[inside_convex(X[ix, :2], q)]] = False
    R, hr = X[good], h[good]
    if len(R) < 20:
        return []
    mb = ev.mask({"building", "wall", "fence"}) & (h >= .5) & (h < 2)
    ub, cb = np.unique(np.floor(X[mb, :2] / CELL).astype(int), axis=0, return_counts=True)
    below = {tuple(x): int(n) for x, n in zip(ub, cb)}
    ij = np.floor(R[:, :2] / CELL).astype(int)
    uc, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    _, starts, counts = np.unique(inv[order], return_index=True, return_counts=True)
    cells = {}
    for ci, st, n in zip(range(len(uc)), starts, counts):
        if n < 3 or below.get(tuple(uc[ci]), 0) > .5 * n:
            continue
        ix = order[st:st+n]
        zz = R[ix, 2]
        if np.percentile(zz, 90) - np.percentile(zz, 10) <= .5:
            cells[tuple(uc[ci])] = (float(np.median(zz)), float(np.median(hr[ix])), int(n))

    remaining = set(cells)
    offsets = [(a, b) for a in range(-3, 4) for b in range(-3, 4) if a or b]
    roofs = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        comp, queue = [seed], [seed]
        while queue:
            x, y = queue.pop()
            for dx, dy in offsets:
                n = (x+dx, y+dy)
                if n in remaining and abs(cells[n][0] - cells[(x, y)][0]) <= .5:
                    remaining.remove(n)
                    comp.append(n)
                    queue.append(n)
        if len(comp) * CELL**2 < 4:
            continue
        comp.sort()
        Q = (np.asarray(comp, float) + .5) * CELL
        zr = np.array([cells[c][0] for c in comp])

        if np.percentile(zr, 90) - np.percentile(zr, 10) > .6:
            continue
        cen = Q.mean(0)
        _, evec = np.linalg.eigh(np.cov((Q-cen).T))
        u = evec[:, -1]
        if u[0] < 0 or (abs(u[0]) < 1e-12 and u[1] < 0):
            u = -u
        nv = np.array([-u[1], u[0]])
        t, s = (Q-cen) @ u, (Q-cen) @ nv
        L, W = float(np.ptp(t) + CELL), float(np.ptp(s) + CELL)
        fill = len(Q) * CELL**2 / (L*W)
        if W < 1.2 or W > 8 or L > 60 or fill < .35:
            continue
        rc = cen + u*(t.max()+t.min())/2 + nv*(s.max()+s.min())/2
        zroof = float(np.median(zr))
        fp = Polygon([rc + a*L/2*u + b*W/2*nv for a, b in ((-1,-1),(1,-1),(1,1),(-1,1))])
        roofs.append(dict(xy=rc.tolist(), u=u.tolist(), nv=nv.tolist(), L=L, W=W,
                          z=zroof, height=float(np.median([cells[c][1] for c in comp])),
                          cells=len(Q), points=sum(cells[c][2] for c in comp), fill=fill,
                          layer_p90_p10=float(np.percentile(zr,90)-np.percentile(zr,10)),
                          footprint=list(map(list, fp.exterior.coords))[:-1]))
    return sorted(roofs, key=lambda r: (r["xy"][0], r["xy"][1], r["z"]))

def inside_convex(xy, q):
    edge = np.roll(q, -1, axis=0) - q
    cross = edge[None, :, 0] * (xy[:, None, 1]-q[None, :, 1]) - edge[None, :, 1] * (xy[:, None, 0]-q[None, :, 0])
    return np.all(cross >= -1e-8, axis=1) | np.all(cross <= 1e-8, axis=1)

def roof_entities(scene, roof):
    fp, z = Polygon(roof["footprint"]), roof["z"]
    bad, candidates, covered = [], [], []
    for oi, o in enumerate(scene["objects"]):
        cat = category(o)
        if not (protected(o) or any(w in cat for w in ("canopy", "shelter"))):
            continue
        for p in primitives(o):
            overlap = fp.intersection(p["fp"]).area
            if not overlap:
                continue
            is_canopy = any(w in cat for w in ("canopy", "shelter"))
            if is_canopy and p.get("role") in ("post", "bench_seat", "bench_leg"):
                continue
            if p["horizontal"] and abs((p["lo"]+p["hi"])/2-z) <= .5:
                candidates.append(dict(id=o.get("id"), object_index=oi, path=p["path"],
                                       roof_coverage=overlap/fp.area,
                                       entity_coverage=overlap/max(p["fp"].area,1e-9)))
                covered.append(fp.intersection(p["fp"]))
                continue
            frac = overlap/max(p["fp"].area, 1e-9)
            thin = p["width"] <= .6 or (is_canopy and (p["hi"]-p["lo"] > .3 or p["horizontal"]))
            top_ok=(p["lo"] <= z+.8) if is_canopy else (p["hi"] <= z+.8)
            if frac >= .5 and thin and p["length"] >= 1 and p["hi"] > z-roof["height"]+.5 and top_ok:
                bad.append(dict(id=o.get("id"), object_index=oi, path=p["path"],
                                overlap_fraction=frac, width=p["width"], top=p["hi"],
                                why="thin wall/tilted or misplaced canopy inside LiDAR open roof"))

    combined=unary_union(covered).area/fp.area if covered else 0.
    correct=[dict(p,combined_roof_coverage=combined) for p in candidates
             if max(p["roof_coverage"],p["entity_coverage"],combined)>=.5-1e-8]
    return bad, correct

def detect(scene, evidence, roofs=None):

    out = []
    for roof in (roof_layers(scene, evidence) if roofs is None else roofs):
        bad, correct = roof_entities(scene, roof)
        if bad or not correct:
            out.append(dict(code="OPEN_SHELTER", **roof,
                            ids=list(dict.fromkeys(p["id"] for p in bad)),
                            offending=bad, correct_canopies=correct,
                            reason="wall_or_tilted_plane" if bad else "missing_horizontal_roof"))
    return out

def part(role, shape, c, s, u=(1., 0.), provenance=""):
    u = np.asarray(u)
    R = [[float(u[0]), float(-u[1]), 0.], [float(u[1]), float(u[0]), 0.], [0., 0., 1.]]
    p=dict(role=role, shape=shape, center=list(map(float,c)), size=list(map(float,s)),
           R=R, rgb=[.55,.56,.58] if role != "bench_seat" else [.45,.33,.22],
           provenance=provenance)
    if shape=="cyl":
        p["axis"]=2
    return p

def envelope(parts, u=None):
    v = np.concatenate([vertices(p) for p in parts])
    R = np.eye(3)
    if u is not None:
        R[:2, 0], R[:2, 1] = u, [-u[1], u[0]]
    local = v @ R
    lo, hi = local.min(0), local.max(0)
    return dict(frame=-1, center=(((lo+hi)/2) @ R.T).tolist(),
                size=(hi-lo).tolist(), R=R.tolist())

def static_obstacles(scene, ignore=()):
    ignore = set(ignore)
    out = []
    for o in scene["objects"]:
        if category(o) in GROUND | {"marking", "grass", "drivable_area", "lane", "crosswalk", "plaza", "path"}:
            continue
        for p in primitives(o):
            if (o.get("id"), p["path"]) not in ignore:
                out.append(dict(p, id=o.get("id"), source="static"))
    return out

def vehicle_obstacles(scene, ev, roof):

    rfp = Polygon(roof["footprint"]).buffer(2)
    xmin, ymin, xmax, ymax = rfp.bounds
    objects = list(ev.tracks) + [o for o in scene["objects"] if o.get("kind") == "dynamic"]
    out = []
    for o in objects:
        cls = str(o.get("cls", o.get("category", ""))).lower()
        if not any(w in cls for w in ("vehicle", "car", "truck", "bus", "trailer", "train", "motorcycle", "bicycle", "cyclist", "rider")):
            continue
        track = o.get("track") or o.get("boxes") or []
        track = sorted(track, key=lambda b: b.get("f", b.get("frame", -1)))
        last = None
        for b in track:
            if not all(k in b for k in ("center", "size")):
                continue

            v = vertices(b)
            vv = np.concatenate([last, v]) if last is not None else v
            last = v
            lo, hi = vv.min(0), vv.max(0)
            if hi[0] < xmin or lo[0] > xmax or hi[1] < ymin or lo[1] > ymax:
                continue
            fp = hull(vv[:, :2]).buffer(.3, join_style=2)
            if fp.intersects(rfp):

                out.append(dict(fp=fp, lo=-math.inf, hi=math.inf,
                                id=o.get("id"), source="GT_vehicle_swept"))
    return out

def road_obstacles(scene, roof):

    region = Polygon(roof["footprint"]).buffer(.1)
    xmin, ymin, xmax, ymax = region.bounds
    pieces = []
    for o in scene["objects"]:
        if category(o) not in DRIVABLE or o.get("kind") != "stuff" or "poly" not in o:
            continue
        v = np.asarray(o["poly"], float)
        if len(v) < 3 or v[:, 0].max() < xmin or v[:, 0].min() > xmax or v[:, 1].max() < ymin or v[:, 1].min() > ymax:
            continue
        p = slab_polygon(o)
        if p is not None and p.intersects(region):
            pieces.extend(polygons(p.intersection(region)))
    return [dict(fp=p, lo=-math.inf, hi=math.inf, id=None,
                 source="road_drivable_footprint") for p in polygons(unary_union(pieces))]

def collides(p, obstacles, clearance=.02):
    v = vertices(p)
    fp = hull(v[:, :2]).buffer(clearance, join_style=2)
    lo, hi = v[:, 2].min(), v[:, 2].max()
    for ob in obstacles:
        if hi <= ob["lo"]+1e-6 or lo >= ob["hi"]-1e-6:
            continue
        if fp.intersection(ob["fp"]).area > 1e-7:
            return dict(id=ob["id"], source=ob["source"])
    return None

def safe_roof(roof, obstacles):

    rc, u, nv = (np.asarray(roof[k]) for k in ("xy", "u", "nv"))
    L, W, z = (roof[k] for k in ("L", "W", "z"))
    bounds = []
    for ob in obstacles:
        if ob["hi"] <= z-.08 or ob["lo"] >= z+.08:
            continue
        if not ob["fp"].intersects(Polygon(roof["footprint"]).buffer(.05)):
            continue

        blocked = ob["fp"].intersection(Polygon(roof["footprint"]).buffer(.05))
        if blocked.area <= 1e-9:
            continue
        q = np.asarray(blocked.convex_hull.exterior.coords)[:, :2] - rc
        t, s = q@u, q@nv
        bounds.append((float(t.min()-.06), float(t.max()+.06), float(s.min()-.06), float(s.max()+.06)))
    candidates = [(-L/2, L/2, -W/2, W/2)]
    area = lambda q: (q[1]-q[0])*(q[3]-q[2])
    for a,b,c,d in sorted(bounds):
        nxt = []
        for x0,x1,y0,y1 in candidates:
            if b <= x0 or a >= x1 or d <= y0 or c >= y1:
                nxt.append((x0,x1,y0,y1))
                continue
            for q in ((x0,min(a,x1),y0,y1),(max(b,x0),x1,y0,y1),
                      (x0,x1,y0,min(c,y1)),(x0,x1,max(d,y0),y1)):
                if q[1]-q[0] >= 1.2 and q[3]-q[2] >= 1.2 and area(q) >= .5*L*W:
                    nxt.append(q)
        candidates = sorted(set(nxt), key=lambda q: (-area(q),q))[:64]
        if not candidates:
            return None
    for q in sorted(candidates, key=lambda q: (-area(q),q)):
        x0,x1,y0,y1 = q
        c = rc + (x0+x1)/2*u + (y0+y1)/2*nv
        p = part("roof", "box", [*c,z], [x1-x0,y1-y0,.16], u,
                 "fitted: nonvegetation LiDAR thin open roof layer; collision-safe rectangle")
        if not collides(p, obstacles):
            return p
    return None

def column_candidates(ev, roof_part):

    X = ev.xyz
    rc = np.asarray(roof_part["center"][:2])
    R = np.asarray(roof_part["R"])
    u, nv = R[:2,0], R[:2,1]
    L,W,_ = roof_part["size"]
    z = roof_part["center"][2]
    q = X[:,:2]-rc
    g,_ = ev.ground(X[:,:2])
    k = ev.mask(STRUCTURE) & (X[:,2] > g+.3) & (X[:,2] < z-.2) & (np.abs(q@u)<=L/2) & (np.abs(q@nv)<=W/2)
    P = X[k]
    if not len(P):
        return []
    ij = np.floor(P[:,:2]/.25).astype(int)
    keys, inv = np.unique(ij,axis=0,return_inverse=True)
    inv = inv.reshape(-1)
    lookup = {tuple(x):i for i,x in enumerate(keys)}
    remaining = set(lookup)
    comps = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        queue, group = [seed],[lookup[seed]]
        while queue:
            x,y=queue.pop()
            for dx,dy in itertools.product((-1,0,1),repeat=2):
                n=(x+dx,y+dy)
                if n in remaining:
                    remaining.remove(n);queue.append(n);group.append(lookup[n])
        comps.append(group)
    out=[]
    for comp in comps:
        Q=P[np.isin(inv,comp)]
        if len(Q)<5:
            continue
        xy=Q[:,:2].mean(0)
        foot=ev.foot(xy)
        local=xy-rc
        edge=min(L/2-abs(local@u),W/2-abs(local@nv))
        if foot is not None and edge <= .6 and np.ptp(Q[:,2]) >= .5*(z-foot) and np.percentile(np.linalg.norm(Q[:,:2]-xy,axis=1),90)<=.3:
            out.append(xy)
    return sorted(out,key=lambda xy:tuple(xy))

def open_shelter_parts(ev, roof_part, obstacles):

    rc = np.asarray(roof_part["center"][:2])
    R = np.asarray(roof_part["R"])
    u,nv = R[:2,0],R[:2,1]
    L,W,_=roof_part["size"]
    top=roof_part["center"][2]-.08
    parts=[roof_part]
    fitted=column_candidates(ev,roof_part)
    candidates=[(p,"LiDAR column") for p in fitted]
    nl=max(2,int(math.ceil((L-.4)/3.5))+1)
    candidates += [(rc+t*u+ss*(W/2-.2)*nv,"corner/edge fallback")
                   for ss in (-1,1) for t in np.linspace(-(L/2-.2),L/2-.2,nl)]
    accepted=[]
    for xy,how in candidates:
        if any(np.linalg.norm(xy-p)<.4 for p in accepted):
            continue

        offsets=(0.,) if how=="LiDAR column" else (0.,.25,-.25,.5,-.5)
        for delta in offsets:
            pxy=xy+delta*u
            local=pxy-rc
            if abs(local@u)>L/2-.09 or abs(local@nv)>W/2-.09:
                continue
            if any(np.linalg.norm(pxy-p)<.4 for p in accepted):
                continue
            pg=ev.foot(pxy)
            if pg is None or not 1.5 <= top-pg <= 6.5:
                continue
            p=part("post","cyl",[*pxy,(pg+top)/2],[.12,.12,top-pg],u,
                   "fitted: "+how+" under measured roof; foot=local LiDAR ground p10")
            if collides(p,obstacles):
                continue
            parts.append(p);accepted.append(pxy)
            break
    if len(accepted)<2:
        return None,dict(why="fewer than two grounded collision-free supports", posts=len(accepted))
    projections=(np.asarray(accepted)-rc)@u
    if np.ptp(projections)<.4*L:
        return None,dict(why="support columns do not span the roof",posts=len(accepted))

    road=ev.xyz[ev.mask({"road"}),:2]
    road=road[np.linalg.norm(road-rc,axis=1)<20]
    road_side=float(np.sign(np.mean((road-rc)@nv))) if len(road)>=20 else 0.
    bench_why="no road evidence"
    if road_side:
        bl=min(L-.8,max(1.2,.6*L))
        bc=rc-road_side*(W/2-.55)*nv
        bg=ev.foot(bc)
        if bg is not None:
            bench=[part("bench_seat","box",[*bc,bg+.45],[bl,.4,.1],u,
                        "fitted: seat on the measured shelter edge away from LiDAR road")]
            for end in (-1,1):
                lp=bc+end*(bl/2-.18)*u
                lg=ev.foot(lp)
                if lg is None or not .2<=bg+.4-lg<=.65:
                    bench=[];break
                bench.append(part("bench_leg","box",[*lp,(lg+bg+.4)/2],[.12,.32,bg+.4-lg],u,
                                  "fitted: bench support foot=local LiDAR ground p10"))

            own=[dict(fp=hull(vertices(p)[:,:2]),lo=vertices(p)[:,2].min(),hi=vertices(p)[:,2].max(),
                      id="new_post",source="shelter_post") for p in parts[1:]]
            if bench and not any(collides(p,obstacles+own) for p in bench):
                parts+=bench;bench_why="bench added away from road"
            else:
                bench_why="bench omitted: collision or uncertain local ground"
        else:
            bench_why="bench omitted: no local ground"
    return parts,dict(posts=len(accepted),lidar_columns=len(fitted),bench=bench_why)

def absorb_walls(scene, bad):

    drop={}
    for b in bad:
        drop.setdefault(b["id"],set()).add(b["path"])
    objects=[]
    changes=[]
    for o in scene["objects"]:
        paths=drop.get(o.get("id"))
        if not paths:
            objects.append(o);continue
        rec=dict(id=o.get("id"),action="remove",why="absorb thin wall/tilted shelter piece under measured open roof",
                 evidence=[b for b in bad if b["id"]==o.get("id")])
        if "poly" in paths:
            changes.append(rec);continue
        new=copy.deepcopy(o)
        for field in ("parts","boxes"):
            if field in new:
                new[field]=[p for i,p in enumerate(new[field]) if f"{field}:{i}" not in paths]
        if new.get("parts"):
            new["boxes"]=[envelope(new["parts"])]
            rec["action"]="remove_offending_parts"
            objects.append(new)
        elif new.get("boxes") and not o.get("parts"):
            rec["action"]="remove_offending_boxes";objects.append(new)
        changes.append(rec)
    return dict(scene,objects=objects),changes

def fix(scene, ev, frozen=False, hits=None):
    result=scene
    changes,skipped=[],[]
    initial=detect(scene,ev) if hits is None else hits
    ids={o.get("id") for o in scene["objects"]}
    d44 = None
    for hit in initial:
        bad,correct=roof_entities(result,hit)
        if not bad and correct:
            continue
        if frozen and (bad or correct):
            skipped.append(dict(xy=hit["xy"],why="frozen key: existing building/wall/canopy left untouched",ids=[b["id"] for b in bad]))
            continue

        proposed,removed=absorb_walls(result,bad)
        ground_changes=[]

        if removed and any(protected(result["objects"][b["object_index"]]) for b in bad):
            if d44 is None:
                d44 = D44Guard(scene)
            ok, guard_log = d44.check(proposed)
            if not ok:
                supported,ground_changes=ground_replacements(result,proposed,bad,ev)
                if supported is not None:
                    ok, support_log=d44.check(supported)
                    if ok:
                        proposed=supported
                    else:
                        guard_log["replacement_check"]=support_log
                if not ok:
                    skipped.append(dict(xy=hit["xy"],why="D44: no supported intact wall-footprint replacement avoids a new ground hole/bay",
                                        evidence=guard_log))
                    continue
        if correct:
            result=proposed;changes+=removed+ground_changes
            continue
        planar = road_obstacles(proposed,hit)+vehicle_obstacles(proposed,ev,hit)
        obstacles=static_obstacles(proposed)+planar
        rp=safe_roof(hit,obstacles)
        if rp is None:
            skipped.append(dict(xy=hit["xy"],why="no collision-free roof rectangle retaining half the measured roof"))
            continue
        parts,info=open_shelter_parts(ev,rp,obstacles)
        if parts is None:
            skipped.append(dict(xy=hit["xy"],**info));continue

        box = envelope(parts,np.asarray(rp["R"])[:2,0])
        invalid = [dict(role=p.get("role"), **ob) for p in parts+[box]
                   if (ob := collides(p,planar,clearance=0.))]
        if invalid:
            skipped.append(dict(xy=hit["xy"],why="road/GT footprint veto",evidence=invalid));continue
        n=0
        while f"{NAME}_{n:03d}" in ids:
            n+=1
        oid=f"{NAME}_{n:03d}";ids.add(oid)
        provenance=(f"fitted: LiDAR thin roof layer ({hit['cells']} cells, {hit['points']} points, "
                    f"p90-p10 {hit['layer_p90_p10']:.3f} m, open beneath); "
                    f"roof z {hit['z']:.3f} m; {info['posts']} grounded posts; "
                    "static solids, road/drivable footprints and swept GT vehicle/cyclist footprints (0.3 m margin) checked; "+info["bench"])
        new=dict(id=oid,category="canopy",kind="static",template="shelter.open",parts=parts,
                 boxes=[box],provenance=provenance,src=NAME)
        proposed=dict(proposed,objects=proposed["objects"]+[new])

        nb,nc=roof_entities(proposed,hit)
        if nb or not nc:
            skipped.append(dict(xy=hit["xy"],why="candidate does not fully resolve detector"));continue
        result=proposed;changes+=removed+ground_changes
        changes.append(dict(id=oid,action="add_open_shelter",why=provenance,
                            evidence=dict(roof=hit,support=info,road_gt_footprints_clear=True,
                                          gt_margin_m=.3,roof_area_retained=rp["size"][0]*rp["size"][1]/(hit["L"]*hit["W"]))))
    return result,changes,skipped

def preserve_source_entities(source, original, result):

    if original == result:
        return source
    assert {k:v for k,v in original.items() if k!="objects"} == {k:v for k,v in result.items() if k!="objects"}
    dec=json.JSONDecoder()
    def ws(i):
        while i<len(source) and source[i].isspace():
            i+=1
        return i
    i=ws(0)+1
    while True:
        key,end=dec.raw_decode(source,ws(i))
        i=ws(end)
        assert source[i]==":"
        start=ws(i+1)
        if key=="objects":
            break
        _,i=dec.raw_decode(source,start)
        i=ws(i)
        assert source[i]==","
        i+=1
    assert source[start]=="["
    i=ws(start+1)
    raw={}
    while source[i]!="]":
        obj,end=dec.raw_decode(source,i)
        raw[obj.get("id")]=(obj,source[i:end])
        i=ws(end)
        if source[i]==",":
            i=ws(i+1)
        else:
            assert source[i]=="]"
    end=i+1
    encoded=[]
    for obj in result["objects"]:
        old=raw.get(obj.get("id"))
        encoded.append(old[1] if old and old[0]==obj else json.dumps(obj,separators=(",",":"),ensure_ascii=False,allow_nan=False))
    return source[:start]+"["+",".join(encoded)+"]"+source[end:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--staging", default=default_ds_staging())
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--detect-only", action="store_true")
    a = ap.parse_args()
    source = ds_file(a.inp).read_bytes().decode("utf-8")
    scene = json.loads(source)
    ev = load_evidence(a.staging, a.key)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"scene.json").exists() or (out/(NAME+"_log.json")).exists():
        raise FileExistsError("refuse to overwrite existing scene or module log in "+str(out))
    hits = detect(scene, ev)
    log=dict(module=NAME,key=a.key,frozen=a.frozen,detect_only=a.detect_only,
             detect_before=len(hits),hits_before=hits,changes=[],skipped=[])
    if a.detect_only:
        after=hits
    else:
        result,changes,skipped=fix(scene,ev,a.frozen,hits)
        result=tag_changes(scene,result,NAME)
        after=detect(result,ev)
        log.update(changes=changes,skipped=skipped)
        guard=D44Guard(scene)
        ok,guard_log=guard.check(result)
        if not ok:
            raise ValueError("refuse to write scene with new D44 hit: "+json.dumps(guard_log))
        log["d44"]=guard_log
        encoded = preserve_source_entities(source,scene,result)
    log.update(detect_after=len(after),hits_after=after)
    write_entities(out, NAME, scene, scene if a.detect_only else result, hits, after, "OPEN_SHELTER", log["changes"])
    with (out / (NAME+"_log.json")).open("x") as f:
        json.dump(log,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    if not a.detect_only:
        with (out/"scene.json").open("x") as f:
            f.write(encoded)
    print(json.dumps(dict(key=a.key,detect_before=len(hits),detect_after=len(after),
                          changes=len(log["changes"]),skipped=len(log["skipped"]))))

if __name__ == "__main__":
    main()
