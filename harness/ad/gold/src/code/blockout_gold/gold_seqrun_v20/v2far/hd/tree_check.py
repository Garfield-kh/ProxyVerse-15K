#!/usr/bin/env python
"""tree_check (tree rule): AD item (t) -- measure only, never edits.
For every tree / palm / shrub / bush object with parts (template trees without parts are drawn as trunk + one ellipsoid by the
renderer and pass by construction):
  trunks = vertical thin cylinders (axis z, diameter <= 1 m, height >= 1.5 x diameter); crown parts = the other parts.
FAIL counters (any > 0 -> FAIL):
  multi_trunk      more than one trunk in one object (one tree = one entity)
  multi_crown      more than one crown part (crowns are ONE ellipsoid; stacked cylinder / box layers are not allowed)
  cyl_crown        crown drawn as a cylinder / box (crown shape must be ell, or cone for a conifer seen in the photos)
  trunk_float      trunk foot more than 0.3 m above (or 0.5 m below) the ground
  crown_float      crown base more than 0.3 m above the trunk top
  crown_off_trunk  trunk position outside the crown's horizontal outline
  no_trunk_high    crown without trunk whose base is more than 0.5 m above the ground (only shrubs may lack a trunk)
  trunk_no_crown   object with a trunk but no crown (a crown split off into another object, or never built)
v_v23b (object_tmpl): parts with role 'branch' / 'twig' (the tree.bare template: Weber-Penn skeleton of a leafless tree) are
branches, neither trunk nor crown; a tree with branches and no crown is a leafless tree (not trunk_no_crown).  Extra counter:
  branch_detached  a branch whose lower end is not on the trunk, or a twig whose lower end is not on a branch / the trunk (> 0.1 m gap)
Ground = the scene's own ground polygons under the point (max of the covering ones), LiDAR ground (G, N x 3) as fallback."""
import math
import numpy as np

TREE_CATS = ("tree", "palm", "palmtree", "shrub", "bush")
GROUND_CATS = ("road", "drivable_area", "lane", "sidewalk", "walkway", "curb", "terrain", "grass", "ground", "parking", "carpark",
               "path", "crosswalk", "ped_crossing", "marking", "road_marking")


def _cat(o):
    return str(o.get("category", "")).lower().replace(" ", "").replace("_", "")


def _is_trunk(p):
    s = p["size"]; ax = p.get("axis"); ax = 2 if ax is None else int(ax)
    return p.get("shape", "box") == "cyl" and ax == 2 and max(s[0], s[1]) <= 1.0 and s[2] >= 1.5 * max(s[0], s[1])


BRANCH_ROLES = ("branch", "twig")


def _seg(p):
    """cylinder part -> (end a, end b, radius) along its axis"""
    ax = p.get("axis"); ax = 2 if ax is None else int(ax); R = np.asarray(p["R"], float); c = np.asarray(p["center"], float)
    h = R[:, ax] * p["size"][ax] / 2; r = min(s for i, s in enumerate(p["size"]) if i != ax) / 2
    return c - h, c + h, r


def _pt_seg(q, a, b, *_):
    ab = b - a; t = float(np.clip((q - a) @ ab / max(ab @ ab, 1e-12), 0, 1)); return float(np.linalg.norm(q - (a + t * ab)))


def _yaw(R):
    R = np.asarray(R, float); return math.atan2(R[1, 0], R[0, 0])


def _pip(x, y, V):
    """point in polygon (even-odd ray casting, numpy; no shapely so it runs in every env)."""
    xi, yi = V[:, 0], V[:, 1]; xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj - yi == 0, 1e-12, yj - yi) + xi)
    return bool(c.sum() % 2)


class _Ground:
    def __init__(self, sc, G=None):
        self.V, self.C, B = [], [], []
        for o in sc["objects"]:
            if "poly" not in o or _cat(o) not in GROUND_CATS:
                continue
            V = np.asarray(o["poly"], float)
            if len(V) < 3 or V.shape[1] < 3:
                continue
            self.V.append(V[:, :2]); B.append([*V[:, :2].min(0), *V[:, :2].max(0)])
            self.C.append(np.linalg.lstsq(np.c_[V[:, :2], np.ones(len(V))], V[:, 2], rcond=None)[0])
        self.B = np.asarray(B, float).reshape(-1, 4)
        self.G = None if G is None else np.asarray(G, float)

    def z(self, x, y):
        if len(self.B):
            m = np.nonzero((self.B[:, 0] <= x) & (self.B[:, 2] >= x) & (self.B[:, 1] <= y) & (self.B[:, 3] >= y))[0]
            zs = [float(self.C[i] @ [x, y, 1]) for i in m if _pip(x, y, self.V[i])]
            if zs:
                return max(zs)
        if self.G is not None and len(self.G):
            d = np.hypot(self.G[:, 0] - x, self.G[:, 1] - y)
            for r in (2.0, 4.0, 8.0):
                mm = d < r
                if mm.sum() >= 5:
                    return float(np.median(self.G[mm, 2]))
        return None


def check(sc, G=None, max_list=8):
    gr = _Ground(sc, G)
    cnt = dict(multi_trunk=0, multi_crown=0, cyl_crown=0, trunk_float=0, crown_float=0, crown_off_trunk=0, no_trunk_high=0, trunk_no_crown=0,
               branch_detached=0)
    bad = {k: [] for k in cnt}; n = 0; shapes = {}
    for o in sc.get("objects", []):
        if _cat(o) not in TREE_CATS or not o.get("parts") or "poly" in o:
            continue
        n += 1; ps = o["parts"]; br = [p for p in ps if p.get("role") in BRANCH_ROLES]; ps = [p for p in ps if p.get("role") not in BRANCH_ROLES]
        tr = [p for p in ps if _is_trunk(p)]; cr = [p for p in ps if not _is_trunk(p)]
        for p in cr:
            shapes[p.get("shape", "box")] = shapes.get(p.get("shape", "box"), 0) + 1

        def hit(k):
            cnt[k] += 1
            if len(bad[k]) < max_list:
                bad[k].append(o["id"])
        if len(tr) > 1:
            hit("multi_trunk")
        if len(cr) > 1:
            hit("multi_crown")
        if any(p.get("shape", "box") not in ("ell", "cone") for p in cr):
            hit("cyl_crown")
        if tr and not cr and not br:
            hit("trunk_no_crown")
        if br:
            segs = [_seg(p) for p in tr]
            for p in sorted(br, key=lambda q: q.get("role") != "branch"):
                a, b_, r_ = _seg(p); lo = a if a[2] <= b_[2] else b_
                if not segs or min(_pt_seg(lo, *sg) - sg[2] for sg in segs) > 0.1:
                    hit("branch_detached"); break
                segs.append((a, b_, r_))
        if tr:
            t = tr[0]; tx, ty = t["center"][:2]; tb = t["center"][2] - t["size"][2] / 2; tt = tb + t["size"][2]
            g = gr.z(tx, ty)
            if g is not None and (tb - g > 0.3 or g - tb > 0.5):
                hit("trunk_float")
            if cr:
                cb = min(p["center"][2] - p["size"][2] / 2 for p in cr)
                if cb - tt > 0.3:
                    hit("crown_float")
                inside = False
                for p in cr:
                    a = _yaw(p["R"]); ca, sa = math.cos(a), math.sin(a); dx, dy = tx - p["center"][0], ty - p["center"][1]
                    u = (ca * dx + sa * dy) / max(p["size"][0] / 2, 1e-6); v = (-sa * dx + ca * dy) / max(p["size"][1] / 2, 1e-6)
                    if math.hypot(u, v) <= 1.0:
                        inside = True
                if not inside:
                    hit("crown_off_trunk")
        elif cr:
            cb = min(p["center"][2] - p["size"][2] / 2 for p in cr)
            cx = float(np.mean([p["center"][0] for p in cr])); cy = float(np.mean([p["center"][1] for p in cr])); g = gr.z(cx, cy)
            if g is not None and cb - g > 0.5:
                hit("no_trunk_high")
    ok = all(v == 0 for v in cnt.values())
    line = (f"t trees {n} (with parts): " + ", ".join(f"{k} {v}" for k, v in cnt.items() if v) + (" all 0" if ok else "")
            + f"; crown shapes {shapes} -> {'PASS' if ok else 'FAIL'}")
    return dict(pass_=ok, n_trees=n, counts=cnt, examples={k: v for k, v in bad.items() if v}, crown_shapes=shapes, line=line)


if __name__ == "__main__":
    import json, sys
    for f in sys.argv[1:]:
        r = check(json.load(open(f))); print(f, r["line"]); print("  ", r["examples"])
