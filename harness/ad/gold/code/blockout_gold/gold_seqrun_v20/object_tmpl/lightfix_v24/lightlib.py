"""lightfix_v24: generic check + fix of light / signal assemblies in a final gold scene (no per-scene special cases).

Check (on the geometry the renderer actually draws, gpu_render.object_instances):
  support set  = static objects whose category is a light / signal / lamp (target) or a pole / sign / gantry
  graph        = every drawn primitive of the support set is a node; two nodes are connected when their sampled solids come
                 within TOL (0.10 m)
  grounded     = a primitive whose lowest point is within GTOL (0.20 m) above the local ground surface (road / sidewalk / ...
                 polygons of the same scene) or below it
  violations   per target entity, per drawn primitive:
     floating_head / floating_arm / floating_pole : the primitive's component holds no grounded primitive
     pole_base_gap : a vertical member of a target entity (or of a pole carrying one) whose base hangs > GTOL above ground
     render_mismatch : box-only sub-part entity (arm / head / housing / cap / base) that the category template draws with
                       less than 60 % of its own box length (e.g. "traffic light arm" 11 m -> 3.3 m slab), or drawn as a
                       vertical stub while the box is horizontal
Fix (fix_pass): see fix_lights.py.
"""
import os
import sys, math, json, copy
import numpy as np
from scipy.spatial import cKDTree

P = os.environ["V2B_PROJ"]
sys.path.insert(0, f"{P}/code/common/scripts")
import gpu_render as GR  # noqa: E402

TOL = 0.10
GTOL = 0.20
STEP = 0.04
GROUND = {"road", "ground", "terrain", "sidewalk", "marking", "curb", "crosswalk", "parking", "path", "grass", "roadmarking"}
SUBPART = ("arm", "head", "housing", "cap", "base", "bracket", "mast")


def cnorm(o):
    return str(o.get("category", "")).lower().replace(" ", "").replace("_", "").replace("-", "")


def is_static(o):
    return "poly" not in o and o.get("boxes") and len(o["boxes"]) == 1 and o["boxes"][0].get("frame") == -1 and o.get("kind") != "human"


def is_target(o):
    if not is_static(o) or o.get("kind") == "stuff":
        return False
    c = cnorm(o)
    return any(k in c for k in ("trafficlight", "signal", "lamp", "streetlight")) or c == "light"


def is_support(o):
    if not is_static(o):
        return False
    c = cnorm(o)
    if is_target(o):
        return True
    return "pole" in c or c.startswith("sign") or "trafficsign" in c or "gantry" in c


def is_subpart(o):
    c = cnorm(o)
    return is_target(o) and any(c.endswith(s) or (s in c and not c.startswith(s)) for s in SUBPART)


# ------------------------------------------------------------------ ground
def _pip(V, x, y):
    n = len(V); inside = False; j = n - 1
    for i in range(n):
        xi, yi = V[i]; xj, yj = V[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


class Ground:
    def __init__(self, scene):
        self.polys = []
        for o in scene["objects"]:
            if "poly" in o and not o.get("height") and cnorm(o) in GROUND:
                V = np.asarray(o["poly"], float)
                if V.ndim == 2 and V.shape[1] >= 3 and len(V) >= 3:
                    self.polys.append(V)
        if self.polys:
            cen = np.array([V[:, :2].mean(0) for V in self.polys])
            self.rad = np.array([np.linalg.norm(V[:, :2] - c, axis=1).max() for V, c in zip(self.polys, cen)])
            self.kd = cKDTree(cen); self.cen = cen
            allv = np.concatenate([V[:, :3] for V in self.polys]); self.kv = cKDTree(allv[:, :2]); self.vz = allv[:, 2]
        cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in scene.get("frames", []) if f.get("c2w")]) if scene.get("frames") else np.zeros((0, 3))
        self.cams = cams
        self.camh = None
        if len(cams) and self.polys:
            hs = [c[2] - z for c in cams[::max(1, len(cams) // 20)] for z, d in [self._z(c[0], c[1])] if z is not None and d < 3]
            self.camh = float(np.median(hs)) if hs else None
        self.cache = {}

    def _z(self, x, y):
        best = None
        r = float(min(self.rad.max(), 120.0))
        for i in self.kd.query_ball_point([x, y], r):
            if np.hypot(*(self.cen[i] - (x, y))) > self.rad[i] + 1e-6:
                continue
            V = self.polys[i]
            if _pip(V[:, :2], x, y):
                A = np.c_[V[:, 0], V[:, 1], np.ones(len(V))]
                try:
                    co, *_ = np.linalg.lstsq(A, V[:, 2], rcond=None); z = co[0] * x + co[1] * y + co[2]
                    z = float(np.clip(z, V[:, 2].min() - 0.05, V[:, 2].max() + 0.05))
                except Exception:
                    z = float(V[:, 2].mean())
                best = z if best is None else max(best, z)
        if best is not None:
            return best, 0.0
        d, j = self.kv.query([x, y], k=6)
        w = 1.0 / np.maximum(d, 0.3); return float((self.vz[j] * w).sum() / w.sum()), float(d.min())

    def z(self, x, y):
        k = (round(x, 1), round(y, 1))
        if k not in self.cache:
            if not self.polys:
                self.cache[k] = (None, 1e9)
            else:
                self.cache[k] = self._z(x, y)
        return self.cache[k]


# ------------------------------------------------------------------ primitives
def _unit(key):
    if isinstance(key, tuple):
        return "cyl", (1.0, 1.0, 0.5)
    if key.startswith("cyl"):
        return "cyl", (1.0, 1.0, 0.5)
    if key == "sph":
        return "sph", (1.0, 1.0, 1.0)
    if key.startswith("cone"):
        return "cone", (1.0, 1.0, 0.5)
    return "box", (0.5, 0.5, 0.5)


def prim_points(key, M, step=STEP, cap=40000):
    kind, h = _unit(key); A = M[:3, :3]; t = M[:3, 3]
    ext = [np.linalg.norm(A[:, i]) * 2 * h[i] for i in range(3)]
    while True:
        n = [int(np.clip(math.ceil(e / step) + 1, 2, 600)) for e in ext]
        if n[0] * n[1] * n[2] <= cap:
            break
        step *= 1.25
    g = np.stack(np.meshgrid(*[np.linspace(-h[i], h[i], n[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    if kind == "cyl":
        g = g[g[:, 0] ** 2 + g[:, 1] ** 2 <= 1.0 + 1e-6]
    elif kind == "sph":
        g = g[(g ** 2).sum(1) <= 1.0 + 1e-6]
    elif kind == "cone":
        g = g[np.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2) <= (0.5 - g[:, 2]) + 1e-6]
    if len(g) == 0:
        g = np.zeros((1, 3))
    return g @ A.T + t


def ptype(pts):
    dz = float(np.ptp(pts[:, 2])); xy = pts[:, :2] - pts[:, :2].mean(0)
    if len(xy) > 2:
        w, v = np.linalg.eigh(np.cov(xy.T) + 1e-12 * np.eye(2)); ax = v[:, -1]; dh = float(np.ptp(xy @ ax)); dw = float(np.ptp(xy @ v[:, 0]))
    else:
        dh = dw = 0.0
    if dz >= 1.5 and dz >= 3 * max(dh, 1e-3):
        return "pole", dz, dh
    if dh >= 1.0 and dh >= 3 * max(dz, 1e-3):
        return "arm", dz, dh
    return "head", dz, dh


def drawn(o, cache):
    return [(m, M) for m, M, c in GR.object_instances(o, 0, True, False, cache)]


def box_members(o):
    """the entity's own geometry (from its LiDAR / detection fit): parts, else its box."""
    if o.get("parts"):
        return [dict(p) for p in o["parts"]]
    b = o["boxes"][0]
    return [dict(shape="box", center=list(b["center"]), size=list(b["size"]), R=[list(r) for r in b["R"]])]


def member_geom(p):
    """(type, center, long axis unit (horizontal), length, z_lo, z_hi, half widths)"""
    C = np.asarray(p["center"], float); R = np.asarray(p["R"], float); S = np.asarray(p["size"], float)
    corners = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)]) * S
    W = corners @ R.T + C
    zl, zh = float(W[:, 2].min()), float(W[:, 2].max())
    hz = [i for i in range(3) if abs(R[2, i]) < 0.5]
    li = max(hz, key=lambda i: S[i]) if hz else 0
    ax = R[:, li].copy(); ax[2] = 0; nrm = np.linalg.norm(ax); ax = ax / nrm if nrm > 1e-6 else np.array([1.0, 0, 0])
    L = float(S[li]); oth = [S[i] for i in hz if i != li]
    dz = zh - zl
    t = "pole" if (dz >= 1.5 and dz >= 3 * max(L, 1e-3)) else "arm" if (L >= 1.0 and L >= 3 * max(dz, 1e-3)) else "head"
    return dict(t=t, C=C, ax=ax, L=L, zl=zl, zh=zh, W=(float(oth[0]) if oth else L), R=R, S=S)


# ------------------------------------------------------------------ analysis
def _ent_gap(prims, idx):
    """(gap of the entity's lowest drawn point above ground, prim index) or None when ground is unknown / far."""
    i = min(idx, key=lambda j: prims[j]["lo"][2]); p = prims[i]
    if p["far"] or p["gap"] is None:
        return None
    return float(p["gap"]), i


def analyze(scene, want_prims=False):
    objs = scene["objects"]; G = Ground(scene); cache = {}
    prims = []
    for o in objs:
        if not is_support(o):
            continue
        try:
            dr = drawn(o, cache)
        except Exception as ex:
            dr = []
        for k, (m, M) in enumerate(dr):
            pts = prim_points(m, np.asarray(M, float))
            prims.append(dict(oid=o["id"], k=k, pts=pts, lo=pts.min(0), hi=pts.max(0), tgt=is_target(o)))
    n = len(prims); par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    if n:
        LO = np.array([p["lo"] for p in prims]) - TOL; HI = np.array([p["hi"] for p in prims]) + TOL
        kds = [None] * n
        for i in range(n):
            ov = np.all((LO[i] <= HI[i + 1:]) & (HI[i] >= LO[i + 1:]), axis=1)
            for jj in np.nonzero(ov)[0]:
                j = i + 1 + jj
                if find(i) == find(j):
                    continue
                if kds[i] is None:
                    kds[i] = cKDTree(prims[i]["pts"])
                d, _ = kds[i].query(prims[j]["pts"], k=1, distance_upper_bound=TOL)
                if np.isfinite(d).any():
                    par[find(i)] = find(j)
    gap_unknown = 0
    for p in prims:
        pts = p["pts"]; zmin = p["lo"][2]; low = pts[pts[:, 2] <= zmin + 0.05]; xy = low[:, :2].mean(0)
        gz, gd = G.z(float(xy[0]), float(xy[1]))
        p["gz"] = gz; p["gdist"] = gd
        p["gap"] = (zmin - gz) if gz is not None else None
        p["far"] = gz is None or gd > 25.0
        p["type"], p["dz"], p["dh"] = ptype(pts)
        p["grounded"] = (p["gap"] is not None and p["gap"] <= GTOL) or (p["far"] and p["type"] == "pole")
    comp_g = {}
    for i, p in enumerate(prims):
        r = find(i); p["root"] = r
        comp_g[r] = comp_g.get(r, False) or p["grounded"]
    byo = {}
    for i, p in enumerate(prims):
        byo.setdefault(p["oid"], []).append(i)
    om = {o["id"]: o for o in objs}
    viol = []
    for oid, idx in byo.items():
        o = om[oid]
        if not is_target(o):
            continue
        for i in idx:
            p = prims[i]
            if not comp_g[p["root"]]:
                viol.append(dict(id=oid, cat=o["category"], kind="floating_" + p["type"], prim=p["k"],
                                 at=[round(float(x), 2) for x in p["pts"].mean(0)], gap=None if p["gap"] is None else round(float(p["gap"]), 2)))
        # pole base gap: entity whose own geometry is vertical (pole / whole light) and whose lowest drawn point hangs > GTOL above ground
        eg = _ent_gap(prims, idx)
        if eg is not None and comp_g[prims[idx[0]]["root"]] and member_geom(box_members(o)[0])["t"] == "pole" and eg[0] > GTOL:
            viol.append(dict(id=oid, cat=o["category"], kind="pole_base_gap", prim=prims[eg[1]]["k"], at=[round(float(x), 2) for x in prims[eg[1]]["pts"].mean(0)], gap=round(float(eg[0]), 2)))
        # render mismatch of box-only sub-parts
        if is_subpart(o) and not o.get("parts") and not o.get("lparts"):
            mg = member_geom(box_members(o)[0])
            pts = np.concatenate([prims[i]["pts"] for i in idx]) if idx else np.zeros((1, 3))
            proj = (pts[:, :2] - mg["C"][:2]) @ mg["ax"][:2]
            dl = float(np.ptp(proj)); dz = float(np.ptp(pts[:, 2]))
            bad = (mg["t"] == "arm" and dl < 0.6 * mg["L"]) or (mg["t"] in ("arm", "head") and dz > 1.5 * (mg["zh"] - mg["zl"]) + 0.3)
            if bad:
                viol.append(dict(id=oid, cat=o["category"], kind="render_mismatch", prim=-1, at=[round(float(x), 2) for x in mg["C"]],
                                 note=f"box {mg['t']} L={mg['L']:.2f} dz={mg['zh']-mg['zl']:.2f}; drawn L={dl:.2f} dz={dz:.2f}"))
    # pole carriers: non-target pole in a component with a target, base hanging
    tgt_roots = {prims[i]["root"] for oid, idx in byo.items() if is_target(om[oid]) for i in idx}
    for oid, idx in byo.items():
        o = om[oid]
        if is_target(o) or prims[idx[0]]["root"] not in tgt_roots or not comp_g[prims[idx[0]]["root"]]:
            continue
        eg = _ent_gap(prims, idx)
        if eg is not None and member_geom(box_members(o)[0])["t"] == "pole" and eg[0] > GTOL:
            viol.append(dict(id=oid, cat=o["category"], kind="carrier_pole_base_gap", prim=prims[eg[1]]["k"], at=[round(float(x), 2) for x in prims[eg[1]]["pts"].mean(0)], gap=round(float(eg[0]), 2)))
    stats = dict(n_targets=sum(1 for o in objs if is_target(o)), n_prims=n, n_viol=len(viol),
                 n_viol_entities=len({v["id"] for v in viol}))
    out = dict(viol=viol, stats=stats)
    if want_prims:
        out.update(prims=prims, comp_g=comp_g, ground=G, byo=byo)
    return out
