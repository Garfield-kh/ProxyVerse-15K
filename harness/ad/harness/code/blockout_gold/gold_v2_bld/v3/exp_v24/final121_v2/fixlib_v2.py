"""fixlib_v2 (FINAL121_v2, W6): evidence-checked entity edit primitives for per-scene patches.

Every primitive has the signature   op(S, ev, eid, **args) -> log dict
  - S   : scene dict (edited in place only when the evidence check passes)
  - ev  : Evidence(key, S)  (static semantic LiDAR + per-frame photo semantic seg, loaded lazily)
  - eid : entity id (exact match on object["id"])
  - log : {"ok": bool, "op", "eid", "why", "evidence": {...measured numbers...}, "change": {...}}
Rules (harness-wide): no scene ids in code; an op whose evidence check fails changes NOTHING (ok=False, why=...);
whole entities are deleted or kept (no fragments); new geometry is a templated entity (terrain slab / box part / category template).
A patch file R/FINAL121_v2/patches/<k>.json = [{op, entity_id, args, evidence, by}] is applied by modules/m_patch.py; any agent
(checker, DeepSeek, teacher) can write patches: it only has to name the op, the entity id and the args; the evidence is re-measured here.

Photo evidence = labels/seg/<frame>.png (Cityscapes train ids: 2 building, 3 wall, 4 fence, 5 pole, 6 traffic light,
7 traffic sign, 8 vegetation, 10 sky); samples on the entity surface are projected with the scene cameras (K scaled to the seg
size).  A sample that lands on SKY means the camera ray through that pixel hits nothing -> the geometry there is unsupported,
whatever occludes what (occlusion-robust).  A sample on building/wall/fence supports structure.
"""
import copy, glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/modules")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W  # noqa: E402
import gclib as G  # noqa: E402

SKY, STRUCT, POLEISH = (10,), (2, 3, 4), (5, 6, 7)
VEH_WORDS = ("car", "vehicle", "van", "truck", "bus", "suv", "pickup")


# ------------------------------------------------------------------------------------------------ evidence
class Evidence:
    def __init__(self, key, S):
        self.key, self.S = key, S
        self._lid = None; self._seg = {}; self._pts = None; self._gv = None; self._gv_n = -1
        self.segdir = f"{W.STG}/{key}/materials/labels/seg"

    @property
    def lidar(self):
        if self._lid is None:
            self._lid = W.Lidar(self.key)
        return self._lid

    def points(self):
        """(xyz, sem, class names) of the static semantic cloud"""
        if self._pts is None:
            f = f"{W.STG}/{self.key}/materials/points_static_sem.npz"
            if os.path.exists(f):
                d = np.load(f); self._pts = (d["xyz"].astype(np.float64), d["sem"], [str(x) for x in d["seg_classes"]])
            else:
                self._pts = (np.zeros((0, 3)), np.zeros(0, int), [])
        return self._pts

    def seg(self, fi):
        if fi not in self._seg:
            p = f"{self.segdir}/{fi:05d}.png"
            if os.path.exists(p):
                import cv2
                self._seg[fi] = cv2.imread(p, -1)
            else:
                self._seg[fi] = None
        return self._seg[fi]

    def project_labels(self, X, stride=3, max_depth=400.0):
        """labels of world points X (n,3) in every stride-th frame -> (labels list per frame (array, -1 = not visible), n_frames)"""
        out = []
        frames = self.S.get("frames", [])
        W0 = float(self.S.get("width", 1));
        for i in range(0, len(frames), stride):
            f = frames[i]; fi = int(f.get("frame", i)); sg = self.seg(fi)
            if sg is None or "c2w" not in f or "K" not in f:
                continue
            s = sg.shape[1] / W0
            K = np.asarray(f["K"], float).copy(); K[:2] *= s
            c2w = np.asarray(f["c2w"], float); Rw = c2w[:3, :3]; t = c2w[:3, 3]
            Xc = (X - t) @ Rw
            z = Xc[:, 2]; lab = np.full(len(X), -1, int)
            ok = (z > 0.5) & (z < max_depth)
            if not ok.any():
                continue
            u = K[0, 0] * Xc[ok, 0] / z[ok] + K[0, 2]; v = K[1, 1] * Xc[ok, 1] / z[ok] + K[1, 2]
            ui, vi = np.round(u).astype(int), np.round(v).astype(int)
            inb = (ui >= 0) & (vi >= 0) & (ui < sg.shape[1]) & (vi < sg.shape[0])
            idx = np.where(ok)[0][inb]
            lab[idx] = sg[vi[inb], ui[inb]]
            lab[lab == 255] = -1
            out.append(lab)
        return out


def find(S, eid):
    for i, o in enumerate(S["objects"]):
        if str(o.get("id")) == str(eid):
            return i, o
    return None, None


def is_inferred(o):
    return not W.measured_entity(o)


def solid_prims(o):
    return G.prims_of(o, static_only=False)


def box_face_samples(c, s, R, spacing):
    """grid samples on the 4 vertical faces + top face of a box (world)."""
    pts = []
    hx, hy, hz = s / 2
    nz = max(2, int(s[2] / spacing) + 1)
    for ax, (h1, h2, n1) in ((0, (hx, hy, s[1])), (1, (hy, hx, s[0]))):
        n = max(2, int(n1 / spacing) + 1)
        a = np.linspace(-h2, h2, n); zz = np.linspace(-hz, hz, nz)
        A, Z = np.meshgrid(a, zz)
        for sg in (-1, 1):
            L = np.zeros((A.size, 3)); L[:, ax] = sg * h1; L[:, 1 - ax] = A.ravel(); L[:, 2] = Z.ravel(); pts.append(L)
    nx, ny = max(2, int(s[0] / spacing) + 1), max(2, int(s[1] / spacing) + 1)
    A, B = np.meshgrid(np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny))
    pts.append(np.c_[A.ravel(), B.ravel(), np.full(A.size, hz)])
    L = np.concatenate(pts)
    return L @ np.asarray(R, float).T + np.asarray(c, float)


def entity_samples(o, spacing=None, cap=6000):
    """surface samples of every solid primitive (box/cyl/ell approximated by their box; prism by its walls)"""
    out = []
    for p in solid_prims(o):
        if p["shape"] == "prism":
            P = p["poly"]; z0 = P[:, 2].min() - p["down"]; z1 = P[:, 2].max() + p["up"]
            per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P[:, :2], P[:1, :2]], axis=0), axis=1))]
            sp = spacing or max(0.25, (per[-1] * (z1 - z0) / cap) ** 0.5)
            for j in range(len(P)):
                a, b = P[j, :2], P[(j + 1) % len(P), :2]; n = max(2, int(np.linalg.norm(b - a) / sp) + 1)
                for z in np.linspace(z0, z1, max(2, int((z1 - z0) / sp) + 1)):
                    t = np.linspace(0, 1, n)[:, None]; xy = a + t * (b - a); out.append(np.c_[xy, np.full(n, z)])
        else:
            s = p["s"]; area = 2 * (s[0] * s[2] + s[1] * s[2]) + s[0] * s[1]
            sp = spacing or max(0.25, (area / cap) ** 0.5)
            out.append(box_face_samples(p["c"], s, p["R"], sp))
    return np.concatenate(out) if out else np.zeros((0, 3))


def photo_label_fracs(ev, X, stride=3):
    """over all frames: n visible samples, sky frac, struct frac"""
    labs = ev.project_labels(X, stride)
    if not labs:
        return dict(n=0, sky=None, struct=None, frames=0)
    L = np.concatenate([l[l >= 0] for l in labs]) if labs else np.zeros(0)
    nf = sum(int((l >= 0).any()) for l in labs)
    if len(L) == 0:
        return dict(n=0, sky=None, struct=None, frames=nf)
    return dict(n=int(len(L)), sky=round(float(np.isin(L, SKY).mean()), 3), struct=round(float(np.isin(L, STRUCT).mean()), 3), frames=nf)


def _log(op, eid, ok, why, evidence=None, change=None):
    return dict(op=op, eid=eid, ok=bool(ok), why=why, evidence=evidence or {}, change=change or {})


def _ground_z_near(S, ev, xy, r=3.0):
    """local ground z: LiDAR ground p10 within r, else z of the nearest ground-slab vertex (KD-tree cached on ev)."""
    z = ev.lidar.ground_z(xy, r) if ev.lidar.ok else None
    if z is not None:
        return z, "lidar_ground_p10"
    if getattr(ev, "_gv", None) is None or ev._gv_n != len(S["objects"]):
        from scipy.spatial import cKDTree
        V = [np.asarray(o["poly"], float) for o in S["objects"] if W.is_ground_poly(o) and W.cat(o) in W.GROUND_CATS]
        V = np.concatenate([v for v in V if v.ndim == 2 and v.shape[1] >= 3]) if V else np.zeros((0, 3))
        ev._gv = (cKDTree(V[:, :2]) if len(V) else None, V); ev._gv_n = len(S["objects"])
    kd, V = ev._gv
    if kd is None:
        return None, None
    d, j = kd.query(np.asarray(xy, float)[:2])
    return float(V[j, 2]), "nearest_ground_vertex"


# ------------------------------------------------------------------------------------------------ primitives
def set_height_from_evidence(S, ev, eid, source="photo_sky", step=1.0, tau=0.5, min_h=3.0, min_samples=80, stride=3):
    """Lower (never raise) the top of an INFERRED building/wall entity to what the evidence supports.
    source='photo_sky': scan 1 m height bands from the top down; a band whose projected surface samples land on SKY in
      >= tau of their visible pixels (>= min_samples) is unsupported -> the top drops below it; stops at the first supported band.
    source='lidar_pct': top = p98 of structure LiDAR points inside the footprint (needs >= 30 points).
    Floor: never below LiDAR structure p98 inside the footprint, never below base+min_h.
    Evidence required: photo seg present (photo_sky) / >=30 structure points (lidar_pct).  Fails -> no change."""
    i, o = find(S, eid)
    if o is None:
        return _log("set_height_from_evidence", eid, False, "entity not found")
    if not is_inferred(o):
        return _log("set_height_from_evidence", eid, False, "measured entity: height not editable by this op")
    pr = solid_prims(o)
    if not pr:
        return _log("set_height_from_evidence", eid, False, "no solid primitives")
    V = np.concatenate([G.prim_vertices(p) for p in pr]); zb, zt = float(V[:, 2].min()), float(V[:, 2].max())
    X, sem, cls = ev.points(); st = np.isin(sem, [cls.index(c) for c in ("building", "wall", "fence") if c in cls]) if cls else np.zeros(0, bool)
    m = np.zeros(len(X), bool)
    for p in pr:
        q = dict(p);
        m |= G.inside(q, X, 0.3) & st
    lid_top = float(np.percentile(X[m, 2], 98)) if m.sum() >= 30 else None
    floor = max(zb + min_h, lid_top or -1e9)
    evd = dict(z_base=round(zb, 2), z_top=round(zt, 2), lidar_struct_pts=int(m.sum()), lidar_p98=None if lid_top is None else round(lid_top, 2))
    if source == "lidar_pct":
        if lid_top is None:
            return _log("set_height_from_evidence", eid, False, "fewer than 30 structure LiDAR points", evd)
        new_top = max(lid_top, zb + min_h)
    else:
        Xs = entity_samples(o)
        labs = ev.project_labels(Xs, stride)
        if not labs:
            return _log("set_height_from_evidence", eid, False, "no photo seg frames", evd)
        new_top = zt; bands = []
        z = zt
        while z - step >= floor - 1e-6:
            sel = (Xs[:, 2] > z - step - 1e-6) & (Xs[:, 2] <= z + 1e-6)
            L = np.concatenate([l[sel][l[sel] >= 0] for l in labs])
            n = len(L); sky = float(np.isin(L, SKY).mean()) if n else None
            bands.append([round(z - step, 1), round(z, 1), n, None if sky is None else round(sky, 3)])
            if n < min_samples or sky < tau:
                break
            new_top = z - step; z -= step
        evd["bands_top_down"] = bands[:60]
        if new_top >= zt - 0.5:
            return _log("set_height_from_evidence", eid, False, "top band supported by photo (or too few samples): no change", evd)
        new_top = max(new_top, floor)
    if new_top >= zt - 0.25:
        return _log("set_height_from_evidence", eid, False, "evidence top >= current top (op only lowers)", evd)
    o2 = copy.deepcopy(o); _set_top(o2, zb, new_top)
    o2.setdefault("fixlib_v2", []).append(dict(op="set_height_from_evidence", source=source, top_before=round(zt, 2), top_after=round(new_top, 2)))
    S["objects"][i] = o2
    return _log("set_height_from_evidence", eid, True, "lowered", evd, dict(top_before=round(zt, 2), top_after=round(new_top, 2)))


def _set_top(o, zb, zt):
    """clip every primitive of o to z <= zt (prims entirely above zt are dropped; boxes keep their base)."""
    if "poly" in o:
        P = np.asarray(o["poly"], float); base = float(P[:, 2].max())
        o["height"] = max(0.3, zt - base); return
    keep = []
    for p in o.get("parts") or []:
        c = np.asarray(p["center"], float); s = np.asarray(p["size"], float); R = np.asarray(p.get("R", np.eye(3)))
        hz = 0.5 * float(np.abs(R[2]) @ s); lo, hi = c[2] - hz, c[2] + hz
        if lo >= zt - 0.05:
            continue
        if hi > zt and abs(R[2, 2]) > 0.999:
            s2 = s.copy(); s2[2] = zt - lo; c2 = c.copy(); c2[2] = lo + s2[2] / 2
            p["size"] = s2.tolist(); p["center"] = c2.tolist()
        keep.append(p)
    if o.get("parts") is not None:
        o["parts"] = keep
    for b in o.get("boxes") or []:
        c = np.asarray(b["center"], float); s = np.asarray(b["size"], float)
        lo = c[2] - s[2] / 2; s[2] = max(0.3, min(s[2], zt - lo)); c[2] = lo + s[2] / 2
        b["size"] = s.tolist(); b["center"] = c.tolist()


def drop_entity(S, ev, eid, require=("inferred",), max_ground_cov=0.1, min_sky=0.6, max_struct_pts=5, stride=3):
    """Delete a whole entity, only if ALL listed evidence requirements hold:
      'inferred'      : entity is not measured/observed
      'off_ground'    : footprint covered by ground slabs < max_ground_cov AND no LiDAR ground within 3 m of its centre
      'photo_sky'     : >= min_sky of its projected surface samples are sky in the photos (photo says nothing is there)
      'no_lidar'      : <= max_struct_pts structure LiDAR points inside it
    Whole entity removed (no fragments).  Any requirement failing -> no change."""
    i, o = find(S, eid)
    if o is None:
        return _log("drop_entity", eid, False, "entity not found")
    evd = {}; fails = []
    if "inferred" in require and not is_inferred(o):
        fails.append("measured")
    pr = solid_prims(o)
    if not pr:
        return _log("drop_entity", eid, False, "no primitives")
    V = np.concatenate([G.prim_vertices(p) for p in pr])
    if "off_ground" in require:
        from shapely.geometry import MultiPoint
        fp = MultiPoint(V[:, :2]).convex_hull; GU = W.ground_union(S)
        cov = fp.intersection(GU).area / max(fp.area, 1e-6); gz = ev.lidar.ground_z(V[:, :2].mean(0), 3.0) if ev.lidar.ok else None
        evd.update(ground_cov=round(cov, 3), lidar_ground_z=gz, dist_to_ground=round(GU.distance(fp), 2))
        if cov >= max_ground_cov or gz is not None:
            fails.append("has ground")
    if "photo_sky" in require:
        f = photo_label_fracs(ev, entity_samples(o), stride); evd["photo"] = f
        if not f["n"] or f["sky"] < min_sky:
            fails.append("photo does not show sky there")
    if "no_lidar" in require:
        X, sem, cls = ev.points(); st = np.isin(sem, [cls.index(c) for c in ("building", "wall", "fence") if c in cls])
        n = sum(int((G.inside(p, X, 0.5) & st).sum()) for p in pr); evd["lidar_struct_pts"] = n
        if n > max_struct_pts:
            fails.append("LiDAR supports it")
    if fails:
        return _log("drop_entity", eid, False, "; ".join(fails), evd)
    del S["objects"][i]
    return _log("drop_entity", eid, True, "deleted whole entity", evd, dict(deleted=eid, category=W.cat(o)))


def _terrain(eid, poly_xyz, why):
    return dict(id=eid, category="terrain", kind="stuff", poly=[[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in poly_xyz],
                thickness=0.1, provenance=dict(geometry="inferred", tool="fixlib_v2", rule=why))


def _row_tiles(g, cell=2.0):
    """cover polygon g by axis-aligned rectangles = horizontal runs of cell x cell grid cells whose centre lies in g"""
    from shapely.geometry import box as sbox
    from shapely import contains_xy
    if g.is_empty:
        return []
    x0, y0, x1, y1 = g.bounds; xs = np.arange(math.floor(x0 / cell) * cell, x1 + cell, cell); out = []
    for y in np.arange(math.floor(y0 / cell) * cell, y1 + cell, cell):
        inside = contains_xy(g, xs + cell / 2, np.full(len(xs), y + cell / 2)); j = 0
        while j < len(xs):
            if inside[j]:
                k = j
                while k + 1 < len(xs) and inside[k + 1]:
                    k += 1
                out.append(sbox(xs[j], y, xs[k] + cell, y + cell)); j = k + 1
            else:
                j += 1
    return out


def ground_tongue(S, ev, eid, max_len=120.0, width=None, pad=1.0, min_photo_struct=0.25, stride=3, max_cov=0.5, tile=2.0, hull_bridge=True, close_r=6.0):
    """Connect an island entity (footprint off the ground slabs) to the scene ground with ONE straight terrain strip + a pad.
    Use when the entity is real (photo struct frac >= min_photo_struct, i.e. the photos show building/wall where it is) but the
    ground under it was never reconstructed (far skyline), or (max_cov up to 0.95) a building hanging partly over the scene edge.
    z: flat tiles; pad tile = local ground z (LiDAR ground p10 within 3 m, else nearest ground vertex), never below the entity base;
    if the entity base is below the ground (sunk far building) the pad sits at ground level and hides the base.  Strip: from the footprint to the nearest ground point, width =
    min(footprint short side, 30 m) unless given; z: entity base at the footprint, ground z at the far end (LiDAR ground p10, else
    the nearest ground vertex), linear in between.  Pad = footprint buffered by `pad`.  Both minus existing ground, laid as tile x tile m row-run rectangles (convex; no fan triangles).
    Fails (no change): photo does not support the entity, gap > max_len, or the entity is already on the ground."""
    from shapely.geometry import MultiPoint, LineString, Polygon
    from shapely.ops import nearest_points
    i, o = find(S, eid)
    if o is None:
        return _log("ground_tongue", eid, False, "entity not found")
    pr = solid_prims(o)
    V = np.concatenate([G.prim_vertices(p) for p in pr]); zb = float(V[:, 2].min())
    fp = MultiPoint(V[:, :2]).convex_hull; GU = W.ground_union(S)
    cov = fp.intersection(GU).area / max(fp.area, 1e-6); gap = GU.distance(fp)
    f = photo_label_fracs(ev, entity_samples(o), stride)
    evd = dict(ground_cov=round(cov, 3), gap_m=round(gap, 1), photo=f, z_base=round(zb, 2))
    if cov >= max_cov:
        return _log("ground_tongue", eid, False, f"already on ground (cov>={max_cov})", evd)
    if not f["n"] or (f["struct"] or 0) < min_photo_struct:
        return _log("ground_tongue", eid, False, "photo does not support the entity (use drop_entity)", evd)
    if gap > max_len:
        return _log("ground_tongue", eid, False, f"gap {gap:.0f} m > max_len", evd)
    a, b = nearest_points(fp, GU)
    ctr = np.array(fp.centroid.coords[0]); gp = np.array(b.coords[0])
    mrr = fp.minimum_rotated_rectangle; xy = np.array(mrr.exterior.coords)[:4]
    sides = sorted([np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])])
    w = float(width or min(sides[0], 30.0))
    d = gp - ctr; L = np.linalg.norm(d)
    if L < 1e-3:
        return _log("ground_tongue", eid, False, "degenerate", evd)
    u = d / L; n = np.array([-u[1], u[0]]); far = gp + u * 1.0
    strip = Polygon([ctr + n * w / 2, far + n * w / 2, far - n * w / 2, ctr - n * w / 2])
    if hull_bridge:   # fill the whole gap: convex hull of the pad and the ground within reach of the nearest point (no concave bays)
        from shapely.geometry import Point as _Pt
        near_g = GU.intersection(_Pt(gp).buffer(max(w, gap) + pad))
        strip = fp.buffer(pad, join_style=2).union(near_g).convex_hull
    gz, gsrc = _ground_z_near(S, ev, gp)
    if gz is None:
        return _log("ground_tongue", eid, False, "no ground z at the far end", evd)
    padp = fp.buffer(pad, join_style=2)
    newobjs = []
    parts_ = [("pad", padp)] + ([("strip", strip.difference(fp))] if gap > 0.5 else [])
    for nm, g in parts_:
        g = g.difference(GU.buffer(-0.05))
        geoms = _row_tiles(g, tile)   # convex rectangles (row runs of tile x tile cells): no fan/sliver triangulation
        for j, gg in enumerate(geoms):
            P = np.array(gg.exterior.coords)[:-1]
            zpad = max(zb, gz)
            cxy = np.array(gg.centroid.coords[0])
            if nm == "pad":   # flat tile at the local ground (never below the entity base)
                v = _ground_z_near(S, ev, cxy)[0]; z = np.full(len(P), max(zb, zpad if v is None else v))
            else:             # flat tile, height linear from pad level (footprint edge) to ground (far end) by tile centre
                tf = float(np.clip(fp.distance(__import__("shapely.geometry", fromlist=["Point"]).Point(cxy)) / max(gap, 1e-6), 0, 1))
                z = np.full(len(P), zpad + (gz - zpad) * tf)
            newobjs.append(_terrain(f"fx2_tongue_{eid}_{nm}{j}", np.c_[P, z], f"ground_tongue {nm}: base z {zb:.2f} -> ground z {gz:.2f} ({gsrc})"))
    if newobjs and close_r > 0:   # fill the concave bays the new ground forms with the old ground (12 m closing, as GROUND_BAY)
        from shapely.ops import unary_union as _uu
        add = _uu([Polygon(np.asarray(x["poly"])[:, :2]) for x in newobjs])
        try:   # same closing as the GROUND_BAY detector (m_ground_edge): ground + buildings, CLOSE_R, minus buildings
            import m_ground_edge as _GE
            S_ = dict(S, objects=S["objects"] + newobjs); U_ = _GE.ground_union(S_); B_ = _GE.bld_union(S_); GB_ = _GE.ground_bld(U_, B_)
            bays = _GE.closed(GB_).difference(GB_)
            if B_ is not None:
                bays = bays.difference(B_)
        except Exception:
            allg = _uu([GU, add]); bays = allg.buffer(close_r, join_style=2).buffer(-close_r, join_style=2).difference(allg)
        bl = [bays] if bays.geom_type == "Polygon" else list(getattr(bays, "geoms", []))
        for j, bg in enumerate(bl):
            if bg.area < 1.0 or bg.area > 5000 or not bg.intersects(add.buffer(1.0)):
                continue
            for q, gg in enumerate(_row_tiles(bg.buffer(0.6, join_style=2), tile)):
                cxy = np.array(gg.centroid.coords[0]); v = _ground_z_near(S, ev, cxy)[0]
                P = np.array(gg.exterior.coords)[:-1]
                newobjs.append(_terrain(f"fx2_tongue_{eid}_bay{j}_{q}", np.c_[P, np.full(len(P), gz if v is None else v)], "ground_tongue bay fill (closing)"))
    if not newobjs:
        return _log("ground_tongue", eid, False, "nothing to add", evd)
    S["objects"].extend(newobjs)
    return _log("ground_tongue", eid, True, "added", dict(evd, ground_z=gz, ground_z_src=gsrc, width=w),
                dict(added=[x["id"] for x in newobjs], area_m2=round(sum(__import__("shapely.geometry", fromlist=["Polygon"]).Polygon(np.asarray(x["poly"])[:, :2]).area for x in newobjs), 1)))


def clip_to_lidar_support(S, ev, eid, zband=1.5, cell=1.0, min_pts_cell=2, min_keep=0.3, classes=("building", "wall", "fence", "pole", "traffic_sign")):
    """Clip a flat roof/canopy poly (unsupported overhang, sharp slanted corner) to the xy area where LiDAR structure points exist
    at the roof height (roof z +- zband) OR where a building/wall entity stands below it.  Keeps the largest piece as the new
    poly (simplified convex-ish outline, per-vertex z re-sampled from the old plane).  Fails (no change): piece < min_keep of
    the old area, or nothing to clip (>= 0.97 kept)."""
    from shapely.geometry import Polygon, box as sbox
    from shapely.ops import unary_union
    i, o = find(S, eid)
    if o is None or "poly" not in o:
        return _log("clip_to_lidar_support", eid, False, "entity not found / not a poly")
    P = np.asarray(o["poly"], float); poly = Polygon(P[:, :2]).buffer(0)
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    X, sem, cls = ev.points(); cm = np.isin(sem, [cls.index(c) for c in classes if c in cls])
    zr = (P[:, 2].min() - zband, P[:, 2].max() + zband)
    m = cm & (X[:, 2] >= zr[0]) & (X[:, 2] <= zr[1])
    from shapely import contains_xy
    m[m] = contains_xy(poly.buffer(cell), X[m, 0], X[m, 1])
    cells = {}
    for x, y in X[m, :2]:
        k = (int(math.floor(x / cell)), int(math.floor(y / cell))); cells[k] = cells.get(k, 0) + 1
    sup = [sbox(a * cell, b * cell, (a + 1) * cell, (b + 1) * cell) for (a, b), n in cells.items() if n >= min_pts_cell]
    below = []
    for o2 in S["objects"]:
        if o2 is o or W.cat(o2) not in ("building", "wall", "house"):
            continue
        for p in solid_prims(o2):
            zlo, zhi = G.prim_zrange(p)
            if zhi >= zr[0] - 0.5 and G.footprint(p).intersects(poly):
                below.append(G.footprint(p))
    support = unary_union(sup + below).buffer(cell, join_style=2).buffer(-cell * 0.5, join_style=2) if (sup or below) else Polygon()
    kept = poly.intersection(support)
    evd = dict(area=round(poly.area, 1), lidar_cells=len(sup), building_below=len(below), kept_area=round(kept.area, 1))
    if kept.is_empty:
        return _log("clip_to_lidar_support", eid, False, "no support anywhere (use drop_entity)", evd)
    if kept.geom_type != "Polygon":
        kept = max(kept.geoms, key=lambda g: g.area)
    kept = kept.simplify(0.5)
    if kept.area < min_keep * poly.area:
        return _log("clip_to_lidar_support", eid, False, "would keep < min_keep of the roof", evd)
    if kept.area > 0.97 * poly.area:
        return _log("clip_to_lidar_support", eid, False, "roof already supported", evd)
    Q = np.array(kept.exterior.coords)[:-1]; z = coef[0] * Q[:, 0] + coef[1] * Q[:, 1] + coef[2]
    o2 = copy.deepcopy(o); o2["poly"] = np.c_[Q, z].round(3).tolist()
    o2.setdefault("fixlib_v2", []).append(dict(op="clip_to_lidar_support", area_before=round(poly.area, 1), area_after=round(kept.area, 1)))
    S["objects"][i] = o2
    return _log("clip_to_lidar_support", eid, True, "clipped", evd, dict(area_before=round(poly.area, 1), area_after=round(kept.area, 1), n_vertices=len(Q)))


def retemplate_vehicle_by_gt_size(S, ev, eid, h_van=2.4, l_van=5.0):
    """Choose the vehicle template class from the GT box size (no photo needed): a generic 'vehicle'/'car' box with
    height >= h_van and length >= l_van is a van / box truck -> category 'truck' (cab + cargo-box template) instead of the
    sedan template (low body + windshield block), which renders a 3.4 m-tall van as a tall slab with a slanted glass face.
    Evidence: GT box median size over frames.  Fails (no change): not a vehicle, already truck/bus, size below thresholds."""
    i, o = find(S, eid)
    if o is None:
        return _log("retemplate_vehicle_by_gt_size", eid, False, "entity not found")
    c = W.cat(o)
    if not any(w in c for w in VEH_WORDS) or any(w in c for w in ("truck", "bus", "trailer")):
        return _log("retemplate_vehicle_by_gt_size", eid, False, f"category {c} not a generic car/vehicle")
    bx = o.get("boxes") or []
    if not bx:
        return _log("retemplate_vehicle_by_gt_size", eid, False, "no GT boxes")
    s = np.median(np.array([b["size"] for b in bx], float), axis=0); L, H = float(max(s[0], s[1])), float(s[2])
    evd = dict(gt_size_median=np.round(s, 2).tolist(), category=c)
    if H < h_van or L < l_van:
        return _log("retemplate_vehicle_by_gt_size", eid, False, "size is a car", evd)
    o2 = copy.deepcopy(o); o2["category"] = "truck"; o2.setdefault("fixlib_v2", []).append(dict(op="retemplate_vehicle_by_gt_size", category_before=c))
    S["objects"][i] = o2
    return _log("retemplate_vehicle_by_gt_size", eid, True, "category -> truck (van/box template)", evd, dict(category_before=c, category_after="truck"))


def add_arm_from_photo(S, ev, eid, z_off=-0.3, max_len=16.0, step=1.0, tau=0.35, min_frames=4, arm_w=0.2, stride=2,
                       max_depth=60.0, angles=36):
    """Add a horizontal mast arm to a signal/light pole when the PHOTOS show one (seg pole/traffic light/sign pixels along it).
    Search: from the pole top (z_top+z_off), every direction (angles steps), extend 1 m segments; a segment is supported when
    >= tau of its visible samples (frames where depth < max_depth) are pole/traffic_light/traffic_sign AND < 0.3 are sky...
    the arm length is the last supported segment of the best direction (consecutive from the pole).  Adds ONE box part
    (role 'arm', name 'mastarm') to the pole entity (explicit parts; the template of the pole is kept as its own part).
    Fails (no change): best arm < 3 m or seen in < min_frames frames."""
    i, o = find(S, eid)
    if o is None:
        return _log("add_arm_from_photo", eid, False, "entity not found")
    pr = solid_prims(o)
    V = np.concatenate([G.prim_vertices(p) for p in pr]); base = V[:, :2].mean(0); zt = float(V[:, 2].max()) + z_off
    best = None; table = []
    for k in range(angles):
        a = 2 * math.pi * k / angles; u = np.array([math.cos(a), math.sin(a)])
        Ls = 0.0; fr_used = 0
        for s0 in np.arange(0.5, max_len, step):
            t = np.linspace(s0, s0 + step, 6)
            Xs = np.c_[base + t[:, None] * u, np.full(len(t), zt)]
            labs = ev.project_labels(Xs, stride, max_depth)
            vis = [l[l >= 0] for l in labs if (l >= 0).any()]
            if len(vis) < min_frames:
                break
            Lb = np.concatenate(vis); sup = float(np.isin(Lb, POLEISH).mean()); sky = float(np.isin(Lb, SKY).mean())
            if sup < tau:
                break
            Ls = s0 + step; fr_used = len(vis)
        table.append((round(math.degrees(a)), round(Ls, 1), fr_used))
        if best is None or Ls > best[1]:
            best = (a, Ls, fr_used)
    evd = dict(pole_top=round(zt, 2), best_deg=round(math.degrees(best[0])), best_len=best[1], frames=best[2],
               by_angle=sorted(table, key=lambda r: -r[1])[:6])
    if best[1] < 3.0:
        return _log("add_arm_from_photo", eid, False, "photo shows no arm >= 3 m", evd)
    a, Ls, _ = best; u = np.array([math.cos(a), math.sin(a)]); c = base + u * (Ls / 2)
    Rz = [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
    o2 = copy.deepcopy(o)
    if not o2.get("parts"):
        bx = [b for b in (o2.get("boxes") or []) if b.get("frame", -1) == -1] or (o2.get("boxes") or [])[:1]
        o2["parts"] = [dict(center=bx[0]["center"], size=bx[0]["size"], R=bx[0].get("R", np.eye(3).tolist()), shape="cyl", role="pole", name="pole")] if bx else []
    o2["parts"].append(dict(center=[float(c[0]), float(c[1]), zt], size=[float(Ls), arm_w, arm_w], R=Rz, shape="box", role="arm", name="mastarm",
                            provenance="inferred", evidence=dict(kind="photo_seg_pole_light", frames=int(best[2]))))
    o2.setdefault("fixlib_v2", []).append(dict(op="add_arm_from_photo", len=Ls, deg=round(math.degrees(a))))
    S["objects"][i] = o2
    return _log("add_arm_from_photo", eid, True, "arm added", evd, dict(arm_len=Ls, deg=round(math.degrees(a))))


def add_box_from_points(S, ev, eid, region, classes=("building", "wall", "fence"), min_pts=200, cell=2.0, z_lo_pct=2, z_hi_pct=98,
                        category="building", bridge_gap=3.0, min_photo_struct=0.3, stride=3, z_range=None):
    """Build ONE box entity (new id = eid) from structure LiDAR points that no existing entity covers, inside `region`
    ([[x,y],...] polygon chosen by the patch author from the renders).  Footprint = min-area rectangle of the largest
    connected cluster (cell grid), z = [p2, p98] of its points; when the cluster's bottom is > bridge_gap above the local
    ground (deck over a road: skybridge/overpass) the box keeps that bottom (category 'bridge'), else it is grounded.
    Evidence: >= min_pts uncovered points AND photo struct frac >= min_photo_struct on the new box.  Fails -> no change."""
    from shapely.geometry import Polygon, MultiPoint, box as sbox
    from shapely.ops import unary_union
    from shapely import contains_xy
    if find(S, eid)[1] is not None:
        return _log("add_box_from_points", eid, False, "id already exists")
    X, sem, cls = ev.points(); m = np.isin(sem, [cls.index(c) for c in classes if c in cls])
    zr = None
    if isinstance(region, dict):
        # view corridor of one camera: {frame, along:[a0,a1], lat:[l0,l1] (left +), z:[z0,z1]} -> world polygon
        f = S["frames"][int(region["frame"])]; c2w = np.asarray(f["c2w"], float); C = c2w[:3, 3]; fw = c2w[:3, 2].copy(); fw[2] = 0
        fw /= np.linalg.norm(fw); lv = np.array([-fw[1], fw[0], 0.0]); a0, a1 = region["along"]; l0, l1 = region["lat"]
        zr = region.get("z")
        region = [(C + fw * a + lv * l)[:2].tolist() for a, l in ((a0, l0), (a1, l0), (a1, l1), (a0, l1))]
    reg = Polygon(region); m[m] = contains_xy(reg, X[m, 0], X[m, 1])
    if zr is None and isinstance(z_range, (list, tuple)):
        zr = z_range
    if zr is not None:
        m &= (X[:, 2] >= zr[0]) & (X[:, 2] <= zr[1])
    Xr = X[m]
    cov = np.zeros(len(Xr), bool)
    for o in S["objects"]:
        for p in solid_prims(o):
            if p["shape"] == "prism" and p["up"] < 0.3:
                continue
            cov |= G.inside(p, Xr, 0.5)
    U = Xr[~cov]
    evd = dict(region_pts=int(len(Xr)), uncovered=int(len(U)))
    if len(U) < min_pts:
        return _log("add_box_from_points", eid, False, "too few uncovered points", evd)
    cells = {}
    for j, (x, y) in enumerate(U[:, :2]):
        cells.setdefault((int(x // cell), int(y // cell)), []).append(j)
    # connected components on the cell grid (8-neighbour)
    seen, comps = set(), []
    for c0 in cells:
        if c0 in seen:
            continue
        st, comp = [c0], []
        seen.add(c0)
        while st:
            c = st.pop(); comp.append(c)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in cells and nb not in seen:
                        seen.add(nb); st.append(nb)
        comps.append(comp)
    comp = max(comps, key=lambda cc: sum(len(cells[c]) for c in cc)); idx = [j for c in comp for j in cells[c]]
    Uc = U[idx]
    if len(Uc) < min_pts:
        return _log("add_box_from_points", eid, False, "largest cluster too small", dict(evd, cluster=len(Uc)))
    mrr = MultiPoint(Uc[:, :2]).minimum_rotated_rectangle; xy = np.array(mrr.exterior.coords)[:4]
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]; l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    a = math.atan2(e1[1], e1[0]); ctr = xy.mean(0)
    zlo, zhi = np.percentile(Uc[:, 2], [z_lo_pct, z_hi_pct])
    gz, gsrc = _ground_z_near(S, ev, ctr, 6.0)
    is_bridge = gz is not None and zlo - gz > bridge_gap
    if not is_bridge and gz is not None:
        zlo = gz
    R = [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
    part = dict(center=[float(ctr[0]), float(ctr[1]), float((zlo + zhi) / 2)], size=[float(max(l1, 0.5)), float(max(l2, 0.5)), float(max(zhi - zlo, 0.5))],
                R=R, shape="box", role="body", name=f"{eid}_0", provenance="fitted",
                evidence=dict(kind="uncovered_structure_lidar", pts=int(len(Uc))))
    o = dict(id=eid, category="bridge" if is_bridge else category, kind="static", parts=[part],
             boxes=[dict(frame=-1, center=part["center"], size=part["size"], R=R)],
             provenance=dict(geometry="fitted", tool="fixlib_v2.add_box_from_points", pts=int(len(Uc))))
    f = photo_label_fracs(ev, entity_samples(o), stride)
    evd.update(cluster=int(len(Uc)), size=np.round(part["size"], 1).tolist(), z=[round(float(zlo), 1), round(float(zhi), 1)], ground_z=gz, bridge=bool(is_bridge), photo=f)
    if not f["n"] or (f["struct"] or 0) < min_photo_struct:
        return _log("add_box_from_points", eid, False, "photo does not show structure on the new box", evd)
    S["objects"].append(o)
    return _log("add_box_from_points", eid, True, "added", evd, dict(added=eid, category=o["category"]))


def refit_wall_to_lidar(S, ev, eid, tol=0.6, min_pts=12, max_rot_deg=90.0, min_h=0.8):
    """Re-fit an INFERRED thin wall poly (4-vertex prism) to the structure LiDAR points that support it: direction = PCA of the
    points' xy, length = point extent along it (never longer than before), height = p98 of the points above the base.
    Use when LiDAR says the wall exists but its outline/orientation/height is off (renders as a slanted slab).
    Fails (no change): < min_pts points, or the PCA is not line-like (ratio < 3)."""
    i, o = find(S, eid)
    if o is None or "poly" not in o:
        return _log("refit_wall_to_lidar", eid, False, "entity not found / not a poly")
    if not is_inferred(o):
        return _log("refit_wall_to_lidar", eid, False, "measured")
    p = solid_prims(o)[0]; X, sem, cls = ev.points(); st = np.isin(sem, [cls.index(c) for c in ("building", "wall", "fence") if c in cls])
    m = G.inside(p, X, tol) & st; Xp = X[m]
    evd = dict(pts=int(m.sum()))
    if m.sum() < min_pts:
        return _log("refit_wall_to_lidar", eid, False, "too few points", evd)
    P = np.asarray(o["poly"], float); base = float(P[:, 2].max())
    mu = Xp[:, :2].mean(0); C = np.cov((Xp[:, :2] - mu).T); w, U = np.linalg.eigh(C); d = U[:, 1]
    ratio = float(np.sqrt(w[1] / max(w[0], 1e-9))); evd["pca_ratio"] = round(ratio, 2)
    t = (Xp[:, :2] - mu) @ d; t0, t1 = np.percentile(t, [2, 98])
    old_d = P[1, :2] - P[0, :2]; old_len = max(np.linalg.norm(P[1, :2] - P[0, :2]), np.linalg.norm(P[2, :2] - P[1, :2]))
    h = float(np.percentile(Xp[:, 2], 98)) - base
    evd.update(len_new=round(float(t1 - t0), 2), len_old=round(float(old_len), 2), h_new=round(h, 2), h_old=round(float(o.get("height", 0)), 2))
    if ratio < 3:
        return _log("refit_wall_to_lidar", eid, False, "points not line-like", evd)
    th = float(o.get("thickness_w", 0)) or min(np.linalg.norm(P[1, :2] - P[0, :2]), np.linalg.norm(P[2, :2] - P[1, :2]))
    n = np.array([-d[1], d[0]]); L0, L1 = mu + d * t0, mu + d * min(t1, t0 + old_len)
    Q = [L0 + n * th / 2, L1 + n * th / 2, L1 - n * th / 2, L0 - n * th / 2]
    o2 = copy.deepcopy(o); o2["poly"] = [[float(q[0]), float(q[1]), base] for q in Q]; o2["height"] = max(min_h, min(h, float(o.get("height", h))))
    o2.setdefault("fixlib_v2", []).append(dict(op="refit_wall_to_lidar", **{k: v for k, v in evd.items()}))
    S["objects"][i] = o2
    return _log("refit_wall_to_lidar", eid, True, "refit", evd, dict(height=o2["height"], length=round(float(np.linalg.norm(L1 - L0)), 2)))


OPS = dict(set_height_from_evidence=set_height_from_evidence, drop_entity=drop_entity, ground_tongue=ground_tongue,
           clip_to_lidar_support=clip_to_lidar_support, retemplate_vehicle_by_gt_size=retemplate_vehicle_by_gt_size,
           add_arm_from_photo=add_arm_from_photo, add_box_from_points=add_box_from_points, refit_wall_to_lidar=refit_wall_to_lidar)
STRUCT_OPS = {"set_height_from_evidence", "drop_entity", "ground_tongue", "clip_to_lidar_support", "add_box_from_points", "refit_wall_to_lidar"}


def apply_patch(S, key, patch, frozen=False, frozen_ok=("retemplate_vehicle_by_gt_size", "add_arm_from_photo", "add_arm_from_lidar", "clip_below_ground")):
    """apply [{op, entity_id, args, evidence, by}] in order; returns (S, logs).  frozen scenes: only ops in frozen_ok run
    (building/wall layer untouched)."""
    ev = Evidence(key, S); logs = []
    for it in patch:
        op = it.get("op"); eid = it.get("entity_id")
        if op not in OPS:
            logs.append(_log(op, eid, False, "unknown op")); continue
        if frozen and op not in frozen_ok:
            logs.append(_log(op, eid, False, "frozen scene: op not allowed")); continue
        if op != "add_box_from_points" and find(S, eid)[1] is None:
            logs.append(_log(op, eid, False, "entity id not found: skipped")); continue
        try:
            lg = OPS[op](S, ev, eid, **(it.get("args") or {}))
        except Exception as e:  # never half-apply: ops edit a deepcopy and swap at the end
            lg = _log(op, eid, False, f"exception {type(e).__name__}: {e}")
        lg["by"] = it.get("by"); lg["claimed_evidence"] = it.get("evidence")
        logs.append(lg)
    return S, logs


# ------------------------------------------------------------------------------------------------ v2 additions (LiDAR-profile ops)
ARM_CLASSES = ("building", "wall", "fence", "pole", "traffic_light", "traffic_sign")   # arms are often labelled building at night


def _covered_mask(S, X, skip_eid=None, tol=0.3):
    cov = np.zeros(len(X), bool)
    for o in S["objects"]:
        if o.get("id") == skip_eid:
            continue
        for p in G.prims_of(o):
            if p["shape"] == "prism" and p["up"] < 0.3:
                continue
            V = G.prim_vertices(p); lo, hi = V.min(0) - tol, V.max(0) + tol
            pre = np.all((X >= lo) & (X <= hi), axis=1)
            if pre.any():
                cov[pre] |= G.inside(p, X[pre], tol)
    return cov


def add_arm_from_lidar(S, ev, eid, zlo=-1.8, zhi=0.8, max_len=16.0, min_pts=12, min_len=3.0, max_gap=2.5, bin_deg=10, arm_w=0.2):
    """Add ONE horizontal mast arm to a pole/signal entity when uncovered LiDAR points (classes ARM_CLASSES) form a horizontal
    line leaving the pole top: points with z in [top+zlo, top+zhi], 0.6..max_len m from the pole axis, not inside any other
    entity; direction = densest bin_deg angular bin; length = farthest point reached from the pole without a gap > max_gap.
    The arm is a box part (role 'arm', name 'mastarm') of the pole entity at the median z of those points.
    Fails (no change): < min_pts points in the best direction or arm < min_len."""
    i, o = find(S, eid)
    if o is None:
        return _log("add_arm_from_lidar", eid, False, "entity not found")
    pr = solid_prims(o); V = np.concatenate([G.prim_vertices(p) for p in pr]); base = V[:, :2].mean(0); top = float(V[:, 2].max())
    if any(str(p.get("role", "")) == "arm" or "arm" in str(p.get("name", "")) for p in (o.get("parts") or [])):
        return _log("add_arm_from_lidar", eid, False, "entity already has an arm part")
    X, sem, cls = ev.points(); m = np.isin(sem, [cls.index(c) for c in ARM_CLASSES if c in cls]) & (X[:, 2] >= top + zlo) & (X[:, 2] <= top + zhi)
    d = np.linalg.norm(X[:, :2] - base, axis=1); m &= (d > 0.6) & (d < max_len)
    Xc = X[m]
    if len(Xc):
        Xc = Xc[~_covered_mask(S, Xc, skip_eid=eid, tol=0.2)]
    evd = dict(pole_top=round(top, 2), cand_pts=int(len(Xc)))
    if len(Xc) < min_pts:
        return _log("add_arm_from_lidar", eid, False, "too few uncovered points at arm height", evd)
    ang = np.degrees(np.arctan2(Xc[:, 1] - base[1], Xc[:, 0] - base[0])) % 360; b = (ang // bin_deg).astype(int)
    cnt = np.bincount(b, minlength=360 // bin_deg); bb = int(np.argmax(cnt + np.roll(cnt, 1) + np.roll(cnt, -1)))
    sel = np.isin(b, [(bb - 1) % len(cnt), bb, (bb + 1) % len(cnt)]); P = Xc[sel]
    a = math.radians(float(np.median(ang[sel]))) if not (bb == 0 or bb == len(cnt) - 1) else math.atan2(np.mean(np.sin(np.radians(ang[sel]))), np.mean(np.cos(np.radians(ang[sel]))))
    u = np.array([math.cos(a), math.sin(a)]); t = np.sort((P[:, :2] - base) @ u); lat = np.abs((P[:, :2] - base) @ np.array([-u[1], u[0]]))
    t = t[t > 0]; reach = 0.6
    for tt in t:
        if tt - reach > max_gap:
            break
        reach = max(reach, tt)
    evd.update(dir_deg=round(math.degrees(a) % 360, 1), dir_pts=int(sel.sum()), reach=round(float(reach), 2), lat_p90=round(float(np.percentile(lat, 90)), 2) if len(lat) else None)
    if sel.sum() < min_pts or reach < min_len:
        return _log("add_arm_from_lidar", eid, False, "no arm-like line from the pole", evd)
    zarm = float(np.median(P[:, 2])); c = base + u * (reach / 2)
    Rz = [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
    o2 = copy.deepcopy(o)
    if not o2.get("parts"):
        bx = [b2 for b2 in (o2.get("boxes") or []) if b2.get("frame", -1) == -1] or (o2.get("boxes") or [])[:1]
        o2["parts"] = [dict(center=bx[0]["center"], size=bx[0]["size"], R=bx[0].get("R", np.eye(3).tolist()), shape="cyl", role="pole", name="pole")] if bx else []
    o2["parts"].append(dict(center=[float(c[0]), float(c[1]), zarm], size=[float(reach), arm_w, arm_w], R=Rz, shape="box", role="arm", name="mastarm",
                            provenance="fitted", evidence=dict(kind="uncovered_lidar_line", pts=int(sel.sum()))))
    o2.setdefault("fixlib_v2", []).append(dict(op="add_arm_from_lidar", len=round(float(reach), 2), deg=evd["dir_deg"]))
    S["objects"][i] = o2
    return _log("add_arm_from_lidar", eid, True, "arm added", evd, dict(arm_len=round(float(reach), 2), deg=evd["dir_deg"], z=round(zarm, 2)))


def _long_axis_prim(o):
    """(kind, c(2), u(2), half_len, prim) of a single-primitive entity: 4-vertex prism wall or single box part."""
    pr = solid_prims(o)
    if len(pr) != 1:
        return None
    p = pr[0]
    if p["shape"] == "prism":
        P = p["poly"][:, :2]
        if len(P) != 4:
            return None
        e = [P[1] - P[0], P[2] - P[1]]; j = int(np.argmax([np.linalg.norm(x) for x in e])); u = e[j] / np.linalg.norm(e[j])
        c = P.mean(0); t = (P - c) @ u
        return ("prism", c, u, float(np.abs(t).max()), p)
    if p["shape"] == "box" and abs(p["R"][2, 2]) > 0.999:
        j = int(np.argmax(p["s"][:2])); u = p["R"][:2, j] / np.linalg.norm(p["R"][:2, j])
        return ("box", p["c"][:2], u, float(p["s"][j] / 2), p)
    return None


def trim_to_lidar_extent(S, ev, eid, bin=1.0, margin=1.0, min_len=2.0, ring=3.0, min_ring_pts=3, min_cut=2.0):
    """Shorten an INFERRED single-primitive wall/building along its long axis to the span its structure LiDAR points cover.
    A 1 m bin with no structure point is only cut when the sensor saw that place (>= min_ring_pts LiDAR points of any class
    within `ring` m of the bin footprint) -- unseen places are kept.  Only end runs are cut (the entity stays one piece);
    kept span = [first, last] supported bin +- margin.  Fails (no change): measured entity, nothing cut (< min_cut m), or
    kept length < min_len (then the entity is unsupported -> drop_entity with 'no_lidar')."""
    i, o = find(S, eid)
    if o is None:
        return _log("trim_to_lidar_extent", eid, False, "entity not found")
    if not is_inferred(o):
        return _log("trim_to_lidar_extent", eid, False, "measured")
    ax = _long_axis_prim(o)
    if ax is None:
        return _log("trim_to_lidar_extent", eid, False, "not a single upright box / 4-vertex prism")
    kind, c, u, hl, p = ax
    X, sem, cls = ev.points(); st = np.isin(sem, [cls.index(k) for k in ("building", "wall", "fence") if k in cls])
    ins = G.inside(p, X, 0.5); Xs = X[ins & st]; ts = (Xs[:, :2] - c) @ u
    nb = int(math.ceil(2 * hl / bin)); edges = -hl + bin * np.arange(nb + 1)
    has = np.histogram(ts, edges)[0] > 0
    # sensor coverage per bin: any point within ring of the bin centre line (outside the entity itself)
    from scipy.spatial import cKDTree
    kd = ev.lidar.ka if ev.lidar.ok else None
    seen = np.zeros(nb, bool)
    for j in range(nb):
        q = c + u * (edges[j] + bin / 2)
        if kd is not None:
            seen[j] = len(kd.query_ball_point(q, ring + (p["s"][1 - int(np.argmax(p["s"][:2]))] / 2 if kind == "box" else 0.5))) >= min_ring_pts
    evd = dict(struct_pts=int(len(Xs)), bins=nb, bins_with_pts=int(has.sum()), bins_seen=int(seen.sum()))
    if not has.any():
        return _log("trim_to_lidar_extent", eid, False, "no structure points at all (use drop_entity no_lidar)", evd)
    j0, j1 = int(np.argmax(has)), int(nb - 1 - np.argmax(has[::-1]))
    # extend over unseen bins at the ends (cannot prove absence there)
    while j0 > 0 and not seen[j0 - 1]:
        j0 -= 1
    while j1 < nb - 1 and not seen[j1 + 1]:
        j1 += 1
    t0 = max(-hl, edges[j0] - margin); t1 = min(hl, edges[j1 + 1] + margin)
    evd.update(keep=[round(float(t0), 1), round(float(t1), 1)], len_before=round(2 * hl, 1))
    if (2 * hl) - (t1 - t0) < min_cut:
        return _log("trim_to_lidar_extent", eid, False, "nothing to cut", evd)
    if t1 - t0 < min_len:
        return _log("trim_to_lidar_extent", eid, False, "kept span < min_len", evd)
    o2 = copy.deepcopy(o)
    if kind == "prism":
        P = np.asarray(o2["poly"], float); tt = (P[:, :2] - c) @ u; tt2 = np.clip(tt, t0, t1)
        P[:, :2] = P[:, :2] + (tt2 - tt)[:, None] * u; o2["poly"] = P.round(3).tolist()
    else:
        part = o2["parts"][0]; j = int(np.argmax(np.abs(np.asarray(part["size"][:2], float))))
        part["size"][j] = float(t1 - t0); cc = np.asarray(part["center"], float); cc[:2] = c + u * ((t0 + t1) / 2); part["center"] = cc.tolist()
        for b in o2.get("boxes") or []:
            b["center"] = list(part["center"]); sz = list(b["size"]); jj = int(np.argmax(sz[:2])); sz[jj] = float(t1 - t0); b["size"] = sz
    o2.setdefault("fixlib_v2", []).append(dict(op="trim_to_lidar_extent", len_before=round(2 * hl, 1), len_after=round(float(t1 - t0), 1)))
    S["objects"][i] = o2
    return _log("trim_to_lidar_extent", eid, True, "trimmed", evd, dict(len_before=round(2 * hl, 1), len_after=round(float(t1 - t0), 1)))


def height_profile_from_lidar(S, ev, eid, seg_len=10.0, merge_dh=3.0, max_parts=8, min_pts=20, pct=98, min_h=3.0):
    """Replace ONE long inferred LoD1 box (one height everywhere) by up to max_parts full-depth boxes along its long axis,
    each as tall as the structure LiDAR p98 in its section (sections with < min_pts take the nearest supported section's
    height); adjacent sections within merge_dh are merged (then the closest pairs until <= max_parts).  Same footprint, same
    entity, same base: only the skyline changes (a 283 m slab at one height becomes a stepped block row).  Heights are never
    raised above the original.  Fails (no change): < 2 supported sections or the profile is flat (all within merge_dh)."""
    i, o = find(S, eid)
    if o is None:
        return _log("height_profile_from_lidar", eid, False, "entity not found")
    if not is_inferred(o):
        return _log("height_profile_from_lidar", eid, False, "measured")
    ax = _long_axis_prim(o)
    if ax is None or ax[0] != "box":
        return _log("height_profile_from_lidar", eid, False, "not a single upright box")
    kind, c, u, hl, p = ax
    zb, zt = G.prim_zrange(p)
    X, sem, cls = ev.points(); st = np.isin(sem, [cls.index(k) for k in ("building", "wall", "fence") if k in cls])
    Xs = X[G.inside(p, X, 0.5) & st]; ts = (Xs[:, :2] - c) @ u
    n = max(1, int(round(2 * hl / seg_len))); edges = np.linspace(-hl, hl, n + 1)
    hs = []
    for j in range(n):
        s = (ts >= edges[j]) & (ts < edges[j + 1])
        hs.append(float(np.percentile(Xs[s, 2], pct)) if s.sum() >= min_pts else None)
    sup = [j for j, h in enumerate(hs) if h is not None]
    evd = dict(sections=n, supported=len(sup), heights=[None if h is None else round(h, 1) for h in hs], z_top=round(zt, 1))
    if len(sup) < 2:
        return _log("height_profile_from_lidar", eid, False, "< 2 supported sections", evd)
    for j in range(n):
        if hs[j] is None:
            jn = min(sup, key=lambda q: abs(q - j)); hs[j] = hs[jn]
    hs = [min(zt, max(zb + min_h, h)) for h in hs]
    groups = [[0, 1, hs[0]]]
    for j in range(1, n):
        g = groups[-1]
        if abs(hs[j] - g[2]) <= merge_dh:
            g[2] = max(g[2], hs[j]) if False else (g[2] * (g[1] - g[0]) + hs[j]) / (g[1] - g[0] + 1); g[1] = j + 1
        else:
            groups.append([j, j + 1, hs[j]])
    while len(groups) > max_parts:
        k = int(np.argmin([abs(groups[q][2] - groups[q + 1][2]) for q in range(len(groups) - 1)]))
        a, b = groups[k], groups[k + 1]; w1, w2 = a[1] - a[0], b[1] - b[0]
        groups[k] = [a[0], b[1], (a[2] * w1 + b[2] * w2) / (w1 + w2)]; del groups[k + 1]
    if len(groups) < 2:
        return _log("height_profile_from_lidar", eid, False, "profile flat within merge_dh", evd)
    o2 = copy.deepcopy(o); part0 = o2["parts"][0]; j_ax = int(np.argmax(np.abs(np.asarray(part0["size"][:2], float))))
    newparts = []
    for q, (a, b, h) in enumerate(groups):
        t0, t1 = edges[a], edges[b]; pp = copy.deepcopy(part0); sz = list(pp["size"]); sz[j_ax] = float(t1 - t0); sz[2] = float(h - zb); pp["size"] = sz
        cc = np.asarray(pp["center"], float); cc[:2] = c + u * ((t0 + t1) / 2); cc[2] = zb + sz[2] / 2; pp["center"] = cc.tolist(); pp["name"] = f"{part0.get('name', eid)}_prof{q}"
        pp["evidence"] = dict(pp.get("evidence") or {}, height=f"structure LiDAR p{pct} of section (fixlib_v2.height_profile_from_lidar)")
        newparts.append(pp)
    o2["parts"] = newparts
    o2.setdefault("fixlib_v2", []).append(dict(op="height_profile_from_lidar", parts=len(newparts), tops=[round(g[2], 1) for g in groups]))
    S["objects"][i] = o2
    return _log("height_profile_from_lidar", eid, True, "profiled", evd, dict(parts=len(newparts), tops=[round(g[2], 1) for g in groups], top_before=round(zt, 1)))


OPS.update(add_arm_from_lidar=add_arm_from_lidar, trim_to_lidar_extent=trim_to_lidar_extent, height_profile_from_lidar=height_profile_from_lidar)
STRUCT_OPS |= {"trim_to_lidar_extent", "height_profile_from_lidar"}


def _ground_surface_z(S, xy):
    """z of the topmost flat ground slab containing xy (plane fit of its vertices), or None"""
    from shapely.geometry import Polygon, Point
    best = None; pt = Point(float(xy[0]), float(xy[1]))
    for o in S["objects"]:
        if not W.is_ground_poly(o) or W.cat(o) not in W.GROUND_CATS:   # flat canopies/roofs are not ground
            continue
        P = np.asarray(o["poly"], float)
        if P.ndim != 2 or len(P) < 3 or P.shape[1] < 3:
            continue
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        if not (lo[0] - 0.01 <= xy[0] <= hi[0] + 0.01 and lo[1] - 0.01 <= xy[1] <= hi[1] + 0.01):
            continue
        g = Polygon(P[:, :2])
        if not g.is_valid:
            g = g.buffer(0)
        if not g.buffer(0.05).contains(pt):
            continue
        A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; cf = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
        z = float(cf[0] * xy[0] + cf[1] * xy[1] + cf[2])
        best = z if best is None else max(best, z)
    return best


def clip_below_ground(S, ev, eid, tol=0.5, sink=0.1):
    """Cut every upright part (trunk, pole, wall box) of a STATIC entity that reaches more than `tol` below the ground surface
    under its own foot, so it starts `sink` m below that surface (a 38 m palm trunk hanging below the terrain shows as a
    thin stick in the sky at the scene edge).  Ground z = topmost ground slab containing the part's xy, else LiDAR ground p10; skipped when slab and LiDAR ground (2 m) disagree by > 1 m.
    Fails (no change): no ground evidence under the part, or nothing reaches below ground."""
    i, o = find(S, eid)
    if o is None:
        return _log("clip_below_ground", eid, False, "entity not found")
    if str(o.get("kind", "")).lower() not in ("static", ""):
        return _log("clip_below_ground", eid, False, "not static")
    o2 = copy.deepcopy(o); ch = []; evd = {}
    for j, p in enumerate(o2.get("parts") or []):
        R = np.asarray(p.get("R", np.eye(3)), float)
        if abs(R[2, 2]) < 0.999 or str(p.get("shape", "box")) not in ("cyl", "box"):   # trunks / poles only (crowns are ell)
            continue
        c = np.asarray(p["center"], float); s = np.asarray(p["size"], float); lo, hi = c[2] - s[2] / 2, c[2] + s[2] / 2
        if s[2] < 2.0 * max(s[0], s[1]):   # not a slender upright part
            continue
        gz = _ground_surface_z(S, c[:2]); src = "ground_slab"
        lz = ev.lidar.ground_z(c[:2], 2.0) if ev.lidar.ok else None
        if gz is None:
            gz = lz; src = "lidar_ground_p10"
        elif lz is not None and abs(gz - lz) > 1.0:   # slab and LiDAR ground disagree (stacked slabs / bridge deck): no evidence
            evd[p.get("name", f"p{j}")] = dict(z_lo=round(lo, 2), slab_z=round(gz, 2), lidar_z=round(lz, 2), skip="slab/LiDAR ground disagree")
            continue
        evd[p.get("name", f"p{j}")] = dict(z_lo=round(lo, 2), ground_z=None if gz is None else round(gz, 2), src=src if gz is not None else None)
        if gz is None or lo >= gz - tol or hi <= gz + 1.0:
            continue
        nlo = gz - sink; s[2] = hi - nlo; c[2] = (hi + nlo) / 2; p["size"] = s.tolist(); p["center"] = c.tolist()
        ch.append(dict(part=p.get("name", f"p{j}"), z_lo_before=round(lo, 2), z_lo_after=round(nlo, 2)))
    if not ch:
        return _log("clip_below_ground", eid, False, "no part below ground (or no ground evidence)", evd)
    # keep the frame -1 bounding box consistent with the parts
    V = np.concatenate([G.prim_vertices(q) for q in G.prims_of(dict(o2, boxes=[]), static_only=False)]) if o2.get("parts") else None
    if V is not None:
        for b in o2.get("boxes") or []:
            if b.get("frame", -1) == -1:
                zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max()); bc = list(b["center"]); bs = list(b["size"])
                bc[2] = (zlo + zhi) / 2; bs[2] = zhi - zlo; b["center"] = bc; b["size"] = bs
    o2.setdefault("fixlib_v2", []).append(dict(op="clip_below_ground", parts=ch))
    S["objects"][i] = o2
    return _log("clip_below_ground", eid, True, "clipped", evd, dict(parts=ch))


OPS.update(clip_below_ground=clip_below_ground)
STRUCT_OPS |= {"clip_below_ground"}
