"""bldkit: helpers for the building-layer fix (numpy / cv2 / scipy / matplotlib only).  Use from your fix script:
    import bldkit as K
    S0 = K.load_start()                 # start scene (dict); K.buildings(S0) -> building + wall objects
    ... edit a deep copy of the building / wall objects ...
    K.save(new_bld_objects)             # -> scene.json = start scene with ONLY its building/wall objects replaced
    K.report("scene.json")              # the same numbers the driver checks (thin3, carriageway/corridor volume, fins, floating, fragments, windows)
Geometry conventions (FORMAT.md): parts = boxes {center[x,y,z], size[sx,sy,sz], R 3x3 (columns = box axes; keep R[2] = [0,0,1] = upright),
role, sub, provenance 'observed' | 'inferred'}; poly buildings = footprint poly [[x,y,z0],...] + height.  z up, metres."""
import json, math, os, copy
import numpy as np, cv2
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__))
BLD = ("building", "wall")
_cache = {}


def jl(p):
    return json.load(open(os.path.join(HERE, p) if not os.path.isabs(p) else p))


def load_start():
    return jl("start/scene.json")


def buildings(S, cats=BLD):
    return [o for o in S["objects"] if o.get("category") in cats]


def save(new_objs, out="scene.json"):
    S0 = load_start(); keep = [o for o in S0["objects"] if o.get("category") not in BLD]
    bad = [o.get("id") for o in new_objs if o.get("category") not in BLD]
    assert not bad, f"only building / wall objects may be saved, got {bad[:5]}"
    ids = [str(o["id"]) for o in new_objs]; dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"duplicate ids {sorted(dup)[:5]}"
    old = {str(o["id"]): o for o in buildings(S0)}
    for o in new_objs:
        o0 = old.get(str(o["id"]))
        if o.get("parts") and not (o0 and json.dumps(o0.get("parts"), sort_keys=True) == json.dumps(o["parts"], sort_keys=True)):
            envelope(o)
    S = dict(S0, objects=keep + new_objs)
    json.dump(S, open(os.path.join(HERE, out), "w"), indent=1)
    return os.path.join(HERE, out)


# ------------------------------------------------------------------ geometry
def parts_of(o):
    if o.get("parts"):
        return o["parts"]
    if "poly" in o:
        Q = np.asarray(o["poly"], float); return [dict(poly=Q[:, :2].tolist(), z0=float(Q[:, 2].min()), z1=float(Q[:, 2].min()) + float(o.get("height") or 0), role="body")]
    return o.get("boxes") or []


def part_rect(p):
    """-> (4x2 footprint corners, z0, z1)"""
    if "poly" in p:
        return np.asarray(p["poly"], float), p["z0"], p["z1"]
    cc = np.asarray(p["center"], float); sz = np.abs(np.asarray(p["size"], float)); R = np.asarray(p["R"], float)
    hx = R[:2, 0] * sz[0] / 2; hy = R[:2, 1] * sz[1] / 2; zh = abs(R[2]) @ sz / 2
    return np.array([cc[:2] - hx - hy, cc[:2] + hx - hy, cc[:2] + hx + hy, cc[:2] - hx + hy]), cc[2] - zh, cc[2] + zh


def obb(xy):
    """(L, W, u, v, centre) min-area rectangle aligned with one polygon edge (same as the driver's thin3)"""
    xy = np.asarray(xy, float); best = None; c = xy.mean(0)
    for i in range(len(xy)):
        e = xy[(i + 1) % len(xy)] - xy[i]; n = np.linalg.norm(e)
        if n < 1e-6:
            continue
        u = e / n; v = np.array([-u[1], u[0]]); a = (xy - c) @ u; b = (xy - c) @ v
        L, W = np.ptp(a), np.ptp(b)
        if best is None or L * W < best[0] * best[1] - 1e-9:
            cc = c + u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
            best = (L, W, u, v, cc) if L >= W else (W, L, v, -u, cc)
    return best


def box(center, size, yaw, role="body", provenance="observed", name=None, **kw):
    """upright box part: center xyz, size (along u, along v, height), yaw = angle of the box x axis (rad)"""
    c, s = math.cos(yaw), math.sin(yaw)
    d = dict(center=[float(x) for x in center], size=[float(x) for x in size], R=[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], shape="box", role=role, provenance=provenance)
    if name:
        d["name"] = name
    d.update(kw); return d


def envelope(o):
    """recompute boxes[0] (the object's envelope, FORMAT.md) from its parts: oriented by the largest body part"""
    ps = o["parts"]; bp = body_parts(o) or ps
    big = max(bp, key=lambda p: abs(p["size"][0] * p["size"][1]) if "size" in p else 0)
    R = np.asarray(big.get("R", np.eye(3)), float); xy = np.concatenate([part_rect(p)[0] for p in ps])
    z0 = min(part_rect(p)[1] for p in ps); z1 = max(part_rect(p)[2] for p in ps)
    u = R[:2, 0] / max(1e-9, np.linalg.norm(R[:2, 0])); v = np.array([-u[1], u[0]]); a = xy @ u; b = xy @ v
    c2 = u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
    yaw = math.atan2(u[1], u[0]); c, s_ = math.cos(yaw), math.sin(yaw)
    o["boxes"] = [dict(frame=-1, center=[float(c2[0]), float(c2[1]), float((z0 + z1) / 2)], size=[float(np.ptp(a)), float(np.ptp(b)), float(z1 - z0)],
                       R=[[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])]
    return o


def body_parts(o):
    return [p for p in parts_of(o) if p.get("sub") != "window_panel" and p.get("role", "body") == "body"]


def hull_dims(o):
    """(L, W, h, hull xy) of a building = convex hull of its body parts (the driver's thin3 basis)"""
    if "poly" in o:
        xy = np.asarray(o["poly"], float)[:, :2]; h = float(o.get("height") or 0)
    else:
        bp = body_parts(o)
        if not bp:
            return None
        xy = np.concatenate([part_rect(p)[0] for p in bp]); xy = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2).astype(float)
        h = max(part_rect(p)[2] for p in bp) - min(part_rect(p)[1] for p in bp)
    L, W, u, v, c = obb(xy); return L, W, h, xy


# ------------------------------------------------------------------ data
def data():
    if "d" not in _cache:
        z = np.load(os.path.join(HERE, "data/zone.npz"))
        G = np.load(os.path.join(HERE, "data/ground_pts.npy")).astype(np.float64)
        _cache["d"] = dict(zone={k: z[k] for k in ("road", "sidewalk", "corridor", "forb_inf")}, lo=z["lo"].astype(float), res=float(z["res"]),
                           B=np.load(os.path.join(HERE, "data/bld_pts.npy")).astype(np.float64), G=G, gt=cKDTree(G[:, :2]),
                           forbid=jl("data/forbid.json"), others=jl("data/others.json"))
    return _cache["d"]


def ground_z(xy):
    d = data(); xy = np.atleast_2d(np.asarray(xy, float)); dist, i = d["gt"].query(xy[:, :2], k=4)
    return np.median(d["G"][i, 2], axis=1)


def zone_at(name, xy):
    """mask value of zone `name` (road / sidewalk / corridor / forb_inf) at xy points"""
    d = data(); R = d["zone"][name]; ij = np.floor((np.atleast_2d(np.asarray(xy, float))[:, :2] - d["lo"]) / d["res"]).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < R.shape[0]) & (ij[:, 1] < R.shape[1]); out = np.zeros(len(ij), np.uint8)
    out[ok] = R[ij[ok, 0], ij[ok, 1]]; return out


def pip(poly, pts):
    poly = np.asarray(poly, float); x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool); j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]; xj, yj = poly[j]
        ins ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi); j = i
    return ins


def part_overlap(p, step=0.25):
    """volume (m3) of a part over carriageway (road) / sidewalk / corridor (same sampling as the driver's e_metrics)"""
    q, z0, z1 = part_rect(p); lo, hi = q.min(0), q.max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1e-6, step), np.arange(lo[1], hi[1] + 1e-6, step)), -1).reshape(-1, 2)
    g = g[pip(q, g)]; h = max(0.0, z1 - z0); a = step * step * h
    r = zone_at("road", g) > 0; s = (zone_at("sidewalk", g) > 0) & ~r; c = (zone_at("corridor", g) > 0) & ~r & ~s
    return dict(vol=len(g) * a, road=r.sum() * a, sidewalk=s.sum() * a, corr=c.sum() * a)


def lidar_near(xy_poly, buf=1.0, zmin=None, zmax=None):
    """building LiDAR points inside a footprint polygon grown by buf metres"""
    d = data(); B = d["B"]; q = np.asarray(xy_poly, float); c = q.mean(0)
    qq = c + (q - c) * (1 + buf / max(1e-6, np.linalg.norm(q - c, axis=1).min()))
    lo, hi = qq.min(0), qq.max(0); m = (B[:, 0] >= lo[0]) & (B[:, 0] <= hi[0]) & (B[:, 1] >= lo[1]) & (B[:, 1] <= hi[1])
    X = B[m]; X = X[pip(qq, X)]
    if zmin is not None:
        X = X[X[:, 2] >= zmin]
    if zmax is not None:
        X = X[X[:, 2] <= zmax]
    return X


# ------------------------------------------------------------------ checks (the driver runs the same definitions)
NOT_BLD_WORDS = ("noise", "barrier", "fence", "billboard", "retaining", "hoarding")


def _inside(b, q, tol=0.0):
    R = np.asarray(b["R"], float); lc = R.T @ (np.asarray(q, float) - np.asarray(b["center"], float))
    return bool((np.abs(lc) <= np.abs(np.asarray(b["size"], float)) / 2 + tol).all())


def metrics(S):
    rows = dict(thin3=[], fins=[], floating=[], tilted=[], frag=[], win_bad=[], over=[])
    tot = dict(road=0.0, corr=0.0, sidewalk=0.0, inf_road=0.0, inf_corr=0.0, inf_sidewalk=0.0)
    for o in S["objects"]:
        cat = o.get("category")
        if cat not in BLD:
            continue
        oid = str(o.get("id")); lab = (oid + " " + str(o.get("label", ""))).lower()
        ps = parts_of(o)
        for p in ps:
            if "size" in p:
                sz = np.abs(np.asarray(p["size"], float))
                if sz.min() < 0.05 or sz.prod() < 0.001:
                    rows["frag"].append(dict(id=oid, part=p.get("name"), size=np.round(sz, 3).tolist()))
                R = np.asarray(p["R"], float)
                if abs(R[2, 2]) < 0.999:
                    rows["tilted"].append(dict(id=oid, part=p.get("name"), Rzz=round(float(R[2, 2]), 4)))
        if "poly" in o:
            zz = np.asarray(o["poly"], float)[:, 2]
            if np.ptp(zz) > 0.3:
                rows["tilted"].append(dict(id=oid, part="poly", z_range=round(float(np.ptp(zz)), 2)))
        if cat != "building":
            continue
        hd = hull_dims(o)
        if hd:
            L, Wd, h, _ = hd
            if h > 3 and Wd < 4.0 and not any(w in lab for w in NOT_BLD_WORDS):
                rows["thin3"].append(dict(id=oid, L=round(L, 1), W=round(Wd, 2), h=round(h, 1)))
        v = dict(road=0.0, corr=0.0, sidewalk=0.0, inf_road=0.0, inf_corr=0.0)
        bps = body_parts(o)
        for p in ps:
            r = part_overlap(p)
            for k in ("road", "corr", "sidewalk"):
                tot[k] += r[k]; v[k] += r[k]
                if p.get("provenance") == "inferred":
                    tot["inf_" + k] += r[k]
                    if k != "sidewalk":
                        v["inf_" + k] += r[k]
        if v["road"] + v["corr"] > 0.5:
            rows["over"].append(dict(id=oid, **{k: round(x, 1) for k, x in v.items()}))
        # fins: thin vertical body parts (short side < 1 m, long >= 3x short, h > 3) open to the air on BOTH long faces
        # (a 0.3 m facade layer backed by the building's volume is fine; a slab sticking out / standing alone is a fin)
        for p in bps:
            if "size" not in p:
                continue
            sz = np.abs(np.asarray(p["size"], float)); ia = 0 if sz[0] < sz[1] else 1; s2 = sorted(sz[:2])
            if not (sz[2] > 3 and s2[0] < 1.0 and s2[1] >= 3 * s2[0]):
                continue
            if len(bps) == 1:
                continue                      # a lone board = thin3, counted there
            R = np.asarray(p["R"], float); cc = np.asarray(p["center"], float); nrm = R[:, ia]; tng = R[:, 1 - ia]
            backed = []
            for sg in (1, -1):
                hits = 0
                for t in np.linspace(-0.4, 0.4, 5):
                    for zf in (-0.25, 0.25):
                        q = cc + nrm * sg * (sz[ia] / 2 + 0.4) + tng * t * sz[1 - ia] + np.array([0, 0, zf * sz[2]])
                        hits += any(_inside(b, q, 0.1) for b in bps if b is not p and "size" in b)
                backed.append(hits >= 5)
            if not any(backed):
                rows["fins"].append(dict(id=oid, part=p.get("name"), size=np.round(sz, 2).tolist()))
        # floating: a non-window part whose bottom is > 1 m above the ground and nothing of the same building under it
        for p in ps:
            if p.get("sub") == "window_panel" or p.get("role") in ("canopy", "awning", "balcony", "cornice"):
                continue
            q, z0, z1 = part_rect(p); gz = float(ground_z(q.mean(0)[None])[0])
            if z0 - gz <= 1.0:
                continue
            A = cv2.contourArea(q.astype(np.float32)); sup = False
            for p2 in ps:
                if p2 is p or p2.get("sub") == "window_panel":
                    continue
                q2, a0, a1 = part_rect(p2)
                if a1 < z0 - 0.3 or a0 > z0 - 0.05:
                    continue
                inter, _ = cv2.intersectConvexConvex(q.astype(np.float32), q2.astype(np.float32))
                if inter > 0.3 * A:
                    sup = True; break
            if not sup:
                rows["floating"].append(dict(id=oid, part=p.get("name"), gap=round(z0 - gz, 2)))
        # window panels: thickness <= 0.3 and flush with a body face (centre within 0.3 m of a body part surface)
        for p in ps:
            if p.get("sub") != "window_panel":
                continue
            sz = np.abs(np.asarray(p["size"], float)); th = float(min(sz[0], sz[1]))
            c = np.asarray(p["center"], float); dmin = 9e9
            for b in bps:
                if "size" not in b:
                    continue
                Rb = np.asarray(b["R"], float); lc = Rb.T @ (c - np.asarray(b["center"], float)); hb = np.abs(np.asarray(b["size"], float)) / 2
                dd = np.maximum(np.abs(lc) - hb, 0); dmin = min(dmin, float(np.linalg.norm(dd)))
            if th > 0.3 or (bps and "size" in bps[0] and dmin > 0.3):
                rows["win_bad"].append(dict(id=oid, part=p.get("name"), thick=round(th, 2), gap=round(dmin, 2)))
    out = {k: len(v) for k, v in rows.items()}
    out.update({k: round(x, 1) for k, x in tot.items()}); out["road_corr"] = round(tot["road"] + tot["corr"], 1)
    out["lists"] = rows
    return out


def report(path="scene.json", start="start/scene.json", show=12):
    A = metrics(jl(start)); Bm = metrics(jl(path))
    keys = ["thin3", "fins", "floating", "tilted", "frag", "win_bad", "road", "corr", "road_corr", "inf_road", "inf_corr", "inf_sidewalk"]
    print(f"{'metric':14s} {'start':>9s} {'yours':>9s}")
    for k in keys:
        flag = ""
        if k in ("frag",) and Bm[k] > 0: flag = "  <-- must be 0"
        elif k == "road_corr" and Bm[k] > A[k] + 1e-6: flag = "  <-- must not exceed start"
        elif k in ("thin3", "fins", "floating", "tilted", "win_bad") and Bm[k] > A[k]: flag = "  <-- worse than start"
        print(f"{k:14s} {A[k]:>9} {Bm[k]:>9}{flag}")
    for k in ("thin3", "fins", "floating", "tilted", "frag", "win_bad", "over"):
        L = Bm["lists"][k]
        if L:
            print(f"-- {k} ({len(L)}):", json.dumps(L[:show]))
    return A, Bm


# ------------------------------------------------------------------ pictures
def bev(path="scene.json", out="my_bev.png", box=None, ppm=None, ids=None, lidar=True):
    """top view of buildings (black, inferred parts magenta, walls green) over the zones + building LiDAR (height-coloured).
    box = (x0, y0, x1, y1) world metres to zoom; ids = highlight these object ids in red"""
    d = data(); S = jl(path); bl = buildings(S)
    if box is None:
        xy = np.concatenate([part_rect(p)[0] for o in bl for p in parts_of(o)] + [np.asarray(d["forbid"]["camera_path_xy"] or [[0, 0]], float)])
        lo, hi = xy.min(0) - 5, xy.max(0) + 5
    else:
        lo, hi = np.array(box[:2], float), np.array(box[2:], float)
    ppm = ppm or min(12.0, 2400.0 / max(hi - lo)); Wd, Hd = int((hi[0] - lo[0]) * ppm), int((hi[1] - lo[1]) * ppm)
    px = lambda xy: np.c_[(np.asarray(xy)[:, 0] - lo[0]) * ppm, (hi[1] - np.asarray(xy)[:, 1]) * ppm].astype(np.int32)
    im = np.full((Hd, Wd, 3), 255, np.uint8)
    gx, gy = np.meshgrid(np.arange(Wd), np.arange(Hd)); X = np.c_[lo[0] + (gx.ravel() + 0.5) / ppm, hi[1] - (gy.ravel() + 0.5) / ppm]
    for nm, col in (("sidewalk", (205, 235, 205)), ("corridor", (255, 220, 180)), ("road", (200, 200, 200))):
        m = zone_at(nm, X).reshape(Hd, Wd) > 0; im[m] = col
    if lidar:
        B = d["B"]; m = (B[:, 0] > lo[0]) & (B[:, 0] < hi[0]) & (B[:, 1] > lo[1]) & (B[:, 1] < hi[1]); B = B[m]
        if len(B):
            hgt = B[:, 2] - ground_z(B[:, :2]); q = px(B); ok = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
            cm = cv2.applyColorMap(np.clip(hgt / 30 * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]; o_ = np.argsort(hgt); o_ = o_[ok[o_]]
            im[q[o_, 1], q[o_, 0]] = cm[o_]
    for o in bl:
        hl = ids and str(o["id"]) in [str(i) for i in ids]
        for p in parts_of(o):
            if p.get("sub") == "window_panel":
                continue
            col = (0, 0, 255) if hl else ((0, 140, 0) if o.get("category") == "wall" else ((200, 0, 200) if p.get("provenance") == "inferred" else (0, 0, 0)))
            cv2.polylines(im, [px(part_rect(p)[0])], True, col, 2 if hl else 1, cv2.LINE_AA)
        c = px(np.concatenate([part_rect(p)[0] for p in parts_of(o)]).mean(0)[None])[0]
        cv2.putText(im, str(o["id"])[:30], (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255) if hl else (0, 0, 0), 1, cv2.LINE_AA)
    step = 10 if max(hi - lo) < 150 else 20
    for xm in np.arange(math.ceil(lo[0] / step) * step, hi[0], step):
        u = int((xm - lo[0]) * ppm); cv2.line(im, (u, 0), (u, 8), (0, 0, 0), 1); cv2.putText(im, f"{xm:.0f}", (u + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    for ym in np.arange(math.ceil(lo[1] / step) * step, hi[1], step):
        v = int((hi[1] - ym) * ppm); cv2.line(im, (0, v), (8, v), (0, 0, 0), 1); cv2.putText(im, f"{ym:.0f}", (10, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(HERE, out), im); return os.path.join(HERE, out)


def side(oid, path="scene.json", out=None, buf=3.0):
    """elevation of one building seen perpendicular to its long axis: LiDAR points within buf m of its footprint
    (colour = depth along the view) + its parts' outlines (black observed, magenta inferred, blue windows)"""
    S = jl(path); o = next(o for o in buildings(S) if str(o["id"]) == str(oid)); ps = parts_of(o)
    xy = np.concatenate([part_rect(p)[0] for p in ps]); L, Wd, u, v, c = obb(xy)
    X = lidar_near(cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2), buf=buf)
    gz = float(ground_z(c[None])[0]); a = (X[:, :2] - c) @ u; b = (X[:, :2] - c) @ v
    zs = [part_rect(p)[2] for p in ps] + [gz + 5]; zmax = max(zs) + 3; ppm = min(20.0, 1600.0 / max(L + 10, zmax - gz + 4))
    Wi, Hi = int((L + 10) * ppm), int((zmax - gz + 4) * ppm)
    im = np.full((Hi, Wi, 3), 255, np.uint8)
    U = lambda s: ((s + L / 2 + 5) * ppm).astype(int); V = lambda z: (Hi - 1 - (z - gz + 2) * ppm).astype(int)
    if len(X):
        cm = cv2.applyColorMap(np.clip((b - b.min()) / max(1e-6, np.ptp(b)) * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
        uu, vv = U(a), V(X[:, 2]); ok = (uu >= 0) & (uu < Wi) & (vv >= 0) & (vv < Hi); im[vv[ok], uu[ok]] = cm[ok]
    for p in ps:
        q, z0, z1 = part_rect(p); s = (q - c) @ u; col = (255, 80, 0) if p.get("sub") == "window_panel" else ((200, 0, 200) if p.get("provenance") == "inferred" else (0, 0, 0))
        cv2.rectangle(im, (int(U(np.array([s.min()]))[0]), int(V(np.array([z1]))[0])), (int(U(np.array([s.max()]))[0]), int(V(np.array([z0]))[0])), col, 1)
    cv2.line(im, (0, int(V(np.array([gz]))[0])), (Wi, int(V(np.array([gz]))[0])), (0, 150, 0), 1)
    cv2.putText(im, f"{oid}: long axis {L:.1f} m, short {Wd:.1f} m; colour = depth across (blue near side .. red far side); green = ground", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    out = out or f"my_side_{str(oid)[:40].replace('/', '_').replace(':', '_')}.png"
    cv2.imwrite(os.path.join(HERE, out), im); return os.path.join(HERE, out)


def project(frame, path="scene.json", out=None, ids=None):
    """draw the building/wall parts' edges into the photo of a frame (photos/f_XXXX.jpg, frames listed in photos/index.json)"""
    idx = jl("photos/index.json"); e = idx[str(frame)]; img = cv2.imread(os.path.join(HERE, e["file"]))
    c2w = np.asarray(e["c2w"], float); Kk = np.asarray(e["K"], float); w2c = np.linalg.inv(c2w)
    S = jl(path)
    for o in buildings(S):
        if ids and str(o["id"]) not in [str(i) for i in ids]:
            continue
        for p in parts_of(o):
            q, z0, z1 = part_rect(p)
            col = (255, 120, 0) if p.get("sub") == "window_panel" else ((0, 160, 0) if o.get("category") == "wall" else ((200, 0, 200) if p.get("provenance") == "inferred" else (0, 0, 255)))
            Pc = np.array([[x, y, z] for z in (z0, z1) for x, y in q])
            Xc = (w2c[:3, :3] @ Pc.T + w2c[:3, 3:4]).T
            if (Xc[:, 2] < 0.5).any():
                continue
            uv = (Kk @ Xc.T).T; uv = uv[:, :2] / uv[:, 2:3]
            for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
                a, b = uv[i], uv[j]
                if np.abs(np.r_[a, b]).max() < 1e5:
                    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 1, cv2.LINE_AA)
    out = out or f"my_proj_f{int(frame):04d}.jpg"
    cv2.imwrite(os.path.join(HERE, out), img); return os.path.join(HERE, out)


if __name__ == "__main__":
    import sys
    report(sys.argv[1] if len(sys.argv) > 1 else "scene.json")
