

import argparse, json, os, sys, time, math
F1 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, F1)
import fp2_build_r10 as R
import numpy as np, cv2
from scipy import ndimage as ndi
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
from shapely.ops import unary_union
EZ, GS = R.EZ, R.GS
P, GB, GSD = R.P, R.GB, R.GSD
RL = 0.25
SMALLKEEP = ("canopy", "awning", "portico", "marquee")
CLOSE_M = float(os.environ.get("FP3_CLOSE", 2.0)); OPEN_M = float(os.environ.get("FP3_OPEN", 1.5)); DMIN = float(os.environ.get("FP3_DMIN", 4.0))
MINSIDE = float(os.environ.get("FP3_MINSIDE", 1.5)); MINCOMP = float(os.environ.get("FP3_MINCOMP", 20.0)); FP3_OSM = int(os.environ.get("FP3_OSM", 1))
ABS_D = 3.0
FP3_POLY = int(os.environ.get("FP3_POLY", 1))

def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d

def lab_of(o):
    return " ".join(str(o.get(k_, "")) for k_ in ("id", "label", "name", "src_label", "source_label")).lower()

def rects_of(o):
    out = []
    for p in EZ.parts_of(o):
        try:
            q, z0, z1 = EZ.part_rect(p); out.append((np.asarray(q, float)[:, :2], float(z0), float(z1)))
        except Exception:
            pass
    return out

def _safe(f, d):
    try:
        return f()
    except Exception:
        return d

def poly_of(rs):
    ps = [Polygon(q).buffer(0) for q, _, _ in rs if len(q) >= 3]
    ps = [p.buffer(0) for p in ps if p.is_valid]
    ps = [p for p in ps if p.area > 1e-4]
    return unary_union(ps) if ps else Polygon()

def dom_theta(segs):

    if not segs:
        return 0.0
    w = np.array([s[0] for s in segs]); t = np.radians([s[1] for s in segs])
    return math.degrees(math.atan2((w * np.sin(4 * t)).sum(), (w * np.cos(4 * t)).sum()) / 4.0) % 90.0

def edges_of(q):
    q = np.asarray(q, float); out = []
    for i in range(len(q)):
        d = q[(i + 1) % len(q)] - q[i]; L = float(np.hypot(*d))
        if L > 0.3:
            out.append((L, math.degrees(math.atan2(d[1], d[0]))))
    return out

def max_rect(M):

    nr, nc = M.shape; h = np.zeros(nc, np.int32); best = (0, 0, 0, 0, 0)
    for r in range(nr):
        h = np.where(M[r], h + 1, 0); st = []
        hh = list(h) + [0]
        for c in range(nc + 1):
            s = c
            while st and st[-1][1] >= hh[c]:
                s, hv = st.pop()
                a = hv * (c - s)
                if a > best[0]:
                    best = (a, r - hv + 1, r + 1, s, c)
            st.append((s, hh[c]))
    return best

def decompose(M, minside):
    M = M.copy(); out = []; ms = max(1, int(round(minside / RL)))
    for _ in range(60):
        if M.sum() < ms * ms:
            break
        a, r0, r1, c0, c1 = max_rect(M)
        if a <= 0:
            break
        if (r1 - r0) < ms or (c1 - c0) < ms:

            break
        out.append((r0, r1, c0, c1)); M[r0:r1, c0:c1] = False
    return out, int(M.sum())

def snap_edges(xy, LD, rec, maxd=2.0):

    n = len(xy); off = np.zeros(n); snaps = []
    ccw = Polygon(xy).exterior.is_ccw
    for i in range(n):
        p, q = xy[i], xy[(i + 1) % n]; d = q - p; L = float(np.hypot(*d))
        if L < 3.0:
            continue
        t = d / L; nout = np.array([t[1], -t[0]]) if ccw else np.array([-t[1], t[0]])
        idx = LD.vt.query_ball_point((p + q) / 2, r=L / 2 + 3.0)
        if len(idx) < 30:
            continue
        r_ = LD.V[idx, :2] - p; a = r_ @ t; b = r_ @ nout
        m = (a > 0.1 * L) & (a < 0.9 * L) & (np.abs(b) <= 2.5)
        if m.sum() < 30:
            continue
        cov = len(np.unique(np.floor(a[m] / 0.5))) * 0.5 / (0.8 * L)
        if cov < 0.3:
            continue
        dd = float(np.median(b[m]))
        if abs(dd) <= maxd and abs(dd) > 0.05:
            off[i] = dd; snaps.append(round(dd, 2))
    if not off.any():
        return xy, snaps
    lines = []
    for i in range(n):
        p, q = xy[i], xy[(i + 1) % n]; d = q - p; t = d / max(np.hypot(*d), 1e-9); nout = np.array([t[1], -t[0]]) if ccw else np.array([-t[1], t[0]])
        lines.append((p + nout * off[i], t, nout))
    new = []
    for i in range(n):
        (p1, t1, n1), (p2, t2, n2) = lines[i - 1], lines[i]
        den = t1[0] * t2[1] - t1[1] * t2[0]
        if abs(den) < 0.17:
            new.append(xy[i] + (n1 * off[i - 1] + n2 * off[i]) / 2)
        else:
            w = p2 - p1; s_ = (w[0] * t2[1] - w[1] * t2[0]) / den; new.append(p1 + t1 * s_)
    new = np.array(new); P0, P1 = Polygon(xy), Polygon(new)
    if not P1.is_valid or abs(P1.area - P0.area) > 0.35 * P0.area:
        return xy, ["rejected"]
    return new, snaps

BITE_MAX = float(os.environ.get("FP3_BITE", 0.6))

def face_retreat(M, obs, rl):

    bite = obs & M
    if not bite.any():
        return M, 0
    M = M.copy(); lb, nb = ndi.label(bite, np.ones((3, 3))); nret = 0
    for k in range(1, nb + 1):
        best = None
        for tr in (False, True):
            for fl in (False, True):
                A = M.T if tr else M; A = A[::-1] if fl else A
                B = (lb.T if tr else lb); B = (B[::-1] if fl else B) == k
                r, c = np.nonzero(B); dep = 0; tops = {}
                for c_ in np.unique(c):
                    r0 = r[c == c_].min(); t_ = r0
                    while t_ + 1 < A.shape[0] and A[t_ + 1, c_]:
                        t_ += 1
                    rr_ = r[c == c_]; dep = max(dep, int(t_ - rr_.min() + 1)); tops[c_] = t_
                if best is None or dep < best[0]:
                    best = (dep, tr, fl, tops)
        dep, tr, fl, tops = best
        if dep * rl > BITE_MAX + 1e-6:
            continue
        A = M.T if tr else M; A = A[::-1] if fl else A
        anyc = A.any(0); colTop = np.where(anyc, A.shape[0] - 1 - np.argmax(A[::-1], 0), -10 ** 6)
        tf = int(np.median(list(tops.values())))
        okc = np.abs(colTop - tf) <= 1
        cs = sorted(tops); c_lo, c_hi = cs[0], cs[-1]
        while c_lo - 1 >= 0 and okc[c_lo - 1]:
            c_lo -= 1
        while c_hi + 1 < A.shape[1] and okc[c_hi + 1]:
            c_hi += 1
        for c_ in range(c_lo, c_hi + 1):
            t_ = int(colTop[c_]) if okc[c_] else int(tops.get(c_, -1))
            if t_ < 0:
                continue
            A[max(0, t_ - dep + 1):t_ + 1, c_] = False
        nret += 1
    return M, nret

def poly_retreat(pg, hs):

    from shapely.geometry import LineString
    from shapely.geometry.polygon import orient
    n = 0
    for h in hs:
        if pg.geom_type != "Polygon" or pg.is_empty:
            break
        hb = h.buffer(0.15, join_style=2)
        if not pg.intersects(hb):
            continue
        it = pg.intersection(hb)
        gs = [g for g in getattr(it, "geoms", [it]) if hasattr(g, "exterior") and not g.is_empty]
        if not gs:
            continue
        ip = np.concatenate([np.asarray(g.exterior.coords) for g in gs])
        xy = np.asarray(orient(pg, 1.0).exterior.coords); best = None
        for a, b in zip(xy[:-1], xy[1:]):
            d = b - a; L = float(np.linalg.norm(d))
            if L < 1e-6 or not LineString([a, b]).intersects(hb):
                continue
            t = d / L; ni = np.array([-t[1], t[0]]); dep = float(((ip - a) @ ni).max())
            if best is None or dep < best[0]:
                best = (dep, a, b, t, ni)
        if best is None or best[0] > BITE_MAX or best[0] <= 0:
            continue
        dep, a, b, t, ni = best
        cut = Polygon([a - t * 0.05 - ni * 0.05, b + t * 0.05 - ni * 0.05, b + t * 0.05 + ni * dep, a - t * 0.05 + ni * dep])
        q = _safe(lambda: pg.difference(cut).buffer(0), pg)
        if q.geom_type == "MultiPolygon":
            q = max(q.geoms, key=lambda g: g.area)
        if q.geom_type == "Polygon" and q.area >= 0.8 * pg.area:
            pg = q; n += 1
    return pg, n

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); K = a.key
    sc = jl(a.src); objs = sc["objects"]; VOTES = (jl(R.VOTEF, {}) or {}).get(K, {})
    LD = R.Lidar(K, sc)
    Gp = np.load(f"{GSD}/v2far/_adref/{K}/ground.npz")["G"][:, :2].astype(np.float64)
    bp = []
    for o in objs:
        if o.get("category") == "building":
            bp += [q for q, _, _ in rects_of(o)]
    Z = EZ.Zone(K, bld_polys=bp)

    GCOV = np.zeros(Z.n, np.uint8); gij = np.floor((Gp - Z.lo) / Z.res).astype(int)
    okg = (gij >= 0).all(1) & (gij[:, 0] < Z.n[0]) & (gij[:, 1] < Z.n[1]); GCOV[gij[okg, 0], gij[okg, 1]] = 1
    GCOV = cv2.dilate(GCOV, np.ones((41, 41), np.uint8))
    def zfill(Rr, q, val=1):
        cv2.fillPoly(Rr, [Z.pix(np.asarray(q, float)[:, :2])], int(val), shift=3)

    keep, units_src, loose = [], [], []
    for o in objs:
        if o.get("category") != "building":
            keep.append(o); continue
        lab = lab_of(o); vote = VOTES.get(str(o.get("id")))
        pv = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
        if vote == "other" or (any(w in lab for w in SMALLKEEP) and not pv.get("fp1")):
            keep.append(o); continue
        if pv.get("fp1"):
            units_src.append(o)
        else:
            loose.append(o)

    FORB = ((Z.road > 0) | (Z.corr > 0)).astype(np.uint8)
    cams = np.array([np.asarray(fr["c2w"], float)[:3, 3] for fr in sc.get("frames") or []])
    hw = max(4.0, float(getattr(Z, "road_hw", 4.0) or 4.0))
    if len(cams) >= 4:
        for e0, e1 in ((cams[-4, :2], cams[-1, :2]), (cams[3, :2], cams[0, :2])):
            d = e1 - e0
            if np.linalg.norm(d) > 0.5:
                d = d / np.linalg.norm(d); nn = np.array([-d[1], d[0]])
                zfill(FORB, [e1 + nn * hw, e1 - nn * hw, e1 + d * 250 - nn * hw, e1 + d * 250 + nn * hw])
    inp = jl(f"{GSD}/gold_new/rounds/pre121_b/{K}/inputs.json", {}) or {}
    obst = [("base", o) for o in keep] + [(lay, o) for lay in ("vt", "ot") for o in ((jl(inp.get(lay) or "", {}) or {}).get("objects", []))]
    n_obst = 0; HARD = []; OBS = np.zeros_like(FORB)
    for lay, o in obst:
        c = str(o.get("category", "")).lower()
        if c == "building" and lay != "base":
            continue
        if any(g_ in c for g_ in GS.GROUNDC) or c in ("marking",) or "tree" in c or "palm" in c:
            continue
        if o.get("kind") == "human" or c in ("person", "pedestrian"):
            for bx in (o.get("boxes") or []):
                try:
                    zfill(FORB, EZ.part_rect(bx)[0])
                except Exception:
                    pass
            n_obst += 1; continue
        if o.get("kind") == "dynamic" or c in ("rider",):
            continue
        for q, z0, z1 in rects_of(o) if (o.get("parts") or "poly" in o) else [(EZ.part_rect(b)[0], 0, 0) for b in (o.get("boxes") or [])[:1]]:
            try:
                zfill(FORB, q); zfill(OBS, q); n_obst += 1; HARD.append(Polygon(q).buffer(0))
            except Exception:
                pass

    TREE = np.zeros(Z.n, np.uint8); TRS = {}
    for lay, o in obst:
        c = str(o.get("category", "")).lower()
        if "tree" in c or "palm" in c:
            TRS[str(o.get("id"))] = o
    for o in TRS.values():
        pts = [p for p in (o.get("parts") or []) if "center" in p]
        cyl = [p for p in pts if p.get("shape") == "cyl" and max(p["size"][0], p["size"][1]) <= 1.2]
        cr = [p for p in pts if p not in cyl] or (o.get("boxes") or [])[:1]
        for p in cyl + ([] if cyl else (o.get("boxes") or [])[:1]):
            cc = np.asarray(p["center"], float); r_ = 0.8; HARD.append(Point(cc[0], cc[1]).buffer(r_))
            zfill(TREE, [[cc[0] - r_, cc[1] - r_], [cc[0] + r_, cc[1] - r_], [cc[0] + r_, cc[1] + r_], [cc[0] - r_, cc[1] + r_]])
        for p in cr:
            try:
                q = np.asarray(EZ.part_rect(p)[0], float); c0_ = q.mean(0); zfill(TREE, c0_ + 0.6 * (q - c0_))
            except Exception:
                pass
    HARD = [h for h in HARD if not h.is_empty and h.is_valid]; HT = STRtree(HARD) if HARD else None

    U = []
    for o in units_src:
        rs = rects_of(o); U.append(dict(id=str(o["id"]), src=[o], rs=rs, poly=poly_of(rs), far=str(o["id"]).startswith("far") or any(str(m).startswith("far_") for m in (o["provenance"]["fp1"].get("members") or []))))
    absorbed = {}
    for o in loose:
        rs = rects_of(o); pg = poly_of(rs)
        if pg.is_empty:
            keep.append(o); continue
        best = None
        for u in U:
            if u["poly"].is_empty:
                continue
            d_ = _safe(lambda: u["poly"].distance(pg), 1e9)
            if d_ <= ABS_D and (best is None or d_ < best[0]):
                best = (d_, u)
        if best:
            u = best[1]; u["src"].append(o); u["rs"] += rs; absorbed.setdefault(u["id"], []).append(str(o["id"]))
        else:
            U.append(dict(id=str(o["id"]), src=[o], rs=rs, poly=pg, far=str(o["id"]).startswith("far")))
    for u in U:
        u["poly"] = poly_of(u["rs"])
    U = [u for u in U if not u["poly"].is_empty]

    LAB = -np.ones(Z.n, np.int32)
    for i, u in enumerate(U):
        for q, _, _ in u["rs"]:
            zfill(LAB, q, i)

    G2 = []
    try:
        pk_ = (jl(f"{GB}/v3/_pick/PICK.json", {}) or {}).get(K, {})
        G2SRC = pk_["bld"] if pk_.get("src") not in (None, "blocked") and pk_.get("bld") else (jl(f"{P}/blockout/lowcost_v21/ds_loop_v22/gold121.json", {}) or {}).get(K, {}).get("gold", "")
        for o in (jl(G2SRC, {}) or {}).get("objects", []):
            if str(o.get("category", "")).lower() in ("building", "house") and not any(w in lab_of(o) for w in SMALLKEEP) and VOTES.get(str(o.get("id"))) not in ("wall", "other"):
                rs = rects_of(o); pg = poly_of(rs)
                if not pg.is_empty:
                    G2.append((pg, max([z1 for _, _, z1 in rs] or [0])))
    except Exception as ex:
        G2SRC = "err " + repr(ex)[:80]

    OSM = []; rep_osm = None
    if FP3_OSM and K.startswith("nuscenes"):
        try:
            import nusc_xf
            B_, _ = nusc_xf.load_osm(K, pad=120, refined=True)
            OSM = [Polygon(b).buffer(0) for b in B_ if len(b) >= 3]; OSM = [p for p in OSM if p.area > 4]
            rx = nusc_xf.refine(K); rep_osm = dict(n=len(OSM), accepted=rx.get("accepted"), mode=rx.get("mode"))
        except Exception as ex:
            print("OSM skipped", ex); OSM = []
    match = {}
    for oi, Pg in enumerate(OSM):
        for i, u in enumerate(U):
            if u["far"]:
                continue
            ia = _safe(lambda: Pg.intersection(u["poly"]).area, 0.0)
            if ia >= 0.3 * u["poly"].area or ia >= 40.0:
                match.setdefault(i, []).append((ia, oi))
    u_osm = {}
    for i, l in match.items():
        u_osm[i] = [oi for ia, oi in l]
    osm_users = {}
    for i, l in u_osm.items():
        for oi in l:
            osm_users.setdefault(oi, []).append(i)

    rep = dict(key=K, src=a.src, rule=__doc__, osm=rep_osm, g2src=G2SRC, n_obst=n_obst, absorbed=absorbed, kept=[str(o.get("id")) for o in keep if o.get("category") == "building"], units=[])
    out_objs = list(keep)
    for i, u in enumerate(U):
        rec = dict(id=u["id"], members=[str(o.get("id")) for o in u["src"]])
        r10top = max(z1 for _, _, z1 in u["rs"]); r10bot = min(z0 for _, _, z0 in u["rs"])
        osm_p = None
        if i in u_osm:
            osm_p = unary_union([OSM[oi] for oi in u_osm[i]])

        if osm_p is not None:
            segs = []
            for g in getattr(osm_p, "geoms", [osm_p]):
                segs += edges_of(np.asarray(g.exterior.coords)[:-1])
            th = dom_theta(segs)
        else:
            segs = []
            for q, _, _ in u["rs"]:
                segs += edges_of(q)
            th = dom_theta(segs)
        e1 = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))]); e2 = np.array([-e1[1], e1[0]])
        geo = u["poly"] if osm_p is None else u["poly"].union(osm_p)
        allpts = np.concatenate([np.asarray(g.exterior.coords) for g in getattr(geo, "geoms", [geo]) if hasattr(g, "exterior")])
        c0 = allpts.mean(0); lu = (allpts - c0) @ e1; lv = (allpts - c0) @ e2; mg = DMIN + 4
        u0, v0 = lu.min() - mg, lv.min() - mg; nu_ = int(math.ceil((lu.max() + mg - u0) / RL)); nv_ = int(math.ceil((lv.max() + mg - v0) / RL))
        if nu_ * nv_ > 6_000_000:
            rec["result"] = "too big, kept r10"; rep["units"].append(rec); out_objs += u["src"]; continue

        uu = u0 + (np.arange(nu_) + 0.5) * RL; vv = v0 + (np.arange(nv_) + 0.5) * RL
        UU, VV = np.meshgrid(uu, vv)
        XY = c0 + UU[..., None] * e1 + VV[..., None] * e2
        ij = np.floor((XY - Z.lo) / Z.res).astype(int); inb = (ij[..., 0] >= 0) & (ij[..., 1] >= 0) & (ij[..., 0] < Z.n[0]) & (ij[..., 1] < Z.n[1])
        ii = np.clip(ij[..., 0], 0, Z.n[0] - 1); jj = np.clip(ij[..., 1], 0, Z.n[1] - 1)
        forb = (FORB[ii, jj] > 0) & inb; lab = np.where(inb, LAB[ii, jj], -1); other = (lab >= 0) & (lab != i)
        allowed = ~forb & ~other
        def rast(pg):
            M = np.zeros((nv_, nu_), np.uint8)
            for g in getattr(pg, "geoms", [pg]):
                if not hasattr(g, "exterior") or g.is_empty:
                    continue
                q = np.asarray(g.exterior.coords)[:, :2] - c0; pts = np.c_[(q @ e1 - u0) / RL - 0.5, (q @ e2 - v0) / RL - 0.5]
                cv2.fillPoly(M, [np.round(pts * 8).astype(np.int32)], 1, shift=3)
                for h_ in g.interiors:
                    q = np.asarray(h_.coords)[:, :2] - c0; pts = np.c_[(q @ e1 - u0) / RL - 0.5, (q @ e2 - v0) / RL - 0.5]
                    cv2.fillPoly(M, [np.round(pts * 8).astype(np.int32)], 0, shift=3)
            return M > 0
        own = rast(u["poly"]) & ~other
        treec = (TREE[ii, jj] > 0) & inb
        allowed = allowed & ~(treec & ~own)
        g2m = np.zeros_like(own); g2top = 0.0
        for pg, gt in (G2 if int(os.environ.get("FP3_G2", 1)) else []):
            ia_ = _safe(lambda: pg.intersection(u["poly"]).area, 0.0)
            if ia_ >= 0.2 * min(pg.area, max(u["poly"].area, 1e-6)) or ia_ >= 15.0:
                g2m |= rast(pg); g2top = max(g2top, gt)
        if osm_p is not None:
            om = rast(osm_p) & allowed
            users = sorted(set(j for oi in u_osm[i] for j in osm_users.get(oi, [])))
            if len(users) > 1:

                def urange(mj):
                    cols = np.nonzero(mj.any(0))[0]; return (cols.min(), cols.max()) if len(cols) else None
                cols = np.arange(nu_)
                def udist(rg):
                    return np.maximum(0, np.maximum(rg[0] - cols, cols - rg[1])).astype(float) if rg else np.full(nu_, np.inf)
                du_me = udist(urange(own)); du_o = np.full(nu_, np.inf); mo = np.zeros_like(own)
                for j in users:
                    if j == i:
                        continue
                    mj = rast(U[j]["poly"]); mo |= mj; du_o = np.minimum(du_o, udist(urange(mj)))
                colmine = du_me < du_o; colother = du_o < du_me; tie = ~colmine & ~colother
                keepm = np.zeros_like(own); keepm[:, colmine] = True
                if tie.any() and mo.any():
                    dist_me = ndi.distance_transform_edt(~own); dist_o = ndi.distance_transform_edt(~mo)
                    keepm[:, tie] = (dist_me <= dist_o)[:, tie]
                om &= keepm
                rec["block_split"] = [U[j]["id"] for j in users]

            ext = om & ~own & ~g2m
            gc = (GCOV[ii, jj] > 0) & inb
            rec["osm_off_ground_m2"] = round(float((ext & ~gc).sum()) * RL * RL, 1); om &= ~(ext & ~gc); ext &= gc
            if ext.any():

                H_ = max(r10top - r10bot, 3.0); xs = XY[ext]; cj = LD.cells(xs)
                bs = [b for b in range(len(R.FREE_BANDS) - 1) if R.FREE_BANDS[b + 1] > 2.5 and R.FREE_BANDS[b] < H_]
                hh = (LD.hitB[bs][:, cj[:, 0], cj[:, 1]].sum(0) >= 3) & bool(int(os.environ.get("FP3_HITRM", 0)))
                E2 = np.zeros_like(om); E2[ext] = hh
                E2 = cv2.dilate(E2.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                om &= ~(E2 & ext); rec["osm_lidar_hit_removed_m2"] = round(float((E2 & ext).sum()) * RL * RL, 1); ext &= ~E2
                xs = XY[ext]; fr = LD.is_free(xs, H_)
                tmp = np.zeros(int(ext.sum()), bool); tmp[:] = fr; E = np.zeros_like(om); E[ext] = tmp; om &= ~E
                rec["osm_free_removed_m2"] = round(float(tmp.sum()) * RL * RL, 1)

            g2a = float(g2m.sum()) * RL * RL or float(own.sum()) * RL * RL
            seen = own.copy(); q_ = LD.V[:, :2] - c0; pa_ = ((q_ @ e1 - u0) / RL).astype(int); pb_ = ((q_ @ e2 - v0) / RL).astype(int)
            okq = (pa_ >= 0) & (pb_ >= 0) & (pa_ < nu_) & (pb_ < nv_); vin = np.zeros_like(own); vin[pb_[okq], pa_[okq]] = True
            seen |= vin & om; seen = cv2.dilate(seen.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            reach = float((ndi.distance_transform_edt(~seen)[om]).max()) * RL if om.any() and seen.any() else 0.0
            oa = float(om.sum()) * RL * RL
            if oa > 2.5 * g2a or reach > 30.0:
                rec["osm_rejected_oversize"] = dict(osm_m2=round(oa, 1), g2_m2=round(g2a, 1), reach_beyond_seen_m=round(reach, 1)); osm_p = None
            else:
                M = om | (own & allowed)
                rec["footprint"] = "osm" + (" block" if len(users) > 1 else "")
        if osm_p is None:
            M = (own | (g2m & allowed))
            k = max(1, int(round(CLOSE_M / RL)))
            Mc = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
            M = M | (Mc & allowed)
            Mf = ndi.binary_fill_holes(M); M = M | (Mf & allowed)

            for ax in (0, 1):
                A_ = M if ax == 0 else M.T; AL = allowed if ax == 0 else allowed.T; FB = forb if ax == 0 else forb.T
                n_ = A_.shape[0]; nd = int(round(DMIN / RL)); sh = int(round(6.0 / RL))

                minus = sum(int(FB[max(0, r - sh):r, c].any()) for c in range(A_.shape[1]) for r in [np.argmax(A_[:, c])] if A_[:, c].any())
                plus = sum(int(FB[r + 1:r + 1 + sh, c].any()) for c in range(A_.shape[1]) for r in [n_ - 1 - np.argmax(A_[::-1, c])] if A_[:, c].any())
                inward = 1 if minus >= plus else -1
                ext_n = 0
                for c in range(A_.shape[1]):
                    col = A_[:, c]
                    if not col.any():
                        continue
                    rr = np.nonzero(col)[0]; run = rr.max() - rr.min() + 1
                    if run >= nd:
                        continue
                    if inward > 0:
                        r = rr.max() + 1
                        while r < n_ and r - rr.min() < nd and AL[r, c]:
                            A_[r, c] = True; r += 1; ext_n += 1
                    else:
                        r = rr.min() - 1
                        while r >= 0 and rr.max() - r < nd and AL[r, c]:
                            A_[r, c] = True; r -= 1; ext_n += 1
                M = A_ if ax == 0 else A_.T
                rec.setdefault("thin_ext_m2", []).append(round(ext_n * RL * RL, 1))
            rec["footprint"] = "fp1-regularised r10 union" + (" + G2" if g2m.any() else "")
        obs_u = (OBS[ii, jj] > 0) & inb
        M0_ = M.copy(); M, nret_ = face_retreat(M, obs_u, RL)
        if nret_:
            rec["face_retreats"] = nret_; allowed = allowed & ~(M0_ & ~M)
        M &= allowed
        ko = max(1, int(round(OPEN_M / RL)))
        M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8)) > 0
        lb, nl = ndi.label(M)
        if nl:
            ar = ndi.sum(M, lb, range(1, nl + 1)) * RL * RL
            for k_, a_ in enumerate(ar):
                if a_ < MINCOMP:
                    M[lb == k_ + 1] = False

        TOP = np.zeros((nv_, nu_), np.float32)
        srcs = [(Polygon(q).buffer(0), z1) for q, _, z1 in u["rs"]] + [(pg, gt) for pg, gt in G2 if g2m.any() and _safe(lambda: pg.intersects(geo), False)]
        for pg, z1 in srcs:
            if pg.is_empty:
                continue
            mm = rast(pg); TOP[mm] = np.maximum(TOP[mm], z1)
        if (TOP > 0).any():
            _, ind = ndi.distance_transform_edt(TOP <= 0, return_indices=True); TOP = TOP[ind[0], ind[1]]
        else:
            TOP[:] = r10top
        def top_at(W):
            q_ = W - c0; a_ = np.clip(((q_ @ e1 - u0) / RL).astype(int), 0, nu_ - 1); b_ = np.clip(((q_ @ e2 - v0) / RL).astype(int), 0, nv_ - 1); return TOP[b_, a_]

        RW = []; left = 0; drop_g = []; thetas = []
        lb, nl = ndi.label(M)
        for k_ in range(1, nl + 1):
            Mk = lb == k_

            Wk_ = XY[Mk].astype(np.float32); (_, _), (w_a, w_b), _ = cv2.minAreaRect(Wk_)
            if min(w_a, w_b) + RL < 3.0:
                near_o = (cv2.dilate(Mk.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & other
                if near_o.any():
                    rec.setdefault("thin_dropped_m2", []).append(round(float(Mk.sum()) * RL * RL, 1)); continue
                rec.setdefault("thin_kept_m2", []).append(round(float(Mk.sum()) * RL * RL, 1))
            cs, _ = cv2.findContours(Mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cn = max(cs, key=cv2.contourArea); ap_ = cv2.approxPolyDP(cn, 6, True)[:, 0, :].astype(float)
            Wc = c0 + np.outer(u0 + (ap_[:, 0] + 0.5) * RL, e1) + np.outer(v0 + (ap_[:, 1] + 0.5) * RL, e2)
            thc = dom_theta(edges_of(Wc)) if len(Wc) >= 3 else th
            if R.angd(thc, th, 90.0) <= 2.0:
                f1, f2, cc_, ua, va, Mf, XYf = e1, e2, c0, u0, v0, Mk, XY
            else:
                f1 = np.array([math.cos(math.radians(thc)), math.sin(math.radians(thc))]); f2 = np.array([-f1[1], f1[0]])
                Wk = XY[Mk]; cc_ = Wk.mean(0); a_ = (Wk - cc_) @ f1; b_ = (Wk - cc_) @ f2
                ua, va = a_.min() - 1.0, b_.min() - 1.0; na, nb_ = int(math.ceil((a_.max() + 1 - ua) / RL)) + 1, int(math.ceil((b_.max() + 1 - va) / RL)) + 1
                Mf = np.zeros((nb_, na), np.uint8); Mf[((b_ - va) / RL).astype(int), ((a_ - ua) / RL).astype(int)] = 1
                Mf = cv2.morphologyEx(Mf, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
                AA, BB = np.meshgrid(ua + (np.arange(na) + 0.5) * RL, va + (np.arange(nb_) + 0.5) * RL)
                XYf = cc_ + AA[..., None] * f1 + BB[..., None] * f2

                q_ = XYf - c0; ia = ((q_ @ e1 - u0) / RL).astype(int); ib = ((q_ @ e2 - v0) / RL).astype(int)
                okf = (ia >= 0) & (ib >= 0) & (ia < nu_) & (ib < nv_)
                Mf &= okf & np.where(okf, Mk[np.clip(ib, 0, nv_ - 1), np.clip(ia, 0, nu_ - 1)] | cv2.dilate(Mk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)[np.clip(ib, 0, nv_ - 1), np.clip(ia, 0, nu_ - 1)], False)
                Mf &= np.where(okf, allowed[np.clip(ib, 0, nv_ - 1), np.clip(ia, 0, nu_ - 1)], False)
            thetas.append(round(thc if f1 is not e1 else th, 1))
            rects, lft = decompose(Mf, MINSIDE); left += lft

            nr_ = len(rects); par_ = list(range(nr_))
            def fd(x):
                while par_[x] != x:
                    par_[x] = par_[par_[x]]; x = par_[x]
                return x
            for p_ in range(nr_):
                for q2 in range(p_ + 1, nr_):
                    A1, B1 = rects[p_], rects[q2]
                    if A1[0] <= B1[1] and B1[0] <= A1[1] and A1[2] <= B1[3] and B1[2] <= A1[3]:
                        par_[fd(q2)] = fd(p_)
            garea = {}
            for p_, (r0, r1, cc0, cc1) in enumerate(rects):
                garea[fd(p_)] = garea.get(fd(p_), 0.0) + (r1 - r0) * (cc1 - cc0) * RL * RL
            drop_g += [round(v_, 1) for g_, v_ in garea.items() if v_ < 25.0]
            for p_, (r0, r1, cc0, cc1) in enumerate(rects):
                if garea[fd(p_)] >= 25.0:
                    RW.append((f1, f2, cc_, ua, va, r0, r1, cc0, cc1, XYf[r0:r1, cc0:cc1].reshape(-1, 2), k_))
        if drop_g:
            rec["dropped_isolated_m2"] = drop_g
        if not RW:

            rec["result"] = "no solid footprint"
            if r10top - r10bot <= 6.0:
                for o in u["src"]:
                    w = json.loads(json.dumps(o)); w["category"] = "wall"; w["provenance"] = dict(src=o.get("provenance"), fp3_recat="no solid LoD1 footprint, <= 6 m"); out_objs.append(w)
                rec["result"] += " -> wall"
            else:
                out_objs += u["src"]; rec["result"] += " -> kept r10"
            rep["units"].append(rec); continue
        parts = []; hs_ = []; zbs = []
        for n_, (f1, f2, cc_, ua, va, r0, r1, cc0, cc1, sub, kc_) in enumerate(RW):
            gz = LD.ground(sub); zb = float(max(gz.min(), np.percentile(gz, 5) - 2.0)) - 0.2
            ref_top = float(np.percentile(top_at(sub), 75))
            q_ = LD.V[:, :2] - cc_; pa = (q_ @ f1 - ua) / RL; pb = (q_ @ f2 - va) / RL
            m_ = (pb >= r0 - 2) & (pb < r1 + 2) & (pa >= cc0 - 2) & (pa < cc1 + 2)
            if m_.sum() >= 80 and int(os.environ.get("FP3_LIDARH", 1)):
                lt = float(np.percentile(LD.V[m_, 2], 98))
                if lt - zb < 0.7 * (ref_top - zb):
                    top = ref_top; hsrc = "r10/G2 top (LiDAR p98 %.1f < 0.7 H: FOV truncation)" % lt
                else:
                    top = lt; hsrc = "LiDAR roof p98 (%d pts)" % int(m_.sum())
            else:
                top = ref_top; hsrc = "r10/G2 top (LiDAR %d pts)" % int(m_.sum())
            top = max(top, zb + 2.5); hs_.append(hsrc.split(" (")[0]); zbs.append(zb)
            cu = ua + (cc0 + cc1) / 2 * RL; cv_ = va + (r0 + r1) / 2 * RL; ctr = cc_ + f1 * cu + f2 * cv_
            Rm = [[float(f1[0]), float(f2[0]), 0.0], [float(f1[1]), float(f2[1]), 0.0], [0.0, 0.0, 1.0]]
            parts.append(dict(center=[float(ctr[0]), float(ctr[1]), (zb + top) / 2], size=[(cc1 - cc0) * RL, (r1 - r0) * RL, top - zb], R=Rm, shape="box", role="body",
                              name=f"{u['id']}_lod1_{n_}", provenance="inferred",
                              evidence=dict(kind="fp3_lod1", footprint=rec["footprint"], height=hsrc)))
        top = max(p_["center"][2] + p_["size"][2] / 2 for p_ in parts); zb = min(zbs); th = thetas
        hsrc = ", ".join("%s x%d" % (k_, hs_.count(k_)) for k_ in sorted(set(hs_)))
        ent = dict(id=u["id"], category="building", kind="static", parts=parts, boxes=[R.GS_env(parts)],
                   provenance=dict(fp3=dict(tool="fp3_build.py (LoD1 replacement)", footprint=rec["footprint"], height=hsrc, theta=th),
                                   fp1=dict(members=rec["members"])))
        ents = [ent]
        if osm_p is not None and FP3_POLY:

            ents = []; kcs = [w_[-1] for w_ in RW]
            for kc in sorted(set(kcs)):
                pk = [p_ for p_, k2 in zip(parts, kcs) if k2 == kc]
                Mk = (lb == kc).astype(np.uint8)
                cs, hier = cv2.findContours(Mk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                holes = sum(cv2.contourArea(c_) for c_, h_ in zip(cs, hier[0]) if h_[3] >= 0) * RL * RL
                if holes > float(os.environ.get("FP3_HOLE", 0.5)):
                    ents.append(dict(id=f"{u['id']}_c{kc}", category="building", kind="static", parts=pk, boxes=[R.GS_env(pk)], provenance=ent["provenance"])); continue
                cn = max([c_ for c_, h_ in zip(cs, hier[0]) if h_[3] < 0], key=cv2.contourArea)
                ap_ = cv2.approxPolyDP(cn, 2.0, True)[:, 0, :].astype(float)
                Wc = c0 + np.outer(u0 + (ap_[:, 0] + 0.5) * RL, e1) + np.outer(v0 + (ap_[:, 1] + 0.5) * RL, e2)
                from shapely.geometry.polygon import orient
                pg = Polygon(Wc).buffer(RL / 2, join_style=2).simplify(0.3)

                pg2 = _safe(lambda: pg.buffer(-1.0, join_style=2).buffer(1.0, join_style=2), pg)
                if pg2.geom_type == "MultiPolygon":
                    pg2 = max(pg2.geoms, key=lambda g: g.area)
                if pg2.geom_type == "Polygon" and pg2.area >= 0.5 * pg.area:
                    pg = pg2
                xy_s, snaps = snap_edges(np.asarray(orient(pg, 1.0).exterior.coords)[:-1], LD, rec) if pg.geom_type == "Polygon" else (None, [])
                if xy_s is not None:
                    pg = Polygon(xy_s).buffer(0); rec.setdefault("edge_snaps", []).extend(snaps)
                if HT is not None and not pg.is_empty:
                    hs = [HARD[j] for j in HT.query(pg)]
                    if hs:
                        pg, nr2_ = poly_retreat(pg, hs)
                        if nr2_:
                            rec["poly_face_retreats"] = rec.get("poly_face_retreats", 0) + nr2_
                        pg = _safe(lambda: pg.difference(unary_union(hs).buffer(0.15, join_style=2)), pg)
                if pg.geom_type == "MultiPolygon":
                    gs = sorted(pg.geoms, key=lambda g: -g.area); pg = gs[0]; rec.setdefault("poly_split_dropped_m2", []).extend([round(g.area, 1) for g in gs[1:]])
                if pg.geom_type != "Polygon" or pg.area < 20 or len(pg.interiors):
                    ents.append(dict(id=f"{u['id']}_c{kc}", category="building", kind="static", parts=pk, boxes=[R.GS_env(pk)], provenance=ent["provenance"])); continue
                pg = orient(pg.simplify(0.2), 1.0); xy_ = np.asarray(pg.exterior.coords)[:-1]
                ar_ = np.array([p_["size"][0] * p_["size"][1] for p_ in pk]); tp_ = np.array([p_["center"][2] + p_["size"][2] / 2 for p_ in pk])
                o_ = np.argsort(tp_); tmed = float(tp_[o_][np.searchsorted(np.cumsum(ar_[o_]), 0.5 * ar_.sum())])
                zbk = min(p_["center"][2] - p_["size"][2] / 2 for p_ in pk)
                ents.append(dict(id=f"{u['id']}_c{kc}", category="building", kind="static", poly=[[float(x), float(y), zbk] for x, y in xy_], height=tmed - zbk,
                                 provenance=dict(ent["provenance"], fp3=dict(ent["provenance"]["fp3"], prism="OSM component prism, height = area-weighted median of its LoD1 cells", inferred=True))))
            if len(ents) == 1:
                ents[0]["id"] = u["id"]
        out_objs += ents
        rec.update(result="lod1", n_parts=len(parts), area_m2=round(float(M.sum()) * RL * RL, 1), dropped_cells_m2=round(left * RL * RL, 1), top=round(top, 2), zb=round(zb, 2), r10top=round(r10top, 2), hsrc=hsrc)
        rep["units"].append(rec)

        LAB[ii[M], jj[M]] = i
    sc["objects"] = out_objs
    rep["secs"] = round(time.time() - t0, 1)
    json.dump(sc, open(f"{a.out}/scene.json", "w"))
    json.dump(rep, open(f"{a.out}/build_report.json", "w"), indent=1, default=float)
    nl_ = sum(1 for r in rep["units"] if r.get("result") == "lod1")
    print(K, "units", len(U), "lod1", nl_, "osm", sum(1 for r in rep["units"] if str(r.get("footprint", "")).startswith("osm")), "secs", rep["secs"], flush=True)

if __name__ == "__main__":
    main()
