"""W304 PART_TEMPLATE_MISSING (mesh route LaMAR / EgoBody, p1_l6 lane before the W301 / W217 interpenetration lanes).
Where the scan is sparse (EgoBody foodlab lounge: the room scan misses it, only W300 HoloLens voxels), the L3 template fitters fail and fall back to
one envelope: shell chairs became blue solid boxes (fit_seat_v03: "no seat-base layer"), tripods became fit_small ellipsoid stacks (white
"propellers"), the small black round tables became a slice + one leg. Every object must be a template entity, no fragments.

detector (static, estimated, kind from the L3 VLM class word in the id / category):
  chair  (seat + chair / stool / office_chair): not a chair template = one or two parts (envelope), or no seat-like slab (z <= 12 cm, both sides
         >= 25 cm), or an L7-glued bag of pieces without a slab + upright (gold tally v2: office chairs = seat + back + one post + star base pass).
  tripod (id / subtype tripod): any ellipsoid part, or fewer than 3 parts.
  table  (category table, no cylinder top yet): the top layer of the scan points inside the envelope (+15 cm) is ROUND (convex hull area <= 0.86 x
         its minimum-area rectangle, rectangle aspect <= 1.3, area >= 0.1 m2, >= 15 top points), or, when only the rim arc is seen (HoloLens), a
         RANSAC circle r 0.2-0.75 m holds >= 50 % of the top points within 3 cm over >= 150 degrees of arc.
fix = part template sized by the scan points inside the envelope (+3 cm; scan triangles not on floor / wall / ceiling planes + HoloLens voxels,
not labelled wall), frame = minimum-area rectangle of those points (main part yaw when < 20 points); no default orientation:
  chair  seat slab at the seat layer (lowest 2 cm layer 25-65 cm above the floor whose 4 cm top-view occupancy is >= 60 % of the widest one: the
         rim of a shell is wider than its seat; none -> 55 % of the height),
         back panel on the side where the material above the seat lies (the axis with the smallest spread of those points, the sign of their mean),
         4 legs from the floor to the seat (seat >= 10 cm up; office_chair: gas-lift post + 5-spoke base); footprint = 3-97 % of the points, capped at 0.85 m per side (centred on the points).
         No material above the seat and height <= 0.6 m -> stool (seat on legs).  Bottom within 0.5 m of the floor -> legs reach the floor.
  tripod 3 legs (2.5 cm) from the floor to the apex (62 % of the height), mast to the top, head box 18 x 8 x 8 cm; spread radius = 90 % of the
         radial distances of the lower third of the points (15-45 cm); height < 45 cm -> grown up the column of points above it (r 12 cm, gaps
         <= 10 cm, <= 1.8 m); still < 45 cm -> not a tripod-sized thing.
  shell chair: the material above the seat wraps the back AND both sides (lateral bands >= 12 % each, front < 10 %) -> seat / back / arm
         ellipsoids + 4 splayed legs (gold foodlab shell style; no fixed per-segment rule).
  table  pedestal case: a table with a top and <= 1 support, top <= 1.0 m, sparse points (< 200) -> round pedestal table (diameter = top's long
         side, a seen chord).  round top (4 cm, diameter = the rectangle sides' mean) + centre column (6 cm) + base disc (half the diameter); when the material under
         the top sits on the rim (ring points > centre points) the existing thin legs are kept instead of the column.
  table  top slab only (nothing 10 cm below its underside, >= 30 cm up): square-ish <= 1.2 m -> round pedestal table, else top + 4 legs.
  A chair piece < 30 cm both ways is first grown from the points around it (r 35 cm, floor..1.1 m; >= 30 points, >= 30 cm).
  A chair / tripod piece too small to be one (top-view side < 30 cm and height < 30 cm, or a tripod < 45 cm after growing) is a fragment: it is
  dropped (the neighbouring template covers its material, or it is scan noise).
W307 FLOOR_UNDER_FURNITURE (floor patches under floor-standing objects) lives at the bottom of this module (its own lane, run before W304).
gate (p1_l6): relaxed depth gate: err_c must not rise (tol 5e-4), hole may rise <= 0.005 (err_c already counts unrendered pixels as 1.0;
an envelope that also covered unbuilt structure behind it exposes that hole once it becomes a chair; foodlab chair_21 alone +0.0026).
"""
import re, numpy as np

CHAIR = re.compile(r"(^|_)(chair|stool|office_chair)(_|$)", re.I)
NOTCHAIR = re.compile(r"bench|sofa|couch|armchair", re.I)
TRIPOD = re.compile(r"(^|_)tripod(_\d|$)", re.I)
ELL = ("ell", "ellipsoid", "sphere")


def _corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
    g = np.array([[a, b, d] for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)]); return c + (g * s) @ R.T


def _parts(x): return [p for p in (x.get("parts") or x.get("boxes") or []) if "size" in p and "center" in p]


def _env(x):
    C = np.concatenate([_corners(p) for p in _parts(x)]); return C.min(0), C.max(0)


def kind_of(x):
    cat = str(x.get("category", "")); i = x["id"]; st = str(x.get("subtype", "") or "")
    if TRIPOD.search(i) or st == "tripod": return "tripod"
    if cat in ("seat", "chair") and CHAIR.search(i) and not NOTCHAIR.search(i): return "chair"
    if cat == "table" and not re.search(r"(^|_)desk(_|$)", i) and st != "desk": return "table"      # desks are rectangular work tops
    return None


def _thin_up(p):
    s = np.asarray(p["size"], float); R = np.asarray(p.get("R", np.eye(3)), float); ax = int(np.argmax(s))
    return s[ax] >= 0.15 and abs(R[2, ax]) > 0.7 and sorted(s)[1] <= 0.08


def _slab(p):
    s = np.asarray(p["size"], float); R = np.asarray(p.get("R", np.eye(3)), float); ax = int(np.argmin(s)); o = [a for a in range(3) if a != ax]
    return s[ax] <= 0.12 and abs(R[2, ax]) > 0.9 and min(s[o]) >= 0.25


def _yawR(a): return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


class Points:
    """scan triangle centroids (struct label 0) + HoloLens voxels (not wall), above the floor"""
    def __init__(self, P, fz):
        self.P = np.asarray(P, float); self.fz = fz

    def inside(self, lo, hi, pad=0.03):
        m = np.all((self.P >= lo - pad) & (self.P <= hi + pad), 1) & (self.P[:, 2] > self.fz + 0.03); return self.P[m]


def _frame(x, Q):
    """yaw: minimum-area rectangle of the points (>= 20), else the largest part's long axis"""
    import cv2
    if len(Q) >= 20:
        (cx, cy), (w, h), a = cv2.minAreaRect(np.ascontiguousarray(Q[:, :2], np.float32)); return np.deg2rad(a)
    ps = _parts(x); p = max(ps, key=lambda p: np.prod(p["size"])); R = np.asarray(p.get("R", np.eye(3)), float)
    s = np.asarray(p["size"], float); k = max((0, 1), key=lambda a: s[a] * (1 - abs(R[2, a])))
    return float(np.arctan2(R[1, k], R[0, k]))


def _round_top(Q):
    """-> (is_round, centre xy, diameter, top z) from the top layer of the points"""
    import cv2
    if len(Q) < 15: return False, None, None, None
    z = Q[:, 2]; bins = np.floor((z - z.min()) / 0.02).astype(int); nb = bins.max() + 1
    cells = np.array([len(set(map(tuple, np.floor(Q[bins == b, :2] / 0.03).astype(int).tolist()))) if (bins == b).any() else 0 for b in range(nb)])
    if cells.max() < 8: return False, None, None, None
    kt = int(np.nonzero(cells >= 0.4 * cells.max())[0].max()); zt = z.min() + (kt + 1) * 0.02
    T = Q[(z >= zt - 0.06) & (z <= zt + 0.01)]
    if len(T) < 15: return False, None, None, None
    xy = np.ascontiguousarray(T[:, :2], np.float32); (cx, cy), (w, h), a = cv2.minAreaRect(xy); hull = cv2.convexHull(xy)
    ar = cv2.contourArea(hull); ra = max(w * h, 1e-9); asp = max(w, h) / max(min(w, h), 1e-6)
    ok = ra >= 0.1 and asp <= 1.3 and ar / ra <= 0.86
    if ok: return True, np.array([cx, cy]), float((w + h) / 2), float(zt)
    cf = _circle(T[:, :2]) if len(T) < 200 else None    # sparse HoloLens tops only: only the rim arc is seen (dense scan tops use the hull test)
    if cf is not None: return True, cf[0], 2 * cf[1], float(zt)
    return False, np.array([cx, cy]), float((w + h) / 2), float(zt)


def _circle(xy, rmin=0.2, rmax=0.75, tol=0.03, it=400):
    """RANSAC circle on the top-layer points: >= 50 % (>= 12) inliers within 3 cm, arc >= 5 of 12 30-degree sectors -> (centre, r)"""
    n = len(xy)
    if n < 12: return None
    rg = np.random.default_rng(0); best = None
    for _ in range(it):
        a, b, c = xy[rg.choice(n, 3, replace=False)]
        A = 2 * np.array([b - a, c - a]); d = np.array([b @ b - a @ a, c @ c - a @ a])
        if abs(np.linalg.det(A)) < 1e-9: continue
        o = np.linalg.solve(A, d); r = np.linalg.norm(a - o)
        if not (rmin <= r <= rmax): continue
        inl = np.abs(np.linalg.norm(xy - o, axis=1) - r) < tol
        if best is None or inl.sum() > best[2].sum(): best = (o, r, inl)
    if best is None: return None
    o, r, inl = best
    if inl.sum() < max(12, 0.5 * n): return None
    ang = np.arctan2(xy[inl, 1] - o[1], xy[inl, 0] - o[0]); sec = len(set(np.floor((ang + np.pi) / (np.pi / 6)).astype(int).tolist()))
    return (o, float(r)) if sec >= 5 else None


def detect(sc, PT, is_gt=lambda x: False):
    out = []
    for x in sc["objects"]:
        if x.get("kind") != "static" or not _parts(x) or is_gt(x): continue
        k = kind_of(x)
        if k is None: continue
        ps = _parts(x)
        if k in ("chair", "tripod") and PT is not None and _env(x)[0][2] - PT.fz > 0.5: continue    # v3: a 'chair' hanging 0.5 m+ up is not a chair (1501: one under the ceiling)
        if k == "chair":       # v2 (gold tally: 1501 office chairs = seat + back + one gas lift + star base): only envelopes / glued bags
            if len(ps) >= 4 and not x.get("merged"): continue
            if len(ps) == 3 and not x.get("merged") and any(_slab(p) for p in ps): continue
            if x.get("merged") and any(_slab(p) for p in ps) and sum(_thin_up(p) for p in ps) >= 1: continue
            out.append(dict(id=x["id"], kind=k, n_parts=len(ps), merged=len(x.get("merged", []))))
        elif k == "tripod":
            if not any(p.get("shape") in ELL for p in ps) and len(ps) >= 3: continue
            out.append(dict(id=x["id"], kind=k, n_parts=len(ps)))
        else:
            if any(p.get("shape") == "cyl" and _slab(p) for p in ps): continue
            lo, hi = _env(x); Q = PT.inside(lo, hi, 0.15); ok, c, D, zt = _round_top(Q)
            if ok: out.append(dict(id=x["id"], kind=k, n_parts=len(ps), diam=round(D, 3)))
            elif _pedestal_case(x, Q): out.append(dict(id=x["id"], kind=k, n_parts=len(ps), pedestal=True))
            elif PT is not None and _top_only(x, PT.fz): out.append(dict(id=x["id"], kind=k, n_parts=len(ps), top_only=True))
    return out


def _box(cl, size, Rw, c0):
    return dict(shape="box", center=(c0 + Rw @ np.asarray(cl, float)).tolist(), size=[float(v) for v in size], R=Rw.tolist())


def _cyl_between(a, b, d):
    a = np.asarray(a, float); b = np.asarray(b, float); v = b - a; L = float(np.linalg.norm(v)); z = v / max(L, 1e-9)
    t = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0]); xax = np.cross(t, z); xax /= np.linalg.norm(xax); yax = np.cross(z, xax)
    return dict(shape="cyl", center=((a + b) / 2).tolist(), size=[d, d, L], R=np.c_[xax, yax, z].tolist())


def build_chair(x, PT, cam=None):
    lo, hi = _env(x); Q = PT.inside(lo, hi); fz = PT.fz
    yaw = _frame(x, Q); Rw = _yawR(yaw); c0 = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
    C = np.concatenate([_corners(p) for p in _parts(x)]); Cl = (C - c0) @ Rw; llo, lhi = Cl.min(0), Cl.max(0)
    zb = fz if lo[2] - fz < 0.5 else lo[2]; top = hi[2]; H = top - zb
    ql = (Q - c0) @ Rw if len(Q) else np.zeros((0, 3))
    if max(lhi[0] - llo[0], lhi[1] - llo[1]) < 0.3 and (hi[2] - lo[2]) < 0.3:
        # v5: a chair piece too small to be a chair (a foot / leg seen alone) -> grow it from the points around it (r 35 cm, floor .. 1.1 m);
        # dropping it lost the only match of a real chair (lamar_1501 recall 121 -> 118)
        c_ = (lo + hi) / 2; P = PT.P; m = (np.linalg.norm(P[:, :2] - c_[:2], axis=1) < 0.35) & (P[:, 2] > fz + 0.03) & (P[:, 2] < fz + 1.1)
        if m.sum() < 30: return None, "fragment (< 30 cm both ways, < 30 points around it)"
        G = P[m]; glo, ghi = np.percentile(G, 3, 0), np.percentile(G, 97, 0)
        if max(ghi[0] - glo[0], ghi[1] - glo[1]) < 0.3 or ghi[2] - glo[2] < 0.3: return None, "fragment (< 30 cm both ways, grown < 30 cm)"
        x = dict(x, parts=[dict(shape="box", center=((glo + ghi) / 2).tolist(), size=(ghi - glo).tolist(), R=np.eye(3).tolist())])
        return build_chair(x, PT, cam)
    rng = []
    for a in (0, 1):
        if len(ql) >= 20: a0, a1 = np.percentile(ql[:, a], [3, 97]); a0, a1 = max(a0, llo[a]), min(a1, lhi[a])
        else: a0, a1 = llo[a], lhi[a]
        if a1 - a0 > 0.85:
            m = float(np.median(ql[:, a])) if len(ql) >= 20 else (a0 + a1) / 2; m = float(np.clip(m, a0 + 0.425, a1 - 0.425)); a0, a1 = m - 0.425, m + 0.425
        rng.append((a0, a1))
    (x0, x1), (y0, y1) = rng; w = np.array([x1 - x0, y1 - y0]); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    zs = None
    if len(ql) >= 10:
        zz = np.arange(zb + 0.25, min(zb + 0.65, top) + 1e-6, 0.02); occ = []
        for z_ in zz:
            m = np.abs(ql[:, 2] - z_) <= 0.02
            occ.append(len(set(map(tuple, np.floor(ql[m, :2] / 0.04).astype(int).tolist()))) if m.any() else 0)
        occ = np.array(occ)
        if len(occ) and occ.max() >= 6: zs = float(zz[np.nonzero(occ >= 0.6 * occ.max())[0][0]])   # lowest dense layer (a shell's rim is wider than its seat)
    how = "seat layer" if zs is not None else "55 % of height"
    if zs is None: zs = zb + 0.55 * H if H > 0.6 else top
    zs = min(zs, top)
    parts = []; back = None; shell = False
    up = ql[ql[:, 2] > zs + 0.12] if len(ql) else ql
    if top - zs >= 0.15:
        if len(up) >= 8:
            sd = np.array([up[:, a].std() / max(w[a], 1e-3) for a in (0, 1)]); a = int(np.argmin(sd))
            mc = up[:, a].mean() - (cx, cy)[a]; back = (a, 1.0 if mc >= 0 else -1.0, "material above the seat")
            # shell (one-piece curved seat + back + arms, e.g. Eames shells): the material above the seat wraps round: both lateral bands
            # (outer 25 % of the side axis) hold >= 12 % of it each and the front band < 10 %
            b_ = 1 - a; ub = (up[:, b_] - (cx, cy)[b_]) / max(w[b_] / 2, 1e-3); ua = (up[:, a] - (cx, cy)[a]) * back[1] / max(w[a] / 2, 1e-3)
            if (ub > 0.5).mean() >= 0.12 and (ub < -0.5).mean() >= 0.12 and (ua < -0.5).mean() < 0.10 and not re.search(r"office_chair", x["id"]):
                shell = True
        elif cam is not None and H > 0.6:
            v = (np.asarray(cam, float) - c0) @ Rw; a = int(np.argmax(np.abs(v[:2]) / np.maximum(w, 1e-3))); back = (a, -np.sign(v[a]) or 1.0, "away from the cameras (no points above the seat)")
    elif H <= 0.6:
        how += ", stool"
    ts = 0.05; tb = 0.05
    if shell and zs - zb >= 0.2:
        return _shell(x, Rw, c0, cx, cy, w, back, zs, zb, top, yaw), f"shell chair: {how}, seat z {zs - zb:.2f} m, material wraps back + both sides, {len(Q)} pts"
    parts.append(_box([cx, cy, zs - ts / 2], [w[0], w[1], ts], Rw, c0))
    if back is not None:
        a, sg, why_b = back; ctr = [cx, cy, (zs + top) / 2]; sz = [w[0], w[1], top - zs]
        ctr[a] = (cx, cy)[a] + sg * (w[a] / 2 - tb / 2); sz[a] = tb; parts.append(_box(ctr, sz, Rw, c0))
    if zs - ts - zb >= 0.10 and re.search(r"office_chair", x["id"]):     # office chair: gas-lift post + 5-spoke base (gold 1501 style)
        cw = c0 + Rw @ np.array([cx, cy, 0.0]); rs = 0.5 * min(w[0], w[1]); parts.append(_cyl_between(np.r_[cw[:2], zb + 0.06], np.r_[cw[:2], zs - ts], 0.05))
        for k in range(5):
            a = yaw + k * 2 * np.pi / 5; parts.append(_cyl_between(np.r_[cw[:2], zb + 0.04], np.r_[cw[:2] + rs * np.array([np.cos(a), np.sin(a)]), zb + 0.03], 0.035))
        how += ", post + 5-spoke base"
    elif zs - ts - zb >= 0.10:
        ix, iy = max(w[0] / 2 - 0.05, 0.02), max(w[1] / 2 - 0.05, 0.02)
        for sx in (-1, 1):
            for sy in (-1, 1):
                b = c0 + Rw @ np.array([cx + sx * ix, cy + sy * iy, 0.0]); parts.append(_cyl_between(np.r_[b[:2], zb], np.r_[b[:2], zs - ts], 0.03))
    else:
        parts[0] = _box([cx, cy, (zb + zs) / 2], [w[0], w[1], zs - zb], Rw, c0); how += ", seat block to the floor"
    return parts, f"chair: {how}, seat z {zs - zb:.2f} m, back {back[2] if back else 'none'}, {len(Q)} pts"


def _ell(cl, size, Rw, c0):
    p = _box(cl, size, Rw, c0); p["shape"] = "ell"; return p


def _shell(x, Rw, c0, cx, cy, w, back, zs, zb, top, yaw):
    """shell chair from the seat / table parts library (gold foodlab shells): seat ellipsoid, back ellipsoid on the back side, two arm
    ellipsoids along the sides, 4 splayed legs; all sizes from the point footprint / seat level / top"""
    a, sg, _ = back; b = 1 - a; c = np.array([cx, cy]); hb = max(top - zs, 0.15); parts = []
    w = np.minimum(np.asarray(w, float), 0.69); hb = min(hb, 0.59)     # ellipsoids <= the gold seat maximum 0.59 m (W228 cap)
    def L(da, db, z):      # local point from (back-axis offset, side-axis offset)
        v = np.zeros(3); v[a] = c[a] + da; v[b] = c[b] + db; v[2] = z; return v
    def S(sa, sb, sz):
        v = np.zeros(3); v[a] = sa; v[b] = sb; v[2] = sz; return v
    parts.append(_ell(L(0, 0, zs - 0.04), S(0.85 * w[a], 0.85 * w[b], 0.08), Rw, c0))
    parts.append(_ell(L(sg * (0.85 * w[a] / 2 - 0.045), 0, zs + hb / 2), S(0.09, 0.85 * w[b], hb), Rw, c0))
    for sb_ in (-1, 1):
        parts.append(_ell(L(sg * 0.1 * w[a], sb_ * (0.85 * w[b] / 2 - 0.035), zs + 0.08), S(0.65 * w[a], 0.07, 0.16), Rw, c0))
    ia, ib = max(0.85 * w[a] / 2 - 0.12, 0.05), max(0.85 * w[b] / 2 - 0.12, 0.05)
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            top_p = c0 + Rw @ L(s1 * ia, s2 * ib, zs - 0.08); bot = c0 + Rw @ L(s1 * (ia + 0.06), s2 * (ib + 0.06), zb)
            parts.append(_cyl_between(bot, top_p, 0.028))
    return parts


def build_tripod(x, PT):
    lo, hi = _env(x); Q = PT.inside(lo, hi); fz = PT.fz
    c = np.median(Q[:, :2], 0) if len(Q) >= 10 else (lo[:2] + hi[:2]) / 2
    zb = fz if lo[2] - fz < 0.3 else lo[2]; top = hi[2]; how = "envelope height"
    if top - zb < 0.45:
        P = PT.P; m = (np.linalg.norm(P[:, :2] - c, axis=1) < 0.12) & (P[:, 2] > top) & (P[:, 2] < zb + 1.8)
        for z_ in np.sort(P[m, 2]):
            if z_ - top > 0.10: break
            top = z_
        how = "grown up the point column"
    H = top - zb
    if H < 0.45: return None, f"fragment (tripod {H:.2f} m tall after growing)"
    yaw = _frame(x, Q)
    low = Q[Q[:, 2] < zb + 0.35 * H] if len(Q) else Q
    if len(low) >= 8: r = float(np.clip(np.percentile(np.linalg.norm(low[:, :2] - c, axis=1), 90), 0.15, 0.45))
    else: r = float(np.clip(0.5 * min(hi[0] - lo[0], hi[1] - lo[1]), 0.15, 0.45))
    za = zb + 0.62 * H; apex = np.r_[c, za]; parts = []
    for k in range(3):
        a = yaw + k * 2 * np.pi / 3; parts.append(_cyl_between(np.r_[c + r * np.array([np.cos(a), np.sin(a)]), zb], apex, 0.025))
    parts.append(_cyl_between(np.r_[c, za - 0.05], np.r_[c, top - 0.08], 0.035))
    parts.append(_box([0, 0, 0], [0.18, 0.08, 0.08], _yawR(yaw), np.r_[c, top - 0.04]))
    return parts, f"tripod: {how}, H {H:.2f} m, spread r {r:.2f} m, {len(Q)} pts"


def _top_only(x, fz):
    """a table that is only its top slab (no part reaches 10 cm below the top's underside) and stands >= 30 cm above the floor"""
    ps = _parts(x)
    if not ps: return False
    tp = max(ps, key=lambda p: np.prod(sorted(p["size"])[1:])); C = _corners(tp); zb = C[:, 2].min()
    if zb - fz < 0.3 or sorted(tp["size"])[0] > 0.12: return False
    return not any(_corners(p)[:, 2].min() < zb - 0.10 for p in ps)


def _pedestal_case(x, Q):
    """one-support table seen only in part (HoloLens): the fitter found a top and at most one support, the top is small (<= 1.0 m) and its
    points are sparse (< 200) -> a single-support table is a pedestal table; its top is a chord of a round top (diameter = the long side)"""
    ps = _parts(x); legs = [p for p in ps if _thin_up(p) or (np.asarray(p["size"], float)[2] > 0.15 and max(p["size"][:2]) < 0.2)]
    lo, hi = _env(x); L = max(hi[0] - lo[0], hi[1] - lo[1])
    return len(legs) <= 1 and 0.3 <= L <= 1.0 and len(Q) < 200


def build_table(x, PT):
    lo, hi = _env(x); Q = PT.inside(lo, hi, 0.15); fz = PT.fz
    ok, c, D, zt = _round_top(Q)
    if not ok and _pedestal_case(x, Q):
        ps = _parts(x); tp = max(ps, key=lambda p: np.prod(p["size"][:2]))
        C = _corners(tp); c = (C.min(0)[:2] + C.max(0)[:2]) / 2; D = float(max(sorted(tp["size"])[1:])); zt = float(C.max(0)[2]); ok = True
    if not ok and _top_only(x, fz):     # v5: top slab only -> square-ish <= 1.2 m: round pedestal table; else the top + 4 legs to the floor
        ps = _parts(x); tp = max(ps, key=lambda p: np.prod(sorted(p["size"])[1:])); sz = np.asarray(tp["size"], float); R = np.asarray(tp.get("R", np.eye(3)), float)
        C = _corners(tp); zt = float(C[:, 2].max()); h2 = sorted(sz)[1:]; c = np.asarray(tp["center"], float)
        if h2[1] <= 1.2 and h2[1] / max(h2[0], 1e-3) <= 1.3: ok, c, D = True, c[:2], float(np.mean(h2))
        else:
            zb = fz; ax = [a for a in range(3) if abs(R[2, a]) < 0.5]; parts = [tp]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    q = c + R[:, ax[0]] * s1 * (sz[ax[0]] / 2 - 0.05) + R[:, ax[1]] * s2 * (sz[ax[1]] / 2 - 0.05)
                    parts.append(_cyl_between(np.r_[q[:2], zb], np.r_[q[:2], C[:, 2].min()], 0.04))
            return parts, f"table: top only -> top + 4 legs to the floor, top z {zt - fz:.2f} m"
    if not ok: return None, "not round any more"
    D = float(min(D, max(hi[0] - lo[0], hi[1] - lo[1]))); zb = fz if lo[2] - fz < 1.0 else lo[2]     # a table top stands on the floor
    parts = [_cyl_between(np.r_[c, zt - 0.04], np.r_[c, zt], D)]; parts[0]["size"] = [D, D, 0.04]
    under = Q[(Q[:, 2] > zb + 0.10) & (Q[:, 2] < zt - 0.10)]; rr = np.linalg.norm(under[:, :2] - c, axis=1) if len(under) else np.zeros(0)
    ring, centre = int((rr >= 0.6 * D / 2).sum()), int((rr <= 0.15).sum())
    legs = [p for p in _parts(x) if _thin_up(p)]
    if ring > centre and ring >= 10 and legs:
        parts += legs; how = f"round top + {len(legs)} existing legs (material on the rim {ring} > centre {centre})"
    else:
        parts.append(_cyl_between(np.r_[c, zb + 0.03], np.r_[c, zt - 0.04], 0.06)); b = _cyl_between(np.r_[c, zb], np.r_[c, zb + 0.03], D / 2)
        b["size"] = [D / 2, D / 2, 0.03]; parts.append(b); how = f"round top + column + base (rim {ring} / centre {centre})"
    return parts, f"table: {how}, D {D:.2f} m, top z {zt - zb:.2f} m"


def fix(sc, items, PT, camc=None):
    byid = {x["id"]: x for x in sc["objects"]}; n = 0; drop = set(); log = []
    for it in items:
        x = byid.get(it["id"])
        if x is None: continue
        k = it["kind"]
        if k == "chair":
            lo, hi = _env(x); parts, why = build_chair(x, PT, camc((lo + hi) / 2) if camc else None)
        elif k == "tripod": parts, why = build_tripod(x, PT)
        else: parts, why = build_table(x, PT)
        log.append((x["id"], why))
        if parts is None:
            if why.startswith("fragment"): drop.add(x["id"]); n += 1
            continue
        x["parts"] = parts; C = np.concatenate([_corners(p) for p in parts]); lo, hi = C.min(0), C.max(0)
        if x.get("boxes"): x["boxes"][0].update(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())
        if isinstance(x.get("fixed_by", []), list): x.setdefault("fixed_by", []).append(dict(det="W304", why=why))
        n += 1
    sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop]
    for i, w in log: print("W304", i, w)
    return n


def load_points(sid):
    """scan centroids (struct label 0) + HoloLens voxels (label 0) -> Points"""
    import os
    from tcommon import load_mesh, sd, jload
    V, F = load_mesh(sid, aug=False); lab = np.load(f"{sd(sid)}/struct_trilabel.npy"); C = V[F[lab == 0]].mean(1)
    fz = jload(f"{sd(sid)}/structure.json")["info"]["floor_z"]
    hp = f"{sd(sid)}/holofill.npz"
    if os.path.exists(hp) and os.environ.get("P1_HOLO", "1") == "1" and not os.path.exists(f"{sd(sid)}/holo_off.json"):
        z = np.load(hp)
        if len(z["vox"]): C = np.concatenate([C, z["vox"][z["lab"] == 0].astype(float)])
    return Points(C, fz)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# W307 FLOOR_UNDER_FURNITURE (k7, same module): the room floor is rebuilt from the input depth (W221 / W231 hole fill), and the input depth
# never sees the floor UNDER an object -> every floor-standing object leaves a floor-less patch.  Hidden while the object is a solid envelope,
# exposed (background = hole) as soon as W304 opens it into seat / legs (ego_foodlab: hole 0.0033 -> 0.0069 with W304 alone).
# detector: static estimated object (not structure / opening / hanging) whose bottom is within 8 cm of the main floor level and < 50 % of whose
#   top-view footprint (5 cm grid) is inside a floor polygon at that level.
# fix: floor patch = the flagged footprints dilated 30 cm, closed over 60 cm (one patch for a group of chairs), minus the existing floor,
#   components >= 0.1 m2 -> floor polygons (2 cm simplified) at the main floor level, 5 cm thick.
NOFLOOR = re.compile(r"wall|window|door|ceiling|floor|column|arch|beam|lamp|picture|curtain|radiator|whiteboard|clock|person", re.I)


def _floors(sc):
    out = []
    for x in sc["objects"]:
        if x.get("category") == "floor" and x.get("poly"):
            P = np.asarray(x["poly"], float); a = 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1)))
            out.append((P, float(np.median(P[:, 2])) if P.shape[1] > 2 else 0.0, a))
    return out


def _main_z(fl):
    return max(fl, key=lambda f: f[2])[1] if fl else None


def _raster(fl, z0, lo, res):
    import cv2
    H, W = int(np.ceil((lo[3] - lo[1]) / res)), int(np.ceil((lo[2] - lo[0]) / res)); m = np.zeros((H, W), np.uint8)
    for P, z, a in fl:
        if abs(z - z0) > 0.10: continue
        q = np.round(np.c_[(P[:, 0] - lo[0]) / res, (P[:, 1] - lo[1]) / res]).astype(np.int32); cv2.fillPoly(m, [q], 1)
    return m


def _foot(x):
    C = np.concatenate([_corners(p) for p in _parts(x)]); return C


def detect_floor(sc, is_gt=lambda x: False):
    fl = _floors(sc); z0 = _main_z(fl)
    if z0 is None: return []
    out = []
    for x in sc["objects"]:
        if x.get("kind") != "static" or not _parts(x) or NOFLOOR.search(f"{x.get('category', '')} {x['id']}"): continue
        C = _foot(x); lo, hi = C.min(0), C.max(0)
        if abs(lo[2] - z0) > 0.08: continue
        res = 0.05; bb = (lo[0] - 0.1, lo[1] - 0.1, hi[0] + 0.1, hi[1] + 0.1); m = _raster(fl, z0, bb, res)
        import cv2
        fm = np.zeros_like(m); hull = cv2.convexHull(np.round(np.c_[(C[:, 0] - bb[0]) / res, (C[:, 1] - bb[1]) / res]).astype(np.int32)); cv2.fillPoly(fm, [hull], 1)
        if fm.sum() == 0: continue
        cov = float((m & fm).sum() / fm.sum())
        if cov < 0.5: out.append(dict(id=x["id"], cov=round(cov, 2), z0=round(z0, 3)))
    return out


def fix_floor(sc, items, res=0.05):
    import cv2
    if not items: return 0
    byid = {x["id"]: x for x in sc["objects"]}; fl = _floors(sc); z0 = items[0]["z0"]
    Cs = [_foot(byid[i["id"]]) for i in items if i["id"] in byid]
    A = np.concatenate(Cs); bb = (A[:, 0].min() - 1.0, A[:, 1].min() - 1.0, A[:, 0].max() + 1.0, A[:, 1].max() + 1.0)
    have = _raster(fl, z0, bb, res); fm = np.zeros_like(have)
    for C in Cs:
        hull = cv2.convexHull(np.round(np.c_[(C[:, 0] - bb[0]) / res, (C[:, 1] - bb[1]) / res]).astype(np.int32)); cv2.fillPoly(fm, [hull], 1)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r / res) + 1,) * 2)
    fm = cv2.dilate(fm, k(0.30)); fm = cv2.morphologyEx(fm, cv2.MORPH_CLOSE, k(0.30))
    new = (fm > 0) & (have == 0); n = 0
    cs, _ = cv2.findContours(new.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        if cv2.contourArea(c) * res * res < 0.1: continue
        c = cv2.approxPolyDP(c, 0.02 / res, True).reshape(-1, 2)
        if len(c) < 3: continue
        P = [[float(bb[0] + (u + 0.5) * res), float(bb[1] + (v + 0.5) * res), float(z0)] for u, v in c]
        sc["objects"].append(dict(id=f"w307_floor_{n}", category="floor", kind="stuff", poly=P, thickness=0.05, src="W307 floor under floor-standing furniture",
                                  evidence=f"{len(Cs)} objects with < 50 % floor under them")); n += 1
    return n


# ---------------------------------------------------------------------------------------------------------------------------------------------
# W308 PART_SPECKS (k7): parts of one object whose every side is < 8 cm while the object has a real body (a part >= 30 cm): scan specks glued on
# by the L7 small-piece merge or by a fitter's stretcher / leg search (lamar_0620 bench_757: 9 skirting specks 4 x 2 x 6 cm in a row along the
# floor = a "comb"; exposed once W303 moved the wall back).  fix: those parts are removed (envelope recomputed).  Thin long parts (tripod legs,
# 2.5 cm x 0.8 m) are not specks.
def detect_specks(sc, is_gt=lambda x: False, smax=0.08, body=0.30):
    out = []
    for x in sc["objects"]:
        if x.get("kind") != "static" or is_gt(x): continue
        ps = x.get("parts") or []
        mx = [max(p["size"]) for p in ps if "size" in p]
        if len(mx) < 2 or max(mx) < body: continue
        k = [i for i, m in enumerate(mx) if m < smax]
        if k: out.append(dict(id=x["id"], parts=k, n=len(mx)))
    return out


def fix_specks(sc, items):
    byid = {x["id"]: x for x in sc["objects"]}; n = 0
    for it in items:
        x = byid.get(it["id"])
        if x is None: continue
        ps = [p for p in x["parts"] if "size" in p]; keep = [p for i, p in enumerate(ps) if i not in set(it["parts"])]
        if not keep: continue
        x["parts"] = keep; C = np.concatenate([_corners(p) for p in keep]); lo, hi = C.min(0), C.max(0)
        if x.get("boxes"): x["boxes"][0].update(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())
        n += len(it["parts"])
    return n
