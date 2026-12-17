"""④ Second batch of fitters (added for SimReady / Infinigen; do not modify fitters.py, only reuse its utility functions).
All parameters come from local solid-voxel measurements (no category-prior sizes); no special cases for individual objects.

  fit_table_v03  table: preserve space under the table. Tabletop = top continuous high-coverage layer; horizontal parts under the tabletop are split into "bars" (a ring apron becomes 4 bars, not one solid box);
                 legs = per-layer centerline tracking from floor blocks; cross-section from per-layer **connected-component area** (box / cyl chosen by fill ratio for square / circle), not enlarged by tilted bounding box.
  fit_seat_v03   chair: seat thickness uses only continuous "plate" layers below the seat surface (coverage >= half the seat layer); do not fill from the lowest large coverage layer up to the seat surface;
                 legs as above (area cross-section); stretchers between legs split into bars; draw legs if present; add solid variant only when the mesh under the seat is solid (under-seat voxel fill >= 50%).
                 Backrest / armrest use the measurement method from fitters.fit_seat.
  fit_rack       open shelf (shelf_open_v03): vertical column spanning >= 80% height = post; after removing posts, continuous layers with coverage >= 0.15 = one shelf level (including beam height,
                 clear opening height = this level top to previous level bottom); remaining elongated connected components = brace (diagonal support, PCA slanted box); write level heights to arrangement parameter.
  fit_boards_v03 board rack / open cabinet: after fitters.fit_boards splits boards, normalize top / bottom / shelf to shelf (shelf_open_v03) or keep them (cabinet_open), and write arrangement parameters.
  fit_pallet     pallet (extended template pallet): top continuous coverage layer = deck; bottom continuous coverage layer = runner (per piece); middle-layer connected components = block (per piece). Leave fork openings empty.
  fit_plant_canopy plant fallback: pot (lowest pot segment of vertical split) + one canopy envelope (all voxels above pot top), not degraded to one box overall.
  fit_split_as   split-box coverage for small objects, with renamed roles (e.g. slope for ramp).
"""
import numpy as np
from scipy import ndimage as ndi
import meshops as M
import fitters as FT

part, cellbox, frame_from_z, pca_box = FT.part, FT.cellbox, FT.frame_from_z, FT.pca_box
_FIT_SEAT_BASE = FT.fit_seat          # capture original function at import time (control experiment replaces FT.fit_seat at runtime)


def _cov(c):
    prof = c.occ.sum((0, 1)).astype(float)
    area = float((c.bhi[0] - c.blo[0]) * (c.bhi[1] - c.blo[1]))
    return prof / max(area, 1)


# ------------------------------------------------------------------ legs: area cross-section
def track_legs_area(c, k_from, k_to, skip_layers=(), max_legs=8, exclude=None):
    """Same as fitters.track_legs (track floor blocks upward per layer, least-squares centerline, tilt allowed), but cross-section uses median per-layer connected-component area:
    fill ratio (area / bounding box) >= 0.70 and aspect ratio < 1.3: separate circular (fill approx 0.785) and square cross-sections by area: fill < 0.85 -> cyl, otherwise box."""
    occ = c.occ if exclude is None else (c.occ & ~exclude)
    foot_h = max(2, c.cells(0.04))
    foot = occ[:, :, k_from:k_from + foot_h].any(2)
    comps = [q for q in M.components2d(foot) if q["cells"] >= 1]
    comps.sort(key=lambda q: -q["cells"])
    legs = []
    for q in comps[:max_legs]:
        mask = q["mask"]; cents = []; areas = []; dims = []
        for k in range(k_from, k_to):
            if k in skip_layers:
                continue
            lay = occ[:, :, k]
            lab, n = ndi.label(lay)
            hit = np.unique(lab[ndi.binary_dilation(mask, iterations=2) & lay]); hit = hit[hit > 0]
            if not len(hit):
                break
            m = np.isin(lab, hit); a = int(m.sum())
            if areas and a > 4 * max(np.median(areas), 4):
                break
            w = np.argwhere(m); cents.append((w.mean(0), k)); areas.append(a); dims.append(w.max(0) - w.min(0) + 1)
            mask = m
        if len(cents) < 2:
            continue
        Pc = np.array([[x, y] for (x, y), _ in cents]); K = np.array([k for _, k in cents], float)
        A = np.stack([K, np.ones_like(K)], 1)
        coef, *_ = np.linalg.lstsq(A, Pc, rcond=None)
        k0, k1 = K.min(), K.max() + 1
        p0 = np.array([*(coef[0] * k0 + coef[1]), k0]); p1 = np.array([*(coef[0] * k1 + coef[1]), k1])
        w0 = c.g.lo + (p0 + [0.5, 0.5, 0]) * c.p; w1 = c.g.lo + (p1 + [0.5, 0.5, 0]) * c.p
        d = w1 - w0; Lh = float(np.linalg.norm(d))
        a_med = float(np.median(areas)) * c.p * c.p              # horizontal cross-section area (m^2)
        cosv = max(abs(d[2]) / max(Lh, 1e-9), 0.2)
        a_perp = a_med * cosv                                     # tilted leg: horizontal cross-section = vertical cross-section / cos
        dm = np.median(np.array(dims), 0).astype(float)
        fill = float(np.median(areas)) / max(dm[0] * dm[1], 1)
        asp = max(dm) / max(min(dm), 1)
        if asp < 1.3 and fill < 0.85:
            r = np.sqrt(a_perp / np.pi); shape = "cyl"; sz = [2 * r, 2 * r, Lh]
        else:
            ex = np.maximum(dm * c.p, c.p); s = np.sqrt(a_perp / max(ex[0] * ex[1], 1e-9))
            shape = "box"; sz = [float(max(ex[0] * s, c.p)), float(max(ex[1] * s, c.p)), Lh]
        R = frame_from_z(d)
        L_ = dict(center=((w0 + w1) / 2).tolist(), size_xyz=[float(x) for x in sz], R=R.tolist(), shape=shape,
                  _k=(int(k0), int(k1)), _area_m2=a_med, _fill=fill)
        if shape == "cyl":
            L_["axis"] = 2
        legs.append(L_)
    return legs


def _extend_to(L_, z_target):
    C = np.array(L_["center"]); R = np.array(L_["R"]); h = L_["size_xyz"][2]
    top = C + R[:, 2] * h / 2; bot = C - R[:, 2] * h / 2
    d = R[:, 2]; top = bot + d * (z_target - bot[2]) / max(d[2], 1e-6)
    L_["center"] = ((top + bot) / 2).tolist(); L_["size_xyz"][2] = float(np.linalg.norm(top - bot))


def leg_mask(c, legs, pad=1):
    """Voxels occupied by legs (place cross-section per layer along centerline); used to exclude legs from stretcher search."""
    m = np.zeros(c.occ.shape, bool)
    for L_ in legs:
        C = np.array(L_["center"]); R = np.array(L_["R"]); h = L_["size_xyz"][2]
        r = max(L_["size_xyz"][:2]) / 2 + pad * c.p
        bot = C - R[:, 2] * h / 2
        for k in range(c.occ.shape[2]):
            z = c.z_of(k) + c.p / 2
            t = (z - bot[2]) / max(R[2, 2], 1e-6)
            if t < -c.p or t > h + c.p:
                continue
            q = bot + R[:, 2] * t
            i = (q[:2] - c.g.lo[:2]) / c.p
            x0, x1 = int(np.floor(i[0] - r / c.p)), int(np.ceil(i[0] + r / c.p)) + 1
            y0, y1 = int(np.floor(i[1] - r / c.p)), int(np.ceil(i[1] + r / c.p)) + 1
            m[max(x0, 0):x1, max(y0, 0):y1, k] = True
    return m


def _tight_box(c, w):
    """Voxel set -> box: choose smaller volume of axis-aligned bbox and PCA slanted box (draw slanted support plates and A-frame braces as slanted boxes, not filled by vertical bbox)."""
    a, b = cellbox(c, w.min(0), w.max(0) + 1)
    ax = part("box", a, b)
    if len(w) < 8:
        return ax
    X = c.g.lo + (w + 0.5) * c.p
    C, S, R = pca_box(X, c.p, q_major=1, q_thin=3)
    if np.prod(S) < 0.7 * np.prod(b - a):
        return dict(shape="box", center=C.tolist(), size_xyz=S.tolist(), R=R.tolist())
    return ax


def _split_boxes(c, w, depth=0):
    """Blocks full in top view but 3D hollow (e.g. A-frame / lambda braces: two slanted plates meet at top): when 3D fill ratio < 0.35, bisect along shortest horizontal axis (2-means),
    take a tight box for each half (slanted plate -> PCA slanted box), recurse at most 2 levels; otherwise take one tight box overall."""
    ext = w.max(0) - w.min(0) + 1
    fill3 = len(w) / max(float(np.prod(ext)), 1)
    if fill3 >= 0.35 or depth >= 2 or len(w) < 16:
        return [_tight_box(c, w)]
    ax = int(np.argmin(ext[:2]))
    x = w[:, ax].astype(float); m0, m1 = x.min(), x.max()
    for _ in range(10):
        lab = np.abs(x - m0) > np.abs(x - m1)
        if lab.all() or (~lab).all():
            return [_tight_box(c, w)]
        m0, m1 = x[~lab].mean(), x[lab].mean()
    return _split_boxes(c, w[~lab], depth + 1) + _split_boxes(c, w[lab], depth + 1)


def bars_in_band(c, k0, k1, exclude=None, min_len=0.12, kl_m=0.08, max_bars=8):
    """Split horizontal parts in layers [k0, k1) into bars: 3D connected components -> top-view projection; fill ratio >= 0.5 treated as one plate (1 box),
    otherwise split into straight bars with line-structure opening along x / y (ring apron -> 4 bars), each taking its z range. A single diagonal bar uses PCA slanted box."""
    occ = c.occ.copy()
    if exclude is not None:
        occ &= ~exclude
    occ[:, :, :k0] = False; occ[:, :, k1:] = False
    lab, n = ndi.label(occ)
    out = []
    kl = max(3, int(round(kl_m / c.p)))
    for i in range(1, n + 1):
        vox0 = lab == i
        w0 = np.argwhere(vox0)
        if len(w0) < 4:
            continue
        # split one connected component into height segments by per-layer projected area (new segment when area changes > 30%): thin base plate + vertical web no longer fused into one solid box
        ks = np.unique(w0[:, 2]); areas = np.array([vox0[:, :, k].sum() for k in ks])
        segs = []; cur = [0]
        for j in range(1, len(ks)):
            a0 = areas[cur[0]]
            if ks[j] == ks[j - 1] + 1 and abs(areas[j] - a0) <= 0.3 * max(a0, 1):
                cur.append(j)
            else:
                segs.append(cur); cur = [j]
        segs.append(cur)
        for sg in segs:
            vs = vox0.copy(); kk = ks[sg]
            vs[:, :, :kk.min()] = False; vs[:, :, kk.max() + 1:] = False
            for q2 in M.components2d(vs.any(2)):              # process top-view separated blocks within a segment separately (e.g. two slanted plates in lower half of lambda brace)
                vox = vs & q2["mask"][:, :, None]
                w = np.argwhere(vox)
                if len(w) < 4:
                    continue
                ext = (w.max(0) - w.min(0) + 1) * c.p
                if max(ext[:2]) < min_len:
                    continue
                m2 = vox.any(2); x0, y0 = w.min(0)[:2]; x1, y1 = w.max(0)[:2] + 1
                fill = m2.sum() / max((x1 - x0) * (y1 - y0), 1)
                if fill >= 0.5:
                    out += _split_boxes(c, w); continue
                got = 0
                for st in (np.ones((kl, 1), bool), np.ones((1, kl), bool)):
                    mm = ndi.binary_opening(m2, structure=st)
                    for q in M.components2d(mm):
                        if q["cells"] < 3:
                            continue
                        ww = np.argwhere(vox & q["mask"][:, :, None])
                        if not len(ww):
                            continue
                        a, b = cellbox(c, ww.min(0), ww.max(0) + 1)
                        if max(b[:2] - a[:2]) >= min_len:
                            out.append(_tight_box(c, ww)); got += 1
                if not got:                                      # diagonal bar
                    X = c.g.lo + (w + 0.5) * c.p
                    C, S, R = pca_box(X, c.p, q_major=1, q_thin=5)
                    out.append(dict(shape="box", center=C.tolist(), size_xyz=S.tolist(), R=R.tolist()))
    out.sort(key=lambda d: -np.prod(d["size_xyz"]))
    return out[:max_bars]


# ------------------------------------------------------------------ table
def fit_table_v03(c):
    occ = c.occ; cov = _cov(c)
    k = c.bhi[2] - 1
    while k >= c.blo[2] and cov[k] < 0.6:
        k -= 1
    if k < c.blo[2] or (c.bhi[2] - 1 - k) * c.p > 0.06:
        return None, "no top slab (coverage >= 0.6) within 6 cm of the top"
    while k >= c.blo[2] and cov[k] >= 0.6:
        k -= 1
    k0 = k + 1
    tm = occ[:, :, k0:c.bhi[2]].any(2); w = np.argwhere(tm)
    lo, hi = cellbox(c, [*w.min(0), k0], [*(w.max(0) + 1), c.bhi[2]])
    parts = {"top": [part("box", lo, hi)]}
    legs = track_legs_area(c, c.blo[2], k0)
    if not legs:
        return None, "no floor-contact components below the top"
    zt = lo[2]; notes = []
    for L_ in legs:
        C = np.array(L_["center"]); R = np.array(L_["R"]); h = L_["size_xyz"][2]
        top = C + R[:, 2] * h / 2; bot = C - R[:, 2] * h / 2
        if zt - top[2] < 0.35 * (zt - bot[2]):
            _extend_to(L_, zt)
        else:
            notes.append("a leg track stops %.2f m below the top" % (zt - top[2]))
    lm = leg_mask(c, legs)
    bars = bars_in_band(c, c.blo[2] + max(2, c.cells(0.03)), k0, exclude=lm)
    apr, stre = [], []
    for b in bars:
        btop = b["center"][2] + b["size_xyz"][2] / 2
        (apr if zt - btop < 0.03 else stre).append(b)       # touching tabletop bottom = apron, otherwise stretcher
    if apr:
        parts["apron"] = apr[:4]
    if stre:
        parts["stretcher"] = stre[:4]
    big = [L_ for L_ in legs if max(L_["size_xyz"][:2]) > 0.5 * max(c.size[:2])]
    clean = lambda L_: {k: v for k, v in L_.items() if not k.startswith("_")}
    if len(legs) == 1 and not big:
        variant = "pedestal"; parts["column"] = [clean(legs[0])]
    elif big:
        variant = "panel"; parts["side_panel"] = [clean(L_) for L_ in legs[:4]]
    else:
        variant = "legs"; parts["leg"] = [clean(L_) for L_ in legs[:8]]
    return dict(template="table", variant=variant, parts=parts,
                params=dict(top_z=float(hi[2]), top_thickness=float(hi[2] - lo[2]), n_support=len(legs), n_apron=len(apr[:4]), n_stretcher=len(stre[:4]),
                            leg_section=[dict(shape=L_["shape"], area_cm2=round(L_["_area_m2"] * 1e4, 1), fill=round(L_["_fill"], 2)) for L_ in legs]),
                notes=notes), None


# ------------------------------------------------------------------ chair
def under_fill(c, z_top):
    """Fraction of solid voxels in bbox below seat / tabletop (above 3 cm from floor): test whether it is a real solid base."""
    kt = int((z_top - c.g.lo[2]) / c.p); kb = c.blo[2] + max(2, c.cells(0.03))
    if kt <= kb:
        return 0.0
    sub = c.occ[c.blo[0]:c.bhi[0], c.blo[1]:c.bhi[1], kb:kt]
    return float(sub.mean())


def fit_seat_v03(c, allow_solid=True):
    base, why = _FIT_SEAT_BASE(c, allow_legs=True)
    if base is None:
        return None, why
    parts = {k: v for k, v in base["parts"].items() if k not in ("seat", "leg")}
    cov = _cov(c)
    ks = int(round((base["params"]["seat_z"] - c.g.lo[2]) / c.p))       # seat surface layer (mode platform of fit_seat)
    ks = min(max(ks, c.blo[2] + 1), c.bhi[2])
    kref = max(c.blo[2], ks - 1); cref = max(cov[max(c.blo[2], ks - 3):ks].max() if ks - 3 < ks else cov[kref], 1e-6)
    k = kref
    while k > c.blo[2] and cov[k - 1] >= 0.5 * cref:
        k -= 1
    kb = k
    x0, y0 = c.blo[:2]; x1, y1 = c.bhi[:2]
    # seat plate top-view extent: occupied bbox of seat plate layers
    w = np.argwhere(c.occ[:, :, kb:ks].any(2))
    if len(w):
        (x0, y0), (x1, y1) = w.min(0), w.max(0) + 1
    a, b = cellbox(c, [x0, y0, kb], [x1, y1, ks])
    seat_bottom = float(a[2])
    legs = track_legs_area(c, c.blo[2], kb, max_legs=6) if (kb - c.blo[2]) * c.p >= 0.03 else []
    fillu = under_fill(c, seat_bottom)
    notes = list(base.get("notes") or [])
    if legs:
        for L_ in legs:
            _extend_to(L_, seat_bottom)
        parts["leg"] = [{k: v for k, v in L_.items() if not k.startswith("_")} for L_ in legs]
        lm = leg_mask(c, legs)
        bars = bars_in_band(c, c.blo[2] + max(2, c.cells(0.03)), kb, exclude=lm, max_bars=6)
        if bars:
            parts["stretcher"] = bars
        variant = "legs"
        parts["seat"] = [part("box", a, b)]
    elif allow_solid and fillu >= 0.5:
        variant = "solid"; a2, b2 = cellbox(c, [x0, y0, c.blo[2]], [x1, y1, ks]); parts["seat"] = [part("box", a2, b2)]
        notes.append(f"no legs tracked; under-seat solid fill {fillu:.2f} >= 0.5 -> solid")
    else:
        return None, f"no legs tracked and under-seat fill {fillu:.2f} < 0.5: refuse solid (would fill open space)"
    params = dict(base["params"], seat_z=float(b[2]), seat_bottom_z=seat_bottom, seat_thickness=float(b[2] - a[2]), n_leg=len(legs),
                  n_stretcher=len(parts.get("stretcher", [])), under_seat_fill=round(fillu, 3),
                  leg_section=[dict(shape=L_["shape"], area_cm2=round(L_["_area_m2"] * 1e4, 1), fill=round(L_["_fill"], 2)) for L_ in legs])
    return dict(template="seat", variant=variant, parts=parts, params=params, notes=notes), None


# ------------------------------------------------------------------ arrangement parameters
def arrangement(parts_list, axis=2):
    """Repeated parts of the same role -> count + arrangement parameters (center coordinates along local axis, spacing, equal spacing, thickness)."""
    if not parts_list:
        return None
    cs = sorted(float(p["center"][axis]) for p in parts_list)
    pitch = np.diff(cs).tolist()
    uni = bool(len(pitch) <= 1 or (np.ptp(pitch) <= 0.02 * max(np.mean(pitch), 1e-6) + 0.01))
    th = [float(p["size_xyz"][axis]) for p in sorted(parts_list, key=lambda p: p["center"][axis])]
    return dict(count=len(cs), axis="xyz"[axis], centers_m=[round(x, 4) for x in cs], pitch_m=[round(x, 4) for x in pitch],
                uniform=uni, pitch_mean_m=round(float(np.mean(pitch)), 4) if pitch else None, thickness_m=[round(x, 4) for x in th])


# ------------------------------------------------------------------ open shelf
def fit_rack(c, post_frac=0.8, level_cov=0.15):
    occ = c.occ; nz = c.bhi[2] - c.blo[2]
    colcnt = occ[:, :, c.blo[2]:c.bhi[2]].sum(2)
    post2 = colcnt >= post_frac * nz
    posts = []
    for q in M.components2d(post2):
        (x0, y0), (x1, y1) = q["lo"], q["hi"]
        sub = occ[x0:x1, y0:y1, :]; kk = np.nonzero(sub.any((0, 1)))[0]
        a, b = cellbox(c, [x0, y0, kk.min()], [x1, y1, kk.max() + 1])
        posts.append(part("box", a, b))
    if len(posts) < 2:
        return None, f"only {len(posts)} full-height column(s): not a post rack"
    pm = np.zeros(occ.shape, bool)
    pm2 = ndi.binary_dilation(post2, iterations=1)
    pm[:, :, :] = pm2[:, :, None]
    rest = occ & ~pm
    fx = (c.bhi[0] - c.blo[0]) * (c.bhi[1] - c.blo[1])
    covr = rest.sum((0, 1)) / max(fx, 1)
    runs = []; cur = []
    for k in range(c.blo[2], c.bhi[2]):
        if covr[k] >= level_cov:
            cur.append(k)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    shelves = []; used = np.zeros(occ.shape, bool)
    for r in runs:
        k0, k1 = r[0], r[-1] + 1
        w = np.argwhere(rest[:, :, k0:k1].any(2))
        a, b = cellbox(c, [*w.min(0), k0], [*(w.max(0) + 1), k1])
        shelves.append(part("box", a, b)); used[:, :, k0:k1] = True
    if not shelves:
        return None, "no shelf levels"
    left = rest & ~ndi.binary_dilation(used, iterations=1)
    braces = []
    lab, n = ndi.label(left)
    for i in range(1, n + 1):
        w = np.argwhere(lab == i)
        if len(w) < 6:
            continue
        X = c.g.lo + (w + 0.5) * c.p
        C, S, R = pca_box(X, c.p, q_major=1, q_thin=5)
        if S.max() < 0.15:
            continue
        braces.append(dict(shape="box", center=C.tolist(), size_xyz=S.tolist(), R=R.tolist(), _n=len(w)))
    braces.sort(key=lambda d: -d["_n"])
    parts = {"post": posts[:8], "shelf": shelves}
    if braces:
        parts["brace"] = [{k: v for k, v in d.items() if not k.startswith("_")} for d in braces]
    notes = []
    if len(posts) > 8:
        notes.append(f"{len(posts)} posts found, kept 8 largest")
    lv = sorted(shelves, key=lambda p: p["center"][2])
    gaps = [round(float((lv[i + 1]["center"][2] - lv[i + 1]["size_xyz"][2] / 2) - (lv[i]["center"][2] + lv[i]["size_xyz"][2] / 2)), 4) for i in range(len(lv) - 1)]
    return dict(template="shelf_open_v03", variant=None, parts=parts,
                params=dict(n_post=len(posts), n_level=len(shelves), n_brace=len(braces), slot_clear_height_m=gaps),
                arrangement={"shelf": arrangement(shelves, 2)}, notes=notes), None


# ------------------------------------------------------------------ board rack / open cabinet
def fit_boards_v03(c, template):
    f, why = FT.fit_boards(c, roles_mode="cabinet")
    if f is None:
        return None, why
    parts = dict(f["parts"])
    if not parts.get("back"):
        bk = _back_board(c)
        if bk is not None:
            parts["back"] = [bk]; f["notes"] = list(f["notes"]) + ["back board found with relaxed coverage (>= 0.6 over the outermost 2 depth layers)"]
    if template == "shelf_open_v03":
        hs = parts.pop("top", []) + parts.pop("bottom", []) + parts.get("shelf", [])
        if hs:
            parts["shelf"] = hs
    arr = {}
    if parts.get("shelf"):
        arr["shelf"] = arrangement(parts["shelf"], 2)
    if parts.get("divider"):
        lat = 1 - int(np.argmin(c.size[:2]))
        arr["divider"] = arrangement(parts["divider"], lat)
    return dict(template=template, variant="open" if template == "cabinet_open" else None, parts=parts, params=f["params"],
                arrangement=arr, notes=f["notes"]), None


def _back_board(c, cov_min=0.6):
    """Back-board criterion in fitters.fit_boards (full-layer coverage >= 0.8) misses holes / thin backs; here the union coverage of the outermost 2 depth layers >= 0.6 is used."""
    occ = c.occ; dep = int(np.argmin(c.size[:2])); lat = 1 - dep
    O = np.transpose(occ, (lat, dep, 2)); lo3, hi3 = M.occ_bbox(O)
    area = float((hi3[0] - lo3[0]) * (hi3[2] - lo3[2]))
    best = None
    for d0, d1 in ((lo3[1], lo3[1] + 2), (hi3[1] - 2, hi3[1])):
        cv = O[:, d0:d1, :].any(1).sum() / max(area, 1)
        if cv >= cov_min and (best is None or cv > best[0]):
            best = (cv, d0, d1)
    if best is None:
        return None
    lo = [0, 0, 0]; hi = [0, 0, 0]
    lo[lat], hi[lat] = lo3[0], hi3[0]; lo[dep], hi[dep] = best[1], best[2]; lo[2], hi[2] = lo3[2], hi3[2]
    return part("box", *cellbox(c, lo, hi))


# ------------------------------------------------------------------ pallet
def _run_from(cov, ks, tol=0.15):
    """Continuous layers from layer ks (in ks sequence direction) whose coverage differs from the start by <= tol * start."""
    c0 = cov[ks[0]]; run = []
    for k in ks:
        if c0 > 0 and abs(cov[k] - c0) <= tol * c0:
            run.append(k)
        else:
            break
    return run


def fit_pallet(c):
    """Fit pallet in its own deck frame: thinnest axis = deck normal (deck is vertical for a pallet standing upright); transform to z before measuring, then map parts back to object local frame."""
    k = int(np.argmin(c.size))
    if k == 2:
        return _fit_pallet_z(c)
    perm = [(k + 1) % 3, (k + 2) % 3, k]                  # cyclic permutation, preserving right-handed frame
    Pm = np.eye(3)[:, perm]                                # new coordinates = V @ Pm
    c2 = FT.Ctx(c.V @ Pm, c.F)
    f, why = _fit_pallet_z(c2)
    if f is None:
        return None, why
    for ps in f["parts"].values():
        for p in ps:
            p["center"] = (Pm @ np.array(p["center"])).tolist()
            sz = np.array(p["size_xyz"]); R = Pm @ np.array(p.get("R", np.eye(3)))
            p["size_xyz"] = sz.tolist(); p["R"] = R.tolist()
    f["notes"] = list(f["notes"]) + [f"deck normal = local axis {'xyz'[k]} (pallet not lying flat); fitted in the deck frame"]
    return f, None


def _cov_runs(cov, k0, k1, tol=0.2):
    """Segment layers [k0, k1) by coverage: adjacent layers with coverage change relative to segment start <= tol stay in the same segment."""
    runs = []; cur = [k0]
    for k in range(k0 + 1, k1):
        c0 = cov[cur[0]]
        if c0 > 0 and abs(cov[k] - c0) <= tol * c0:
            cur.append(k)
        else:
            runs.append(cur); cur = [k]
    runs.append(cur)
    return runs


def _fit_pallet_z(c):
    """Pallet with horizontal deck: segment z by coverage -> top segment = deck, bottom segment (and not the only middle segment) = runner (per piece),
    for each middle segment, take 3D connected components: those spanning > 60% of footprint along length = stringer (longitudinal beam / pad), others = block."""
    cov = _cov(c)
    runs = _cov_runs(cov, c.blo[2], c.bhi[2])
    if len(runs) < 2:
        return None, "no layered structure (single coverage run)"
    top = runs[-1]; mids = runs[:-1]; bot = None
    if len(mids) >= 2:
        bot = mids[0]; mids = mids[1:]
    w = np.argwhere(c.occ[:, :, top[0]:top[-1] + 1].any(2))
    a, b = cellbox(c, [*w.min(0), top[0]], [*(w.max(0) + 1), top[-1] + 1])
    parts = {"deck": [part("box", a, b)]}
    L = max(c.bhi[0] - c.blo[0], c.bhi[1] - c.blo[1])
    for r in mids:
        lab, n = ndi.label(c.occ[:, :, r[0]:r[-1] + 1])
        for i in range(1, n + 1):
            ww = np.argwhere(lab == i)
            if len(ww) < 3:
                continue
            ww[:, 2] += r[0]
            a2, b2 = cellbox(c, ww.min(0), ww.max(0) + 1)
            ext = ww.max(0)[:2] - ww.min(0)[:2] + 1
            role = "stringer" if max(ext) >= 0.6 * L else "block"
            parts.setdefault(role, []).append(part("box", a2, b2))
    if bot:
        lab, n = ndi.label(c.occ[:, :, bot[0]:bot[-1] + 1])
        for i in range(1, n + 1):
            ww = np.argwhere(lab == i)
            if len(ww) < 3:
                continue
            ww[:, 2] += bot[0]
            parts.setdefault("runner", []).append(part("box", *cellbox(c, ww.min(0), ww.max(0) + 1)))
    if not (parts.get("block") or parts.get("stringer")):
        return None, "no supports between deck and runners"
    kb1 = (bot[-1] + 1) if bot else c.blo[2]
    arr = {}
    for role in ("block", "stringer", "runner"):
        ps = parts.get(role) or []
        if len(ps) >= 2:
            ax = 0 if np.ptp([p["center"][0] for p in ps]) >= np.ptp([p["center"][1] for p in ps]) else 1
            a_ = arrangement(ps, ax)
            a_["grid"] = dict(n_x=len(np.unique(np.round([p["center"][0] for p in ps], 2))), n_y=len(np.unique(np.round([p["center"][1] for p in ps], 2))))
            arr[role] = a_
    return dict(template="pallet", variant=None, parts=parts,
                params=dict(deck_thickness=float(b[2] - a[2]), n_block=len(parts.get("block", [])), n_stringer=len(parts.get("stringer", [])),
                            n_runner=len(parts.get("runner", [])), coverage_runs=len(runs), fork_pocket_height=float(a[2] - c.z_of(kb1))),
                arrangement=arr, notes=[]), None


# ------------------------------------------------------------------ plant fallback: pot + canopy envelope
def fit_plant_canopy(c):
    f, why = FT.fit_stack(c, "plant", kmax=4)
    if f is None or not f["parts"].get("pot"):
        cuts = FT.stack_bands(c, 2)
        pot = FT.band_part(c, *cuts[0], shapes=("cup", "cyl", "box")) if cuts else None
        if pot is None:
            return None, "no pot band"
        pot = {k: v for k, v in pot.items() if not k.startswith("_")}
    else:
        pot = f["parts"]["pot"][0]
    ztop = pot["center"][2] + pot["size_xyz"][2] / 2
    kt = int(np.clip(round((ztop - c.g.lo[2]) / c.p), 0, c.occ.shape[2]))
    up = c.occ.copy(); up[:, :, :kt] = False
    w = np.argwhere(up)
    if not len(w):
        return None, "nothing above the pot"
    a, b = cellbox(c, w.min(0), w.max(0) + 1)
    sh = "ell"
    gx = np.argwhere(up)
    return dict(template="potted_plant", variant=None, parts={"pot": [pot], "foliage": [part(sh, a, b)]},
                params=dict(pot_top_z=float(ztop), canopy="single envelope of all voxels above the pot"), notes=["canopy = 1 envelope (plant fallback)"]), None


def fit_split_as(c, role, kmax=3):
    f, why = FT.fit_split(c, kmax)
    if f is None:
        return None, why
    ps = f["parts"]["body"]
    for p in ps:
        if p["shape"] not in ("box",):
            p["shape"] = "box"; p.pop("axis", None); p.pop("t", None); p.pop("floor", None)
    return dict(parts={role: ps}, params=f["params"], notes=f["notes"]), None
