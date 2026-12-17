"""Gold-style templates for the local_p1 L3 fitter (W228: "monitor built as a grey half-dome").
The 20 dev golds build: display = flat screen panel + stem + base (lamar_CAB_0120_1501 furnish.py `display()`, ego_kitchen monitor),
curtain / picture / whiteboard / radiator / book = one box panel, appliances = boxes / cylinders (ellipsoids only <= 0.22 m).
The generic fit_small (fit_stack / fit_split with box / cyl / ell / cup per band) picks an ellipsoid for a screen + stem point cloud, which is the
half-dome.  Here:
  fit_display(c)      voxel layers of the instance in its top-view frame (x = long side): screen = the top run of layers whose x-extent is
                      >= 50 % of the widest upper layer; below it the neck (narrower layers) = stand; the bottom run that widens again = base.
                      Layers below the neck that are WIDER than the screen (a desk top merged into the instance) are not part of the display
                      and are dropped.  No neck (panel reaches the bottom: wall TV) -> panel only.  Template 'display' (panel / stand / base).
  small_restricted(c, shapes)  fit_small with the band shapes limited to the gold shape set of the class (appliances: box / cyl).
Hooked into build_sim.candidates by tobj.py (fitter names 'fit_display', 'fit_small_bc')."""
import numpy as np
import fitters as FT


def _ext(m2, ax):
    w = np.nonzero(m2.any(1 - ax))[0]
    return (0, 0) if not len(w) else (int(w[0]), int(w[-1]) + 1)


def fit_display(c, wide=0.5):
    occ = c.occ; nz = occ.shape[2]
    lay = [occ[:, :, k] for k in range(nz)]
    wx = np.array([(_ext(m, 0)[1] - _ext(m, 0)[0]) if m.any() else 0 for m in lay], float)
    occk = np.nonzero(wx > 0)[0]
    if len(occk) < 2: return None, "empty"
    k0, k1 = int(occk[0]), int(occk[-1])
    km = (k0 + k1) // 2 + int(np.argmax(wx[(k0 + k1) // 2: k1 + 1])); wmax = wx[km]       # widest layer of the upper half = inside the screen
    if wmax <= 0: return None, "empty upper half"
    ks = kt = km
    while ks - 1 >= k0 and wx[ks - 1] >= wide * wmax and wx[ks - 1] <= 1.25 * wmax: ks -= 1
    while kt + 1 <= k1 and wx[kt + 1] >= wide * wmax: kt += 1
    k1 = kt                                   # specks above the screen top (narrower than half the screen) are not built
    def box(ka, kb):
        sub = occ[:, :, ka:kb]; m2 = sub.any(2)
        if not m2.any(): return None
        w = np.argwhere(m2); x0, y0 = w.min(0); x1, y1 = w.max(0) + 1
        a, b = FT.cellbox(c, [x0, y0, ka], [x1, y1, kb]); return FT.part("box", a, b)
    panel = box(ks, k1 + 1)
    parts = {"panel": [panel]}; notes = []
    if ks > k0:
        # neck = layers narrower than the panel; stop when a layer is wider than the panel (desk top merged in) -> drop the rest
        kn = ks - 1; stand_lo = ks
        while kn >= k0 and 0 < wx[kn] < wide * wmax: stand_lo = kn; kn -= 1
        base_lo = stand_lo
        while kn >= k0 and wx[kn] > 0 and wx[kn] <= 1.05 * wmax: base_lo = kn; kn -= 1
        if kn >= k0 and wx[kn] > 1.05 * wmax: notes.append(f"layers below z={c.z_of(kn + 1):.2f} wider than the screen (merged desk) dropped")
        if stand_lo < ks:
            st = box(stand_lo, ks)
            if st is not None: parts["stand"] = [st]
        if base_lo < stand_lo:
            bs = box(base_lo, stand_lo)
            if bs is not None: parts["base"] = [bs]
        elif stand_lo == ks and base_lo == ks:
            notes.append("no neck: panel only")
    return dict(parts=parts, params=dict(panel_z=[float(c.z_of(ks)), float(c.z_of(k1 + 1))]), notes=notes), None


def small_restricted(c, allowed):
    orig = FT.band_part
    def bp(cc, k0, k1, shapes=("box", "cyl")):
        sh = tuple(s for s in shapes if s in allowed) or ("box",)
        return orig(cc, k0, k1, shapes=sh)
    FT.band_part = bp
    try:
        a, wa = FT.fit_stack(c, "body", kmax=3); b, wb = FT.fit_split(c, 3)
    finally:
        FT.band_part = orig
    tag = "/".join(allowed)
    return [("small_object", a, f"fit_stack(body,{tag})", wa), ("small_object", b, f"fit_split(3,{tag})", wb)]


def fit_bench(c, seat_share=0.5, max_seat=0.10):
    """gold bench (ego_cab_g_benches_01 m_bench_*: seat slab + lower shelf + two end-panel legs): in the top-view frame (x = long side) the seat =
    the top run of layers whose area is >= 50 % of the largest layer (<= 10 cm thick); below it the material is projected on x: every contiguous
    run of occupied 1-cell bins = one leg panel (its own y / z extent, down to the bottom); a lower layer with >= 40 % of the seat area = shelf
    (role 'stretcher').  f round: fit_seat_v03 needs tracked legs and degraded scan benches to one solid envelope (the blue plates)."""
    occ = c.occ; nz = occ.shape[2]; ar = occ.reshape(-1, nz).sum(0).astype(float)
    if ar.max() <= 0: return None, "empty"
    ks = [k for k in range(nz) if ar[k] >= seat_share * ar.max()]
    kt = ks[-1]; kb = kt
    while kb - 1 >= 0 and ar[kb - 1] >= seat_share * ar.max() and (kt - kb + 2) * c.p <= max_seat: kb -= 1
    def bx(sub, ka, kb_):
        if not sub.any(): return None
        w = np.argwhere(sub.any(2)); x0, y0 = w.min(0); x1, y1 = w.max(0) + 1
        a, b = FT.cellbox(c, [x0, y0, ka], [x1, y1, kb_]); return FT.part("box", a, b)
    seat = bx(occ[:, :, kb:kt + 1], kb, kt + 1)
    parts = {"seat": [seat]}; below = occ[:, :, :kb]
    if kb == 0 or not below.any(): return dict(parts=parts, params={}, notes=["seat only"]), None
    # lower shelf
    sh = [k for k in range(kb - 1) if ar[k] >= 0.25 * ar[kb:kt + 1].max() and k > 0]
    if sh:
        k1 = max(sh); k0 = k1
        while k0 - 1 in sh: k0 -= 1
        s_ = bx(occ[:, :, k0:k1 + 1], k0, k1 + 1)
        if s_: parts["stretcher"] = [s_]
        below = below.copy(); below[:, :, k0:k1 + 1] = False
    cnt = below.sum((1, 2)).astype(float); colx = cnt >= 0.3 * cnt.max(); legs = []; x = 0; nx = len(colx)   # dense x-bins = leg panels (sparse slats are not legs)
    while x < nx:
        if not colx[x]: x += 1; continue
        x0 = x
        while x < nx and colx[x]: x += 1
        sub = np.zeros_like(below); sub[x0:x] = below[x0:x]
        w = np.argwhere(sub); y0, z0 = w[:, 1].min(), w[:, 2].min(); y1 = w[:, 1].max() + 1
        a, b = FT.cellbox(c, [x0, y0, 0], [x, y1, kb]); legs.append(FT.part("box", a, b))
    if legs: parts["leg"] = legs
    return dict(parts=parts, params=dict(seat_z=float(c.z_of(kt + 1))), notes=[f"{len(legs)} leg panels"]), None


def fit_table_p1(c, top_share=0.4, max_top=0.08, leg_fill=0.5):
    """gold table / desk (lamar_CAB_0120_1501 desks, ego_kitchen office_desk: top slab + leg posts / side panels): in the top-view frame the top =
    the highest layer with >= 40 % of the largest layer area, grown down while the layers stay that wide and <= 8 cm thick; under it every
    8-connected top-view region of columns occupied in >= 50 % of the layers below the top = one leg / panel box from its lowest occupied layer
    to the underside of the top.  Material under the top that is not a leg (PC case left in the piece, cables) is not built; the open space
    under the top stays open (g round: fit_table_v03 needs tracked legs, degraded scan desk rows fell back to one solid envelope)."""
    from scipy import ndimage as ndi
    occ = c.occ; nz = occ.shape[2]; ar = occ.reshape(-1, nz).sum(0).astype(float)
    if ar.max() <= 0: return None, "empty"
    kt = int(np.nonzero(ar >= top_share * ar.max())[0].max()); kb = kt
    while kb - 1 >= 0 and ar[kb - 1] >= top_share * ar.max() and (kt - kb + 2) * c.p <= max_top: kb -= 1
    def bx(sub, ka, kb_):
        if not sub.any(): return None
        w = np.argwhere(sub.any(2)); x0, y0 = w.min(0); x1, y1 = w.max(0) + 1
        a, b = FT.cellbox(c, [x0, y0, ka], [x1, y1, kb_]); return FT.part("box", a, b)
    top = bx(occ[:, :, kb:kt + 1], kb, kt + 1); parts = {"top": [top]}
    if kb < 2: return dict(parts=parts, params={}, notes=["top only (no room under it)"]), None
    below = occ[:, :, :kb]; fill = below.sum(2) / kb; lb, n = ndi.label(fill >= leg_fill, np.ones((3, 3))); legs = []
    for q in range(1, n + 1):
        m = lb == q; zs = np.nonzero(below[m].any(0))[0]
        w = np.argwhere(m); x0, y0 = w.min(0); x1, y1 = w.max(0) + 1
        a, b = FT.cellbox(c, [x0, y0, int(zs.min())], [x1, y1, kb]); legs.append(FT.part("box", a, b))
    if legs: parts["leg"] = legs
    return dict(parts=parts, params=dict(top_z=float(c.z_of(kt + 1))), notes=[f"{len(legs)} legs / panels"]), None


def fit_sofa_p1(c, band=0.3, rise=0.10, leg_fill=0.5):
    """gold sofa / armchair (adt_work136 BlackArmChair / GreySofa, ego_kitchen sofa: seat cushion + back + 2 arms + legs).  Top-view frame of
    the piece; column top heights h(x, y).  seat top = the most common column-top level between 20 and 70 cm above the bottom (area-weighted,
    3 cm bins); 'high' columns rise > 10 cm above it.  back = the side band (outer 30 % of one side) holding the most high columns; arms = high
    columns in the two side bands perpendicular to it.  seat = the footprint minus back / arm columns, from the seat top down to where the layer
    area falls under 50 % of the seat area (cushion + base); under it leg posts as in fit_table_p1 (columns filled >= 50 %).  Back / arms from
    the seat top to the median top of their columns."""
    from scipy import ndimage as ndi
    occ = c.occ; nx, ny, nz = occ.shape
    if nz < 4 or nx < 3 or ny < 3: return None, "too small"
    has = occ.any(2); top = np.where(has, nz - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1)
    k20, k70 = int(0.2 / c.p), min(nz - 1, int(0.7 / c.p) + 1)
    t = top[has]; cand = t[(t >= k20) & (t <= k70)]
    if len(cand) < 4: return None, "no seat level"
    ks = int(np.bincount(cand).argmax()); hi = has & (top > ks + max(1, int(round(rise / c.p))))
    bx_, by_ = max(1, int(round(min(band * nx, 0.35 / c.p)))), max(1, int(round(min(band * ny, 0.35 / c.p))))   # side band <= 35 cm (sofa arms are narrow)
    sides = {"-x": (slice(0, bx_), slice(None)), "+x": (slice(nx - bx_, nx), slice(None)), "-y": (slice(None), slice(0, by_)), "+y": (slice(None), slice(ny - by_, ny))}
    score = {k: hi[s].sum() / max(1, has[s].sum()) for k, s in sides.items()}
    back = max(score, key=score.get)
    if score[back] < 0.3: return None, "no back"
    perp = ("-y", "+y") if back in ("-x", "+x") else ("-x", "+x")
    def bx(m2, ka, kb):
        if not m2.any() or kb <= ka: return None
        w = np.argwhere(m2); x0, y0 = w.min(0); x1, y1 = w.max(0) + 1
        a, b = FT.cellbox(c, [x0, y0, ka], [x1, y1, kb]); return FT.part("box", a, b)
    mb = np.zeros_like(has); mb[sides[back]] = True; mb &= hi
    ma = []
    for p in perp:
        m = np.zeros_like(has); m[sides[p]] = True; m &= hi & ~mb
        if m.sum() >= 2: ma.append(m)
    parts = {}
    kb_top = int(np.median(top[mb])) + 1; pb = bx(mb, ks + 1, kb_top)
    if pb is not None: parts["back"] = [pb]
    arms = [bx(m, ks + 1, int(np.median(top[m])) + 1) for m in ma]; arms = [a for a in arms if a is not None]
    if arms: parts["arm"] = arms
    seat2 = has & ~mb
    for m in ma: seat2 &= ~m
    if seat2.sum() < 4: seat2 = has & ~mb
    ar = occ[seat2].sum(0).astype(float); k0 = ks
    while k0 - 1 >= 0 and ar[k0 - 1] >= 0.5 * ar[ks]: k0 -= 1
    parts["seat"] = [bx(seat2, k0, ks + 1)]
    if k0 >= 2:
        below = occ[:, :, :k0]; fill = below.sum(2) / k0; lb, n = ndi.label(fill >= leg_fill, np.ones((3, 3))); legs = []
        for q in range(1, n + 1):
            m = lb == q; zs = np.nonzero(below[m].any(0))[0]
            l_ = bx(m, int(zs.min()), k0)
            if l_ is not None: legs.append(l_)
        if legs: parts["leg"] = legs
    if "back" not in parts: return None, "no back part"
    return dict(parts=parts, params=dict(seat_z=float(c.z_of(ks + 1)), back=back), notes=[f"back {back}, {len(arms)} arms, {len(parts.get('leg', []))} legs"]), None
