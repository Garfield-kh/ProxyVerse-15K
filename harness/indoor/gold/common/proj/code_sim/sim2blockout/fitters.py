"""(4) Template fitting: one fitter per template; all parameters are measured from the local solid voxels of the GT mesh (no category prior sizes).

Input: local object mesh (V, F) (Z up, meters, arbitrary local origin). Output Fit:
  template / variant / state / parts{role: [local part dict]} / params / notes
  All part parameters come from fitting (measured on the mesh); residuals are recomputed on the final geometry in the quality gate (quality.py).
Fitters (no special cases for single objects, dispatched by template only):
  fit_table   table: top large-coverage layer = tabletop; layers below with coverage >= 0.3 = stretchers/shelves; floor-touching components tracked upward layer by layer = legs (may tilt, placed along the tracked center line)
  fit_seat    chair: floor blocks = legs; lowest large-coverage layer = seat base; median of the center height map = seat surface; edge strip with the highest mean height = backrest (PCA oriented box);
              side strips above the seat surface = armrests
  fit_boards  panel furniture (open cabinets/bookshelves, door frames): horizontal/vertical line-structure opening on the front projection separates the panels; vertical panels touching both sides = side, others = divider;
              top/bottom/middle horizontal panels = top / bottom / shelf; outermost full-coverage layer = back
  fit_stack   vertical segmentation (lamps, potted plants, coat stands, small items, poufs): minimum-segment partition (DP) of per-layer cross-section bounding boxes, each segment box / cyl / ell / cup,
              then mapped by the template's role rules (thin segment = stem/pole, wide segment below = base/pot, wide segment above = shade/foliage/hook)
  fit_split   small-item alternative: binary cover with at most 3 boxes (greedy splits maximizing voxel IoU)
  fit_envelope single envelope (generic fallback / cabinet_closed body / glass_panel pane)
"""
import numpy as np
from scipy import ndimage as ndi
import meshops as M


class Ctx:
    def __init__(self, V, F):
        self.V, self.F = V, F
        self.lo, self.hi = V.min(0), V.max(0); self.size = self.hi - self.lo
        self.p = M.pick_pitch(self.size)
        self.g = M.Grid(self.lo, self.hi, self.p)
        self.occ, self.shell = M.voxelize_solid(V, F, self.g)
        self.blo, self.bhi = M.occ_bbox(self.occ)

    def z_of(self, k):
        return self.g.lo[2] + k * self.p

    def cells(self, m):
        return max(1, int(round(m / self.p)))


def part(shape, lo, hi, R=None, **kw):
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    d = dict(shape=shape, center=((lo + hi) / 2).tolist(), size_xyz=np.maximum(hi - lo, 1e-3).tolist())
    if R is not None:
        d["R"] = np.asarray(R, float).tolist()
    d.update(kw)
    return d


def cellbox(c, lo3, hi3):
    a = c.g.lo + np.asarray(lo3) * c.p; b = c.g.lo + np.asarray(hi3) * c.p
    return a, b


def frame_from_z(zdir, xhint=(1, 0, 0)):
    z = np.asarray(zdir, float); z /= np.linalg.norm(z)
    x = np.asarray(xhint, float) - (np.dot(xhint, z)) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0, 1.0, 0]) - z[1] * z
    x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def pca_box(X, p, q_major=2, q_thin=10):
    """Point set -> oriented box (center, size, R columns = principal axes, right-handed). The two long axes use the 2-98 percentiles, the thinnest axis the 10-90 percentiles (so the thickness direction of panels
    is not thickened by stray voxels of cushions / armrest roots), plus one voxel."""
    mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    R = Vt.T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    L = (X - mu) @ R
    a = np.array([np.percentile(L[:, k], q_major if k < 2 else q_thin) for k in range(3)])
    b = np.array([np.percentile(L[:, k], 100 - q_major if k < 2 else 100 - q_thin) for k in range(3)])
    c = mu + R @ ((a + b) / 2)
    return c, (b - a) + p, R


# ------------------------------------------------------------------ legs: floor-touching components tracked upward layer by layer
def track_legs(c, k_from, k_to, skip_layers=(), max_legs=8):
    occ = c.occ; foot_h = max(2, c.cells(0.04))
    foot = occ[:, :, k_from:k_from + foot_h].any(2)
    comps = [q for q in M.components2d(foot) if q["cells"] >= 2]
    comps.sort(key=lambda q: -q["cells"])
    legs = []
    for q in comps[:max_legs]:
        mask = q["mask"]; cents = []; dims = []; areas = []
        for k in range(k_from, k_to):
            if k in skip_layers:
                continue
            lay = occ[:, :, k]
            lab, n = ndi.label(lay)
            hit = np.unique(lab[ndi.binary_dilation(mask, iterations=2) & lay])
            hit = hit[hit > 0]
            if not len(hit):
                break
            m = np.isin(lab, hit)
            a = m.sum()
            if areas and a > 4 * max(np.median(areas), 4):     # merged into a large block (stretcher / seat base): the leg ends here
                break
            w = np.argwhere(m); cents.append((w.mean(0), k)); dims.append(w.max(0) - w.min(0) + 1); areas.append(a)
            mask = m
        if len(cents) < 2:
            continue
        P = np.array([[x, y] for (x, y), _ in cents]); K = np.array([k for _, k in cents], float)
        A = np.stack([K, np.ones_like(K)], 1)
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)              # x(k), y(k) straight lines
        k0, k1 = K.min(), K.max() + 1
        p0 = np.array([*(coef[0] * k0 + coef[1]), k0]); p1 = np.array([*(coef[0] * k1 + coef[1]), k1])
        w0 = c.g.lo + (p0 + [0.5, 0.5, 0]) * c.p; w1 = c.g.lo + (p1 + [0.5, 0.5, 0]) * c.p
        dxy = np.median(np.array(dims), 0) * c.p
        d = w1 - w0; Lh = float(np.linalg.norm(d))
        # cross-section size: median of per-layer bounding boxes minus the horizontal shift caused by tilt
        slope = np.abs(coef[0]) * 1.0
        sx = max(dxy[0] - slope[0] * c.p, c.p); sy = max(dxy[1] - slope[1] * c.p, c.p)
        R = frame_from_z(d)
        legs.append(dict(center=((w0 + w1) / 2).tolist(), size_xyz=[float(sx), float(sy), Lh], R=R.tolist(), shape="box",
                         _k=(int(k0), int(k1)), _resid_px=float(np.sqrt(np.mean((A @ coef - P) ** 2)))))
    return legs


# ------------------------------------------------------------------ table
def fit_table(c):
    occ = c.occ; prof = occ.sum((0, 1)).astype(float)
    area = float((c.bhi[0] - c.blo[0]) * (c.bhi[1] - c.blo[1])); cov = prof / max(area, 1)
    k = c.bhi[2] - 1
    while k >= c.blo[2] and cov[k] < 0.6:
        k -= 1
    if k < c.blo[2] or (c.bhi[2] - 1 - k) * c.p > 0.06:
        return None, "no top slab (coverage >= 0.6) within 6 cm of the top"
    k1 = k + 1
    while k >= c.blo[2] and cov[k] >= 0.6:
        k -= 1
    k0 = k + 1
    tm = occ[:, :, k0:c.bhi[2]].any(2); w = np.argwhere(tm)
    lo, hi = cellbox(c, [*w.min(0), k0], [*(w.max(0) + 1), c.bhi[2]])
    parts = {"top": [part("box", lo, hi)]}
    # horizontal members under the tabletop (stretchers / shelves): layers with a component spanning >= 50% along the table's long or short side
    nx_, ny_ = c.bhi[0] - c.blo[0], c.bhi[1] - c.blo[1]
    span_layers = {}
    for k in range(c.blo[2] + max(2, c.cells(0.04)), k0 - 1):
        for q in M.components2d(occ[:, :, k]):
            ex = q["hi"] - q["lo"]
            if ex[0] >= 0.5 * nx_ or ex[1] >= 0.5 * ny_:
                span_layers.setdefault(k, []).append(q["mask"])
    slabs = []; run = []
    for k in sorted(span_layers):
        if run and k != run[-1] + 1:
            slabs.append(run); run = []
        run.append(k)
    if run:
        slabs.append(run)
    skip = set()
    for r in slabs[:4]:
        m = np.zeros(occ.shape[:2], bool)
        for k in r:
            for mm in span_layers[k]:
                m |= mm
        w = np.argwhere(m)
        a, b = cellbox(c, [*w.min(0), r[0]], [*(w.max(0) + 1), r[-1] + 1])
        parts.setdefault("stretcher", []).append(part("box", a, b)); skip |= set(r)
    legs = track_legs(c, c.blo[2], k0, skip_layers=skip)
    notes = []
    if not legs:
        return None, "no floor-contact components below the top"
    # tracked up to the tabletop underside: if a leg top stops within 6 cm below the tabletop or at a stretcher, extend it to the tabletop bottom
    zt = lo[2]
    for L_ in legs:
        C = np.array(L_["center"]); R = np.array(L_["R"]); h = L_["size_xyz"][2]
        top = C + R[:, 2] * h / 2; bot = C - R[:, 2] * h / 2
        if zt - top[2] < 0.25 * (zt - bot[2]):
            d = R[:, 2]; t = (zt - bot[2]) / max(d[2], 1e-6); top = bot + d * t
            L_["center"] = ((top + bot) / 2).tolist(); L_["size_xyz"][2] = float(np.linalg.norm(top - bot))
        else:
            notes.append("a leg track stops %.2f m below the top" % (zt - top[2]))
    big = [L_ for L_ in legs if max(L_["size_xyz"][:2]) > 0.5 * max(c.size[:2])]
    if len(legs) == 1 and not big:
        variant = "pedestal"; parts["column"] = [{k: v for k, v in legs[0].items() if not k.startswith("_")}]
    elif big:
        variant = "panel"; parts["side_panel"] = [{k: v for k, v in L_.items() if not k.startswith("_")} for L_ in legs[:4]]
    else:
        variant = "legs"; parts["leg"] = [{k: v for k, v in L_.items() if not k.startswith("_")} for L_ in legs[:8]]
    return dict(template="table", variant=variant, parts=parts,
                params=dict(top_z=float(hi[2]), top_thickness=float(hi[2] - lo[2]), n_support=len(legs), n_stretcher=len(slabs[:4]),
                            leg_track_rms_cells=[round(L_["_resid_px"], 2) for L_ in legs]), notes=notes), None


# ------------------------------------------------------------------ chair
def fit_seat(c, allow_legs=True):
    occ = c.occ; prof = occ.sum((0, 1)).astype(float)
    area = float((c.bhi[0] - c.blo[0]) * (c.bhi[1] - c.blo[1])); cov = prof / max(area, 1)
    kb = next((k for k in range(c.blo[2], c.bhi[2]) if cov[k] >= 0.35), None)
    if kb is None:
        return None, "no seat-base layer (coverage >= 0.35)"
    has_legs = allow_legs and (kb - c.blo[2]) * c.p >= 0.03
    hm = np.where(occ.any(2), occ.shape[2] - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1)
    x0, x1, y0, y1 = c.blo[0], c.bhi[0], c.blo[1], c.bhi[1]
    nx, ny = x1 - x0, y1 - y0
    tops = hm[x0:x1, y0:y1]; tops = tops[tops > kb]
    if not len(tops):
        return None, "nothing above the seat base"
    # seat surface = the largest plateau in the top-down height map (mode over 2-layer bins), not the center point (cushions / reclined backrests cover the center)
    hist = np.bincount(tops // 2); ks = int(np.argmax(hist)) * 2 + 2
    sw = max(1, int(0.15 * min(nx, ny)))
    strips = {"-x": hm[x0:x0 + sw, y0:y1], "+x": hm[x1 - sw:x1, y0:y1], "-y": hm[x0:x1, y0:y0 + sw], "+y": hm[x0:x1, y1 - sw:y1]}
    mh = {k: float(np.percentile(np.where(v >= 0, v, 0), 80)) for k, v in strips.items()}
    back = max(mh, key=mh.get)
    notes = []
    margin = max(2, c.cells(0.03))
    if (mh[back] - ks) * c.p < 0.1:
        back = None; notes.append("no side rises >= 10 cm above the seat: no back")
    parts = {}
    zlo = kb if has_legs else c.blo[2]
    a, b = cellbox(c, [x0, y0, zlo], [x1, y1, ks])
    parts["seat"] = [part("box", a, b)]
    above = occ.copy(); above[:, :, :ks + margin] = False
    arm_cells = np.zeros(occ.shape[:2], bool)
    if back is not None:
        lat = 1 if back[1] == "x" else 0          # lateral axis of the armrests
        dep = 1 - lat
        # lateral profile: median of the height map along the depth (backrest strip removed)
        hm2 = hm.copy()
        bs = slice(x0, x0 + sw) if back == "-x" else slice(x1 - sw, x1) if back == "+x" else slice(y0, y0 + sw) if back == "-y" else slice(y1 - sw, y1)
        if dep == 0:
            hm2[bs, :] = -1
        else:
            hm2[:, bs] = -1
        rng_lat = range(y0, y1) if lat == 1 else range(x0, x1)
        profl = []
        for i in rng_lat:
            col = hm2[x0:x1, i] if lat == 1 else hm2[i, y0:y1]
            col = col[col >= 0]
            profl.append(np.median(col) if len(col) else -1)
        profl = np.array(profl); thr = ks + c.cells(0.06)
        for side, seq in (("lo", range(len(profl))), ("hi", range(len(profl) - 1, -1, -1))):
            n = 0
            for i in seq:
                if profl[i] > thr:
                    n += 1
                else:
                    break
            if n >= 2 and n < 0.45 * len(profl):
                idx = list(rng_lat)[:n] if side == "lo" else list(rng_lat)[len(profl) - n:]
                m = np.zeros(occ.shape[:2], bool)
                if lat == 1:
                    m[x0:x1, idx[0]:idx[-1] + 1] = True
                else:
                    m[idx[0]:idx[-1] + 1, y0:y1] = True
                if dep == 0:
                    m[bs, :] = False
                else:
                    m[:, bs] = False
                vox = above & m[:, :, None]
                w = np.argwhere(vox)
                if len(w) >= 4:
                    a, b = cellbox(c, w.min(0), w.max(0) + 1)
                    parts.setdefault("arm", []).append(part("box", a, b)); arm_cells |= m
        bv = above & ~arm_cells[:, :, None]
        w = np.argwhere(bv)
        if len(w) >= 8:
            X = c.g.lo + (w + 0.5) * c.p
            C, S, R = pca_box(X, c.p)
            parts["back"] = [dict(shape="box", center=C.tolist(), size_xyz=S.tolist(), R=R.tolist())]
    legs = []
    if has_legs:
        legs = track_legs(c, c.blo[2], kb, max_legs=6)
        zb = c.z_of(kb)
        for L_ in legs:
            C = np.array(L_["center"]); R = np.array(L_["R"]); h = L_["size_xyz"][2]
            top = C + R[:, 2] * h / 2; bot = C - R[:, 2] * h / 2
            if zb - top[2] > 1e-6:
                d = R[:, 2]; top = bot + d * (zb - bot[2]) / max(d[2], 1e-6)
                L_["center"] = ((top + bot) / 2).tolist(); L_["size_xyz"][2] = float(np.linalg.norm(top - bot))
        if legs:
            parts["leg"] = [{k: v for k, v in L_.items() if not k.startswith("_")} for L_ in legs]
    variant = "legs" if legs else "solid"
    return dict(template="seat", variant=variant, parts=parts,
                params=dict(seat_z=float(c.z_of(ks)), base_z=float(c.z_of(zlo)), back_side=back, back_style="panel" if back else None,
                            n_arm=len(parts.get("arm", [])), n_leg=len(legs)), notes=notes), None


# ------------------------------------------------------------------ panel furniture (panels from the front projection)
def fit_boards(c, roles_mode="cabinet", kmax_len=0.10):
    occ = c.occ
    ext = c.size[:2]; dep = int(np.argmin(ext)); lat = 1 - dep
    O = np.transpose(occ, (lat, dep, 2))           # (width, depth, height)
    lo3, hi3 = M.occ_bbox(O)
    area = float((hi3[0] - lo3[0]) * (hi3[2] - lo3[2]))
    covd = O.sum((0, 2)) / max(area, 1)
    back = []
    for seq in (range(lo3[1], hi3[1]), range(hi3[1] - 1, lo3[1] - 1, -1)):
        run = []
        for j in seq:
            if covd[j] >= 0.8:
                run.append(j)
            else:
                break
        if run and len(run) < 0.5 * (hi3[1] - lo3[1]):
            back = run; break
    R_ = O.copy()
    if back:
        R_[:, min(back):max(back) + 1, :] = False
    dcount = R_.sum(1); B = dcount >= 0.5 * (hi3[1] - lo3[1] - len(back))   # panels run through the full depth; cells contain only the back panel
    kl = max(3, int(round(kmax_len / c.p)))
    Hm = ndi.binary_opening(B, structure=np.ones((kl, 1), bool))
    Vm = ndi.binary_opening(B, structure=np.ones((1, kl), bool))
    boards = []
    for kind, Mk in (("h", Hm), ("v", Vm)):
        for q in M.components2d(Mk):
            if q["cells"] < 4:
                continue
            (a0, z0), (a1, z1) = q["lo"], q["hi"]
            sub = R_[a0:a1, :, z0:z1]
            dd = np.argwhere(sub.any((0, 2)))
            d0, d1 = (dd.min(), dd.max() + 1) if len(dd) else (lo3[1], hi3[1])
            boards.append((kind, a0, a1, d0, d1, z0, z1))
    if not boards:
        return None, "no board structure in the front projection"

    def tobox(a0, a1, d0, d1, z0, z1):
        lo = [0, 0, 0]; hi = [0, 0, 0]
        lo[lat], hi[lat] = a0, a1; lo[dep], hi[dep] = d0, d1; lo[2], hi[2] = z0, z1
        return cellbox(c, lo, hi)
    parts = {}
    W = hi3[0] - lo3[0]; H = hi3[2] - lo3[2]; tol = 2
    for kind, a0, a1, d0, d1, z0, z1 in boards:
        if roles_mode == "frame":
            role = "frame"
        elif kind == "v":
            role = "side" if (a0 - lo3[0] <= tol or hi3[0] - a1 <= tol) and (z1 - z0) >= 0.6 * H else "divider"
        else:
            if hi3[2] - z1 <= tol and (a1 - a0) >= 0.6 * W:
                role = "top"
            elif z0 - lo3[2] <= tol and (a1 - a0) >= 0.6 * W:
                role = "bottom"
            else:
                role = "shelf"
        a, b = tobox(a0, a1, d0, d1, z0, z1)
        parts.setdefault(role, []).append(part("box", a, b))
    if back:
        a, b = tobox(lo3[0], hi3[0], min(back), max(back) + 1, lo3[2], hi3[2])
        parts["back"] = [part("box", a, b)]
    # when a role exceeds its cap keep by volume (recorded in notes), frame cap 4
    notes = []
    for role, mx in (("top", 1), ("bottom", 1), ("back", 1), ("side", 4), ("frame", 4)):
        if len(parts.get(role, [])) > mx:
            ps = sorted(parts[role], key=lambda d: -np.prod(d["size_xyz"]))
            notes.append(f"{role}: {len(ps)} boards found, kept the {mx} largest by volume")
            extra = ps[mx:]; parts[role] = ps[:mx]
            if role in ("top", "bottom"):
                parts.setdefault("shelf", []).extend(extra)
            elif role == "side":
                parts.setdefault("divider", []).extend(extra)
    params = dict(n_h=sum(1 for b in boards if b[0] == "h"), n_v=sum(1 for b in boards if b[0] == "v"), back=bool(back),
                  front_axis="xy"[dep], opening_kernel_m=kl * c.p)
    return dict(parts=parts, params=params, notes=notes), None


# ------------------------------------------------------------------ vertical segmentation
def _layer_boxes(c):
    out = []
    for k in range(c.blo[2], c.bhi[2]):
        w = np.argwhere(c.occ[:, :, k])
        out.append(None if not len(w) else (w.min(0), w.max(0) + 1, len(w)))
    return out


def stack_bands(c, kmax):
    lb = _layer_boxes(c); n = len(lb)
    pre = [x if x is not None else (np.array([0, 0]), np.array([0, 0]), 0) for x in lb]

    minh = max(3, int(round(0.03 * n)))

    def cost(a, b):
        if b - a < minh and not (a == 0 and b == n):
            return 1e18
        los = np.array([pre[k][0] for k in range(a, b) if pre[k][2]]); his = np.array([pre[k][1] for k in range(a, b) if pre[k][2]])
        if not len(los):
            return 0.0
        A = float(np.prod(his.max(0) - los.min(0)))
        return float(sum(A - pre[k][2] for k in range(a, b)))
    C = [[0.0] * (n + 1) for _ in range(n + 1)]
    for a in range(n):
        for b in range(a + 1, n + 1):
            C[a][b] = cost(a, b)
    INF = float("inf"); best = {}
    D = [[INF] * (n + 1) for _ in range(kmax + 1)]; arg = [[0] * (n + 1) for _ in range(kmax + 1)]
    D[0][0] = 0.0
    for K in range(1, kmax + 1):
        for b in range(1, n + 1):
            for a in range(K - 1, b):
                v = D[K - 1][a] + C[a][b]
                if v < D[K][b]:
                    D[K][b] = v; arg[K][b] = a
        cuts = []; b = n
        for KK in range(K, 0, -1):
            a = arg[KK][b]; cuts.append((a, b)); b = a
        best[K] = (D[K][n], cuts[::-1]) if D[K][n] < 1e17 else (1e18, [])
    kmax = max(K for K in best if best[K][0] < 1e17) if any(best[K][0] < 1e17 for K in best) else 1
    c1 = best[1][0] or 1.0; cK = best[kmax][0]
    for K in range(1, kmax + 1):
        if best[K][0] < 1e17 and best[K][0] <= 1.2 * cK + 0.02 * c1:
            return [(a + c.blo[2], b + c.blo[2]) for a, b in best[K][1]]
    return [(a + c.blo[2], b + c.blo[2]) for a, b in best[kmax][1]]


def band_part(c, k0, k1, shapes=("box", "cyl")):
    sub = c.occ[:, :, k0:k1]; m2 = sub.any(2)
    # thin attachments (width <= 2 voxels, e.g. cup handles, hook wires) do not inflate the main envelope: use the opened outline when the opening keeps >= 60% of the area
    op = ndi.binary_opening(m2, structure=np.ones((3, 3), bool), iterations=1)
    if op.sum() >= 0.6 * m2.sum() and op.sum() > 0:
        m2 = op; sub = sub & op[:, :, None]
    w = np.argwhere(m2)
    if not len(w):
        return None
    x0, y0 = w.min(0); x1, y1 = w.max(0) + 1
    a, b = cellbox(c, [x0, y0, k0], [x1, y1, k1])
    gx = (np.arange(x0, x1) + 0.5 - (x0 + x1) / 2) / max((x1 - x0) / 2, 1e-6)
    gy = (np.arange(y0, y1) + 0.5 - (y0 + y1) / 2) / max((y1 - y0) / 2, 1e-6)
    E = (gx[:, None] ** 2 + gy[None] ** 2) <= 1.0
    occb = sub[x0:x1, y0:y1]
    res = {}
    if "box" in shapes:
        res["box"] = M.iou(occb, np.ones_like(occb))
    if "cyl" in shapes:
        res["cyl"] = M.iou(occb, np.repeat(E[:, :, None], occb.shape[2], 2))
    if "ell" in shapes:
        nz = occb.shape[2]; gz = (np.arange(nz) + 0.5 - nz / 2) / max(nz / 2, 1e-6)
        res["ell"] = M.iou(occb, (gx[:, None, None] ** 2 + gy[None, :, None] ** 2 + gz[None, None] ** 2) <= 1.0)
    # cup: the upper part of the segment is a ring (> 30% more after 2D hole filling)
    if "cup" in shapes and k1 - k0 >= 3:
        ring = []
        for k in range(k0, k1):
            m = ndi.binary_closing(c.occ[:, :, k], iterations=1) | c.occ[:, :, k]
            if m.sum() == 0:
                continue
            f = ndi.binary_fill_holes(m); ring.append((f.sum() - m.sum()) / max(f.sum(), 1))
        ring = np.array(ring)
        if len(ring) and ring[-max(1, len(ring) // 3):].mean() > 0.3:
            solid = int(np.argmax(ring > 0.15)) if (ring > 0.15).any() else 0
            mt = ndi.binary_closing(c.occ[:, :, k1 - 1], iterations=1) | c.occ[:, :, k1 - 1]
            fill = ndi.binary_fill_holes(mt).sum(); hole = fill - mt.sum()
            r_out = np.sqrt(fill / np.pi); r_in = np.sqrt(max(hole, 0) / np.pi)
            t = max((r_out - r_in) * c.p, c.p); fl = max(solid * c.p, c.p)
            filled = np.repeat(E[:, :, None], occb.shape[2], 2)
            res["cup"] = M.iou(occb, filled) + 0.15                   # ring evidence: cup takes precedence over a solid cylinder
            res["_cup"] = dict(t=float(t), floor=float(fl))
    sh = max([k for k in res if not k.startswith("_")], key=res.get)
    extra = {}
    if sh == "cyl":
        extra["axis"] = 2
    if sh == "cup":
        extra.update(axis=2, **res["_cup"])
    d = part(sh, a, b, **extra)
    d["_w"] = float(max(b[0] - a[0], b[1] - a[1])); d["_k"] = (k0, k1); d["_iou_band"] = float(res[sh] if sh != "cup" else res[sh] - 0.15)
    return d


def merge_parts(ps, shape=None):
    lo = np.min([np.array(p["center"]) - np.array(p["size_xyz"]) / 2 for p in ps], 0)
    hi = np.max([np.array(p["center"]) + np.array(p["size_xyz"]) / 2 for p in ps], 0)
    d = part(shape or ps[0]["shape"], lo, hi)
    if d["shape"] in ("cyl", "cup"):
        d["axis"] = 2
    for k in ("t", "floor"):
        if k in ps[-1]:
            d[k] = ps[-1][k]
    d["_w"] = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    return d


def assign_roles(bands, policy):
    """bands bottom-up. policy: lamp | plant | coat_stand | body | seat"""
    wmax = max(b["_w"] for b in bands)
    thin = [b["_w"] < 0.35 * wmax for b in bands]
    roles = []
    if policy == "body":
        roles = ["body"] * len(bands)
    elif policy == "seat":
        roles = ["seat"] * len(bands)
    elif policy == "plant":
        # pot = all bands below the first thin band (trunk); trunk and crown = foliage; with no thin band, the lowest band is the pot
        first_thin = next((i for i in range(1, len(bands)) if thin[i]), None)
        npot = first_thin if first_thin is not None else 1
        roles = ["pot"] * npot + ["foliage"] * (len(bands) - npot) if len(bands) > 1 else ["foliage"]
    elif policy == "coat_stand":
        # three zones: below first thin band = base, thin band = pole, above last thin band = hook group; if no thin band, split bottom / middle / top
        ti = [i for i in range(len(bands)) if thin[i]]
        if ti:
            roles = ["base" if i < ti[0] else "hook" if i > ti[-1] else "pole" for i in range(len(bands))]
        else:
            roles = ["base"] + ["pole"] * (len(bands) - 2) + ["hook"] if len(bands) >= 3 else (["pole", "hook"] if len(bands) == 2 else ["pole"])
    else:
        for i, b in enumerate(bands):
            if thin[i]:
                roles.append("stem" if policy == "lamp" else "pole")
            else:
                below_thin_above = any(thin[j] for j in range(i + 1, len(bands)))
                if i == 0 and below_thin_above:
                    roles.append("base")
                else:
                    roles.append("shade" if policy == "lamp" else "hook")
    return roles


ROLE_MAX = {"lamp": {"base": 1, "stem": 2, "shade": 2}, "coat_stand": {"base": 1, "pole": 1, "hook": 1},
            "plant": {"pot": 1, "foliage": 3}, "body": {"body": 3}, "seat": {"seat": 1}}
ROLE_SHAPES = {"base": ("box", "cyl"), "stem": ("box", "cyl"), "shade": ("box", "cyl", "ell", "cup"), "pole": ("box", "cyl"),
               "hook": ("box", "cyl"), "pot": ("box", "cyl", "cup"), "foliage": ("ell", "cyl", "box"),
               "body": ("box", "cyl", "ell", "cup"), "seat": ("box", "cyl")}


def fit_stack(c, policy, kmax=4):
    cuts = stack_bands(c, kmax)
    bands = [band_part(c, a, b, shapes=("box", "cyl", "ell", "cup")) for a, b in cuts]
    bands = [b for b in bands if b is not None]
    if not bands:
        return None, "empty"
    roles = assign_roles(bands, policy)
    # each band starts as its own group; when a role exceeds the cap, merge the two closest adjacent groups in that role until within cap
    groups = [(r, [b]) for b, r in zip(bands, roles)]
    mx = ROLE_MAX[policy]
    while True:
        cnt = {}
        for r, _ in groups:
            cnt[r] = cnt.get(r, 0) + 1
        over = [r for r, n in cnt.items() if n > mx.get(r, 99)]
        if not over:
            break
        r = over[0]; idx = [i for i, g in enumerate(groups) if g[0] == r]
        i0 = min(range(len(idx) - 1), key=lambda t: idx[t + 1] - idx[t]); a, b = idx[i0], idx[i0 + 1]
        groups = groups[:a] + [(r, groups[a][1] + groups[b][1])] + groups[a + 1:b] + groups[b + 1:]
    parts = {}
    for r, bs in groups:
        if len(bs) == 1:
            p = bs[0]
        else:
            k0, k1 = bs[0]["_k"][0], bs[-1]["_k"][1]
            p = band_part(c, k0, k1, shapes=ROLE_SHAPES[r])
        if p["shape"] not in ROLE_SHAPES[r]:
            p = band_part(c, *p["_k"], shapes=ROLE_SHAPES[r])
        parts.setdefault(r, []).append({k: v for k, v in p.items() if not k.startswith("_")})
    return dict(parts=parts, params=dict(n_bands=len(bands), band_cuts_m=[[float(c.z_of(a)), float(c.z_of(b))] for a, b in cuts]), notes=[]), None


# ------------------------------------------------------------------ split-box coverage (fallback for small objects)
def fit_split(c, kmax=3):
    occ = c.occ
    boxes = [tuple(map(tuple, M.occ_bbox(occ)))]

    def tight(lo, hi):
        sub = occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        a, b = M.occ_bbox(sub)
        return None if a is None else (tuple(np.array(lo) + a), tuple(np.array(lo) + b))

    def vol_cover(bs):
        m = np.zeros_like(occ)
        for lo, hi in bs:
            m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
        return M.iou(occ, m)
    cur = vol_cover(boxes)
    while len(boxes) < kmax:
        best = None
        for i, (lo, hi) in enumerate(boxes):
            for ax in range(3):
                for s in range(lo[ax] + 1, hi[ax]):
                    h1 = list(hi); h1[ax] = s; l2 = list(lo); l2[ax] = s
                    A = tight(lo, h1); Bx = tight(l2, hi)
                    if A is None or Bx is None:
                        continue
                    nb = boxes[:i] + [A, Bx] + boxes[i + 1:]
                    v = vol_cover(nb)
                    if best is None or v > best[0]:
                        best = (v, nb)
        if best is None or best[0] - cur < 0.03:
            break
        cur, boxes = best
    # within each box region, choose shape by voxel IoU (box / cyl / ell / cup), same as segment fit in fit_stack
    sub_parts = []
    for lo, hi in boxes:
        cc = _SubCtx(c, lo, hi)
        p = band_part(cc, lo[2], hi[2], shapes=("box", "cyl", "ell", "cup"))
        sub_parts.append({k: v for k, v in p.items() if not k.startswith("_")} if p else part("box", *cellbox(c, lo, hi)))
    return dict(parts={"body": sub_parts}, params=dict(n_boxes=len(boxes), shapes=[p["shape"] for p in sub_parts]), notes=[]), None


class _SubCtx:
    """View of only the voxels in one box region (used by band_part)."""

    def __init__(self, c, lo, hi):
        self.p, self.g = c.p, c.g
        self.occ = np.zeros_like(c.occ); self.occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = c.occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    def z_of(self, k):
        return self.g.lo[2] + k * self.p


def fit_envelope(c, role="body", shape="box"):
    return dict(parts={role: [part(shape, c.lo, c.hi, **({"axis": 2} if shape == "cyl" else {}))]}, params={}, notes=[]), None
