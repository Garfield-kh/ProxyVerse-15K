"""Outdoor structure layer: nuScenes / Waymo / Oxford Spires -> structure.json.

CPU geometry only, no learned models. Inputs are the labelpack clip (cameras, frames, world points; all in the
clip's world frame: z up, metres) plus dataset GT:
  nuScenes : map expansion polygons (drivable_area, walkway, ped_crossing, carpark_area)  [extent: dataset_annotation]
             + accumulated LIDAR_TOP points for heights                                       [z: sensor -> fit]
             (sweeps moved to true ego height; nuScenes pins ego z = 0 -> frame.z_correction)
  Waymo    : accumulated 3D lidar-segmentation points (road 18 + lane_marker 19, sidewalk 22, curb 17, building 14)
             + map_v143 road_edge polylines as region barriers, crosswalk polygons            [cls: dataset_annotation]
  Oxford   : TLS map points (labelpack points_static.npz), no semantics; ground and vertical facades by geometric
             rules only                                                                        [cls: fit, uncertain]
Surfaces are 'slab_chain' entities: one entity per connected same-class region, made of <= 8 inclined planar
parts (k-means split only when a single plane misfits, p90 > 12 cm). Extent is limited to where the sensor saw
ground (observed area dilated 2 m): no infinite planes, no grid tiles.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

P_ROOT = os.environ["V2B_PROJ"]
LAB = f"{P_ROOT}/labels"
RES = 0.25          # XY raster for outdoor regions [m]
FIT_P90 = 0.12      # slab misfit threshold [m]
MAX_PARTS = 8       # per-entity part cap (template rule, never relaxed)
MAX_K = 24          # planar pieces a region may be fitted with; > MAX_PARTS -> split into several entities
CLS_COL = {"road": (110, 110, 110), "sidewalk": (230, 160, 60), "crosswalk": (255, 255, 255), "parking": (170, 120, 200),
           "ground": (120, 200, 120), "curb": (255, 60, 60), "building": (70, 130, 230), "wall": (70, 130, 230)}


# ----------------------------------------------------------------------------- io
GROUP = None   # set in segment-merge mode: {"name", "clips", "offset": {clip: [dx,dy,dz]}, "frames": [...]}
ZFIX = None    # nuScenes ego-height correction: {"dz": {clip: per-frame dz}, "qc": {...}}; None = off
ZFIX_ON = True


def _low_grid(X, ego, cell=1.0, rmax=35.0, rmin=3.0):
    """per-sweep ground grid: 10th-percentile z per 1 m cell (>= 5 pts) within rmin..rmax of the ego.
    returns (cell keys int64[m,2], z[m])."""
    r = np.linalg.norm(X[:, :2] - ego[:2], axis=1)
    X = X[(r < rmax) & (r > rmin)]
    if len(X) < 50:
        return np.zeros((0, 2), np.int64), np.zeros(0)
    k = np.floor(X[:, :2] / cell).astype(np.int64)
    o = np.lexsort((X[:, 2], k[:, 1], k[:, 0])); k, z = k[o], X[o, 2]
    b = np.r_[0, np.where((np.diff(k, axis=0) != 0).any(1))[0] + 1, len(z)]
    a, c = b[:-1], b[1:]
    ok = (c - a) >= 5
    return k[a[ok]], z[(a + (0.1 * (c - a)).astype(int))[ok]]


def nus_ego_height(clips, step=2, max_gap=20, ridge=200.0):
    """Ego-height correction. nuScenes pins ego z = 0 (ego_pose z is always 0) and its pitch/roll are only approximate, so the
    labelpack world (raw global, no zfix) is distorted PER FRAME: every sweep, box and camera of frame f is off by a
    small frame-dependent height field (offset 0.3-2 m on slopes + ~1-2 % tilt). Fusing sweeps over a sloped segment
    mixes heights (same road seen 0.3-2 m apart) and the slabs land between them.
    Recover a per-frame affine height correction dz_f(x, y) = a_f + b_f (x - ex_f) + c_f (y - ey_f) (ex,ey = ego xy)
    from the GT LIDAR_TOP sweeps alone: per sampled frame a 1 m grid of low-percentile ground heights; for every frame
    pair (i, j) up to `max_gap` samples apart and every common cell q:  g_i(q) + dz_i(q) = g_j(q) + dz_j(q).
    Huber-IRLS least squares (normal equations). Gauge (a global affine height field is unobservable): weak ridge on
    the tilts b, c and zero median of dz at the ego positions.
    Returns ({clip: [[A, gx, gy] per clip frame]}, qc) with  z_true = z_clip + A + gx * x_clip + gy * y_clip."""
    metas = [json.load(open(f"{LAB}/nuscenes/{c}/meta.json")) for c in clips]
    off0 = np.array(metas[0].get("world_origin_offset", [0, 0, 0]), float)
    grids, owner, egos, nfr, dks, egos_all = [], [], [], [], [], []
    for ci, (c, m) in enumerate(zip(clips, metas)):
        dk = np.array(m.get("world_origin_offset", [0, 0, 0]), float) - off0; dks.append(dk)
        cams = json.load(open(f"{LAB}/nuscenes/{c}/cameras.json"))
        cams = cams if isinstance(cams, list) else cams.get("frames", cams)
        pf = sorted(glob.glob(f"{LAB}/nuscenes/{c}/points/*.npz"))
        nfr.append(len(pf))
        E = np.array([np.array(cams[min(f, len(cams) - 1)]["c2w"], float)[:3, 3] + dk for f in range(len(pf))])
        egos_all.append(E)
        sel = list(range(0, len(pf), step))
        if sel and sel[-1] != len(pf) - 1:
            sel.append(len(pf) - 1)
        for f in sel:
            z = np.load(pf[f]); X = z["xyz_cm"].astype(np.float64) / 100.0 + z["origin"] + dk
            grids.append(_low_grid(X, E[f])); owner.append((ci, f)); egos.append(E[f])
    n = len(grids); egos = np.array(egos)
    keyd = [dict(zip(map(tuple, g[0]), g[1])) for g in grids]
    pairs = []
    for i in range(n):
        for j in range(i + 1, min(n, i + max_gap + 1)):
            com = keyd[i].keys() & keyd[j].keys()
            if len(com) < 30:
                continue
            q = np.array(list(com), float) + 0.5
            gi = np.array([keyd[i][t] for t in com]); gj = np.array([keyd[j][t] for t in com])
            pairs.append((i, j, q, gi - gj))
    qc = {"method": "per-frame affine height correction from pairwise lidar-ground cells, Huber-IRLS LSQ", "n_samples": n, "n_pairs": len(pairs)}
    if n < 2 or not pairs:
        qc["status"] = "no_overlap -> dz = 0"
        return {c: [[0.0, 0.0, 0.0]] * k for c, k in zip(clips, nfr)}, qc
    th = np.zeros(3 * n)          # [a, b, c] per sample, ego-relative
    for it in range(4):
        H = np.zeros((3 * n, 3 * n)); gvec = np.zeros(3 * n); allres = []
        for i, j, q, d0 in pairs:
            Ji = np.c_[np.ones(len(q)), q[:, 0] - egos[i, 0], q[:, 1] - egos[i, 1]]
            Jj = np.c_[np.ones(len(q)), q[:, 0] - egos[j, 0], q[:, 1] - egos[j, 1]]
            r = d0 + Ji @ th[3 * i:3 * i + 3] - Jj @ th[3 * j:3 * j + 3]
            w = np.ones(len(q)) if it == 0 else np.where(np.abs(r) < 0.05, 1.0, 0.05 / np.maximum(np.abs(r), 1e-9))
            w = w * (np.abs(r) < (1.0 if it == 0 else 0.5))     # hard outliers (moving objects, occluders)
            allres.append(r[w > 0])
            J = np.c_[Ji, -Jj]; Jw = J * w[:, None]
            idx = np.r_[3 * i:3 * i + 3, 3 * j:3 * j + 3]
            H[np.ix_(idx, idx)] += J.T @ Jw
            gvec[idx] += Jw.T @ (r - J @ np.r_[th[3 * i:3 * i + 3], th[3 * j:3 * j + 3]])
        for k in range(n):
            H[3 * k + 1, 3 * k + 1] += ridge; H[3 * k + 2, 3 * k + 2] += ridge
        H[0::3, 0::3] += 1e-3          # gauge on offsets
        th = np.linalg.solve(H, -gvec)
    res = np.concatenate(allres)
    T3 = th.reshape(n, 3)
    gidx = np.array([sum(nfr[:ci]) + f for ci, f in owner], float)
    N = sum(nfr); fi = np.arange(N)
    a_ = np.interp(fi, gidx, T3[:, 0]); b_ = np.interp(fi, gidx, T3[:, 1]); c_ = np.interp(fi, gidx, T3[:, 2])
    a_ -= np.median(a_)                # dz at the ego positions has zero median
    Eall = np.vstack(egos_all)
    out, k0 = {}, 0
    for ci, (c, k) in enumerate(zip(clips, nfr)):
        rows = []
        for f in range(k):
            g = k0 + f; ex, ey = Eall[g, :2]
            # absolute form in CLIP coordinates: x_seg = x_clip + dk
            A = a_[g] - b_[g] * ex - c_[g] * ey + b_[g] * dks[ci][0] + c_[g] * dks[ci][1]
            rows.append([round(float(A), 5), round(float(b_[g]), 6), round(float(c_[g]), 6)])
        out[c] = rows; k0 += k
    tilt = np.hypot(b_, c_)
    qc.update({"status": "ok", "cell_resid_rms_cm": round(float(np.sqrt(np.mean(res ** 2))) * 100, 2),
               "cell_resid_p90_cm": round(float(np.percentile(np.abs(res), 90)) * 100, 2),
               "dz_at_ego_range_m": [round(float(a_.min()), 3), round(float(a_.max()), 3)],
               "tilt_pct_p50_p90": [round(float(np.median(tilt)) * 100, 2), round(float(np.percentile(tilt, 90)) * 100, 2)]})
    return out, qc


def zfix_at(row, x, y):
    return row[0] + row[1] * x + row[2] * y


def load_clip(ds, clip, every=1):
    """single clip, or a comma-separated list of clips of one segment/sequence (merge mode): all clips are moved
    into the FIRST clip's world frame (clip frames differ only by a translation: world_origin_offset), points are
    concatenated (sensor-level fusion; entities are then extracted once from the fused points = no duplicates)."""
    global GROUP
    if "," in clip:
        clips = clip.split(",")
        metas = [json.load(open(f"{LAB}/{ds}/{c}/meta.json")) for c in clips]
        off0 = np.array(metas[0].get("world_origin_offset", [0, 0, 0]), float)
        P_all, L_all, cams_all, frames_all, offs = [], [], [], [], {}
        for c, m in zip(clips, metas):
            dk = np.array(m.get("world_origin_offset", [0, 0, 0]), float) - off0
            offs[c] = dk.tolist()
            d_, _, cams_, P_, L_ = load_clip(ds, c, every)
            if ds == "oxspires":           # dense TLS subsets overlap heavily: thin per clip before fusing
                P_, L_, _ = C.voxel_down(P_, 0.05, L_)
            P_all.append(P_ + dk); L_all.append(L_)
            fr = sorted(glob.glob(f"{d_}/frames/*.jpg"))
            for i, cm in enumerate(cams_):
                T = np.array(cm["c2w"], float); T[:3, 3] += dk
                cams_all.append(dict(cm, c2w=T.tolist(), K=cm["K"])); frames_all.append(fr[i] if i < len(fr) else fr[-1])
        P = np.vstack(P_all); L = np.concatenate(L_all)
        if ds == "oxspires":
            P, L, _ = C.voxel_down(P, 0.05, L)
        GROUP = {"name": GROUP_NAME, "clips": clips, "offset": offs, "frames": frames_all}
        return f"{LAB}/{ds}/{clips[0]}", metas[0], cams_all, P, L
    d = f"{LAB}/{ds}/{clip}"
    meta = json.load(open(f"{d}/meta.json"))
    cams = json.load(open(f"{d}/cameras.json"))
    pts, labs, origins = [], [], []
    dzc = ZFIX["dz"].get(clip) if (ZFIX and ds == "nuscenes") else None
    for fi, f in list(enumerate(sorted(glob.glob(f"{d}/points/*.npz"))))[::every]:
        z = np.load(f)
        X = z["xyz_cm"].astype(np.float64) / 100.0 + z["origin"]
        if dzc is not None:
            X[:, 2] += zfix_at(dzc[min(fi, len(dzc) - 1)], X[:, 0], X[:, 1])
        pts.append(X)
        labs.append(z["lab"] if "lab" in z.files else np.full(len(X), -1, np.int8))
    if not pts and os.path.exists(f"{d}/points_static.npz"):
        z = np.load(f"{d}/points_static.npz")
        pts = [z["xyz"].astype(np.float64)]; labs = [np.full(len(pts[0]), -1, np.int8)]
    if dzc is not None:
        cams2 = []
        for i, cm in enumerate(cams):
            T = np.array(cm["c2w"], float); T[2, 3] += zfix_at(dzc[min(i, len(dzc) - 1)], T[0, 3], T[1, 3])
            cams2.append(dict(cm, c2w=T.tolist()))
        cams = cams2
    return d, meta, cams, np.vstack(pts), np.concatenate(labs)


class XY:
    def __init__(self, lo, hi, res=RES):
        self.res, self.lo = res, np.asarray(lo, float)
        self.W = int(math.ceil((hi[0] - lo[0]) / res)) + 1
        self.H = int(math.ceil((hi[1] - lo[1]) / res)) + 1

    def ij(self, XYp):
        q = np.floor((np.asarray(XYp)[:, :2] - self.lo) / self.res).astype(int)
        return np.clip(q[:, 0], 0, self.W - 1), np.clip(q[:, 1], 0, self.H - 1)

    def occ(self, XYp):
        m = np.zeros((self.H, self.W), np.uint8)
        x, y = self.ij(XYp); m[y, x] = 1
        return m

    def px(self, poly_xy):
        return np.round((np.asarray(poly_xy)[:, :2] - self.lo) / self.res - 0.5).astype(np.int32).reshape(-1, 1, 2)

    def to_xy(self, cnt):
        return (cnt.reshape(-1, 2).astype(float) + 0.5) * self.res + self.lo

    def centers(self, m):
        ys, xs = np.nonzero(m)
        return np.stack([(xs + 0.5) * self.res + self.lo[0], (ys + 0.5) * self.res + self.lo[1]], 1), ys, xs


def close(m, r_m, res=RES):
    k = max(1, int(round(r_m / res)))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


def comps(m, min_area, res=RES):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = [(lab == i).astype(np.uint8) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] * res * res >= min_area]
    out.sort(key=lambda x: -int(x.sum()))
    return out


def mask_polys(m, g, simplify=0.3):
    """mask -> list of (outer_xy, [holes_xy]) for every outer contour."""
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if not cnts:
        return out
    hier = hier[0]
    for i in range(len(cnts)):
        if hier[i][3] >= 0 or cv2.contourArea(cnts[i]) < 4:
            continue
        o = cv2.approxPolyDP(cnts[i], simplify / g.res, True)
        hs = [cv2.approxPolyDP(cnts[j], simplify / g.res, True) for j in range(len(cnts)) if hier[j][3] == i]
        hs = [h for h in hs if len(h) >= 3 and cv2.contourArea(h) * g.res ** 2 > 0.5]
        if len(o) >= 3:
            out.append((g.to_xy(o), [g.to_xy(h) for h in hs]))
    return out


def ground_filter(P, cell=1.0, above=0.20, coarse=6.0, coarse_above=0.8):
    """two-scale geometric ground proxy: within `above` m of the fine-cell 5th percentile AND within
    `coarse_above` m of the coarse-cell 5th percentile (rejects canopy/roof-only fine cells)."""
    m1 = _low_band(P, cell, above)
    m2 = _low_band(P, coarse, coarse_above)
    return m1 & m2


def _low_band(P, cell, above):
    k = np.floor(P[:, :2] / cell).astype(np.int64)
    key = k[:, 0] * 1000003 + k[:, 1]
    order = np.argsort(key); ks = key[order]
    starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    lo = np.empty(len(P))
    z = P[order, 2]
    for a, b in zip(starts, np.r_[starts[1:], len(ks)]):
        lo[order[a:b]] = np.percentile(z[a:b], 5)
    return P[:, 2] <= lo + above


# ----------------------------------------------------------------------------- slab chains
def plane_z(n, d, xy):
    return -(n[0] * xy[:, 0] + n[1] * xy[:, 1] + d) / n[2]


MAX_SLOPE_NZ = 0.99   # slabs may tilt at most ~8 deg (14 % grade); steeper ground is not a road/walk slab


def fit_up_plane(Q, rng, iters=300, thr=0.08):
    """RANSAC restricted to near-horizontal planes, LSQ-refined on inliers."""
    S = Q[:: max(1, len(Q) // 40000)]
    best, bn, bd = None, None, None
    for _ in range(iters):
        t = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(t[1] - t[0], t[2] - t[0]); L = np.linalg.norm(n)
        if L < 1e-9:
            continue
        n /= L
        if n[2] < 0:
            n = -n
        if n[2] < MAX_SLOPE_NZ:
            continue
        d = -n @ t[0]
        m = np.abs(S @ n + d) < thr
        if best is None or m.sum() > best.sum():
            best, bn, bd = m, n, d
    if best is None:     # degenerate: horizontal plane at the median height
        bn, bd = np.array([0., 0., 1.]), -float(np.median(Q[:, 2]))
    else:
        n2, d2 = C.fit_plane_lsq(S[best])
        if n2[2] < 0:
            n2, d2 = -n2, -d2
        if n2[2] >= MAX_SLOPE_NZ:
            bn, bd = n2, d2
    r = np.abs(Q @ bn + bd)
    return bn, bd, float(np.percentile(r, 90))


def fill_small_holes(m, max_area, res=RES):
    """fill interior holes smaller than max_area (occlusion by vehicles/people); returns mask, filled m2."""
    inv = (1 - m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = m.copy(); filled = 0
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        if a * res * res <= max_area:
            out[lab == i] = 1; filled += a
    return out, filled * res * res


def slab_chain(eid, cls, mask, g, Q, provenance, extra=None, rng=None):
    """one entity per connected region; <= MAX_PARTS inclined planar parts (k-means on support points)."""
    from sklearn.cluster import KMeans
    rng = rng or np.random.default_rng(0)
    if len(Q) < 30:
        return None
    best = None
    for k in range(1, MAX_K + 1):
        if k == 1:
            labs = np.zeros(len(Q), int); cent = Q[:, :2].mean(0, keepdims=True)
        else:
            if len(Q) < 30 * k:
                break
            km = KMeans(k, n_init=3, random_state=0).fit(Q[:: max(1, len(Q) // 20000), :2])
            cent = km.cluster_centers_; labs = km.predict(Q[:, :2])
        planes = []
        for j in range(k):
            Qj = Q[labs == j]
            if len(Qj) < 20:
                planes = None; break
            planes.append(fit_up_plane(Qj, rng))
        if planes is None:
            break
        worst = max(p[2] for p in planes)
        best = (k, cent, planes, worst)
        if worst <= FIT_P90:
            break
    k, cent, planes, worst = best
    xy, ys, xs = g.centers(mask)
    owner = np.argmin(((xy[:, None, :] - cent[None]) ** 2).sum(-1), 1)
    parts, pmasks = [], []
    for j in range(k):
        mj = np.zeros_like(mask); mj[ys[owner == j], xs[owner == j]] = 1
        n, d, p90 = planes[j]
        for outer, holes in mask_polys(mj, g):
            pm = np.zeros_like(mask); cv2.fillPoly(pm, [g.px(outer)], 1); pmasks.append(pm)
            Wo = np.c_[outer, plane_z(n, d, outer)]
            o, u, v, w = C.plane_frame(n, d, Wo)
            part = {"type": "extruded_polygon", "plane": {"n": C.r3(n, 5), "d": round(float(d), 4)},
                    "frame": {"origin": C.r3(o), "u": C.r3(u, 5), "v": C.r3(v, 5), "w": C.r3(n, 5)},
                    "outer_uv": C.r3(C.to_uv(Wo, o, u, v), 3),
                    "holes_uv": [C.r3(C.to_uv(np.c_[h, plane_z(n, d, h)], o, u, v), 3) for h in holes],
                    "extrude": "-w", "thickness": None,
                    "render_thickness": {"value": 0.05, "source": "display_default", "note": "render-only, not a measurement"},
                    "slope_deg": round(math.degrees(math.acos(min(1, n[2]))), 2), "fit_p90_m": round(p90, 3)}
            parts.append(part)
    if not parts:
        return None
    # template cap: <= MAX_PARTS parts per entity. If a region needs more, split it into spatially connected
    # groups of adjacent parts (BFS over part adjacency), each its own entity. The cap is never relaxed.
    chunks = [list(range(len(parts)))]
    if len(parts) > MAX_PARTS:
        ker = np.ones((3, 3), np.uint8)
        dil = [cv2.dilate(m_, ker) for m_ in pmasks]
        adj = [[j for j in range(len(parts)) if j != i and (dil[i] & pmasks[j]).any()] for i in range(len(parts))]
        left = set(range(len(parts))); chunks = []
        while left:
            seed = max(left, key=lambda i: int(pmasks[i].sum()))
            grp, queue = [], [seed]
            while queue and len(grp) < MAX_PARTS:
                i = queue.pop(0)
                if i not in left:
                    continue
                left.discard(i); grp.append(i)
                queue += sorted([j for j in adj[i] if j in left], key=lambda j: -int(pmasks[j].sum()))
            chunks.append(grp)
    out = []
    for ci, grp in enumerate(chunks):
        e = {"id": eid if len(chunks) == 1 else f"{eid}_{ci}", "entity_type": "structure", "cls": cls, "motion_type": "static",
             "template": "slab_chain", "geometry": {"type": "slab_chain", "parts": [parts[i] for i in grp]},
             "area_m2": round(float(sum(int(pmasks[i].sum()) for i in grp)) * g.res ** 2, 1), "n_parts": len(grp),
             "provenance": provenance, "missing": {"thickness": "not_observed"},
             "extent": {"scope": "observed_only"}, "presence": "present"}
        if extra:
            e.update(extra)
        if len(chunks) > 1:
            e["split_from"] = {"region": eid, "reason": f"region needed {len(parts)} planar parts > cap {MAX_PARTS}; split into adjacent groups"}
        out.append(e)
    return out


def expand(ents):
    """pseudo extruded_polygon entities for lookups/rendering (slab parts, building side faces, curb strips)."""
    out = []
    for e in ents:
        g = e["geometry"]
        if g["type"] == "slab_chain":
            for k, p in enumerate(g["parts"]):
                out.append({"id": f'{e["id"]}#p{k}', "cls": e["cls"], "geometry": p})
        elif g["type"] == "extruded_polygon":
            out.append(e)
        elif g["type"] in ("footprint_extrusion", "swept_profile"):
            if g["type"] == "footprint_extrusion":
                R = np.array(g["polygon_xy"]); R = np.vstack([R, R[:1]])
                segs = [(a, b, g["z0"], g["z0"] + g["height"]) for a, b in zip(R[:-1], R[1:])]
            else:
                pth = np.array(g["path"])
                hh = g["render_height"]["value"]
                segs = [(a[:2], b[:2], min(a[2], b[2]) - hh, max(a[2], b[2])) for a, b in zip(pth[:-1], pth[1:])]
            for k, (a, b, z0, z1) in enumerate(segs):
                L = np.linalg.norm(b - a)
                if L < 0.05:
                    continue
                t = np.r_[(b - a) / L, 0]; n = np.cross(t, [0, 0, 1.0]); n /= np.linalg.norm(n)
                o = np.r_[a, z0]; d = -n @ o
                out.append({"id": f'{e["id"]}#f{k}', "cls": e["cls"], "geometry": {
                    "type": "extruded_polygon", "plane": {"n": n.tolist(), "d": float(d)},
                    "frame": {"origin": o.tolist(), "u": t.tolist(), "v": [0, 0, 1.0], "w": n.tolist()},
                    "outer_uv": [[0, 0], [L, 0], [L, z1 - z0], [0, z1 - z0]], "holes_uv": []}})
    return out


# ----------------------------------------------------------------------------- render
def render_outdoor(out_dir, d, cams, ents, Pshow, Cshow, title, n_views=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 12), dpi=100)
    ax.scatter(Pshow[:, 0], Pshow[:, 1], s=0.1, c=Cshow / 255.0, alpha=0.4, linewidths=0, rasterized=True)
    for e in ents:
        col = np.array(CLS_COL.get(e["cls"], (0, 0, 0))) / 255.0
        g = e["geometry"]
        if g["type"] == "slab_chain":
            for p in g["parts"]:
                n = np.array(p["plane"]["n"]); o = np.array(p["frame"]["origin"]); u = np.array(p["frame"]["u"]); v = np.array(p["frame"]["v"])
                for k, ring in enumerate([p["outer_uv"]] + p["holes_uv"]):
                    W = C.from_uv(np.array(ring), o, u, v); W = np.vstack([W, W[:1]])
                    ax.plot(W[:, 0], W[:, 1], '-' if k == 0 else ':', color=col, lw=1.4)
                if k == 0:
                    W = C.from_uv(np.array(p["outer_uv"]), o, u, v)
                    ax.fill(W[:, 0], W[:, 1], color=col, alpha=0.18)
        elif g["type"] == "footprint_extrusion":
            R = np.array(g["polygon_xy"]); ax.fill(R[:, 0], R[:, 1], color=col, alpha=0.45); ax.plot(np.r_[R[:, 0], R[0, 0]], np.r_[R[:, 1], R[0, 1]], color=col, lw=1)
        elif g["type"] == "swept_profile":
            Pp = np.array(g["path"]); ax.plot(Pp[:, 0], Pp[:, 1], color=col, lw=2.5)
        elif g["type"] == "extruded_polygon":
            n = np.array(g["plane"]["n"]); o = np.array(g["frame"]["origin"]); u = np.array(g["frame"]["u"]); v = np.array(g["frame"]["v"])
            um = np.array(g["outer_uv"]); vm = 0.5 * (um[:, 1].min() + um[:, 1].max())
            ab = C.from_uv(np.array([[um[:, 0].min(), vm], [um[:, 0].max(), vm]]), o, u, v)
            ax.plot(ab[:, 0], ab[:, 1], color=col, lw=3)
    tr = np.array([np.array(c["c2w"])[:3, 3] for c in cams])
    ax.plot(tr[:, 0], tr[:, 1], 'k--', lw=1)
    hs = [plt.Line2D([], [], color=np.array(v) / 255, lw=4, label=k) for k, v in CLS_COL.items() if any(e["cls"] == k for e in ents)]
    ax.legend(handles=hs, loc="upper right", fontsize=8)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(f"{out_dir}/check_topdown.png"); plt.close(fig)
    # camera views
    pe = expand(ents)
    struct = {"entities": pe}
    for e in pe:
        C.CLS_COL.setdefault(e["cls"], CLS_COL.get(e["cls"], (200, 200, 200)))
    C.CLS_COL.update({k: v for k, v in CLS_COL.items()})
    frames = GROUP["frames"] if GROUP else sorted(glob.glob(f"{d}/frames/*.jpg"))
    tiles = []
    for i in np.linspace(0.05, 0.95, n_views) * (len(cams) - 1):
        i = int(i)
        img = cv2.imread(frames[i])
        K = np.array(cams[i]["K"]); c2w = np.array(cams[i]["c2w"])
        sc = min(1.0, 640 / img.shape[1])
        o = C.render_camera(img, K, c2w, struct, scale=sc, alpha=0.45)
        cv2.putText(o, os.path.basename(frames[i]), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(np.hstack([cv2.resize(img, (o.shape[1], o.shape[0])), o]))
    cv2.imwrite(f"{out_dir}/check_views.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def finish(out_dir, ds, clip, d, meta, cams, ents, sources, absent, notes, qc, Pshow, Cshow, t0, title):
    if GROUP:
        clip = GROUP["name"]
    struct = {"schema": "structure_layer-0.1-pilot_v15", "dataset": ds, "scene": clip,
              "frame": {"up": "+z", "units": "m", "world": meta.get("world") or meta.get("world_frame"),
                        "source_to_scene": np.eye(4).tolist(), "clip_labelpack": f"labels/{ds}/{clip}"},
              "sources": sources,
              "provenance_legend": {"sensor": "measured by lidar / TLS", "dataset_annotation": "human label / official map shipped with the dataset",
                                    "fit": "CPU geometric fit / rule on sensor points", "display_default": "render-only placeholder, never a measurement"},
              "conventions": __doc__.strip(), "entities": ents, "absent": absent, "notes": notes}
    if GROUP:
        struct["frame"]["clip_labelpack"] = None
        struct["frame"]["world"] = (struct["frame"]["world"] or "") + f" — segment frame = world frame of clip {GROUP['clips'][0]}"
        struct["segment"] = {"name": GROUP["name"], "clips": GROUP["clips"],
                             "clip_to_segment": {c: [[1, 0, 0, o[0]], [0, 1, 0, o[1]], [0, 0, 1, o[2]], [0, 0, 0, 1]] for c, o in GROUP["offset"].items()},
                             "note": "X_segment = T @ X_clip (pure translation; clip frames differ by world_origin_offset). Entities were extracted ONCE from the fused sensor points of all clips (dedup by refit, not concatenation)."}
    if ZFIX and ds == "nuscenes":
        struct["frame"]["world"] = (struct["frame"]["world"] or "") + " — z ego-height corrected: see frame.z_correction"
        struct["frame"]["z_correction"] = {
            "why": "nuScenes pins ego z = 0 and its pitch/roll are approximate, so the labelpack clip world is distorted per frame: "
                   "points/boxes/cameras of clip frame f are off by a small frame-dependent height field (0.3-2 m offset on slopes, "
                   "~1-2 % tilt). A static surface cannot match all frames in the clip world; the structure is built in the "
                   "corrected (consistent) frame instead.",
            "rule": "for an observation at clip frame f (box, lidar sweep, camera) at clip coords (x, y, z): "
                    "dz = A + gx*x + gy*y with [A, gx, gy] = dz_per_frame[clip][f];  X_structure = T_clip_to_segment @ (x, y, z + dz). "
                    "Inverse for a slab height under clip-frame point (x, y) at frame f: z_clip = z_structure - dz.",
            "provenance": "fit (from GT LIDAR_TOP sweeps only: pairwise ground-cell height differences, Huber LSQ, per-frame offset + tilt); "
                          "gauge: weak ridge on tilts, zero median dz at the ego positions",
            "dz_per_frame": ZFIX["dz"], "qc": ZFIX["qc"]}
        qc["z_correction"] = ZFIX["qc"]
    qc["n_entities"] = {}
    for e in ents:
        qc["n_entities"][e["cls"]] = qc["n_entities"].get(e["cls"], 0) + 1
    qc["runtime_s"] = round(time.time() - t0, 1)
    struct["qc"] = qc
    os.makedirs(out_dir, exist_ok=True)
    C.jdump(struct, f"{out_dir}/structure.json")
    render_outdoor(out_dir, d, cams, ents, Pshow, Cshow, title)
    print(json.dumps(qc)[:3000], flush=True)


def cov(Pc, ents, cls_list):
    pe = [e for e in expand(ents) if e["cls"] in cls_list]
    if not pe or not len(Pc):
        return None
    L = C.build_lookups(pe)
    r = C.coverage(Pc, pe, L, thr=0.15, dil_cells=10)
    return r


def show_colors(P, lab=None):
    if lab is None or (lab < 0).all():
        z = P[:, 2]; t = np.clip((z - np.percentile(z, 2)) / (np.ptp(np.percentile(z, [2, 98])) + 1e-6), 0, 1)
        return np.stack([60 + 150 * t, 60 + 100 * (1 - t), 200 - 150 * t], 1)
    col = np.full((len(P), 3), 190.0)
    for k, c in {18: (110, 110, 110), 19: (110, 110, 110), 22: (230, 160, 60), 21: (200, 200, 120), 17: (255, 60, 60), 14: (70, 130, 230), 15: (90, 180, 90)}.items():
        col[lab == k] = c
    return col


# ----------------------------------------------------------------------------- nuScenes
def run_nuscenes(clip, out_dir):
    global ZFIX
    t0 = time.time()
    if ZFIX_ON:
        dz, zq = nus_ego_height(clip.split(","))
        ZFIX = {"dz": dz, "qc": zq}
        print("zfix", json.dumps(zq), flush=True)
    d, meta, cams, P, _ = load_clip("nuscenes", clip)
    N = f"{P_ROOT}/data/nuscenes/trainval"
    off = np.array(meta["world_origin_offset"])
    scene = meta["seq"]
    sc = {s["name"]: s for s in json.load(open(f"{N}/v1.0-trainval/scene.json"))}[scene]
    loc = {l["token"]: l for l in json.load(open(f"{N}/v1.0-trainval/log.json"))}[sc["log_token"]]["location"]
    M = json.load(open(f"{N}/maps/expansion/{loc}.json"))
    node = {n["token"]: (n["x"], n["y"]) for n in M["node"]}
    poly = {p["token"]: p for p in M["polygon"]}
    # observed ground (geometric proxy; nuScenes has no lidarseg) and ROI
    gm = ground_filter(P)
    G = P[gm]
    lo, hi = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
    g = XY(lo, hi)
    seen = cv2.dilate(close(g.occ(G), 1.0), np.ones((17, 17), np.uint8))   # observed ground area + 2 m

    def raster(tokens):
        m = np.zeros((g.H, g.W), np.uint8)
        for t in tokens:
            p = poly[t]
            ext = np.array([node[k] for k in p["exterior_node_tokens"]]) - off[:2]
            if (ext.max(0) < lo).any() or (ext.min(0) > hi).any():
                continue
            cv2.fillPoly(m, [g.px(ext)], 1)
            for h in p.get("holes", []):
                hh = np.array([node[k] for k in h["node_tokens"]]) - off[:2]
                cv2.fillPoly(m, [g.px(hh)], 0)
        return m
    drv = raster([t for a in M["drivable_area"] for t in a["polygon_tokens"]])
    walk = raster([a["polygon_token"] for a in M["walkway"]])
    cross = raster([a["polygon_token"] for a in M["ped_crossing"]])
    park = raster([a["polygon_token"] for a in M["carpark_area"]])
    layers = {"road": drv & (1 - park) & (1 - cross), "crosswalk": cross & drv, "parking": park, "sidewalk": walk & (1 - drv)}
    ents, qc, notes = [], {}, []
    rng = np.random.default_rng(0)
    gi = g.ij(G)
    for cls, m in layers.items():
        m = m & seen
        k = 0
        for cm in comps(m, 4.0 if cls != "road" else 20.0):
            cm, filled = fill_small_holes(cm, 50.0)
            sel = cm[gi[1], gi[0]] > 0
            Q = G[sel]
            e = slab_chain(f"{cls}_{k:03d}", cls, cm, g, Q, rng=rng,
                           provenance={"cls": "dataset_annotation", "extent": "dataset_annotation ∩ observed_ground",
                                       "pose": "fit", "z": "fit (lidar ground proxy" + (", ego-height corrected: frame.z_correction)" if ZFIX else ")")},
                           extra={"src_layer": {"road": "drivable_area − carpark − ped_crossing", "crosswalk": "ped_crossing",
                                                "parking": "carpark_area", "sidewalk": "walkway − drivable_area"}[cls],
                                  "z_support_pts": int(len(Q)), "filled_unobserved_m2": round(filled, 1)})
            if e is None:
                notes.append(f"{cls} component {int(cm.sum()*RES*RES)} m2 dropped: < 30 lidar ground points")
                continue
            for e_ in e:
                if cls == "crosswalk":
                    e_["render_hint"] = "ground decal (BLOCKOUT §4), not a raised slab"
            ents += e; k += 1
    for cls in ("road", "sidewalk", "crosswalk", "parking"):
        sel = layers[cls][gi[1], gi[0]] > 0
        qc[f"{cls}_ground_pts"] = cov(G[sel], ents, [cls])
    qc["clip_area_map_coverage"] = {c: round(float((layers[c] & seen).sum()) * RES * RES, 1) for c in layers}
    absent = {"building": "nuScenes map has no building layer and lidar has no semantics -> not produced (would be invented)",
              "curb": "no curb layer; drivable_area/walkway boundary only (not raised)",
              "semantic_points": "no lidarseg in our download; heights come from a geometric ground proxy"}
    finish(out_dir, "nuscenes", clip, d, meta, cams, ents,
           [{"id": "map", "kind": "dataset_annotation", "ref": f"maps/expansion/{loc}.json"},
            {"id": "lidar", "kind": "sensor", "ref": f"labels/nuscenes/{clip}/points/*.npz (LIDAR_TOP)"}],
           absent, notes, qc, P[::4], show_colors(P[::4]), t0,
           f"nuscenes {clip} ({loc}): map layers ∩ observed ground; heights from lidar ground proxy; dashed = ego path")


# ----------------------------------------------------------------------------- Waymo
W_ROAD, W_LANE, W_CURB, W_SIDE, W_WALK, W_BLD = 18, 19, 17, 22, 21, 14


def run_waymo(clip, out_dir):
    # semantic (labelled) road points: no canopy contamination, so allow steep streets up to ~18 deg (32 %);
    # the 8 deg cap is only for the geometric ground proxy used on nuScenes / Oxford
    global MAX_SLOPE_NZ
    MAX_SLOPE_NZ = 0.95
    t0 = time.time()
    d, meta, cams, P, lab = load_clip("waymo", clip)
    off = np.array(meta["world_origin_offset"])
    seg = meta["seq"]
    mpath = f"{P_ROOT}/data/waymo/map_v143/{seg}.map.json"
    mp = json.load(open(mpath)) if os.path.exists(mpath) else None
    L = lab >= 0
    PL, LL = P[L], lab[L]
    lo, hi = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
    g = XY(lo, hi)
    barrier = np.zeros((g.H, g.W), np.uint8)
    n_edges = 0
    if mp is not None:
        for e in mp.get("road_edge", []):
            pts = np.array(e["pts"])[:, :2] - off[:2]
            if len(pts) >= 2 and not ((pts.max(0) < lo).any() or (pts.min(0) > hi).any()):
                cv2.polylines(barrier, [g.px(pts)], False, 1, 1); n_edges += 1
    ents, qc, notes, absent = [], {}, [], {}
    rng = np.random.default_rng(0)
    defs = {"road": [W_ROAD, W_LANE], "sidewalk": [W_SIDE]}
    for cls, ids in defs.items():
        Q = PL[np.isin(LL, ids)]
        if len(Q) < 50:
            absent[cls] = "no labelled points in this clip"
            continue
        m = close(g.occ(Q), 1.0)
        if cls == "road":
            m = m & (1 - barrier)       # do not bridge across official road edges
        gi = g.ij(Q)
        k = 0
        for cm in comps(m, 10.0 if cls == "road" else 3.0):
            cm, filled = fill_small_holes(cm, 50.0)
            sel = cm[gi[1], gi[0]] > 0
            e = slab_chain(f"{cls}_{k:03d}", cls, cm, g, Q[sel], rng=rng,
                           provenance={"cls": "dataset_annotation", "extent": "fit (closure of labelled points" + (", cut at map road_edge)" if cls == "road" else ")"),
                                       "pose": "fit", "z": "fit"},
                           extra={"src_cls_ids": ids, "z_support_pts": int(sel.sum()), "filled_unobserved_m2": round(filled, 1),
                                  "fill_note": "interior holes <= 50 m2 (vehicle/pedestrian occlusion) filled: inferred"})
            if e is not None:
                ents += e; k += 1
        qc[cls] = cov(Q, ents, [cls])
    # crosswalks from the official map (decal), z from the road slab under them
    if mp is not None:
        k = 0
        Qr = PL[np.isin(LL, [W_ROAD, W_LANE])]
        for cw in mp.get("crosswalk", []):
            pg = np.array(cw["poly"])[:, :2] - off[:2]
            if (pg.max(0) < lo).any() or (pg.min(0) > hi).any() or len(pg) < 3:
                continue
            cm = np.zeros((g.H, g.W), np.uint8); cv2.fillPoly(cm, [g.px(pg)], 1)
            gi = g.ij(Qr); sel = cm[gi[1], gi[0]] > 0
            e = slab_chain(f"crosswalk_{k:03d}", "crosswalk", cm, g, Qr[sel], rng=rng,
                           provenance={"cls": "dataset_annotation", "extent": "dataset_annotation (map crosswalk)", "z": "fit"},
                           extra={"render_hint": "ground decal (BLOCKOUT §4), not a raised slab"})
            if e is not None:
                ents += e; k += 1
            else:
                notes.append("map crosswalk without labelled road points under it -> no z, skipped")
    # curbs: elongated clusters of curb points -> swept profile (path at curb top, height above local road)
    Qc = PL[LL == W_CURB]
    if len(Qc) >= 50:
        from sklearn.cluster import DBSCAN
        cl = DBSCAN(eps=0.6, min_samples=8).fit_predict(Qc[:, :2])
        road_parts = [p for e in ents if e["cls"] == "road" for p in e["geometry"]["parts"]]
        k = 0
        for c in sorted(set(cl) - {-1}):
            S = Qc[cl == c]
            if len(S) < 40:
                continue
            m = S[:, :2].mean(0); _, sv, Vt = np.linalg.svd(S[:, :2] - m, full_matrices=False)
            if sv[0] < 3 * max(sv[1], 1e-3) or np.ptp((S[:, :2] - m) @ Vt[0]) < 2.0:
                continue
            t = (S[:, :2] - m) @ Vt[0]
            bins = np.arange(t.min(), t.max() + 1.0, 1.0)
            path = []
            for a, b in zip(bins[:-1], bins[1:]):
                sb = S[(t >= a) & (t < b)]
                if len(sb) >= 3:
                    path.append([*np.median(sb[:, :2], 0), np.percentile(sb[:, 2], 90)])
            if len(path) < 2:
                continue
            path = np.array(path)
            hts = []
            for p in road_parts:
                n = np.array(p["plane"]["n"]); dd = p["plane"]["d"]
                hts.append(path[:, 2] - plane_z(n, dd, path[:, :2]))
            h = None
            if hts:
                hh = np.min(np.abs(np.array(hts)), 0)
                h = float(np.median(hh)) if np.median(hh) < 0.5 else None
            e = {"id": f"curb_{k:03d}", "entity_type": "structure", "cls": "curb", "motion_type": "static",
                 "template": "curb_sweep", "geometry": {"type": "swept_profile", "path": C.r3(path, 3),
                                                        "height": round(h, 3) if h is not None else None, "width": None,
                                                        "render_height": {"value": round(h, 3), "source": "measured"} if h is not None else
                                                        {"value": 0.15, "source": "display_default", "note": "render-only, not a measurement"}},
                 "provenance": {"cls": "dataset_annotation", "path": "fit", "height": "fit" if h is not None else "missing"},
                 "missing": {"width": "not_observed"} | ({} if h is not None else {"height": "no road plane within 0.5 m"}),
                 "extent": {"scope": "observed_only"}, "n_pts": int(len(S)), "presence": "present"}
            ents.append(e); k += 1
        notes.append(f"curb: {len(set(cl) - {-1})} clusters, {k} elongated ones kept as swept profiles (curved/short clusters not handled in pilot)")
    else:
        absent["curb"] = "no labelled curb points"
    # buildings: ONLY the observed facade planes of labelled building points (no footprint extrusion)
    Qb = PL[LL == W_BLD]
    hw = "highway" in json.dumps(meta).lower()
    src_note = ("Waymo lidar_segmentation class 14 'building'; on highways and arterials this class also covers sound walls, "
                "retaining walls and barriers, so an entity here may be a wall/barrier rather than a building facade")
    if len(Qb) >= 100:
        Qb_d, _ = C.voxel_down(Qb, 0.08)
        bents, fnote = facade_planes(Qb_d, cams, rng, "building", "building", min_area=3.0, min_height=1.0,
                                     provenance={"cls": "dataset_annotation", "pose": "fit", "extent": "fit"},
                                     extra={"subtype": "facade_plane", "src_cls": "waymo:14 building", "src_cls_note": src_note})
        ents += bents; notes.append(fnote)
        qc["building"] = cov(Qb, ents, ["building"])
    else:
        absent["building"] = "no labelled building points"
    absent["building_footprint"] = ("not produced: only the lidar-visible facade is observed; extruding a footprint to an "
                                    "observed height would invent depth and roof height (surface-only geometry rule)")
    absent["walkable"] = "Waymo class 21 (walkable, non-sidewalk) not mapped in pilot"
    qc["labelled_frames_pts"] = int(L.sum()); qc["map_road_edges_used"] = n_edges
    finish(out_dir, "waymo", clip, d, meta, cams, ents,
           [{"id": "lidar_seg", "kind": "dataset_annotation", "ref": f"labels/waymo/{clip}/points/*.npz lab (Waymo lidar_segmentation)"},
            {"id": "map", "kind": "dataset_annotation", "ref": "data/waymo/map_v143 (frame 0)"}],
           absent, notes, qc, PL[::2], show_colors(PL[::2], LL[::2]), t0,
           f"waymo {clip}: road/sidewalk/crosswalk slabs, curbs (red), building footprints (blue); points = labelled frames")


def facade_planes(V, cams, rng, cls, prefix, min_area, min_height, provenance, extra, max_planes=60, tile=40.0):
    """sequential RANSAC for vertical planes in V, raster polygons, coplanar-touching pieces merged, then
    keep merged walls >= min_area observed and >= min_height tall. Returns (entities, note).
    Large areas (merged sequences) are processed in 40 m XY tiles (processing unit only); pieces from all tiles
    are merged afterwards, so a facade crossing a tile border is still one entity."""
    pieces = []
    if len(V) and np.ptp(V[:, :2], 0).max() > 1.5 * tile:
        key = np.floor(V[:, :2] / tile).astype(np.int64)
        for kk in np.unique(key, axis=0):
            Vt = V[(key == kk).all(1)]
            if len(Vt) >= 300:
                pieces += _facade_pieces(Vt, cams, rng, max_planes)
    else:
        pieces = _facade_pieces(V, cams, rng, max_planes)
    return _facade_merge(pieces, cls, prefix, min_area, min_height, provenance, extra)


def _facade_pieces(V, cams, rng, max_planes):
    pieces = []
    rest = np.arange(len(V))
    for _ in range(max_planes):
        if len(rest) < 300:
            break
        n, dd, msk = C.ransac_plane(V[rest], thr=0.08, iters=200, rng=rng)
        if msk.sum() < 300:
            break
        if abs(n[2]) > 0.15:
            rest = rest[~msk]; continue
        Q = V[rest[msk]]
        o, u, v, w = C.plane_frame(n, dd, Q)
        cc_ = np.array([np.array(c["c2w"])[:3, 3] for c in cams])
        near = cc_[np.argsort(np.linalg.norm(cc_[:, :2] - Q[:, :2].mean(0), axis=1))[:5]]
        if np.mean((near - o) @ n) < 0:     # face the nearest cameras (merged sequences see both sides)
            n, dd = -n, -dd; o, u, v, w = C.plane_frame(n, dd, Q)
        UV = C.to_uv(Q, o, u, v)
        gg = C.Grid(UV, cell=0.15)
        mm, _ = C.close_fill(gg.occ(UV), close_m=0.45, cell=0.15)
        for cc in C.components(mm, min_area=1.0, cell=0.15):
            outer, holes = C.mask_to_polygons(cc, gg, simplify_m=0.15)
            if outer is not None:
                pieces.append((n, dd, C.from_uv(outer, o, u, v),
                               {"geometry": {"outer_uv": outer.tolist()}}))
        rest = rest[~msk]
    return pieces


def _facade_merge(pieces, cls, prefix, min_area, min_height, provenance, extra):
    groups = merge_facades(pieces)
    out = []
    for grp in groups:
        Wpts = np.vstack([s_[2] for s_ in grp])
        n0 = grp[0][0]
        if len(Wpts) >= 3 and np.linalg.matrix_rank(Wpts - Wpts.mean(0), tol=1e-3) >= 2:
            n, dd = C.fit_plane_lsq(Wpts)
            if n @ n0 < 0:
                n, dd = -n, -dd
            if abs(n[2]) > 0.2:
                n, dd = n0, grp[0][1]
        else:
            n, dd = n0, grp[0][1]
        o, u, v, w = C.plane_frame(n, dd, Wpts)
        gg = C.Grid(C.to_uv(Wpts, o, u, v), cell=0.15)
        mm = np.zeros((gg.H, gg.W), np.uint8)
        for s_ in grp:
            R = C.to_uv(s_[2], o, u, v)
            cv2.fillPoly(mm, [np.round((R - gg.lo) / gg.cell).astype(np.int32).reshape(-1, 1, 2)], 1)
        cc = C.components(mm, min_area=min_area, cell=0.15)
        if not cc:
            continue
        outer, holes = C.mask_to_polygons(cc[0], gg, simplify_m=0.2)
        if outer is None or np.ptp(outer[:, 1]) < min_height:
            continue
        e = C.surface_entity(f"{prefix}_{len(out):03d}", cls, n, dd, o, u, v, outer, holes,
                             provenance=dict(provenance), extra=dict(extra, merged_pieces=len(grp)))
        e["template"] = "facade_plane" if cls != "wall" else "wall_slab"
        e["params"] = C.wall_params(o, u, v, n, outer); e["params"]["thickness"] = None
        e["extent"] = {"scope": "partial" if cls == "building" else "observed_only"}
        out.append(e)
    C.add_render_thickness(out)
    for e in out:
        if cls == "building":
            e["geometry"]["render_thickness"]["value"] = 0.10
    return out, f"{cls} facades: {len(pieces)} RANSAC pieces -> {len(groups)} coplanar groups -> {len(out)} kept (>= {min_area} m2, >= {min_height} m tall)"


def merge_facades(segs, ang=5.0, off=0.20, gap=1.0):
    """union-find over (n, d, corner pts, ent): same orientation, coplanar within 20 cm, polygons within 1 m."""
    par = list(range(len(segs)))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            ni, di, Wi, _ = segs[i]; nj, dj, Wj, _ = segs[j]
            if ni @ nj < math.cos(math.radians(ang)):
                continue
            if np.abs(Wj @ ni + di).max() > off * 2 or abs(np.median(Wj @ ni + di)) > off:
                continue
            # bbox gap in the plane
            lo_i, hi_i = Wi.min(0), Wi.max(0); lo_j, hi_j = Wj.min(0), Wj.max(0)
            if np.any(lo_j > hi_i + gap) or np.any(lo_i > hi_j + gap):
                continue
            par[f(i)] = f(j)
    G = {}
    for i in range(len(segs)):
        G.setdefault(f(i), []).append(segs[i])
    return sorted(G.values(), key=lambda g: -sum(C.ring_area(np.array(s[3]["geometry"]["outer_uv"])) for s in g))


# ----------------------------------------------------------------------------- Oxford
def run_oxford(clip, out_dir):
    t0 = time.time()
    d, meta, cams, P, _ = load_clip("oxspires", clip)
    P, _ = C.voxel_down(P, 0.08)
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.4, max_nn=30))
    N = np.abs(np.asarray(pc.normals))
    gm = ground_filter(P, cell=2.0, above=0.25) & (N[:, 2] > 0.85)
    G = P[gm]
    lo, hi = P[:, :2].min(0) - 2, P[:, :2].max(0) + 2
    g = XY(lo, hi)
    ents, qc, notes = [], {}, []
    rng = np.random.default_rng(0)
    m = close(g.occ(G), 0.5)
    gi = g.ij(G)
    k = 0
    for cm in comps(m, 10.0):
        sel = cm[gi[1], gi[0]] > 0
        e = slab_chain(f"ground_{k:03d}", "ground", cm, g, G[sel], rng=rng,
                       provenance={"cls": "fit", "extent": "fit", "pose": "fit", "z": "fit"},
                       extra={"cls_rule": "upward normal and within 25 cm of local (2 m cell) 5th-percentile height",
                              "uncertainty": "no semantic GT: road / path / lawn are NOT distinguished; low flat objects may be included"})
        if e is not None:
            ents += e; k += 1
    qc["ground"] = cov(G, ents, ["ground"])
    # vertical facades: sequential RANSAC on non-ground near-vertical points
    V = P[(~gm) & (N[:, 2] < 0.2)]
    walls2, fnote = facade_planes(V, cams, rng, "wall", "wall", min_area=6.0, min_height=2.5,
                                  provenance={"cls": "fit", "pose": "fit", "extent": "fit"},
                                  extra={"subtype": "facade_or_freestanding_wall",
                                         "cls_rule": "vertical TLS plane(s) >= 6 m2 observed and >= 2.5 m tall",
                                         "uncertainty": "no semantic GT: may be a building facade, garden wall or large hedge face; building footprints NOT derived"})
    notes.append(fnote)
    ents = ents + walls2
    C.add_render_thickness([e for e in ents if e["cls"] == "wall"])
    qc["vertical_pts_explained_by_walls"] = cov(V, ents, ["wall"])
    absent = {"road/sidewalk/curb": "no semantic GT; only class 'ground' (fit)",
              "building footprint": "not derived in pilot (facade planes only; grouping into buildings would need inference)"}
    finish(out_dir, "oxspires", clip, d, meta, cams, ents,
           [{"id": "tls", "kind": "sensor", "ref": f"labels/oxspires/{clip}/points_static.npz (TLS map subset, 3 cm)"}],
           absent, notes, qc, P[::3], show_colors(P[::3]), t0,
           f"oxspires {clip}: ground (fit, green) and vertical facades (fit, blue); NO semantic GT")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["nuscenes", "waymo", "oxspires"])
    ap.add_argument("--clip", required=True, help="clip, or comma-separated clips of one segment (merge mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", default=None, help="segment name in merge mode")
    ap.add_argument("--no-zfix", action="store_true", help="nuScenes: reproduce output without the ego-height correction (no ego-height correction)")
    a = ap.parse_args()
    GROUP_NAME = a.group
    ZFIX_ON = not a.no_zfix
    {"nuscenes": run_nuscenes, "waymo": run_waymo, "oxspires": run_oxford}[a.ds](a.clip, a.out)
