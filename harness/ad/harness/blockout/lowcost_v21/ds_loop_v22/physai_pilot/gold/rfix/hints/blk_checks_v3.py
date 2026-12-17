

import argparse, json, os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
HERE = f"{PP}/gold/rfix/hints"; CACHE = f"{HERE}/cache"; DIST = f"{HERE}/old_dist_v2.json"
GROUND = ("terrain", "ground", "grass", "soil", "rock face"); ROADS = ("road", "sidewalk", "curb", "crosswalk")
FOOT = ("tree", "palm tree", "vegetation", "leafless tree", "street lamp", "pole", "sign", "traffic light", "lamp", "car", "vehicle", "truck", "bus", "cabinet", "shrub")
TREE = ("tree", "palm tree", "vegetation", "leafless tree"); VOX = 0.5; R1 = 1.0

def polys(sc, cats):
    for o in sc["objects"]:
        if o.get("category") in cats and o.get("poly") and len(o["poly"]) >= 3:
            p = np.array(o["poly"], float)
            if p.ndim == 2 and p.shape[1] == 3: yield o, p

def lidar(key):

    f = f"{CACHE}/{key}.npy"
    if os.path.exists(f): return np.load(f).astype(np.float32) * VOX
    d = f"{PP}/raw/{key}/lidar"; S = []
    if not os.path.isdir(d): return np.zeros((0, 3), np.float32)
    for n in sorted(os.listdir(d))[::4]:
        a = np.load(f"{d}/{n}")["xyz"]
        if len(a): S.append(np.unique(np.round(a / VOX).astype(np.int32), axis=0))
    if not S: return np.zeros((0, 3), np.float32)
    v = np.unique(np.vstack(S), axis=0); v = v[(np.abs(v) < 32000).all(1)].astype(np.int16)
    os.makedirs(CACHE, exist_ok=True); t = f"{f}.{os.getpid()}.npy"; np.save(t, v); os.replace(t, f)
    return v.astype(np.float32) * VOX

def segcache(key):

    f = f"{CACHE}/{key}_seg.npz"
    if os.path.exists(f):
        z = np.load(f); return z["idx"], z["seg"]
    sd = f"{PP}/raw/{key}/seg"; fd = f"{PP}/raw/{key}/frames"
    if not os.path.isdir(sd): return np.zeros(0, int), np.zeros((0, 270, 480), np.uint8)
    idx, S = [], []
    for n in sorted(os.listdir(sd))[::6]:
        i = int(n.split(".")[0]); a = cv2.imread(f"{sd}/{n}", cv2.IMREAD_UNCHANGED); im = cv2.imread(f"{fd}/{i:05d}.jpg")
        if a is None or im is None: continue
        a = a.astype(np.uint8); e = 2 * im[..., 1].astype(np.int16) - im[..., 0] - im[..., 2]; a[(a == 8) & (e < 12)] = 108
        S.append(cv2.resize(a, (480, 270), interpolation=cv2.INTER_NEAREST)); idx.append(i)
    idx, S = np.array(idx), np.stack(S) if S else np.zeros((0, 270, 480), np.uint8)
    os.makedirs(CACHE, exist_ok=True); t = f"{f}.{os.getpid()}.npz"; np.savez(t, idx=idx, seg=S); os.replace(t, f)
    return idx, S

def photo_crowns(sc, Cr, seg):

    idx, S = seg; n = len(Cr); out = np.full((n, 3), np.nan)
    if not len(idx): return out
    sx = 480 / float(sc["width"]); sy = 270 / float(sc["width"]) * 1920 / 1080
    Fr = [(np.array(sc["frames"][i]["c2w"], float), np.array(sc["frames"][i]["K"], float), j) for j, i in enumerate(idx) if i < len(sc["frames"])]
    for c in range(n):
        ct = Cr[c]["c"]; w = Cr[c]["w"]; h = Cr[c]["h"]; rows = []
        for T, K, j in Fr:
            p = T[:3, :3].T @ (ct - T[:3, 3])
            if not 6 <= p[2] <= 35: continue
            u = (K[0, 0] * p[0] / p[2] + K[0, 2]) * sx; v = (K[1, 1] * p[1] / p[2] + K[1, 2]) * sx; rx = K[0, 0] * sx * w / 2 / p[2]; ry = K[1, 1] * sx * h / 2 / p[2]
            if u - rx < 0 or u + rx >= 480 or v + ry >= 270 or v - ry < 0 or rx < 4: continue
            x0, x1, y0, y1 = int(u - rx), int(u + rx) + 1, int(v - ry), int(v + ry) + 1; Y, X = np.mgrid[y0:y1, x0:x1]; m = ((X - u) / rx) ** 2 + ((Y - v) / ry) ** 2 <= 1
            q = S[j, y0:y1, x0:x1][m]
            if len(q): rows.append((float((q == 10).mean()), float(((q == 8) | (q == 108)).mean()), float((q == 108).sum() / max(((q == 8) | (q == 108)).sum(), 1))))
        if rows: out[c] = np.median(np.array(rows), axis=0)
    return out

def cam_xyz(sc):
    return np.array([np.array(f["c2w"])[:3, 3] for f in sc["frames"]])

def box_of(o):
    b = o.get("boxes") or []
    return b[0] if b and o.get("kind") != "dynamic" else None

def box_foot(b):
    c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b.get("R", np.eye(3)), float)
    q = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * s[:2] / 2
    return c[:2] + q @ R[:2, :2].T

class G1:
    def __init__(self, xy, res=R1):
        self.res = res; self.o = xy.min(0) - 6; s = np.ceil((xy.max(0) + 6 - self.o) / res).astype(int) + 1; self.h, self.w = int(s[1]), int(s[0])

    def px(self, xy): return np.round((np.asarray(xy) - self.o) / self.res).astype(np.int32)

    def xy(self, ij): return np.asarray(ij, float) * self.res + self.o

    def inb(self, ij): return (ij[..., 0] >= 0) & (ij[..., 1] >= 0) & (ij[..., 0] < self.w) & (ij[..., 1] < self.h)

    def mask(self, P):
        m = np.zeros((self.h, self.w), np.uint8)
        for p in P: cv2.fillPoly(m, [self.px(p[:, :2] if p.shape[1] == 3 else p)], 1)
        return m

def comps(m, g, topn=6, minarea=0):
    n, L, st, c = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); out = []
    for i in range(1, n):
        a = st[i, 4] * g.res ** 2
        if a >= minarea: out.append(dict(area_m2=round(float(a), 1), at=[round(float(x), 1) for x in g.xy(c[i])]))
    out.sort(key=lambda e: -e["area_m2"]); return out[:topn], len(out), float(sum(e["area_m2"] for e in out))

def outline(sc, V, cams):
    Gr = [p for _, p in polys(sc, GROUND + ROADS)]
    if not Gr: return dict(conv=0.0, hull_gap_m2=0, perim_ratio=0.0, jag=0.0, spikes=0, spike_share=0.0, islands=0, island_share=0.0, band_p50=0.0, lidar_uncovered=1.0, lidar_cells=0, float_n=0, float_share=0.0, float_bld=0, items_spike=[], items_gap=[], items_float=[], items_notch=[], items_island=[], _g=None, _m=None)
    allp = np.vstack([p[:, :2] for p in Gr] + [cams[:, :2]]); g = G1(allp); m = g.mask(Gr)
    n, L, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); big = 1 + int(np.argmax(st[1:, 4])) if n > 1 else 0
    main = (L == big).astype(np.uint8); cs, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)
    fill = np.zeros_like(main); cv2.drawContours(fill, [c], -1, 1, -1); h = cv2.convexHull(c); hm = np.zeros_like(main); cv2.fillPoly(hm, [h], 1)
    ha = float(hm.sum()); fa = float(fill.sum()); conv = fa / max(ha, 1); per = cv2.arcLength(c, True); hper = cv2.arcLength(h, True)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sm = cv2.morphologyEx(cv2.morphologyEx(fill, cv2.MORPH_OPEN, k(3)), cv2.MORPH_CLOSE, k(3)); csm, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    psm = sum(cv2.arcLength(x, True) for x in csm) or 1.0
    op = cv2.morphologyEx(fill, cv2.MORPH_OPEN, k(6)); res = (fill > 0) & (op == 0)
    dt = cv2.distanceTransform((op == 0).astype(np.uint8), cv2.DIST_L2, 3) if op.any() else np.full(fill.shape, 0, np.float32)
    n2, L2, st2, _ = cv2.connectedComponentsWithStats(res.astype(np.uint8), connectivity=8); spk = []; spk_area = 0.0
    for i in range(1, n2):
        a = float(st2[i, 4])
        if a < 40: continue
        ys, xs = np.nonzero(L2 == i); j = int(np.argmax(dt[ys, xs])); ln = float(dt[ys[j], xs[j]])
        if ln < 8: continue
        spk_area += a; spk.append(dict(tip=[round(float(v), 1) for v in g.xy([xs[j], ys[j]])], length_m=round(ln, 1), area_m2=round(a)))
    spk.sort(key=lambda e: -e["length_m"])
    notch = (hm > 0) & (fill == 0); notch_items, _, _ = comps(notch, g, 6, 200)
    other = (m > 0) & (L != big); isl_items, isl_n, isl_a = comps(other, g, 6, 25)

    dti = cv2.distanceTransform(fill, cv2.DIST_L2, 3); q = g.px(cams[:, :2]); ok = g.inb(q)
    band = float(np.median(dti[q[ok, 1], q[ok, 0]])) if ok.any() else 0.0

    unc = 0.0; ncell = 0; gap_items = []
    if len(V):
        tr = cKDTree(cams[:, :2]); _, ic = tr.query(V[:, :2], k=1); dz = V[:, 2] - cams[ic, 2]; low = (dz > -9) & (dz < 0.5)
        ij = g.px(V[low, :2]); ij = ij[g.inb(ij)]; seen = np.zeros_like(m); seen[ij[:, 1], ij[:, 0]] = 1
        seen = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, k(1)); md = cv2.dilate(m, k(2)); ncell = int(seen.sum()); u = (seen > 0) & (md == 0); unc = float(u.sum()) / max(ncell, 1)
        gap_items, _, _ = comps(u, g, 6, 30)

    md1 = cv2.dilate(m, k(1)); floats = []; nf = 0; fbld = 0; Nb = 0
    for o in sc["objects"]:
        cat = o.get("category")
        if cat == "building":
            P = None
            if o.get("poly") and len(o["poly"]) >= 3: P = np.array(o["poly"], float)[:, :2]
            elif box_of(o): P = box_foot(box_of(o))
            if P is None: continue
            f = g.mask([P]); ring = cv2.dilate(f, k(4)) - f; rs = int(ring.sum())
            if not rs: continue
            Nb += 1; cov = float(((ring > 0) & (md1 > 0)).sum()) / rs
            if cov < 0.25:
                fbld += 1; ct = P.mean(0); floats.append(dict(id=o["id"], cat="building", ground_around=round(cov, 2), at=[round(float(ct[0]), 1), round(float(ct[1]), 1)]))
        elif cat in FOOT and box_of(o):
            ct = np.array(box_of(o)["center"], float)[:2]; ij = g.px(ct)
            if not g.inb(ij): continue
            nf += 1
            if not md1[ij[1], ij[0]]: floats.append(dict(id=o["id"], cat=cat, ground_around=0.0, at=[round(float(ct[0]), 1), round(float(ct[1]), 1)]))
    nfl = len(floats) - fbld; floats.sort(key=lambda e: (e["cat"] != "building", e["at"]))
    return dict(conv=round(conv, 3), hull_gap_m2=round(ha - fa), perim_ratio=round(per / max(hper, 1), 3), jag=round(per / psm, 3), spikes=len(spk), spike_share=round(spk_area / max(fa, 1), 3), islands=isl_n, island_share=round(isl_a / max(fa + isl_a, 1), 3), band_p50=round(band, 1), lidar_uncovered=round(unc, 3), lidar_cells=ncell,
                float_n=nfl, float_share=round(nfl / max(nf, 1), 3), float_bld=fbld, items_spike=spk[:6], items_gap=gap_items, items_float=floats[:8], items_notch=notch_items, items_island=isl_items, _g=g, _m=m)

def crowns(sc, V, cams, seg=None):

    Cr = []
    for o in sc["objects"]:
        if o.get("category") not in TREE: continue
        for p in o.get("parts") or []:
            if p.get("shape") in ("ell", "cone"):
                a, b, c = p["size"]; ct = np.array(p["center"], float); Cr.append(dict(id=o["id"], shape=p["shape"], w=float(max(a, b)), h=float(c), c=ct))
    E = dict(n=0, ratio_p50=0.0, ratio_p90=0.0, big_share=0.0, unmeasured=0.0, w_p90=0.0, w_max=0.0, near_big=0, ang_max=0.0, low_base=0.0, hw_p90=0.0, tall_share=0.0, flat_share=0.0, sphere_share=0.0, taper_share=0.0, cone_share=0.0, w_cv=0.0, canopy_share=0.0, near_big_share=0.0, photo_seen=0, photo_sky_p90=0.0, photo_sky_share=0.0, photo_lowveg_share=0.0, photo_nongreen=0.0, fill_p50=0.0, items_big=[], items_near=[], items_taper=[], items_photo=[])
    if not Cr: return E
    gv = np.vstack([p for _, p in polys(sc, GROUND + ROADS)]) if any(True for _ in polys(sc, GROUND + ROADS)) else np.zeros((1, 3))
    tg = cKDTree(gv[:, :2]); C = np.array([x["c"] for x in Cr]); _, ig = tg.query(C[:, :2]); gz = gv[ig, 2]
    W = np.array([x["w"] for x in Cr]); H = np.array([x["h"] for x in Cr]); Rr = W / 2; base = C[:, 2] - H / 2; rel = base - gz
    n = len(Cr); Vn = V[:, :] if len(V) else np.zeros((0, 3), np.float32); ratio = np.full(n, np.nan); taper = np.full(n, np.nan)
    if len(Vn):
        lim = (Vn[:, 0] > C[:, 0].min() - W.max() * 1.5) & (Vn[:, 0] < C[:, 0].max() + W.max() * 1.5) & (Vn[:, 1] > C[:, 1].min() - W.max() * 1.5) & (Vn[:, 1] < C[:, 1].max() + W.max() * 1.5)
        Vn = Vn[lim]; tv = cKDTree(Vn[:, :2]); best = np.full(len(Vn), 1e9, np.float32); owner = np.full(len(Vn), -1, np.int32)
        for i in range(n):
            idx = np.array(tv.query_ball_point(C[i, :2], 1.4 * max(Rr[i], 0.5)), dtype=np.int64)
            if not len(idx): continue
            z = Vn[idx, 2]; k = (z > max(base[i] - 0.5, gz[i] + 0.8)) & (z < C[i, 2] + H[i] / 2 + 1.0); idx = idx[k]
            d = np.hypot(*(Vn[idx, :2] - C[i, :2]).T) / max(Rr[i], 0.5); u = d < best[idx]; best[idx[u]] = d[u]; owner[idx[u]] = i
        o2 = np.argsort(owner, kind="stable"); own = owner[o2]; st = np.searchsorted(own, np.arange(n)); en = np.searchsorted(own, np.arange(n), side="right")
        for i in range(n):
            pi = o2[st[i]:en[i]]
            if len(pi) < 20: continue
            d = np.hypot(*(Vn[pi, :2] - C[i, :2]).T); ratio[i] = Rr[i] / max(np.percentile(d, 85), 0.3)
            if len(pi) >= 60 and Cr[i]["shape"] == "ell":
                z = Vn[pi, 2]; z0, z1 = np.percentile(z, [5, 95])
                if z1 - z0 > 2.0:
                    ctr = Vn[pi, :2].mean(0); dd = np.hypot(*(Vn[pi, :2] - ctr).T); t = z > z0 + 0.67 * (z1 - z0); b = z < z0 + 0.33 * (z1 - z0)
                    if t.sum() >= 8 and b.sum() >= 8: taper[i] = np.percentile(dd[t], 80) / max(np.percentile(dd[b], 80), 0.2)
    Ph = photo_crowns(sc, Cr, seg) if seg is not None else np.full((n, 3), np.nan); seen = np.isfinite(Ph[:, 0])
    tc = cKDTree(cams[:, :2]); dc, _ = tc.query(C[:, :2]); surf = np.maximum(dc - Rr, 1.0); ang = W / surf
    ms = np.isfinite(ratio); ar = W / np.maximum(H, 1e-3); hw = H / np.maximum(W, 1e-3); isell = np.array([x["shape"] == "ell" for x in Cr])
    Big = np.where(ms & (ratio > 1.4))[0]; Big = Big[np.argsort(-W[Big])][:6]; Near = np.argsort(-ang)[:6]; Tp = np.where(np.nan_to_num(taper, nan=9) < 0.55)[0][:6]
    rec = lambda i, **kw: dict(id=Cr[i]["id"], w=round(float(W[i]), 1), h=round(float(H[i]), 1), at=[round(float(C[i, 0]), 1), round(float(C[i, 1]), 1)], **kw)
    gnd = sum(cv2.contourArea(p[:, :2].astype(np.float32)) for _, p in polys(sc, GROUND + ROADS))
    return dict(n=n, ratio_p50=round(float(np.median(ratio[ms])), 2) if ms.any() else 0.0, ratio_p90=round(float(np.percentile(ratio[ms], 90)), 2) if ms.any() else 0.0, big_share=round(float((ratio[ms] > 1.4).mean()), 3) if ms.any() else 0.0,
                unmeasured=round(float((~ms & (dc < 40)).sum() / max((dc < 40).sum(), 1)), 3), w_p90=round(float(np.percentile(W, 90)), 1), w_max=round(float(W.max()), 1), near_big=int(((dc - Rr < 15) & (W > 9)).sum()), ang_max=round(float(ang.max()), 2), low_base=round(float(((rel < 1.0) & (W > 4)).mean()), 3),
                hw_p90=round(float(np.percentile(hw, 90)), 2), tall_share=round(float((hw > 2).mean()), 3), flat_share=round(float((ar > 2).mean()), 3), sphere_share=round(float((np.abs(hw - 1) < 0.2).mean()), 3), taper_share=round(float((np.nan_to_num(taper, nan=9) < 0.55).sum() / max(np.isfinite(taper).sum(), 1)), 3), cone_share=round(float((~isell).mean()), 3),
                w_cv=round(float(W.std() / max(W.mean(), 1e-3)), 3), canopy_share=round(float((np.pi * Rr ** 2).sum() / max(gnd, 1)), 3),
                near_big_share=round(float(((dc - Rr < 15) & (W > 9)).sum() / max((dc - Rr < 15).sum(), 1)), 3), photo_seen=int(seen.sum()), photo_sky_p90=round(float(np.percentile(Ph[seen, 0], 90)), 3) if seen.any() else 0.0, photo_sky_share=round(float((Ph[seen, 0] > 0.25).mean()), 3) if seen.any() else 0.0, photo_lowveg_share=round(float((Ph[seen, 1] < 0.5).mean()), 3) if seen.any() else 0.0, photo_nongreen=round(float(np.median(Ph[seen, 2])), 3) if seen.any() else 0.0,
                items_photo=[rec(int(i), photo_sky=round(float(Ph[i, 0]), 2), photo_vegetation=round(float(Ph[i, 1]), 2)) for i in (np.where(seen)[0][np.argsort(Ph[seen, 1] - Ph[seen, 0])][:6] if seen.any() else [])],
                items_big=[rec(int(i), crown_over_points=round(float(ratio[i]), 2)) for i in Big], items_near=[rec(int(i), width_over_distance=round(float(ang[i]), 2), base_above_ground=round(float(rel[i]), 1)) for i in Near], items_taper=[rec(int(i), top_over_bottom_radius=round(float(taper[i]), 2)) for i in Tp])

def stations(cams, step=10.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cams[:, :2], axis=0), axis=1))]; out = []
    for d in np.arange(0, s[-1], step):
        i = int(np.searchsorted(s, d)); i = min(i, len(cams) - 1); a = max(i - 5, 0); b = min(i + 5, len(cams) - 1); t = cams[b, :2] - cams[a, :2]; n = np.linalg.norm(t)
        if n < 1e-3: continue
        out.append((cams[i], t / n, i))
    return out

def sample_tri(a, b, c, step=0.5):
    n = max(int(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step), 1)
    u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n); k = u + v <= 1
    return a + u[k, None] * (b - a) + v[k, None] * (c - a)

def solid_pts(sc, box, cats=("wall", "ceiling", "rock face", "terrain", "ground", "building", "canopy", "bridge", "overpass", "tunnel")):

    S = []; x0, y0, x1, y1 = box
    for o in sc["objects"]:
        if o.get("category") not in cats and "tunnel" not in o.get("id", ""): continue
        if o.get("poly") and len(o["poly"]) >= 3:
            p = np.array(o["poly"], float)
            if p.ndim != 2 or p.shape[1] != 3 or p[:, 0].max() < x0 or p[:, 0].min() > x1 or p[:, 1].max() < y0 or p[:, 1].min() > y1: continue
            for i in range(1, len(p) - 1): S.append(sample_tri(p[0], p[i], p[i + 1]))
            h = o.get("height")
            if h and o.get("category") in ("building",):
                q = p.copy(); q[:, 2] += float(h)
                for i in range(1, len(q) - 1): S.append(sample_tri(q[0], q[i], q[i + 1]))
        for b in o.get("parts") or []:
            c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b.get("R", np.eye(3)), float)
            if c[0] + s.max() < x0 or c[0] - s.max() > x1 or c[1] + s.max() < y0 or c[1] - s.max() > y1: continue
            u = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], float) * s[:2] / 2
            for sg in (-1, 1):
                q = c + np.c_[u, np.full(4, sg * s[2] / 2)] @ R.T; S.append(sample_tri(q[0], q[1], q[2])); S.append(sample_tri(q[0], q[2], q[3]))
    return np.vstack(S) if S else np.zeros((0, 3))

def roof_profile(P, st, half=14, along=2.0):

    c, t = st[:2]; n = np.array([-t[1], t[0]]); d = P[:, :2] - c[:2]; a = d @ t; l = d @ n; z = P[:, 2] - c[2]; k = (np.abs(a) < along) & (np.abs(l) < half) & (z > 1.0) & (z < 25); out = np.full(2 * half + 1, np.nan)
    if not k.any(): return out
    b = np.round(l[k]).astype(int) + half; zz = z[k]
    for i in np.unique(b): out[i] = zz[b == i].min()
    return out

def span(pr, half=14):

    c = half; x = np.isfinite(pr)
    if not x[c - 2:c + 3].any(): return None
    i = c - 2 + int(np.argmax(x[c - 2:c + 3])); lo = hi = i
    while lo > 0 and (x[lo - 1] or (lo > 1 and x[lo - 2])): lo -= 1
    while hi < 2 * half and (x[hi + 1] or (hi < 2 * half - 1 and x[hi + 2])): hi += 1
    return lo, hi

def section(pr, half=14):

    s = span(pr, half)
    if s is None or s[1] - s[0] < 5: return None
    z = pr[s[0]:s[1] + 1]; f = np.isfinite(z); top = float(np.nanmax(z)); w = s[1] - s[0] + 1; up = z[f & (z > 2.0)]
    if len(up) < 4: return None
    return dict(w=w, top=top, flat=float((np.abs(up - top) < 0.5).mean()), low=float(np.nanmin(z)), mid=(s[0] + s[1]) / 2 - half)

def open_sky(sts, seg):

    if seg is None or not len(seg[0]): return False
    idx, S = seg; J = np.unique([int(np.argmin(np.abs(idx - s[2]))) for s in sts]); return bool(np.median((S[J][:, :135] == 10).mean((1, 2))) > 0.05)

def tunnel(sc, V, cams, seg=None):
    E = dict(n_st=0, runs=[], has=0)
    if not len(V): return E
    st = stations(cams); nv = cKDTree(V[:, :2]); roofed = []; PR = []
    for s in st:
        idx = np.array(nv.query_ball_point(s[0][:2], 20), dtype=np.int64); pr = roof_profile(V[idx], s) if len(idx) else np.full(29, np.nan); PR.append(pr); e = section(pr)
        roofed.append(bool(e and 6 <= e["w"] <= 26 and 3.5 <= e["top"] <= 11 and e["low"] < 3.0))
    roofed = np.array(roofed, bool); runs = []; i = 0
    while i < len(roofed):
        if roofed[i]:
            j = i
            while j + 1 < len(roofed) and (roofed[j + 1] or (j + 2 < len(roofed) and roofed[j + 2])): j += 1
            if j - i >= 4 and not open_sky(st[i:j + 1], seg): runs.append((i, j))
            i = j + 1
        else: i += 1
    E["n_st"] = int(roofed.sum()); E["has"] = int(bool(runs))
    if not runs: return E
    a = np.array([s[0][:2] for s in st]); pad = 30; S = solid_pts(sc, (a[:, 0].min() - pad, a[:, 1].min() - pad, a[:, 0].max() + pad, a[:, 1].max() + pad)); ns = cKDTree(S[:, :2]) if len(S) else None
    for i, j in runs:
        L, Sc, Mis, Miss = [], [], [], []
        for q in range(i, j + 1):
            spr = roof_profile(S[np.array(ns.query_ball_point(st[q][0][:2], 20), dtype=np.int64)], st[q]) if ns is not None else np.full(29, np.nan); x = section(PR[q]); y = section(spr)
            if x: L.append(x)
            if y: Sc.append(y)
            sp = span(PR[q])
            if sp:
                k = np.zeros(29, bool); k[sp[0]:sp[1] + 1] = True; k &= np.isfinite(PR[q]); Miss.append(float((~np.isfinite(spr[k])).mean()) if k.any() else 1.0); k &= np.isfinite(spr)
                if k.sum() >= 4: Mis.append(float(np.abs(PR[q][k] - spr[k]).mean()))
        md = lambda A, n: round(float(np.median([e[n] for e in A])), 2) if A else None
        rec = dict(start=[round(float(v), 1) for v in st[i][0][:2]], end=[round(float(v), 1) for v in st[j][0][:2]], length_m=(j - i) * 10, lidar_w=md(L, "w"), scene_w=md(Sc, "w"), lidar_top=md(L, "top"), scene_top=md(Sc, "top"), lidar_flat=md(L, "flat"), scene_flat=md(Sc, "flat"), roof_gap_m=round(float(np.median(Mis)), 2) if Mis else None, roof_missing=round(float(np.median(Miss)), 2) if Miss else None, portals=[])
        Sg = solid_pts(sc, (a[:, 0].min() - pad, a[:, 1].min() - pad, a[:, 0].max() + pad, a[:, 1].max() + pad), cats=GROUND + ("building",)); cov = []
        for q in range(i, j + 1):
            c, t = st[q][:2]; d = Sg[:, :2] - c[:2] if len(Sg) else np.zeros((0, 2)); nn = np.array([-t[1], t[0]]); a3 = d @ t; l3 = d @ nn; k = (np.abs(a3) < 6) & (np.abs(l3) > 8) & (np.abs(l3) < 24) & (Sg[:, 2] - c[2] > 3) if len(Sg) else np.zeros(0, bool); cov.append(len(np.unique(np.round(l3[k] / 2))) / 16)
        rec["scene_ground_beside"] = round(float(np.mean(cov)), 2)
        for q, tag in ((i, "entry"), (j, "exit")):
            if q <= 1 or q >= len(st) - 2: rec["portals"].append(dict(end=tag, at=None, note="clip starts or ends inside")); continue
            c, t = st[q][:2]; out = -t if tag == "entry" else t; p0 = c[:2]; nn = np.array([-t[1], t[0]])
            def embed(P):
                if not len(P): return 0.0
                d = P[:, :2] - p0; a2 = d @ out; l2 = d @ nn; z = P[:, 2] - c[2]; k = (a2 > -16) & (a2 < 8) & (np.abs(l2) > 7) & (np.abs(l2) < 23) & (z > 4); return round(float(len(np.unique(np.round(l2[k] / 2)))) / 16, 2)
            idx = np.array(nv.query_ball_point(p0, 34), dtype=np.int64); rec["portals"].append(dict(end=tag, at=[round(float(v), 1) for v in p0], lidar_mass_beside=embed(V[idx]) if len(idx) else 0.0, scene_mass_beside=embed(S)))
        E["runs"].append(rec)
    return E

def ground_bits(sc, g):

    E = dict(mark_off=0, mark_off_m=0.0, road_bits=0, ground_bits=0, thin=0, items_mark=[], items_bits=[])
    if g is None: return E
    road = [p for _, p in polys(sc, ROADS)]; g5 = G1(g.xy([[0, 0], [g.w, g.h]]), 0.5); rm = g5.mask(road); rd = cv2.dilate(rm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))); off = []
    for o, p in polys(sc, ("marking", "crosswalk", "lane line", "road marking")):
        ct = g5.px(p[:, :2]); ok = g5.inb(ct)
        if not ok.any(): continue
        fr = rd[ct[ok, 1], ct[ok, 0]].mean()
        if fr < 0.5:
            ln = float(np.linalg.norm(p[:, :2].max(0) - p[:, :2].min(0))); off.append(dict(id=o["id"], length_m=round(ln, 1), at=[round(float(v), 1) for v in p[:, :2].mean(0)]))
    off.sort(key=lambda e: -e["length_m"]); E["mark_off"] = len(off); E["mark_off_m"] = round(sum(e["length_m"] for e in off), 1); E["items_mark"] = off[:6]
    out = []
    for nm, cats, key in (("road", ROADS, "road_bits"), ("ground", GROUND, "ground_bits")):
        P = [p for _, p in polys(sc, cats)]
        if not P: continue
        m = g5.mask(P); n, L, st, c = cv2.connectedComponentsWithStats(m, connectivity=8); ct = 0
        if n <= 1: continue
        big = st[1:, 4].max()
        for i in range(1, n):
            a = st[i, 4] * .25
            if a < 30 and st[i, 4] < big:
                ct += 1; out.append(dict(layer=nm, area_m2=round(float(a), 1), at=[round(float(v), 1) for v in g5.xy(c[i])]))
        E[key] = ct
    all_g = g5.mask([p for _, p in polys(sc, GROUND + ROADS)]); out.sort(key=lambda e: e["area_m2"])
    E["items_bits"] = [e for e in out if all_g[tuple(np.clip(g5.px(e["at"])[::-1], 0, [g5.h - 1, g5.w - 1]))]][:6]
    return E

def slivers(sc):

    R = []
    for o, p in polys(sc, GROUND + ROADS):
        for i in range(1, len(p) - 1):
            a, b, c = p[0], p[i], p[i + 1]; n = np.cross(b - a, c - a); ar = np.linalg.norm(n) / 2
            if ar < 0.05: continue
            sl = np.degrees(np.arccos(min(1, abs(n[2]) / (2 * ar))))
            if sl < 55: continue
            L = max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c))
            if L >= 2.0: R.append(dict(id=o["id"], length_m=round(float(L), 1), area_m2=round(float(ar), 1), slope_deg=round(float(sl)), at=[round(float(v), 1) for v in ((a + b + c) / 3)[:2]]))
    R.sort(key=lambda e: -e["length_m"]); return dict(sliver_n=len(R), sliver_m=round(sum(e["length_m"] for e in R), 1), items_sliver=R[:6])

def thin_solids(sc, V, g):

    E = dict(thin_n=0, thin_m=0.0, thin_unsup=0, items_thin=[])
    if g is None: return E
    rm = g.mask([p for _, p in polys(sc, ROADS)]); rd = cv2.dilate(rm, np.ones((3, 3), np.uint8)); tv = cKDTree(V[:, :2]) if len(V) else None; R = []
    for o in sc["objects"]:
        if o.get("category") not in ("wall", "fence", "barrier", "railing", "canopy", "building", "guardrail") or "tunnel" in o.get("id", ""): continue
        pts = []
        if o.get("poly") and len(o["poly"]) >= 3:
            p = np.array(o["poly"], float); pts = [(p[:, :2], float(p[:, 2].min()), float(p[:, 2].max()) + float(o.get("height") or 0))]
        else:
            for b in o.get("parts") or []:
                if b.get("shape") == "box":
                    c = np.array(b["center"], float); pts.append((box_foot(b), float(c[2] - b["size"][2] / 2), float(c[2] + b["size"][2] / 2)))
        for P, z0, z1 in pts:
            (cx, cy), (a, b), _ = cv2.minAreaRect(P.astype(np.float32)); L, W = max(a, b), min(a, b)
            if L < 5 or W > 1.2 or L / max(W, 0.05) < 5: continue
            ij = g.px([cx, cy])
            if not g.inb(ij) or rd[ij[1], ij[0]]: continue
            sup = None
            if tv is not None:
                idx = np.array(tv.query_ball_point([cx, cy], L / 2 + 1), dtype=np.int64)
                if len(idx):
                    q = V[idx]; k = (q[:, 2] > z0 - 0.5) & (q[:, 2] < z1 + 0.5); d = cv2.pointPolygonTest; hit = sum(1 for x in q[k, :2] if d(P.astype(np.float32), (float(x[0]), float(x[1])), True) > -1.0); sup = round(hit / max(L, 1), 2)
                else: sup = 0.0
            R.append(dict(id=o["id"], cat=o["category"], length_m=round(L, 1), width_m=round(W, 2), lidar_per_m=sup, at=[round(float(cx), 1), round(float(cy), 1)]))
    R.sort(key=lambda e: (e["lidar_per_m"] if e["lidar_per_m"] is not None else 0, -e["length_m"]))
    return dict(thin_n=len(R), thin_m=round(sum(e["length_m"] for e in R), 1), thin_unsup=sum(1 for e in R if (e["lidar_per_m"] or 0) < 1.0), items_thin=R[:6])

def road_side(sc, g, start=None):

    E = dict(on_road=0, items_on=[])
    if g is None: return E
    g5 = G1(g.xy([[0, 0], [g.w, g.h]]), 0.5); r = g5.mask([p for _, p in polys(sc, ("road",))]) > 0; L = []
    for o in sc["objects"]:
        if o.get("category") in ("tree", "palm tree", "vegetation", "leafless tree", "street lamp", "pole", "sign", "traffic light", "lamp") and box_of(o) and "tunnel" not in o.get("id", ""):
            c = np.array(box_of(o)["center"], float)[:2]; ij = g5.px(c)
            if g5.inb(ij) and r[ij[1], ij[0]]: L.append(dict(id=o["id"], cat=o["category"], at=[round(float(v), 1) for v in c]))
    E["on_road"] = len(L); E["items_on"] = L[:8]
    if start:
        a = json.load(open(start)); r0 = g5.mask([p for _, p in polys(a, ("road",))]) > 0; s0 = g5.mask([p for _, p in polys(a, ("sidewalk",))]) > 0; n = r & ~r0; c, _, tot = comps(n, g5, 6, 25)
        E.update(road_gain_m2=round(tot), road_gain_on_sidewalk_m2=round(float((n & s0).sum()) * .25), items_gain=c)
    return E

def edge3(sc, V, g):

    Gr = [p for _, p in polys(sc, GROUND + ROADS)]
    if not Gr: return dict(far_m2=0, longest=0, verts=0, items=[])
    m = g.mask(Gr); H, W = m.shape; ij = g.px(V[:, :2]); ok = g.inb(ij); ij = ij[ok]; z = V[ok, 2]; lo = np.full((H // 4 + 1, W // 4 + 1), 1e9); np.minimum.at(lo, (ij[:, 1] // 4, ij[:, 0] // 4), z)
    lg = z < lo[ij[:, 1] // 4, ij[:, 0] // 4] + 1.5; c = np.zeros((H, W), np.uint8); c[ij[lg, 1], ij[lg, 0]] = 1
    dist = cv2.distanceTransform(1 - c, cv2.DIST_L2, 5) * g.res; far = (m > 0) & (dist > 20); n, L, st, ce = cv2.connectedComponentsWithStats(far.astype(np.uint8), connectivity=8)
    items = sorted(({"area_m2": int(st[i, 4] * g.res ** 2), "at": [round(float(x), 1) for x in g.xy(ce[i])]} for i in range(1, n) if st[i, 4] * g.res ** 2 > 200), key=lambda e: -e["area_m2"])[:5]
    cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); ct = max(cs, key=cv2.contourArea); ap = cv2.approxPolyDP(ct, 1.5 / g.res, True)[:, 0, :].astype(float) * g.res; se = np.linalg.norm(np.roll(ap, -1, 0) - ap, axis=1)
    return dict(far_m2=int(far.sum() * g.res ** 2), longest=int(se.max()), verts=len(ap), items=items)

def run(key, scene, start=None):
    sc = json.load(open(scene)); cams = cam_xyz(sc); V = lidar(key); o = outline(sc, V, cams); g = o.pop("_g"); o.pop("_m"); b = ground_bits(sc, g); b.update(thin_solids(sc, V, g)); b.update(slivers(sc)); b.update(road_side(sc, g, start))
    sg = segcache(key)
    return dict(outline=o, edge=edge3(sc, V, g), crown=crowns(sc, V, cams, sg), tunnel=tunnel(sc, V, cams, sg), bits=b)

def flat(r):
    o, c, b, t = r["outline"], r["crown"], r["bits"], r["tunnel"]; F = {f"o_{k}": v for k, v in o.items() if not k.startswith("items") and isinstance(v, (int, float))}
    F.update({f"c_{k}": v for k, v in c.items() if not k.startswith("items")}); F.update({f"b_{k}": v for k, v in b.items() if not k.startswith("items") and not k.startswith("road_gain")}); F["t_has"] = t["has"]; return F

def lean(r):
    o, c, b, u = r["outline"], r["crown"], r["bits"], r["tunnel"]; J = lambda L, n=4: "; ".join(json.dumps(i, separators=(",", ":"), ensure_ascii=False) for i in (L or [])[:n]) or "-"
    L = ["GEOMETRY HINTS 2 (repair entry points with world x,y; not pass/fail, no quota; check each one in `blk orbit` and the photos, ignore it if the photos show it is real):"]
    e = r["edge"]; L.append(f"  ground outer edge: {e['far_m2']} m2 of ground is over 20 m from any near-ground LiDAR, largest {json.dumps(e['items'][:4], separators=(',', ':'))}; outer polygon {e['verts']} corners, longest straight edge {e['longest']} m. A convex or rectangular outline is not the target: it should follow the observed land with a modest margin as a smooth curve (review/ground_outline.jpg). Trim what neither the photos nor the LiDAR support.")
    L.append(f"    extend the ground here (LiDAR-seen low surface with no ground under it): {J(o['items_gap'])}")
    L.append(f"    narrow arms, keep the road and grow the ground around them (tip): {J(o['items_spike'])}")
    L.append(f"    standing on nothing: buildings {o['float_bld']}, other objects {o['float_n']}  {J(o['items_float'])}")
    L.append(f"  crowns: {c['near_big']} wider than 9 m within 15 m of the path; compare these with the same frame of the photos: {J(c['items_near'])}")
    for e in u.get("runs", []):
        L.append(f"  tunnel {e['start']} to {e['end']}: section LiDAR {e['lidar_w']} x {e['lidar_top']} m, scene {e['scene_w']} x {e['scene_top']} m; roof that is one flat plane LiDAR {e['lidar_flat']}, scene {e['scene_flat']}; hill or ground beside the walls {e['scene_ground_beside']}")
        for p in e["portals"]:
            if p.get("at"): L.append(f"    {p['end']} opening at {p['at']}: rock or structure beside it LiDAR {p['lidar_mass_beside']}, scene {p['scene_mass_beside']}")
    if "road_gain_m2" in b: L.append(f"  road gained over the start scene: {b['road_gain_m2']} m2, {b['road_gain_on_sidewalk_m2']} m2 on the old sidewalk; check curbs and medians in the photos: {J(b['items_gain'])}; poles or trees now on the road: {J(b['items_on'])}")
    return "\n".join(L)

def text(r, mark=True):
    D = json.load(open(DIST)) if mark and os.path.exists(DIST) else {}; F = flat(r)
    def t(k):
        m = D.get(k); v = F.get(k); return ("** ABOVE REFERENCE ** " if m and v is not None and v > m["max"] else "") + f"{v}" + (f" (reference gold scenes: median {m['med']}, max {m['max']})" if m else "")
    J = lambda L, n=6: "; ".join(json.dumps(i, separators=(",", ":"), ensure_ascii=False) for i in (L or [])[:n]) or "-"
    o, c, b, u = r["outline"], r["crown"], r["bits"], r["tunnel"]
    L = ["GEOMETRY HINTS 2 (repair entry points with world x,y; not pass/fail, no quota; check each one in `blk orbit` and the photos, ignore it if the photos show it is real):"]
    L.append(f"  ground outline: ground fills {t('o_conv')} of its convex outline, camera to ground edge median {o['band_p50']} m, arms {t('o_spikes')}, separate pieces {t('o_islands')}")
    L.append(f"    LiDAR-seen low surface with no ground under it: share {t('o_lidar_uncovered')}  largest: {J(o['items_gap'])}")
    L.append(f"    narrow arms sticking out of the ground plate (tip): {J(o['items_spike'])}")
    L.append(f"    bays cut into the outline: {J(o['items_notch'], 4)}")
    L.append(f"    standing on nothing: buildings {t('o_float_bld')}, other objects {t('o_float_n')}  {J(o['items_float'], 8)}")
    L.append(f"  crowns vs their own LiDAR points: radius over 85% point radius p50 {t('c_ratio_p50')}, p90 {t('c_ratio_p90')}, share >1.4 {t('c_big_share')}; near-camera crowns without points {t('c_unmeasured')}")
    L.append(f"    wider than their points: {J(c['items_big'])}")
    L.append(f"    widest in view (width over distance to the path): {J(c['items_near'], 4)}")
    L.append(f"    what the photos show inside the crown outline ({c['photo_seen']} crowns seen at 6-35 m): share of crowns over 25% sky {t('c_photo_sky_share')}, share under 50% vegetation {t('c_photo_lowveg_share')}, foliage not green {c['photo_nongreen']}  {J(c['items_photo'], 5)}")
    L.append(f"    height/width p90 {t('c_hw_p90')}; share of near-round crowns {c['sphere_share']}; points narrowing upward while the crown is an ellipsoid: share {c['taper_share']}  {J(c['items_taper'], 4)}")
    if u.get("has"):
        for e in u["runs"]:
            L.append(f"  tunnel {e['start']} to {e['end']} ({e['length_m']} m): section width LiDAR {e['lidar_w']} m, scene {e['scene_w']} m; top LiDAR {e['lidar_top']} m, scene {e['scene_top']} m above the camera; share of the roof that is one flat plane LiDAR {e['lidar_flat']}, scene {e['scene_flat']}; scene surface vs LiDAR {e['roof_gap_m']} m; section bins with LiDAR but no scene surface {e['roof_missing']}; hill or ground beside the tunnel above its walls, share of bins {e['scene_ground_beside']}")
            for p in e["portals"]:
                if p.get("at"): L.append(f"    {p['end']} opening at {p['at']}: share of 2 m bins beside the opening with rock or structure above 4 m, LiDAR {p['lidar_mass_beside']}, scene {p['scene_mass_beside']}")
    L.append(f"  paint off the road: {t('b_mark_off')} pieces, {b['mark_off_m']} m  {J(b['items_mark'])}")
    L.append(f"  small isolated pieces: road layer {t('b_road_bits')}, ground layer {t('b_ground_bits')}  {J(b['items_bits'])}")
    L.append(f"  poles, trees and signs standing on the road surface: {t('b_on_road')}  {J(b['items_on'], 8)}" + (" (a row of them can be a median: then the road is two carriageways)" if b["on_road"] >= 3 else ""))
    if "road_gain_m2" in b: L.append(f"    road gained over the start scene: {b['road_gain_m2']} m2, {b['road_gain_on_sidewalk_m2']} m2 of it on the old sidewalk; check each in the photos: {J(b['items_gain'], 6)}")
    L.append(f"  near-vertical ground or road slivers (draw as white strips from above): {t('b_sliver_n')} pieces, {b['sliver_m']} m  {J(b['items_sliver'])}")
    L.append(f"  long thin grey solids outside the road: {t('b_thin_n')} pieces, {b['thin_m']} m, {b['thin_unsup']} with little LiDAR on them  {J(b['items_thin'])}")
    return "\n".join(L)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("--start"); ap.add_argument("--json"); ap.add_argument("--tmp"); ap.add_argument("--nomark", action="store_true"); ap.add_argument("--lean", action="store_true")
    a = ap.parse_args(); r = run(a.key, a.scene, a.start)
    if a.json: json.dump(dict(flat=flat(r), full=r), open(a.json, "w"), default=float)
    print(lean(r) if a.lean else text(r, not a.nomark))
