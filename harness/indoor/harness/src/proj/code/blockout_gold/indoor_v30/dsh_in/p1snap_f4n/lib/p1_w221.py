"""W221 STRUCT_HOLE (local_p1 L2 completion): the INPUT depth (materials/sensor_depth = GT / scan-mesh depth of the package, never the
referee depth) sees a surface where the blockout renders nothing.
detect: per input frame, share of valid input-depth pixels (people masked out with the L1 panoptic) with no blockout hit; item = frame with share > 3 %.
fix (whole-layer, from the input depth only): back-project the hole pixels with per-pixel normals (camera-facing), split by normal + height relative to
  the camera that saw them:
    floor   : up-facing (n_z > 0.85) and > 1.0 m below the camera   -> per height level (5 cm bins) occupancy 10 cm, close, fill -> floor polygon(s)
    ceiling : down-facing (n_z < -0.85) and > 0.3 m above the camera -> same -> ceiling polygon(s)
    wall    : vertical (|n_z| < 0.25), 5 cm cells whose points span >= 1.0 m in height -> sequential RANSAC lines (7 cm) split at 0.4 m gaps,
              >= 0.4 m long -> wall slab 10 cm thick behind the observed face, z from the lowest to the highest point (snapped to floor within 0.3 m)
  pieces smaller than 0.25 m2 (floor / ceiling) or 0.4 m (wall) are not built (no fragments)."""
import os, json, numpy as np, cv2, torch

PERSON_LABEL = 0


def render_hits(GR, raster, sc, frames, scale, scene_dir, pk):
    S2 = json.loads(json.dumps(sc)); byid = {int(f["frame"]): f for f in S2["frames"]}
    n = max(max(byid), max(frames)) + 1; lst = []
    for i in range(n):
        f = dict(byid.get(i) or byid[min(byid, key=lambda k: abs(k - i))]); f["frame"] = i
        if i in pk.cam:
            K, c2w = pk.cam[i]; f["K"] = K.tolist(); f["c2w"] = c2w.tolist()
        lst.append(f)
    S2["frames"] = lst
    res = GR.passes(S2, frames, scale, raster=raster, scene_dir=scene_dir); out = {}
    for f in frames:
        d, idx = res[f]; out[f] = (idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)) > 0
    return out


def person_mask(pan, segs, f, shape):
    if pan is None or f >= len(segs): return np.zeros(shape, bool)
    m = np.zeros(pan[f].shape, bool)
    for sg in segs[f]:
        if sg["label"] == PERSON_LABEL: m |= pan[f] == sg["id"]
    m = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def holes(GR, raster, sc, scene_dir, pk, pan, segs, fstep=2, scale=0.5):
    frames = [f for f in pk.vis if f % fstep == 0 and f in pk.cam]
    hits = render_hits(GR, raster, sc, frames, scale, scene_dir, pk); per = {}; pts = []
    for f in frames:
        hit = hits[f]; d = pk.depth(f)
        if d is None: continue
        g = cv2.resize(d, (hit.shape[1], hit.shape[0]), interpolation=cv2.INTER_NEAREST)
        v = (g > 0.1) & (g < 30) & ~person_mask(pan, segs, f, g.shape)
        hm = v & ~hit; per[f] = float(hm.sum() / max(v.sum(), 1))
        if hm.sum() < 30: continue
        K, c2w = pk.cam[f]; H, W = g.shape; sx = W / pk.W; sy = H / pk.H
        vv, uu = np.mgrid[0:H, 0:W]
        x = ((uu + 0.5) / sx - K[0, 2]) / K[0, 0] * g; y = ((vv + 0.5) / sy - K[1, 2]) / K[1, 1] * g
        Pc = np.dstack([x, y, g])
        du = np.zeros_like(Pc); dv = np.zeros_like(Pc); du[:, 1:-1] = Pc[:, 2:] - Pc[:, :-2]; dv[1:-1] = Pc[2:] - Pc[:-2]
        n = np.cross(du, dv); nn = np.linalg.norm(n, axis=2, keepdims=True); n = n / np.maximum(nn, 1e-9)
        # smooth-surface check: neighbours within 5 % depth
        ok = hm & (nn[..., 0] > 0)
        ok[:, [0, -1]] = False; ok[[0, -1]] = False
        gl = np.abs(Pc[:, 2:, 2] - Pc[:, :-2, 2]); gv = np.abs(Pc[2:, :, 2] - Pc[:-2, :, 2])
        sm = np.zeros_like(ok); sm[1:-1, 1:-1] = (gl[1:-1] < 0.05 * g[1:-1, 1:-1]) & (gv[:, 1:-1] < 0.05 * g[1:-1, 1:-1]); ok &= sm
        sel = np.nonzero(ok[::2, ::2]); r, c = sel[0] * 2, sel[1] * 2
        Pw = Pc[r, c] @ c2w[:3, :3].T + c2w[:3, 3]; Nw = n[r, c] @ c2w[:3, :3].T
        cam = c2w[:3, 3]; s = np.sign(np.sum(Nw * (cam - Pw), axis=1)); Nw *= s[:, None]
        pts.append(np.c_[Pw, Nw, np.full(len(Pw), cam[2]), np.full(len(Pw), f)])
    P = np.concatenate(pts) if pts else np.zeros((0, 8))
    return per, P


def _polys(Pxy, cell=0.10, close=3, min_area=0.25):
    lo = Pxy.min(0) - 0.5; ij = ((Pxy - lo) / cell).astype(int); Hh, Ww = ij[:, 1].max() + 2, ij[:, 0].max() + 2
    occ = np.zeros((Hh, Ww), np.uint16); np.add.at(occ, (ij[:, 1], ij[:, 0]), 1)
    m = (occ >= 2).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * close + 1,) * 2, np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = []
    for c in cs:
        if cv2.contourArea(c) * cell * cell < min_area: continue
        a = cv2.approxPolyDP(c, 1.0, True)[:, 0, :].astype(float)
        if len(a) < 3: continue
        out.append((a + 0.5) * cell + lo)
    return out


def _levels(z, bin=0.05, min_n=200):
    h, e = np.histogram(z, bins=np.arange(z.min() - bin, z.max() + 2 * bin, bin)); lv = []
    used = np.zeros(len(h), bool)
    for i in np.argsort(-h):
        if h[i] < min_n or used[max(0, i - 2):i + 3].any(): continue
        used[max(0, i - 2):i + 3] = True; lv.append(float((e[i] + e[i + 1]) / 2))
    return lv


def _walls(W, floor_z, cell=0.05, min_span=1.0, min_len=0.4, rng=np.random.default_rng(0)):
    if len(W) < 50: return []
    lo = W[:, :2].min(0) - 0.2; ij = ((W[:, :2] - lo) / cell).astype(int); key = ij[:, 0] * 100000 + ij[:, 1]
    order = np.argsort(key); key, Ws = key[order], W[order]; uk, st = np.unique(key, return_index=True); en = np.r_[st[1:], len(key)]
    cells = []
    for a, b in zip(st, en):
        z = Ws[a:b, 2]
        if b - a >= 3 and np.percentile(z, 95) - np.percentile(z, 5) >= min_span:
            cells.append(np.r_[Ws[a:b, :2].mean(0), np.percentile(z, 3), np.percentile(z, 97), Ws[a:b, 3:5].mean(0)])
    C = np.array(cells)
    if len(C) < 8: return []
    out = []; left = np.ones(len(C), bool)
    for _ in range(60):
        idx = np.nonzero(left)[0]
        if len(idx) < 8: break
        best = None
        for _ in range(200):
            i, j = rng.choice(idx, 2, replace=False); d = C[j, :2] - C[i, :2]; L = np.linalg.norm(d)
            if L < 0.2: continue
            d /= L; nrm = np.array([-d[1], d[0]]); dist = np.abs((C[idx, :2] - C[i, :2]) @ nrm); inl = idx[dist < 0.07]
            if best is None or len(inl) > len(best[0]): best = (inl, C[i, :2], d)
        if best is None or len(best[0]) < 8: break
        inl, p0, d = best
        # refit direction by PCA
        Q = C[inl, :2]; mu = Q.mean(0); u, s_, vt = np.linalg.svd(Q - mu); d = vt[0]; t = (Q - mu) @ d
        o_ = np.argsort(t); t, inl = t[o_], inl[o_]; brk = np.nonzero(np.diff(t) > 0.4)[0]
        for seg in np.split(np.arange(len(t)), brk + 1):
            left[inl[seg]] = False
            if len(seg) < 6 or t[seg[-1]] - t[seg[0]] < min_len: continue
            ii = inl[seg]; zl = float(np.percentile(C[ii, 2], 10)); zh = float(np.percentile(C[ii, 3], 90))
            nf = C[ii, 4:6].mean(0); off = mu + d * ((t[seg[0]] + t[seg[-1]]) / 2)
            out.append(dict(a=t[seg[0]], b=t[seg[-1]], mu=mu, d=d, zl=zl, zh=zh, nf=nf, n=len(seg)))
        left[inl] = False
    walls = []
    for w in out:
        fz = [z for z in floor_z if abs(z - w["zl"]) < 0.3]
        if fz: w["zl"] = min(fz)
        if w["zh"] - w["zl"] < min_span: continue
        L = w["b"] - w["a"]; c2 = w["mu"] + w["d"] * (w["a"] + w["b"]) / 2
        nrm = np.array([-w["d"][1], w["d"][0]]); nrm = nrm if nrm @ w["nf"] > 0 else -nrm   # nrm points towards the cameras
        c2 = c2 - nrm * 0.05
        walls.append(dict(c=c2, d=w["d"], L=L, zl=w["zl"], zh=w["zh"]))
    return walls


def build(P, existing_floor_z, tag="w221"):
    """returns list of new scene entities"""
    if not len(P): return []
    X, N, camz = P[:, :3], P[:, 3:6], P[:, 6]; ents = []
    fl = (N[:, 2] > 0.85) & (X[:, 2] < camz - 1.0)
    ce = (N[:, 2] < -0.85) & (X[:, 2] > camz + 0.3)
    wa = np.abs(N[:, 2]) < 0.25
    fz_all = list(existing_floor_z)
    for name, m in (("floor", fl), ("ceiling", ce)):
        if m.sum() < 200: continue
        Z = X[m]
        for k, z0 in enumerate(_levels(Z[:, 2])):
            sel = np.abs(Z[:, 2] - z0) < 0.08
            if sel.sum() < 200: continue
            zz = float(np.median(Z[sel, 2]))
            if name == "floor": fz_all.append(zz)
            for j, poly in enumerate(_polys(Z[sel, :2])):
                ents.append(dict(id=f"{tag}_{name}_{k}_{j}", category=name, kind="stuff", poly=[[float(a), float(b), zz] for a, b in poly], thickness=0.05,
                                 src="W221 input-depth hole fill", evidence=f"{int(sel.sum())} hole pts, {name} level z={zz:.2f}"))
    for j, w in enumerate(_walls(np.c_[X[wa], N[wa, :2]], fz_all)):
        d = np.r_[w["d"], 0]; up = np.array([0, 0, 1.0]); nr = np.cross(up, d); R = np.c_[d, nr, up]
        h = w["zh"] - w["zl"]; c = [float(w["c"][0]), float(w["c"][1]), w["zl"] + h / 2]
        b = dict(frame=-1, center=c, size=[float(w["L"]), 0.10, float(h)], R=R.tolist())
        ents.append(dict(id=f"{tag}_wall_{j}", category="wall", kind="stuff", boxes=[b], parts=[dict(b, shape="box")], src="W221 input-depth hole fill",
                         evidence=f"vertical hole pts spanning {h:.2f} m, {w['L']:.2f} m long"))
    return ents
