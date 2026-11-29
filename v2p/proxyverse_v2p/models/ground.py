#!/usr/bin/env python3
"""Ground head with 6 classes (+ floor); the class count is taken from the checkpoint / prediction in infer / eval (set_nc()).
In eval the key "miou_ground4" is the mean over ALL non-zero classes (5 with floor).
Learnable ground / road head on frozen Pi3X features. Stand-alone: its own small decoder (GHead), its own
training loop, inference and BEV fusion; it does not load or touch the r23 dense head (only the data helpers Seg / in_hw / clips_of / Res
and the frozen Pi3X wrapper are imported, read-only).
Per cell of the stride-7 grid of the network input the head predicts
  - ground class: 0 non-ground, 1 road (markings / crosswalks merged), 2 sidewalk, 3 terrain, 4 curb
  - h = height of the ground point seen through that cell relative to the camera centre (world up axis, metres, negative below camera).
    Chosen instead of the depth along the ray: the camera height above ground is nearly constant, so the target does not inherit the
    per-clip metric scale error of Pi3X; the 3D point follows from the ray and the pose: X = cam + d * (h / d_z).
Targets are computed at data-loading time (ground_target): ray of every cell marched through the segment's BEV height map in 0.25 m horizontal steps up to --maxr (40 m); first crossing -> class of that BEV cell + h.
  occluded by an object box of the scene (ray enters a static / per-frame box before the ground hit) -> ignore (255)
  no ground hit within range: ray pointing above the horizontal -> non-ground (0), otherwise -> ignore
commands:  selfcheck (target overlay images + camera height stats, CPU) | train | infer (per-cell class probabilities + h -> npz) |
           eval (CPU: per-class IoU, height error; optional Pi3X + per-segment scale baseline on the same rays) |
           bev (CPU: lift predictions, vote on a 0.5 m world BEV, export a class-coloured ground mesh in the ground json format)
Run from the v2p/ directory:  python -B scripts/ground.py <cmd> ...
"""
import argparse, glob, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, cv2
NAMES6 = ["none", "road", "sidewalk", "terrain", "curb", "floor"]; NAMES = list(NAMES6); NC = 6; IGN = 255          # + floor (indoor)


def set_nc(n):
    """number of ground classes used by build() / infer / eval (5 = ground_r25_b, 6 = + floor)"""
    global NC, NAMES
    assert int(n) in (5, 6), n; NC = int(n); NAMES = NAMES6[:NC]


STRIDE = 7
COL = np.array([[60, 60, 60], [255, 80, 80], [80, 200, 255], [80, 220, 80], [255, 0, 255], [0, 160, 255]], np.uint8)   # BGR overlay colours per class


# ------------------------------------------------------------------ targets
class Ground:
    def __init__(self, npz):
        d = np.load(npz); self.cls = d["cls"]; self.h = d["h"]; self.lo = d["lo"]; self.res = float(d["res"])
        self.hs = np.where(np.isfinite(self.h), self.h, -1e9).astype(np.float32)
        self.occ_s = d["occ_static"].astype(np.float64); od = d["occ_dyn"].astype(np.float64)
        self.occ_d = {}
        for f in np.unique(od[:, 0]).astype(int) if len(od) else []: self.occ_d[int(f)] = od[od[:, 0] == f][:, 1:]
        self.nx, self.ny = self.cls.shape

    def look(self, x, y):
        ix = np.floor((x - self.lo[0]) / self.res).astype(np.int64); iy = np.floor((y - self.lo[1]) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny); ix = np.clip(ix, 0, self.nx - 1); iy = np.clip(iy, 0, self.ny - 1)
        return np.where(ok, self.hs[ix, iy], -1e9), np.where(ok, self.cls[ix, iy], 0)


def rays(K, c2w, gh, gw, stride):
    u = (np.arange(gw) + 0.5) * stride; v = (np.arange(gh) + 0.5) * stride
    uu, vv = np.meshgrid(u, v)
    dc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1).reshape(-1, 3)
    return dc @ c2w[:3, :3].T, c2w[:3, 3]            # world directions (camera z component = 1 -> ray parameter = camera depth), origin


def ground_target(G, c2w, K, gh, gw, frame, stride=STRIDE, maxr=40.0, step=0.25, margin=0.1):
    """-> cls [gh,gw] uint8 (0..4, 255 ignore), h [gh,gw] float32 (ground height - camera height; valid where cls in 1..4), depth [gh,gw]"""
    dw_all, o = rays(K, c2w, gh, gw, stride); n_all = len(dw_all)
    hn_all = np.maximum(np.linalg.norm(dw_all[:, :2], axis=1), 1e-6)
    cand = np.flatnonzero(dw_all[:, 2] < 0.15 * hn_all)          # rays rising more than 15 % cannot meet the ground within range: non-ground
    cls_all = np.zeros(n_all, np.uint8); h_all = np.zeros(n_all, np.float32); d_all = np.zeros(n_all, np.float32)
    if not len(cand): return cls_all.reshape(gh, gw), h_all.reshape(gh, gw), d_all.reshape(gh, gw)
    dw = dw_all[cand]; hn = hn_all[cand]; n = len(dw)
    s = (np.arange(int(maxr / step)) + 1) * step                                  # horizontal distances
    t = s[None, :] / hn[:, None]                                                  # [n,S] camera depth at each sample
    X = o[0] + dw[:, 0:1] * t; Y = o[1] + dw[:, 1:2] * t; Z = o[2] + dw[:, 2:3] * t
    Hm, Cm = G.look(X, Y)
    below = (Z <= Hm) & (Hm > -1e8)
    hit = below.any(1); k = below.argmax(1); r = np.arange(n)
    d1 = (Z - Hm)[r, k]; km = np.maximum(k - 1, 0); d0 = (Z - Hm)[r, km]
    fr = np.where((k > 0) & (Hm[r, km] > -1e8) & (d0 > 0), d0 / np.maximum(d0 - d1, 1e-6), 1.0)   # fraction of the last step
    th = t[r, km] + (t[r, k] - t[r, km]) * fr; th = np.where(k > 0, th, t[r, k])
    xh = o[0] + dw[:, 0] * th; yh = o[1] + dw[:, 1] * th
    hh, ch = G.look(xh, yh); c2 = Cm[r, k]
    use = (ch > 0) & (hh > -1e8); zc = np.where(use, hh, Hm[r, k]); cc = np.where(use, ch, c2)
    # the ray meets the cell surface of height zc: t = (zc - o_z) / d_z when the ray goes down, else keep the marched value
    tz = np.where(dw[:, 2] < -1e-3, (zc - o[2]) / np.minimum(dw[:, 2], -1e-3), th)
    th = np.where(np.abs(tz - th) * hn <= 2 * step, tz, th)
    cls = np.where(hit, cc, np.where(dw[:, 2] > 0, 0, IGN)).astype(np.uint8)
    h = np.where(hit, zc - o[2], 0.0).astype(np.float32)
    # occluders
    B = G.occ_s
    if len(B): B = B[np.linalg.norm(B[:, :2] - o[:2], axis=1) < maxr + 5 + 0.5 * np.linalg.norm(B[:, 3:5], axis=1)]
    Bd = G.occ_d.get(int(frame))
    if Bd is not None and len(Bd): B = np.concatenate([B, Bd]) if len(B) else Bd
    if len(B) and hit.any():
        hi = np.flatnonzero(hit); dwh = dw[hi]; tent_h = np.full(len(hi), np.inf)
        for b in B:
            c = b[0:3]; hs = b[3:6] / 2 + margin; R = b[6:15].reshape(3, 3)
            ol = (o - c) @ R; dl = dwh @ R
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / np.where(np.abs(dl) < 1e-9, 1e-9, dl)
                t1 = (-hs - ol) * inv; t2 = (hs - ol) * inv
            tn = np.minimum(t1, t2).max(1); tf = np.maximum(t1, t2).min(1)
            ok = (tn <= tf) & (tf > 0.05)
            tent_h = np.where(ok, np.minimum(tent_h, np.maximum(tn, 0.0)), tent_h)
        cls[hi[tent_h < th[hi]]] = IGN
    cls_all[cand] = cls; h_all[cand] = h; d_all[cand] = np.where(hit, th, 0)
    return cls_all.reshape(gh, gw), h_all.reshape(gh, gw), d_all.reshape(gh, gw)


def load_pairs(labels, ground, split):
    """segments that have both an r17-style label (frames / K / c2w / images) and a ground label"""
    import proxyverse_v2p.models.dense as PR
    segs = []
    for f in sorted(glob.glob(os.path.join(labels, "*.npz"))):
        if f.endswith("tmp.npz"): continue
        g = os.path.join(ground, os.path.basename(f))
        if not os.path.isfile(g) or not os.path.isfile(g[:-4] + ".json"): continue
        s = PR.Seg(f, need_box=False); assert s.split == split, (s.key, s.split, split)
        gm = json.load(open(g[:-4] + ".json")); assert gm["split"] == split and gm["key"] == s.key
        s.gnpz = g; segs.append(s)
    return segs


# ------------------------------------------------------------------ commands (CPU)
def cmd_selfcheck(a):
    import proxyverse_v2p.models.dense_base as R
    segs = load_pairs(a.labels, a.ground, a.split)
    if a.keys: segs = [s for s in segs if s.key in a.keys.split(",")]
    os.makedirs(a.out, exist_ok=True)
    for s in segs:
        G = Ground(s.gnpz); Hin, Win = R.in_hw(s.Wm, s.Hm); gh, gw = Hin // STRIDE, Win // STRIDE; st = []
        for i in range(0, s.nf, max(1, s.nf // a.n)):
            K = s.Kin(i, Hin, Win); t0 = time.time()
            cls, h, dep = ground_target(G, np.asarray(s.c2w[i], float), K, gh, gw, int(s.frames[i])); dt = time.time() - t0
            cam = np.asarray(s.c2w[i], float)[:3, 3]; hc, _ = G.look(np.array([cam[0]]), np.array([cam[1]]))
            g = (cls > 0) & (cls < IGN)
            st.append([i, float(cam[2] - hc[0]) if hc[0] > -1e8 else float("nan"), float(np.median(h[g])) if g.any() else float("nan"),
                       *[float((cls == k).mean()) for k in range(NC)], float((cls == IGN).mean()), dt])
            im = s.img(i, Hin, Win)[:, :, ::-1].copy(); ov = im.copy()
            for cj in range(gh):
                for ci in range(gw):
                    if cls[cj, ci] != IGN: ov[cj * STRIDE:(cj + 1) * STRIDE, ci * STRIDE:(ci + 1) * STRIDE] = COL[cls[cj, ci]]
            out = np.concatenate([im, cv2.addWeighted(im, 0.45, ov, 0.55, 0)], 0)
            cv2.imwrite(os.path.join(a.out, f"{s.key}_{i:04d}.jpg"), cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        st = np.array(st)
        print(s.key, "frames", len(st), "cam height above BEV ground med %.2f | median target h %.2f | frac none %.2f road %.2f sidewalk %.2f terrain %.2f curb %.3f ignore %.2f | %.0f ms/frame"
              % (np.nanmedian(st[:, 1]), np.nanmedian(st[:, 2]), *st[:, 3:9].mean(0), 1000 * st[:, 9].mean()), flush=True)


def seg_scale(pred_json, zf, max_depth=40.0, thr=0.35, words=("car",)):
    """per-segment Pi3X depth scale, same rule as the dense head"""
    OFF = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    z = zf["z"].astype(np.float32); K = zf["K_in"]; frames = zf["frames"]; ps = int(zf["patch"]); _, h, w = z.shape
    pr = json.load(open(pred_json)); fi = {int(f): k for k, f in enumerate(frames)}; rat = []
    for fr in pr["frames"]:
        k = fi.get(int(fr["frame"]))
        if k is None: continue
        for b in fr["boxes"]:
            if b["label"] not in words or b["score"] < thr: continue
            c = np.array(b["center_cam"]); Pc = c + (OFF * np.array(b["size_whl"])) @ np.array(b["R_cam"]).T
            if c[2] < 2 or c[2] > max_depth: continue
            uu = K[k] @ c; jx, iy = int(uu[0] / uu[2] / ps), int(uu[1] / uu[2] / ps)
            if not (0 <= jx < w and 0 <= iy < h): continue
            rat.append(0.5 * (c[2] + Pc[:, 2].min()) / max(float(z[k, iy, jx]), 0.1))
    return (float(np.median(rat)) if len(rat) >= 20 else 1.0), len(rat)


def cmd_eval(a):
    """validation only. Prediction npz of cmd_infer vs targets recomputed from the ground labels."""
    import proxyverse_v2p.models.dense_base as R
    segs = load_pairs(a.labels, a.ground, a.split)
    if a.keys: segs = [x for x in segs if x.key in a.keys.split(",")]
    _sh = a.shard.split("/"); segs = segs[int(_sh[0])::int(_sh[1])]
    conf = {}; rows = []; allh = {"head": [], "head_bothground": [], "base": [], "base_noscale": []}; sub_h = {}
    for s in segs:
        pf = os.path.join(a.pred, s.key, "ground_pred.npz")
        if not os.path.isfile(pf): print("no prediction", s.key); continue
        P = np.load(pf); G = Ground(s.gnpz); Hin, Win = map(int, P["in_hw"]); gh, gw = Hin // STRIDE, Win // STRIDE; set_nc(P["prob"].shape[1])          # r36
        fi = {int(f): k for k, f in enumerate(P["frames"])}
        cm = np.zeros((NC, NC), np.int64); eh = []; eb = []; base = []; base0 = []
        zf = None; sc = 1.0; nref = 0
        if a.base_dir and os.path.isfile(os.path.join(a.base_dir, s.key, "zmap.npz")):
            zf = np.load(os.path.join(a.base_dir, s.key, "zmap.npz")); sc, nref = seg_scale(os.path.join(a.base_dir, s.key, "pred.json"), zf)
            zi = {int(f): k for k, f in enumerate(zf["frames"])}
        for i in range(0, s.nf, a.every):
            f = int(s.frames[i]); k = fi.get(f)
            if k is None: continue
            c2w = np.asarray(s.c2w[i], float); K = s.Kin(i, Hin, Win)
            cls, h, _ = ground_target(G, c2w, K, gh, gw, f)
            pc = P["prob"][k].argmax(0); ph = P["h"][k].astype(np.float32)
            v = cls != IGN
            np.add.at(cm, (cls[v].astype(int), pc[v].astype(int)), 1)
            g = (cls > 0) & (cls < IGN)
            eh.append(np.abs(ph[g] - h[g])); eb.append(np.abs(ph[g & (pc > 0)] - h[g & (pc > 0)]))
            if zf is not None and f in zi:
                kz = zi[f]; z = zf["z"][kz].astype(np.float32); hz, wz = z.shape; Kz = zf["K_in"][kz]
                c14, h14, _ = ground_target(G, c2w, Kz, hz, wz, f, stride=14)
                dw, _ = rays(Kz, c2w, hz, wz, 14); hb = (dw[:, 2].reshape(hz, wz)) * z
                g14 = (c14 > 0) & (c14 < IGN)
                base.append(np.abs(hb[g14] * sc - h14[g14])); base0.append(np.abs(hb[g14] - h14[g14]))
        cat = lambda L: np.concatenate(L) if L else np.zeros(0)
        eh, eb, base, base0 = cat(eh), cat(eb), cat(base), cat(base0)
        iou = [cm[k, k] / max(cm[k].sum() + cm[:, k].sum() - cm[k, k], 1) for k in range(NC)]
        med = lambda x: float(np.median(x)) if len(x) else float("nan")
        rows.append(dict(key=s.key, subset=s.subset, iou={NAMES[k]: round(float(iou[k]), 3) for k in range(NC)}, gt_cells={NAMES[k]: int(cm[k].sum()) for k in range(NC)},
                         h_med=round(med(eh), 3), h_med_bothground=round(med(eb), 3), base_med=round(med(base), 3), base_noscale_med=round(med(base0), 3),
                         base_scale=round(sc, 3), base_scale_refs=nref))
        print("SEG", json.dumps(rows[-1]), flush=True)
        for grp in ("all", s.subset):
            conf[grp] = conf.get(grp, 0) + cm
            d = sub_h.setdefault(grp, {k: [] for k in allh})
            d["head"].append(eh); d["head_bothground"].append(eb); d["base"].append(base); d["base_noscale"].append(base0)
    if a.raw:          # per-shard raw counters for an exact merge of shards (eval/geval_merge.py)
        import pickle
        pickle.dump(dict(conf=conf, sub_h={g_: {k_: (np.concatenate(v_) if v_ else np.zeros(0)) for k_, v_ in d_.items()} for g_, d_ in sub_h.items()}, names=list(NAMES), nc=NC), open(a.out + ".raw.pkl", "wb"))
    summ = {}
    for grp, cm in conf.items():
        iou = {NAMES[k]: round(float(cm[k, k] / max(cm[k].sum() + cm[:, k].sum() - cm[k, k], 1)), 3) for k in range(NC)}
        hd = {k: np.concatenate(v) if v else np.zeros(0) for k, v in sub_h[grp].items()}
        summ[grp] = dict(iou=iou, miou_ground4=round(float(np.mean([iou[n] for n in NAMES[1:]])), 3), acc=round(float(np.trace(cm) / max(cm.sum(), 1)), 3),
                         gt_cells={NAMES[k]: int(cm[k].sum()) for k in range(NC)},
                         **{f"h_abs_med_{k}": (round(float(np.median(v)), 3) if len(v) else None) for k, v in hd.items()},
                         **{f"h_abs_p90_{k}": (round(float(np.percentile(v, 90)), 3) if len(v) else None) for k, v in hd.items()},
                         confusion_rows_gt_cols_pred=cm.tolist())
        print("SUMMARY", grp, json.dumps({k: v for k, v in summ[grp].items() if k != "confusion_rows_gt_cols_pred"}), flush=True)
    segmed = lambda k: round(float(np.nanmedian([r[k] for r in rows])), 3)
    summ["per_segment_median"] = {k: segmed(k) for k in ("h_med", "h_med_bothground", "base_med", "base_noscale_med")}
    print("SUMMARY per_segment_median", json.dumps(summ["per_segment_median"]), flush=True)
    json.dump(dict(summary=summ, segments=rows, args=vars(a)), open(a.out, "w"), indent=1)
    print("EVAL_DONE", len(rows), flush=True)


def cmd_bev(a):
    """lift per-cell predictions to 3D with the dataset pose, vote on a world BEV, export a mesh (ground json format, class per poly)."""
    import csv
    rows = {r["key"]: r for r in csv.DictReader(open(a.items), delimiter="\t")}
    for key in a.keys.split(","):
        r = rows[key]; assert r["split"] in ("train", "val_holdout") or a.allow_test, (key, r["split"])
        P = np.load(os.path.join(a.pred, key, "ground_pred.npz")); Hin, Win = map(int, P["in_hw"]); gh, gw = Hin // STRIDE, Win // STRIDE
        cj = json.load(open(r["cams_json"])); c2ws = {int(f["frame"]): np.array(f["c2w"], float) for f in cj["frames"] if f.get("c2w") is not None}
        pts = []; cams = []
        for k, f in enumerate(P["frames"]):
            f = int(f)
            if f not in c2ws: continue
            c2w = c2ws[f]; dw, o = rays(P["K_in"][k], c2w, gh, gw, STRIDE); cams.append(o)
            pr = P["prob"][k].reshape(NC, -1).astype(np.float32) / 255.0; h = P["h"][k].reshape(-1).astype(np.float32)
            c = pr.argmax(0); p = pr.max(0)
            ok = (c > 0) & (p >= a.thr) & (dw[:, 2] < -0.01) & (h < -0.3)
            t = h / np.minimum(dw[:, 2], -0.01); rng = t * np.linalg.norm(dw[:, :2], axis=1)
            ok &= (rng < a.maxr) & (rng > 0.5)
            X = o[None] + dw * t[:, None]
            w = 1.0 / (1.0 + rng / 10.0)
            pts.append(np.c_[X[ok], c[ok], w[ok]])
        Pn = np.concatenate(pts); cams = np.array(cams); cell = a.cell
        lo = np.floor(Pn[:, :2].min(0) / cell) * cell; ij = np.floor((Pn[:, :2] - lo) / cell).astype(int); nx, ny = ij.max(0) + 1
        vote = np.zeros((nx, ny, NC)); np.add.at(vote, (ij[:, 0], ij[:, 1], Pn[:, 3].astype(int)), Pn[:, 4])
        cnt = np.zeros((nx, ny), int); np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1)
        H = np.full((nx, ny), np.nan)
        order = np.lexsort((ij[:, 1], ij[:, 0])); ijs = ij[order]; zs = Pn[order, 2]
        kk = ijs[:, 0] * ny + ijs[:, 1]; br = np.flatnonzero(np.diff(kk)) + 1; st = np.r_[0, br]; en = np.r_[br, len(kk)]
        for s0, e0 in zip(st, en):
            if e0 - s0 >= a.min_pts: H[ijs[s0, 0], ijs[s0, 1]] = np.median(zs[s0:e0])
        n_obs = int(np.isfinite(H).sum())
        nb9 = lambda A, pad: np.stack([np.pad(A, ((1, 1), (1, 1)) + ((0, 0),) * (A.ndim - 2), constant_values=pad)[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny]
                                       for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        for _ in range(a.fill):                                      # hole filling: empty cells next to >= 3 filled cells
            nb = nb9(H, np.nan); nf = np.isfinite(nb).sum(0); fill = ~np.isfinite(H) & (nf >= 3)
            with np.errstate(all="ignore"): H[fill] = np.nanmedian(nb, 0)[fill]
        def win(A, k, fn):                                           # k x k sliding nan-aware filter
            r = k // 2; Ap = np.pad(A, r, constant_values=np.nan)
            V = np.lib.stride_tricks.sliding_window_view(Ap, (k, k)).reshape(nx, ny, k * k)
            with np.errstate(all="ignore"): return fn(V, -1)
        import warnings; warnings.simplefilter("ignore")
        Hs = np.where(np.isfinite(H), win(H, a.hmed, np.nanmedian), np.nan)
        if a.hmean > 1: Hs = np.where(np.isfinite(Hs), win(Hs, a.hmean, np.nanmean), np.nan)
        vs = nb9(vote, 0.0).sum(0) * 0.5 + vote * 0.5                # class: own votes + half-weight 3x3 neighbourhood
        C = np.where(np.isfinite(Hs), vs[..., 1:].argmax(-1) + 1, 0)
        Cp = np.full((nx + 1, ny + 1, 4), np.nan)
        Cp[:-1, :-1, 0] = Hs; Cp[1:, :-1, 1] = Hs; Cp[:-1, 1:, 2] = Hs; Cp[1:, 1:, 3] = Hs
        with np.errstate(all="ignore"): Cz = np.nanmean(Cp, 2)
        objs = []; m = a.merge
        for x in range(0, nx, m):
            for y in range(0, ny, m):
                blk = C[x:x + m, y:y + m]
                if m > 1 and blk.shape == (m, m) and (blk == blk[0, 0]).all() and blk[0, 0] > 0: cells = [(x, y, m)]      # uniform block -> one quad
                else: cells = [(x + dx, y + dy, 1) for dx in range(blk.shape[0]) for dy in range(blk.shape[1]) if blk[dx, dy] > 0]
                for (cx, cy, sz) in cells:
                    x0, y0 = lo + np.array([cx, cy]) * cell; x1, y1 = x0 + sz * cell, y0 + sz * cell
                    q = [[x0, y0, Cz[cx, cy]], [x1, y0, Cz[cx + sz, cy]], [x1, y1, Cz[cx + sz, cy + sz]], [x0, y1, Cz[cx, cy + sz]]]
                    q = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in q]
                    lift = 0.12 if C[cx, cy] in (2, 4) and a.curb_lift else 0.0
                    for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                        objs.append(dict(id=f"gnd_r25_{len(objs):06d}", category=NAMES[int(C[cx, cy])], kind="stuff", thickness=0.05 + lift, poly=[list(p) for p in tri]))
        fin = Hs[np.isfinite(Hs)]
        stt = dict(key=key, ok=True, n_pts=int(len(Pn)), cells_observed=n_obs, cells_out=int(np.isfinite(Hs).sum()), tris=len(objs), cell=cell,
                   cells_per_class={NAMES[k]: int((C == k).sum()) for k in range(1, NC)}, z_p5_p50_p95=[round(float(x), 2) for x in np.percentile(fin, [5, 50, 95])],
                   cam_minus_ground_med=round(float(np.median(cams[:, 2]) - np.median(fin)), 2))
        od = os.path.join(a.out, key); os.makedirs(od, exist_ok=True)
        np.savez_compressed(os.path.join(od, "bev_r25.npz"), cls=C.astype(np.uint8), h=Hs.astype(np.float32), lo=lo, res=cell)
        tmp = os.path.join(od, "ground_r23.json.tmp"); json.dump(dict(stats=stt, params=vars(a), objects=objs), open(tmp, "w")); os.replace(tmp, os.path.join(od, "ground_r23.json"))
        print("BEV", json.dumps(stt), flush=True)
        if a.ground:                                                 # validation only: compare the fused BEV with the label BEV
            gm = json.load(open(os.path.join(a.ground, key + ".json"))); assert gm["split"] in ("val_holdout", "test_holdout")
            G = Ground(os.path.join(a.ground, key + ".npz")); xs, ys = np.nonzero(C > 0)
            hg, cg = G.look(lo[0] + (xs + 0.5) * cell, lo[1] + (ys + 0.5) * cell); v = (cg > 0) & (hg > -1e8)
            dz = Hs[xs, ys][v] - hg[v]; cp = C[xs, ys][v]; cgv = cg[v]
            iou = {NAMES[k]: round(float(((cp == k) & (cgv == k)).sum() / max(((cp == k) | (cgv == k)).sum(), 1)), 3) for k in range(1, NC)}
            print("BEVCMP", key, "cells with label %d / %d | |dz| med %.3f p90 %.3f signed %.3f | class agreement %.3f | IoU on predicted cells %s"
                  % (v.sum(), len(v), np.median(np.abs(dz)), np.percentile(np.abs(dz), 90), np.median(dz), (cp == cgv).mean(), json.dumps(iou)), flush=True)


# ------------------------------------------------------------------ model (GPU)
def build():
    import torch, torch.nn as nn, torch.nn.functional as F
    import proxyverse_v2p.models.dense_base as R

    class GHead(nn.Module):
        def __init__(self, cin=2048, c=192):
            super().__init__()
            self.proj = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, c))
            self.geo = nn.Conv2d(3, c, 1)
            self.b1 = nn.Sequential(*[R.Res(c) for _ in range(3)])
            self.up = nn.ConvTranspose2d(c, c, 2, stride=2)
            self.geo2 = nn.Conv2d(3, c, 1)
            self.b2 = nn.Sequential(*[R.Res(c) for _ in range(2)])
            mk = lambda o: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, o, 1))
            self.cls = mk(NC); self.hh = mk(1)
            self.hh[-1].bias.data.fill_(-1.7)

        def forward(self, hid, z, K):
            """hid [BN,h,w,2048], z [BN,h,w] Pi3X depth, K [BN,3,3] -> class logits [BN,5,2h,2w], h [BN,2h,2w] metres"""
            BN, h, w, _ = hid.shape
            x = self.proj(hid).permute(0, 3, 1, 2)
            g1, _ = R.Head.geo_in(z, K, h, w, 14.0); g1 = g1.clone(); g1[:, 0] = (g1[:, 0] - 2.5) / 1.5
            x = self.b1(x + self.geo(g1)); x = self.up(x)
            g2, _ = R.Head.geo_in(z, K, 2 * h, 2 * w, 7.0); g2 = g2.clone(); g2[:, 0] = (g2[:, 0] - 2.5) / 1.5
            x = self.b2(x + self.geo2(g2))
            return self.cls(x), self.hh(x)[:, 0]
    return GHead


try:
    import torch as _torch
    _DS = _torch.utils.data.IterableDataset
except Exception:                                                    # CPU-only commands do not need torch
    _DS = object


class GTrainSet(_DS):
    def __init__(self, segs, B, N, gap, seed, maxr):
        self.segs = segs; self.B, self.N, self.gap, self.seed, self.maxr = B, N, gap, list(seed), maxr; self.buckets = {}
        for i, s in enumerate(segs):
            if s.nf > (N - 1) * gap: self.buckets.setdefault((s.Wm, s.Hm), []).append(i)
        self.bk = sorted(self.buckets); self.bw = np.array([sum(segs[i].nf for i in self.buckets[k]) for k in self.bk], float); self.bw /= self.bw.sum()

    def __iter__(self):
        import torch
        import proxyverse_v2p.models.dense_base as R
        B, N, gap = self.B, self.N, self.gap
        wi = torch.utils.data.get_worker_info(); wid = wi.id if wi else 0
        rng = np.random.default_rng(self.seed + [wid]); live = []; gc = {}
        while True:
            k = self.bk[rng.choice(len(self.bk), p=self.bw)]; Hin, Win = R.in_hw(*k); gh, gw = Hin // STRIDE, Win // STRIDE
            ims, Ks, Cs, Hs = [], [], [], []
            for _ in range(B):
                si = self.buckets[k][rng.integers(len(self.buckets[k]))]; s = self.segs[si]
                if si in live: live.remove(si)
                live.append(si)
                if len(live) > 32: j = live.pop(0); self.segs[j].drop(); gc.pop(j, None)
                if si not in gc: gc[si] = Ground(s.gnpz)
                t0 = int(rng.integers(s.nf - (N - 1) * gap)); flip = bool(rng.random() < 0.5)
                for n in range(N):
                    i = t0 + n * gap; im = s.img(i, Hin, Win); K = s.Kin(i, Hin, Win)
                    cls, h, _ = ground_target(gc[si], np.asarray(s.c2w[i], float), K, gh, gw, int(s.frames[i]), maxr=self.maxr)
                    if flip: im = im[:, ::-1]; cls = cls[:, ::-1]; h = h[:, ::-1]; K = K.copy(); K[0, 2] = Win - K[0, 2]
                    ims.append(np.ascontiguousarray(im)); Ks.append(K); Cs.append(np.ascontiguousarray(cls)); Hs.append(np.ascontiguousarray(h))
            yield (torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(Ks)).float(),
                   torch.from_numpy(np.stack(Cs)), torch.from_numpy(np.stack(Hs)))


def lr_at(step, total, base, warm_frac=0.05, floor=0.01):
    w = max(1, int(total * warm_frac))
    if step <= w: return base * step / w
    p = (step - w) / max(1, total - w)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def cmd_train(a):
    import torch, torch.nn.functional as F
    import proxyverse_v2p.models.backbone as PF
    assert torch.cuda.device_count() == 1, "single GPU only"
    torch.manual_seed(a.seed)
    segs = load_pairs(a.labels, a.ground, "train")
    assert segs and all(s.split == "train" for s in segs)
    print("train segments", len(segs), {x: sum(1 for s in segs if s.subset == x) for x in sorted(set(s.subset for s in segs))}, "frames", sum(s.nf for s in segs), flush=True)
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    assert not glob.glob(os.path.join(a.out, "ckpt", "ghead_step*.pt")), "output dir already holds a run"
    head = build()().cuda(); opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    ds = GTrainSet(segs, a.B, a.N, a.gap, [a.seed, 0], a.maxr)
    kw = dict(num_workers=a.workers, prefetch_factor=4, multiprocessing_context="spawn", persistent_workers=True) if a.workers > 0 else {}
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=None, **kw))
    bb = PF.load_pi3x()
    assert not bb.training and not any(p.requires_grad for p in bb.parameters())
    wts = torch.tensor([float(x) for x in a.cls_w.split(",")]).cuda()
    print("ghead params M", sum(p.numel() for p in head.parameters()) / 1e6, "frames/step", a.B * a.N, "class weights", a.cls_w, "h_w", a.h_w, flush=True)
    log = open(os.path.join(a.out, "train_log.tsv"), "a"); acc = {}; t0 = time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups: g["lr"] = lr_at(step, a.steps, a.lr)
        ims, K, t_cls, t_h = next(dl)
        ims = ims.cuda(non_blocking=True).float().div(255); K = K.cuda(); t_cls = t_cls.cuda().long(); t_h = t_h.cuda()
        BN = ims.shape[0]; B = BN // a.N
        hid, z = PF.feats(bb, ims.reshape(B, a.N, *ims.shape[1:]), K.reshape(B, a.N, 3, 3))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, ph = head(hid.reshape(BN, *hid.shape[2:]), z.reshape(BN, *z.shape[2:]), K)
        l_cls = F.cross_entropy(lg.float(), t_cls, weight=wts, ignore_index=IGN)
        g = (t_cls > 0) & (t_cls < IGN); ng = g.sum().clamp(min=1)
        l_h = ((ph.float() - t_h).abs() * g).sum() / ng
        loss = l_cls + a.h_w * l_h
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step()
        if not math.isfinite(loss.item()): print("NONFINITE_LOSS step", step, flush=True); sys.exit(3)
        v = t_cls != IGN; accu = ((lg.argmax(1) == t_cls) & v).sum().item() / max(v.sum().item(), 1)
        for k, x in dict(loss=loss.item(), cls=l_cls.item(), h=l_h.item(), acc=accu, ground_frac=g.float().mean().item(), ign_frac=1 - v.float().mean().item()).items():
            acc[k] = acc.get(k, 0.0) + x
        if step % a.log_every == 0:
            msg = f"step {step} " + " ".join(f"{k} {x / a.log_every:.4f}" for k, x in acc.items()) + \
                  f" | lr {opt.param_groups[0]['lr']:.2e} s/step {(time.time() - t0) / step:.3f} peakGB {torch.cuda.max_memory_allocated() / 2**30:.1f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = {}
        if step % a.ckpt_every == 0 or step == a.steps:
            p = os.path.join(a.out, "ckpt", f"ghead_step{step:06d}.pt")
            torch.save(dict(head=head.state_dict(), step=step, args=vars(a), names=NAMES), p + ".tmp"); os.replace(p + ".tmp", p); print("CKPT", p, flush=True)
    print("TRAIN_DONE", a.steps, flush=True)


def cmd_infer(a):
    import torch, csv
    import proxyverse_v2p.models.backbone as PF, proxyverse_v2p.models.dense_base as R, proxyverse_v2p.models.dense as PR
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); N, gap = ck["args"]["N"], ck["args"]["gap"]; set_nc(len(ck["names"]))          # class count of the checkpoint
    rows = list(csv.DictReader(open(a.items), delimiter="\t"))
    if a.keys: rows = [r for r in rows if r["key"] in set(a.keys.split(","))]
    segs = [PR.ImgSeg(r, a.allow_test) for r in rows]           # images + calibration only; never opens a scene file
    print("infer segments", len(segs), {sp: sum(1 for s in segs if s.split == sp) for sp in sorted(set(s.split for s in segs))}, flush=True)
    bb = PF.load_pi3x(); head = build()().cuda(); head.load_state_dict(ck["head"]); head.eval()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); nfr = 0
    with torch.no_grad():
        for s in segs:
            od = os.path.join(a.out, s.key)
            if os.path.isfile(os.path.join(od, "ground_pred.npz")): continue
            Hin, Win = R.in_hw(s.Wm, s.Hm); res = {}
            cl = R.clips_of(len(s.frames), N, gap)
            for b0 in range(0, len(cl), a.B):
                chunk = cl[b0:b0 + a.B]; idx = [i for ch in chunk for i in ch]; B = len(chunk)
                ims = torch.from_numpy(np.stack([np.ascontiguousarray(s.img(i, Hin, Win)) for i in idx])).permute(0, 3, 1, 2).cuda().float().div(255)
                Ks = np.stack([s.Kin(i, Hin, Win) for i in idx]); K = torch.from_numpy(Ks).float().cuda()
                hid, z = PF.feats(bb, ims.reshape(B, N, *ims.shape[1:]), K.reshape(B, N, 3, 3))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, ph = head(hid.reshape(B * N, *hid.shape[2:]), z.reshape(B * N, *z.shape[2:]), K)
                pr = (torch.softmax(lg.float(), 1) * 255).round().byte().cpu().numpy(); ph = ph.float().cpu().numpy().astype(np.float16)
                for n, i in enumerate(idx):
                    if i not in res: res[i] = (pr[n], ph[n], Ks[n])
            ks = sorted(res); os.makedirs(od, exist_ok=True); tmp = os.path.join(od, f"ground_pred.tmp{os.getpid()}.npz")
            np.savez_compressed(tmp, frames=np.asarray(s.frames, np.int64)[ks], prob=np.stack([res[k][0] for k in ks]), h=np.stack([res[k][1] for k in ks]),
                                K_in=np.stack([res[k][2] for k in ks]), in_hw=np.array([Hin, Win]), stride=STRIDE)
            os.replace(tmp, os.path.join(od, "ground_pred.npz")); nfr += len(ks)
            print(s.key, "frames", len(ks), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(ckpt=os.path.abspath(a.ckpt), step=ck["step"], n_segments=len(segs), names=NAMES), open(os.path.join(a.out, "infer_meta.json"), "w"))
    print("INFER_DONE", len(segs), "frames", nfr, "sec/frame", (time.time() - t0) / max(nfr, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("selfcheck"); c.add_argument("--labels", required=True); c.add_argument("--ground", required=True); c.add_argument("--split", default="val_holdout")
    c.add_argument("--keys", default=""); c.add_argument("--out", required=True); c.add_argument("--n", type=int, default=4)
    t = sub.add_parser("train"); t.add_argument("--labels", required=True); t.add_argument("--ground", required=True); t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=3000); t.add_argument("--B", type=int, default=4); t.add_argument("--N", type=int, default=4); t.add_argument("--gap", type=int, default=3)
    t.add_argument("--lr", type=float, default=4e-4); t.add_argument("--workers", type=int, default=6); t.add_argument("--log_every", type=int, default=25)
    t.add_argument("--ckpt_every", type=int, default=1000); t.add_argument("--seed", type=int, default=0); t.add_argument("--maxr", type=float, default=40.0)
    t.add_argument("--cls_w", default="1,1,1.5,1,3,1"); t.add_argument("--h_w", type=float, default=2.0)
    i = sub.add_parser("infer"); i.add_argument("--items", required=True); i.add_argument("--keys", default=""); i.add_argument("--allow_test", action="store_true")
    i.add_argument("--ckpt", required=True); i.add_argument("--out", required=True); i.add_argument("--B", type=int, default=4)
    e = sub.add_parser("eval"); e.add_argument("--labels", required=True); e.add_argument("--ground", required=True); e.add_argument("--pred", required=True)
    e.add_argument("--out", required=True); e.add_argument("--every", type=int, default=1); e.add_argument("--base_dir", default="")
    e.add_argument("--split", default="val_holdout"); e.add_argument("--keys", default=""); e.add_argument("--shard", default="0/1"); e.add_argument("--raw", type=int, default=0)
    b = sub.add_parser("bev"); b.add_argument("--pred", required=True); b.add_argument("--items", required=True); b.add_argument("--keys", required=True); b.add_argument("--out", required=True)
    b.add_argument("--allow_test", action="store_true"); b.add_argument("--thr", type=float, default=0.5); b.add_argument("--maxr", type=float, default=35.0)
    b.add_argument("--cell", type=float, default=0.5); b.add_argument("--min_pts", type=int, default=2); b.add_argument("--fill", type=int, default=2)
    b.add_argument("--hmed", type=int, default=3); b.add_argument("--hmean", type=int, default=1); b.add_argument("--merge", type=int, default=2); b.add_argument("--curb_lift", type=int, default=0); b.add_argument("--ground", default="")
    a = ap.parse_args()
    dict(selfcheck=cmd_selfcheck, train=cmd_train, infer=cmd_infer, eval=cmd_eval, bev=cmd_bev)[a.cmd](a)
