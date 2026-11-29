#!/usr/bin/env python3
"""post/fixground.py + Gaussian low-pass of e(t), --e_sigma_s (default 0.5 s; 0 = no low-pass).
outdoor assembly rules: (G) vertical pose-drift correction from ground self-consistency + rebuilt ground mesh, (S) ground-moving objects stand on the ground.
Why: out30k outdoor_wbx203810 at 13 s: the ground head's per-frame camera height is ~1.5 m all through the clip, but the dataset camera z is 2.2-2.4 m in the
first 10 s and ~1.45 m later (vertical drift of the pose). cmd_bev of proxyverse_v2p/models/ground.py lifts every frame with its pose and takes the per-cell median over ALL
frames, so the cells near the camera seen first in the early frames became a ~0.85 m high plateau; people placed with the later poses (z ~0.2) are buried in it.
Rule G (general, no per-segment settings): every frame lifts its ground cells exactly as cmd_bev (same thresholds); per (frame, 1 m cell) median z m(t,c) of points
  with range < GR_FIT m. Model m(t,c) = G(c) + e(t) (static ground + per-frame vertical pose offset); least squares over all (t,c) with second-difference smoothness
  on e and mean(e) = 0 (scipy lsqr). Ground slopes stay in G(c); only inconsistencies between frames that saw the same cell go into e(t).
  Then: ground points of frame t shifted by -e(t) and the BEV rebuilt with the cmd_bev code path (copied, same parameters: cell 0.5, min_pts 2, fill 2, hmed 3,
  merge 2, thr 0.5, maxr 35); camera z of frame t and every per-frame box of frame t shifted by -e(t) (rigid vertical shift of the whole frame: the camera
  view of the objects is unchanged). Static (frame -1) boxes are not shifted.
Rule S: for objects of GROUNDED classes, every per-frame box gets its bottom set to the ground under its footprint: median over a 5x5 grid of footprint points
  (person footprint widened to >= 0.6 m) of the rebuilt ground, only cells that were OBSERVED (not hole-filled / outside the mesh). Second choice (r61b) when < 30 % of the points have
  an observed cell: the drawn (hole-filled) mesh under the footprint (median of the points that have it), so that the object stands on what is rendered. Last fallback when no point has any mesh: the frame's camera ground = camera z (after G) - median ground-head camera height of that frame (cells at 2-10 m range).
  Shifts larger than S_MAX (1.0 m) are not applied (logged). Height, x, y, yaw unchanged.
Outputs <out>/<key>/: scene_r41.json (rules applied, from the given export), ground_r23.json + bev_r25.npz (+ obs mask), drift.json (e(t)), snap.json (per class counts).
usage: python -B post/fixground.py --key K --export <dir>/<key>/scene_r41.json --pred <gpred dir> --cams <cams json> --out <dir> [--no_g] [--no_s]"""
import argparse, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
STRIDE = 7; NC = 6; NAMES = ["none", "road", "sidewalk", "terrain", "curb", "floor"]
GROUNDED = {"person", "pedestrian", "rider", "car", "truck", "bus", "van", "bicycle", "motorcycle", "scooter", "trailer", "stroller", "wheelchair"}
GR_FIT, C_FIT, LAM, S_MAX, GATE = 15.0, 1.0, 30.0, 1.0, 0.4


def lift(P, c2ws):
    Hin, Win = map(int, P["in_hw"]); gh, gw = Hin // STRIDE, Win // STRIDE; out = []; camh = {}
    for k, f in enumerate(P["frames"]):
        f = int(f)
        if f not in c2ws: continue
        c2w = c2ws[f]; K = P["K_in"][k]; u = (np.arange(gw) + .5) * STRIDE; v = (np.arange(gh) + .5) * STRIDE; uu, vv = np.meshgrid(u, v)
        dw = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1).reshape(-1, 3) @ c2w[:3, :3].T; o = c2w[:3, 3]
        pr = P["prob"][k].reshape(NC, -1).astype(np.float32) / 255.0; h = P["h"][k].reshape(-1).astype(np.float32); c = pr.argmax(0); p = pr.max(0)
        ok = (c > 0) & (p >= 0.5) & (dw[:, 2] < -0.01) & (h < -0.3)
        t = h / np.minimum(dw[:, 2], -0.01); rng = t * np.linalg.norm(dw[:, :2], axis=1); ok &= (rng < 35.0) & (rng > 0.5)
        X = o[None] + dw * t[:, None]; w = 1.0 / (1.0 + rng / 10.0)
        out.append(np.c_[X[ok], c[ok], w[ok], rng[ok], np.full(ok.sum(), f)])
        near = ok & (rng > 2) & (rng < 10); camh[f] = float(np.median(-h[near])) if near.any() else float("nan")
    return np.concatenate(out), camh


def drift(Pn, frames, gr_fit):
    m = Pn[:, 5] < gr_fit; Q = Pn[m]; fi = {f: i for i, f in enumerate(frames)}; T = len(frames)
    ci = np.floor(Q[:, :2] / C_FIT).astype(np.int64); ti = np.array([fi[int(f)] for f in Q[:, 6]])
    key = np.stack([ti, ci[:, 0], ci[:, 1]], 1); uk, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    med = np.zeros(len(uk)); cnt = np.bincount(inv)
    order = np.argsort(inv, kind="stable"); zs = Q[order, 2]; st = np.r_[0, np.cumsum(cnt)[:-1]]
    for j in range(len(uk)): med[j] = np.median(zs[st[j]:st[j] + cnt[j]])
    keep = cnt >= 2; uk, med = uk[keep], med[keep]
    cells, cinv = np.unique(uk[:, 1:], axis=0, return_inverse=True); cinv = cinv.ravel()
    seen = np.bincount(cinv); good = seen[cinv] >= 2; uk, med, cinv = uk[good], med[good], cinv[good]
    cells2, cinv = np.unique(cinv, return_inverse=True); NCe = len(cells2); n = len(med)
    r = np.r_[np.arange(n), np.arange(n)]; cc = np.r_[uk[:, 0], T + cinv]; vv = np.ones(2 * n)
    rows = [r]; cols = [cc]; vals = [vv]; b = [med]; k0 = n
    sm = np.arange(1, T - 1)                                   # smoothness: LAM * (e[t-1] - 2 e[t] + e[t+1]) = 0
    rows += [k0 + np.repeat(np.arange(len(sm)), 3)]; cols += [np.stack([sm - 1, sm, sm + 1], 1).ravel()]; vals += [np.tile([LAM, -2 * LAM, LAM], len(sm))]; b += [np.zeros(len(sm))]; k0 += len(sm)
    rows += [np.full(T, k0)]; cols += [np.arange(T)]; vals += [np.full(T, 10.0)]; b += [np.zeros(1)]; k0 += 1   # mean(e) = 0
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(k0, T + NCe)).tocsr()
    x = lsqr(A, np.concatenate(b), atol=1e-8, btol=1e-8, iter_lim=20000)[0]; e = x[:T]
    res0 = med - (x[T + cinv] + e[uk[:, 0]])
    return e, dict(obs=int(n), cells=int(NCe), frames=T, resid_abs_med=float(np.median(np.abs(res0))))


def bev(Pn, cell=0.5, min_pts=2, fill=2, hmed=3, merge=2):
    """copy of proxyverse_v2p/models/ground.py cmd_bev (after the lifting), + returns the observed-cell mask"""
    lo = np.floor(Pn[:, :2].min(0) / cell) * cell; ij = np.floor((Pn[:, :2] - lo) / cell).astype(int); nx, ny = ij.max(0) + 1
    vote = np.zeros((nx, ny, NC)); np.add.at(vote, (ij[:, 0], ij[:, 1], Pn[:, 3].astype(int)), Pn[:, 4])
    H = np.full((nx, ny), np.nan); order = np.lexsort((ij[:, 1], ij[:, 0])); ijs = ij[order]; zs = Pn[order, 2]
    kk = ijs[:, 0] * ny + ijs[:, 1]; br = np.flatnonzero(np.diff(kk)) + 1; st = np.r_[0, br]; en = np.r_[br, len(kk)]
    for s0, e0 in zip(st, en):
        if e0 - s0 >= min_pts: H[ijs[s0, 0], ijs[s0, 1]] = np.median(zs[s0:e0])
    obs = np.isfinite(H).copy()
    nb9 = lambda A, pad: np.stack([np.pad(A, ((1, 1), (1, 1)) + ((0, 0),) * (A.ndim - 2), constant_values=pad)[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    import warnings; warnings.simplefilter("ignore")
    for _ in range(fill):
        nb = nb9(H, np.nan); nf = np.isfinite(nb).sum(0); fl = ~np.isfinite(H) & (nf >= 3); H[fl] = np.nanmedian(nb, 0)[fl]
    def win(A, k, fn):
        r = k // 2; Ap = np.pad(A, r, constant_values=np.nan); V = np.lib.stride_tricks.sliding_window_view(Ap, (k, k)).reshape(nx, ny, k * k); return fn(V, -1)
    Hs = np.where(np.isfinite(H), win(H, hmed, np.nanmedian), np.nan)
    vs = nb9(vote, 0.0).sum(0) * 0.5 + vote * 0.5; C = np.where(np.isfinite(Hs), vs[..., 1:].argmax(-1) + 1, 0)
    Cp = np.full((nx + 1, ny + 1, 4), np.nan); Cp[:-1, :-1, 0] = Hs; Cp[1:, :-1, 1] = Hs; Cp[:-1, 1:, 2] = Hs; Cp[1:, 1:, 3] = Hs; Cz = np.nanmean(Cp, 2)
    objs = []
    for x in range(0, nx, merge):
        for y in range(0, ny, merge):
            blk = C[x:x + merge, y:y + merge]
            if merge > 1 and blk.shape == (merge, merge) and (blk == blk[0, 0]).all() and blk[0, 0] > 0: cells = [(x, y, merge)]
            else: cells = [(x + dx, y + dy, 1) for dx in range(blk.shape[0]) for dy in range(blk.shape[1]) if blk[dx, dy] > 0]
            for (cx, cy, sz) in cells:
                x0, y0 = lo + np.array([cx, cy]) * cell; x1, y1 = x0 + sz * cell, y0 + sz * cell
                q = [[x0, y0, Cz[cx, cy]], [x1, y0, Cz[cx + sz, cy]], [x1, y1, Cz[cx + sz, cy + sz]], [x0, y1, Cz[cx, cy + sz]]]
                q = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in q]
                for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                    objs.append(dict(id=f"gnd_r66_{len(objs):06d}", category=NAMES[int(C[cx, cy])], kind="stuff", thickness=0.05, poly=[list(p) for p in tri]))
    return objs, dict(C=C, Hs=Hs, obs=obs, lo=lo, res=cell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--export", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--cams", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--no_g", action="store_true"); ap.add_argument("--no_s", action="store_true"); ap.add_argument("--gr_fit", type=float, default=GR_FIT); ap.add_argument("--e_sigma_s", type=float, default=0.5)
    a = ap.parse_args(); GR_FIT = a.gr_fit; od = os.path.join(a.out, a.key); os.makedirs(od, exist_ok=True)
    P = np.load(os.path.join(a.pred, a.key, "ground_pred.npz")); cj = json.load(open(a.cams)); c2ws = {int(f["frame"]): np.array(f["c2w"], float) for f in cj["frames"] if f.get("c2w") is not None}
    Pn, camh = lift(P, c2ws); frames = sorted(set(int(f) for f in Pn[:, 6]))
    # gate of rule G: does the plain fused ground (cmd_bev, no correction) contradict the frame's own ground under the camera?
    # mis(t) = camera z - ground-head camera height - fused ground z under the camera (observed cells), median over +-15 lifted frames; G only if p95 |mis| > GATE
    _, B0 = bev(Pn[:, :5]); H0, ob0, lo0 = B0["Hs"], B0["obs"], B0["lo"]; mis = []
    for f in frames:
        o = c2ws[f][:3, 3]; i, j = int((o[0] - lo0[0]) / 0.5), int((o[1] - lo0[1]) / 0.5)
        ok = 0 <= i < H0.shape[0] and 0 <= j < H0.shape[1] and ob0[i, j] and np.isfinite(camh[f])
        mis.append(o[2] - camh[f] - H0[i, j] if ok else np.nan)
    mis = np.array(mis); misf = np.array([np.nanmedian(mis[max(0, i - 15):i + 16]) if np.isfinite(mis[max(0, i - 15):i + 16]).any() else np.nan for i in range(len(mis))])
    gate_v = float(np.nanpercentile(np.abs(misf), 95)); gate = gate_v > GATE
    if a.no_g or not gate: e = np.zeros(len(frames)); dinfo = dict(skipped=True, forced_off=a.no_g)
    else:
        e, dinfo = drift(Pn, frames, a.gr_fit); dinfo["gr_fit"] = a.gr_fit
        if a.e_sigma_s > 0:   # temporal low-pass of e(t) (lifted frames ~15 fps)
            from scipy.ndimage import gaussian_filter1d
            fps = 30.0 / float(np.median(np.diff(frames))); e_raw = e.copy(); e = gaussian_filter1d(e, a.e_sigma_s * fps, mode="nearest")
            dinfo.update(e_sigma_s=a.e_sigma_s, e_fps=fps, e_smooth_maxabs_change=round(float(np.abs(e - e_raw).max()), 4), de_raw_p95_cm=round(float(np.percentile(np.abs(np.diff(e_raw)), 95) * 100), 3), de_smooth_p95_cm=round(float(np.percentile(np.abs(np.diff(e)), 95) * 100), 3))
    dinfo.update(gate_p95_abs_mismatch=round(gate_v, 3), gate_thr=GATE, applied=bool(gate and not a.no_g))
    ef = dict(zip(frames, e)); fa = np.array(frames)
    def e_at(src):  # nearest lifted frame
        return float(ef[int(fa[np.argmin(np.abs(fa - src))])])
    Pn2 = Pn.copy(); Pn2[:, 2] -= np.array([ef[int(f)] for f in Pn[:, 6]])
    gobjs, B = bev(Pn2[:, :5]); Hs, obs, lo, res = B["Hs"], B["obs"], B["lo"], B["res"]
    np.savez_compressed(os.path.join(od, "bev_r25.npz"), cls=B["C"].astype(np.uint8), h=Hs.astype(np.float32), obs=obs, lo=lo, res=res)
    json.dump(dict(stats=dict(key=a.key, tris=len(gobjs), cells_observed=int(obs.sum()), cells_out=int(np.isfinite(Hs).sum())), params=dict(rule="r66 G (e sigma %.2f s)" % a.e_sigma_s if not a.no_g else "r66 no G"), objects=gobjs), open(os.path.join(od, "ground_r23.json"), "w"))
    json.dump(dict(info=dinfo, frames=frames, e=[round(float(x), 4) for x in e], camh={str(k): v for k, v in camh.items()}), open(os.path.join(od, "drift.json"), "w"))
    print(a.key, "drift", json.dumps(dinfo), "e p0/p5/p50/p95/p100", np.percentile(e, [0, 5, 50, 95, 100]).round(3).tolist(), flush=True)
    sc = json.load(open(a.export))
    for fr in sc["frames"]:
        M = np.array(fr["c2w"], float); M[2, 3] -= e_at(int(fr.get("src_frame", fr["frame"]))); fr["c2w"] = M.tolist()
    sfr = {int(fr["frame"]): int(fr.get("src_frame", fr["frame"])) for fr in sc["frames"]}; fcz = {int(fr["frame"]): float(np.array(fr["c2w"], float)[2, 3]) for fr in sc["frames"]}
    nshift = 0
    for o in sc["objects"]:
        for b in o.get("boxes", []):
            if int(b["frame"]) == -1 or int(b["frame"]) not in sfr: continue
            c = list(b["center"]); c[2] -= e_at(sfr[int(b["frame"])]); b["center"] = c; nshift += 1
        if o.get("poses"): o["poses"] = {k: (np.array(v) - [0, 0, e_at(sfr.get(int(k), int(k)))]).tolist() for k, v in o["poses"].items()}
    # rule S
    nx, ny = Hs.shape
    def gnd(xs, ys, need_obs=True):
        i = np.floor((xs - lo[0]) / res).astype(int); j = np.floor((ys - lo[1]) / res).astype(int); ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        i, j = np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1); ok &= (obs[i, j] | (not need_obs)) & np.isfinite(Hs[i, j]); return np.where(ok, Hs[i, j], np.nan)
    stat = {}
    for o in sc["objects"]:
        cat = o.get("category")
        if cat not in GROUNDED or "boxes" not in o: continue
        s = stat.setdefault(cat, dict(boxes=0, mesh=0, filled=0, camfb=0, skipped_big=0, nofb=0, shifts=[]))
        for b in o["boxes"]:
            R = np.array(b["R"], float); sz = np.array(b["size"], float); c = np.array(b["center"], float); up = int(np.argmax(np.abs(R[2, :]))); hz = [i for i in range(3) if i != up]
            ext = [max(sz[i], 0.6) if cat in ("person", "pedestrian") else sz[i] for i in hz]
            g = np.linspace(-0.5, 0.5, 5); gx, gy = np.meshgrid(g, g); pts = c[None, :2] + (gx.reshape(-1, 1) * ext[0]) * R[:2, hz[0]] + (gy.reshape(-1, 1) * ext[1]) * R[:2, hz[1]]
            z = gnd(pts[:, 0], pts[:, 1]); s["boxes"] += 1
            z2 = gnd(pts[:, 0], pts[:, 1], False)
            if np.isfinite(z).mean() >= 0.3: zg = float(np.nanmedian(z)); s["mesh"] += 1
            elif np.isfinite(z2).any(): zg = float(np.nanmedian(z2)); s["filled"] += 1   # drawn mesh (hole-filled or partly under the box) -> stand on what is drawn
            else:
                f = int(b["frame"]); src = sfr.get(f)
                if src is None: s["nofb"] += 1; continue
                ch = camh.get(int(fa[np.argmin(np.abs(fa - src))]), float("nan"))
                if not np.isfinite(ch): s["nofb"] += 1; continue
                camz = fcz[f]; zg = camz - ch; s["camfb"] += 1
            d = zg - (c[2] - sz[up] / 2)
            if abs(d) > S_MAX: s["skipped_big"] += 1; continue
            if a.no_s: continue
            c[2] += d; b["center"] = c.tolist(); s["shifts"].append(round(float(d), 3))
    for k, s in stat.items():
        sh = np.array(s.pop("shifts")) if s.get("shifts") is not None else np.array([]); s["shift_abs_p50_p95"] = np.percentile(np.abs(sh), [50, 95]).round(3).tolist() if len(sh) else None; s["n_shift_gt_0.2"] = int((np.abs(sh) > 0.2).sum()) if len(sh) else 0
    sc["fixground_r61"] = dict(drift=dinfo, boxes_shifted_by_drift=nshift, snap=stat, source=a.export, no_g=a.no_g, no_s=a.no_s)
    json.dump(sc, open(os.path.join(od, "scene_r41.json"), "w")); json.dump(dict(snap=stat, boxes_shifted_by_drift=nshift), open(os.path.join(od, "snap.json"), "w"), indent=1)
    print(a.key, "boxes shifted by drift", nshift, "snap", json.dumps(stat), flush=True); print("FIXGROUND_DONE")
