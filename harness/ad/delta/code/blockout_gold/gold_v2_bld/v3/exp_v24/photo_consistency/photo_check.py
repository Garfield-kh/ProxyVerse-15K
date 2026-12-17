

import argparse, json, os, sys, time, glob, hashlib
import numpy as np, cv2, torch
from PIL import Image

P0 = (__import__('os').environ['V2B_PROJ'])
GSD = f"{P0}/blockout/gold_seqrun_v20"
MAT = GSD + "/v2far/_staging/{}/materials"
OUT0 = GSD + "/gold_v2_bld/exp_v24/photo_consistency"
CKPT = (__import__('os').environ['V2B_PROJ'] + "/ckpt/moge2/model.pt")
sys.path.insert(0, f"{P0}/code/common/scripts")
import gpu_render as GR

N_FRAMES = 8
WORK_W = 512
ANG_T = 23.0
NORMAL_MODE = os.environ.get("PC_NORMAL_MODE", "face")
FACE_MIN_PX = 20
MONO_DMAX = float(os.environ.get("PC_MONO_DMAX", "40"))
TAU_D = 0.25
TAU_L = 0.12
GAP = 0.30
GAP_L = 0.15
DMIN, DMAX = 1.5, 120.0
ATTR_R = 6.0
FLAG_RATIO = 0.40
FLAG_MIN_PX = 300
BLD_CATS = {"building", "wall"}
SEG_BLD = (2, 3)
SEG_SKY = 10

def key_from_path(p):
    for part in reversed(os.path.abspath(p).split("/")):
        if part.startswith("waymo_") or part.startswith("nuscenes_"):
            return part
    raise ValueError(f"cannot infer key from {p}; pass --key")

class Photo:
    def __init__(self, device="cuda"):
        self.dev = device; self.model = None

    def _load(self):
        if self.model is None:
            from moge.model.v2 import MoGeModel
            self.model = MoGeModel.from_pretrained(CKPT).to(self.dev).eval()

    @staticmethod
    def pick_frames(key, n=N_FRAMES):
        M = MAT.format(key)
        cams = json.load(open(f"{M}/cameras.json"))
        have = sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(f"{M}/sensor_depth/*.png"))
        have = [g for g in have if os.path.exists(f"{M}/frames_all/{g:05d}.jpg") and os.path.exists(f"{M}/labels/seg/{g:05d}.png")]
        if not have:
            raise RuntimeError(f"{key}: no frame with photo+lidar+seg")
        idx = np.unique(np.round(np.linspace(0, len(have) - 1, min(n, len(have)))).astype(int))
        return [have[i] for i in idx], cams

    def get(self, key, cache_dir, sc_ref):

        os.makedirs(f"{cache_dir}/{key}", exist_ok=True)
        cp = f"{cache_dir}/{key}/photo.npz"
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True)
            return {k: z[k] for k in z.files}
        self._load()
        M = MAT.format(key)
        frames, cams = self.pick_frames(key)
        W0, H0 = sc_ref["width"], sc_ref["height"]; scale = WORK_W / W0
        Wt, Ht = round(W0 * scale), round(H0 * scale)
        D, N, S, L, FIT, MSK = [], [], [], [], [], []
        for g in frames:
            fr = cams["frames"][g]; K = np.array(fr["K"])
            assert np.allclose(np.array(sc_ref["frames"][g]["K"]), K, atol=1e-3), f"{key} f{g}: scene K != cameras K"
            im = np.array(Image.open(f"{M}/frames_all/{g:05d}.jpg").convert("RGB"))
            assert im.shape[1] == W0 and im.shape[0] == H0, (im.shape, W0, H0)
            fov = float(np.degrees(2 * np.arctan(W0 / 2 / K[0, 0])))
            x = torch.from_numpy(im).to(self.dev).permute(2, 0, 1).float() / 255
            with torch.no_grad():
                o = self.model.infer(x, fov_x=fov)
            d = o["depth"].float().cpu().numpy(); m = o["mask"].cpu().numpy().astype(bool) & np.isfinite(d)
            nrm = o["normal"].float().cpu().numpy()
            d = np.where(m, d, 0).astype(np.float32)
            d = cv2.resize(d, (Wt, Ht), interpolation=cv2.INTER_NEAREST)
            m = cv2.resize(m.astype(np.uint8), (Wt, Ht), interpolation=cv2.INTER_NEAREST).astype(bool)
            nrm = cv2.resize(nrm, (Wt, Ht), interpolation=cv2.INTER_AREA)
            nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True).clip(1e-6)
            seg = np.array(Image.open(f"{M}/labels/seg/{g:05d}.png"))
            seg = cv2.resize(seg, (Wt, Ht), interpolation=cv2.INTER_NEAREST)

            sd = np.array(Image.open(f"{M}/sensor_depth/{g:05d}.png")).astype(np.float32) * 0.001
            vs, us = np.nonzero((sd > 0) & (sd < 65.0))
            lid = np.zeros((Ht, Wt), np.float32)
            if len(us):
                ut = np.clip(((us + .5) * Wt / sd.shape[1]).astype(int), 0, Wt - 1)
                vt = np.clip(((vs + .5) * Ht / sd.shape[0]).astype(int), 0, Ht - 1)
                dv = sd[vs, us]; o_ = np.argsort(-dv)
                lid[vt[o_], ut[o_]] = dv[o_]
            a, b, st = fit_scale_shift(d, lid, m)
            d = np.where(m, a * d + b, 0).astype(np.float32)
            D.append(d); N.append(nrm.astype(np.float16)); S.append(seg.astype(np.uint8)); L.append(lid); MSK.append(m)
            FIT.append([a, b, *st])
        out = dict(frames=np.array(frames), depth=np.stack(D), normal=np.stack(N), seg=np.stack(S), lidar=np.stack(L),
                   mask=np.stack(MSK), fit=np.array(FIT, np.float64), W=Wt, H=Ht)
        np.savez_compressed(cp, **out)
        return out

def fit_scale_shift(d, lid, m, maxd=80.0):

    v = (lid > 0) & m & (d > 0) & (lid < maxd)
    if v.sum() < 50:
        return 1.0, 0.0, (int(v.sum()), np.nan, np.nan)
    x, y = d[v].astype(np.float64), lid[v].astype(np.float64)
    e0 = float(np.median(np.abs(x - y) / y))
    a, b = float(np.median(y / x)), 0.0
    for _ in range(4):
        r = np.abs(a * x + b - y) / y
        inl = r < max(0.15, np.percentile(r, 50))
        if inl.sum() < 30:
            break
        w = 1.0 / y[inl]
        A = np.stack([x[inl], np.ones(inl.sum())], 1) * w[:, None]
        sol, *_ = np.linalg.lstsq(A, y[inl] * w, rcond=None)
        a, b = float(sol[0]), float(sol[1])
    if not (0.3 < a < 3.0) or abs(b) > 5.0:
        a, b = float(np.median(y / x)), 0.0
    e1 = float(np.median(np.abs(a * x + b - y) / y))
    return a, b, (int(v.sum()), e0, e1)

def render(sc, frames, scale, raster, scene_dir):

    L0, outdoor, objs = GR._prep(sc, "L1", 0.12, scene_dir)
    cache = {}
    st = raster.scene_tris(*GR._collect(objs, ("surf", "stat"), -1, outdoor, L0, cache))
    out = {}
    for f in frames:
        dy = raster.scene_tris(*GR._collect(objs, ("dyn",), f, outdoor, L0, cache))
        tri, oid, col = (torch.cat([a, b]) for a, b in zip(st, dy))
        fr = sc["frames"][f]; fx, fy, cx, cy, W, H = GR.camera_params(sc, fr, scale)
        c2w = np.array(fr["c2w"], float); w2c = np.linalg.inv(c2w)
        R = torch.tensor(w2c[:3, :3], device=raster.dev, dtype=torch.float64); t = torch.tensor(w2c[:3, 3], device=raster.dev, dtype=torch.float64)
        z = (tri @ R.T + t)[..., 2]
        keep = ((z > 0.05).any(1) & (z < 500).any(1)).nonzero()[:, 0]
        depth, tri_of, hit = raster.render(tri, oid, w2c, fx, fy, cx, cy, W, H)
        gi = keep[tri_of]
        idx = torch.where(hit, oid[gi] + 1, torch.zeros((), dtype=torch.long, device=raster.dev))
        Tg = tri[gi] @ R.T + t
        n = torch.linalg.cross(Tg[..., 1, :] - Tg[..., 0, :], Tg[..., 2, :] - Tg[..., 0, :], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        n = torch.where(((n * Tg[..., 0, :]).sum(-1) > 0)[..., None], -n, n)
        n = torch.where(hit[..., None], n, torch.zeros_like(n))
        face = torch.where(hit, gi, torch.full_like(gi, -1))
        out[f] = (depth.float().cpu().numpy(), idx.int().cpu().numpy(), n.float().cpu().numpy(), face.long().cpu().numpy())
    return out

def footprint(o):

    if "poly" in o:
        p = np.array(o["poly"], float)
        if p.ndim == 2 and len(p) >= 3:
            return [p[:, :2]]
        return []
    polys = []
    items = o.get("parts") or [b for b in o.get("boxes", []) if b.get("frame", -1) == -1] or o.get("boxes", [])[:1]
    for b in items:
        if "center" not in b or "size" not in b:
            continue
        c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b.get("R", np.eye(3)), float)
        cor = np.array([[x, y, 0] for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]) * s @ R.T + c
        polys.append(cor[:, :2])
    return polys

class BEVAttr:

    def __init__(self, sc, bld_idx, res=0.5):
        from scipy.ndimage import distance_transform_edt
        polys = [(i, p) for i in bld_idx for p in footprint(sc["objects"][i])]
        self.ok = bool(polys)
        if not self.ok:
            return
        allp = np.concatenate([p for _, p in polys])
        self.lo = allp.min(0) - ATTR_R - 2; hi = allp.max(0) + ATTR_R + 2; self.res = res
        Wg, Hg = (np.ceil((hi - self.lo) / res).astype(int) + 1)
        Wg, Hg = min(Wg, 8000), min(Hg, 8000)
        g = np.full((Hg, Wg), -1, np.int32)
        for i, p in polys:
            q = ((p - self.lo) / res).round().astype(np.int32)
            cv2.fillPoly(g, [q], int(i)); cv2.polylines(g, [q], True, int(i), 1)
        dist, (iy, ix) = distance_transform_edt(g < 0, return_indices=True)
        self.g, self.dist, self.iy, self.ix = g, dist * res, iy, ix

    def lookup(self, xy):
        ids = np.full(len(xy), -1, np.int64); d = np.full(len(xy), np.inf)
        if not self.ok or not len(xy):
            return ids, d
        q = ((xy - self.lo) / self.res).round().astype(int)
        inb = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < self.g.shape[1]) & (q[:, 1] < self.g.shape[0])
        qy, qx = q[inb, 1], q[inb, 0]
        d[inb] = self.dist[qy, qx]
        ids[inb] = self.g[self.iy[qy, qx], self.ix[qy, qx]]
        ids[d > ATTR_R] = -1
        return ids, d

def face_angle(face, matched, npn, nr, ang_px, min_px=FACE_MIN_PX):

    out = ang_px.copy()
    ns = cv2.blur(npn, (5, 5)); ns /= np.linalg.norm(ns, axis=-1, keepdims=True).clip(1e-6)
    out[matched] = np.degrees(np.arccos(np.clip((ns * nr).sum(-1), -1, 1)))[matched]
    fm = face[matched]
    if not len(fm):
        return out
    u, inv, cnt = np.unique(fm, return_inverse=True, return_counts=True)
    acc = np.zeros((len(u), 3)); np.add.at(acc, inv, npn[matched])
    mn = acc / np.linalg.norm(acc, axis=1, keepdims=True).clip(1e-9)
    rn = np.zeros((len(u), 3)); np.add.at(rn, inv, nr[matched]); rn /= np.linalg.norm(rn, axis=1, keepdims=True).clip(1e-9)
    fa = np.degrees(np.arccos(np.clip((mn * rn).sum(1), -1, 1)))
    big = cnt[inv] >= min_px
    vals = out[matched]; vals[big] = fa[inv][big]; out[matched] = vals
    return out

def erode(m, r=1):
    return cv2.erode(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)

def compare(sc, ph, rend, viz_dir=None):
    objs = sc["objects"]
    isb = np.zeros(len(objs) + 1, bool)
    bld_idx = [i for i, o in enumerate(objs) if o.get("category") in BLD_CATS]
    isb[np.array(bld_idx, int) + 1] = True
    attr = BEVAttr(sc, bld_idx)
    ent = {}
    def E(i):
        return ent.setdefault(int(i), dict(matched=0, nbad=0, dbad=0, bad=0, phantom=0, miss=0, ang=[], dr=[]))
    miss_free = []
    tot = dict(matched=0, nbad=0, dbad=0, bad=0, phantom=0, miss_attr=0, miss_free=0, photo_bld=0)
    perframe = []; PTS = []
    for k, f in enumerate(ph["frames"]):
        f = int(f)
        dr, idx, nr, face = rend[f]
        lid = ph["lidar"][k].astype(np.float32)
        dmono = ph["depth"][k].astype(np.float32)
        hasl = (lid > 0) & (lid >= DMIN) & (lid <= DMAX)
        dp = np.where(hasl, lid, dmono)
        tau = np.where(hasl, TAU_L, TAU_D); gap = np.where(hasl, GAP_L, GAP)
        npn = ph["normal"][k].astype(np.float32); seg = ph["seg"][k]
        m = (ph["mask"][k] | hasl) & (dp >= DMIN) & (dp <= DMAX)
        Rb = isb[idx]
        Pb_raw = np.isin(seg, SEG_BLD)
        Pb = erode(Pb_raw); notPb = erode(~Pb_raw)
        sky = erode(seg == SEG_SKY)

        edge = np.zeros_like(Rb)
        for sh in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            edge |= np.roll(idx, sh, (0, 1)) != idx
        core = ~edge
        matched = m & Rb & Pb & core
        cosang = np.clip((npn * nr).sum(-1), -1, 1)
        ang_px = np.degrees(np.arccos(cosang))
        ang = face_angle(face, matched, npn, nr, ang_px) if NORMAL_MODE == "face" else ang_px
        rel = np.abs(dr - dp) / np.maximum(dp, 1e-3)
        nbad = matched & (ang > ANG_T)
        dtest = hasl | (dp <= MONO_DMAX)
        dbad = matched & (rel > tau) & dtest
        bad = nbad | dbad
        phantom = Rb & core & notPb & (sky | (m & dtest & (dp > dr * (1 + gap))))
        missing = m & Pb & ~Rb & ((dr <= 0) | (dtest & (dr > dp * (1 + gap))))

        vs, us = np.nonzero(missing)
        fr = sc["frames"][f]; fx, fy, cx, cy, W, H = GR.camera_params(sc, fr, ph["W"] / sc["width"])
        c2w = np.array(fr["c2w"], float)
        if len(us):
            z = dp[vs, us]
            Pc = np.stack([(us + .5 - cx) / fx * z, (vs + .5 - cy) / fy * z, z], 1)
            Pw = Pc @ c2w[:3, :3].T + c2w[:3, 3]
            ids, _ = attr.lookup(Pw[:, :2])
            for i in np.unique(ids[ids >= 0]):
                E(i)["miss"] += int((ids == i).sum())
            tot["miss_attr"] += int((ids >= 0).sum()); tot["miss_free"] += int((ids < 0).sum())
            if (ids < 0).any():
                miss_free.append(np.c_[Pw[ids < 0], np.full((ids < 0).sum(), f)])

        typ = np.full(dp.shape, -1, np.int8)
        typ[matched] = 0; typ[bad] = 1; typ[phantom] = 2; typ[missing] = 3
        vv, uu = np.nonzero(typ >= 0)
        sel = np.arange(len(vv))[::3]; vv, uu = vv[sel], uu[sel]
        zz = np.where(typ[vv, uu] == 3, dp[vv, uu], dr[vv, uu])
        if len(vv):
            Pc = np.stack([(uu + .5 - cx) / fx * zz, (vv + .5 - cy) / fy * zz, zz], 1)
            Pw = Pc @ c2w[:3, :3].T + c2w[:3, 3]
            PTS.append(np.c_[Pw, typ[vv, uu], np.full(len(vv), f)].astype(np.float32))

        for name, msk in (("matched", matched), ("nbad", nbad), ("dbad", dbad), ("bad", bad), ("phantom", phantom)):
            ii, cc = np.unique(idx[msk] - 1, return_counts=True)
            for i, c in zip(ii, cc):
                E(i)[name] += int(c)
            tot[name] += int(msk.sum())
        ii = idx[matched] - 1; aa = ang[matched]; rr = (dr / np.maximum(dp, 1e-3))[matched]
        if len(ii):
            sub = np.arange(len(ii))[::7]
            for i in np.unique(ii[sub]):
                s_ = sub[ii[sub] == i]; E(i)["ang"].append(aa[s_]); E(i)["dr"].append(rr[s_])
        tot["photo_bld"] += int((m & Pb).sum())
        perframe.append(dict(frame=f, matched=int(matched.sum()), bad=int(bad.sum()), phantom=int(phantom.sum()),
                             missing=int(missing.sum()), fit=[float(x) for x in ph["fit"][k]]))
        if viz_dir:
            save_viz(viz_dir, f, dp, dr, npn, nr, matched, bad, phantom, missing, Pb_raw, Rb)

    rows = []
    for i, c in ent.items():
        if i < 0 or not isb[i + 1]:
            continue
        o = objs[i]
        sup = c["matched"] + c["phantom"] + c["miss"]
        badn = c["bad"] + c["phantom"] + c["miss"]
        rows.append(dict(id=str(o.get("id")), cat=o.get("category"), support=sup, bad=badn,
                         ratio=round(badn / sup, 4) if sup else 0.0, matched=c["matched"], nbad=c["nbad"], dbad=c["dbad"],
                         phantom=c["phantom"], miss=c["miss"],
                         ang_med=round(float(np.median(np.concatenate(c["ang"]))), 1) if c["ang"] else None,
                         depth_ratio_med=round(float(np.median(np.concatenate(c["dr"]))), 3) if c["dr"] else None,
                         xy=[round(float(v), 2) for v in np.concatenate(footprint(o)).mean(0)] if footprint(o) else None))
    rows.sort(key=lambda r: -r["bad"])
    flagged = [r for r in rows if r["support"] >= FLAG_MIN_PX and r["ratio"] > FLAG_RATIO]
    clusters = cluster_missing(np.concatenate(miss_free) if miss_free else np.zeros((0, 4)))
    sup = tot["matched"] + tot["phantom"] + tot["miss_attr"] + tot["miss_free"]
    badall = tot["bad"] + tot["phantom"] + tot["miss_attr"] + tot["miss_free"]
    scene = dict(incons=round(badall / sup, 4) if sup else None, support=sup, bad_total=badall,
                 normal_bad_rate=round(tot["nbad"] / tot["matched"], 4) if tot["matched"] else None,
                 depth_bad_rate=round(tot["dbad"] / tot["matched"], 4) if tot["matched"] else None,
                 phantom_rate=round(tot["phantom"] / sup, 4) if sup else None,
                 missing_rate=round((tot["miss_attr"] + tot["miss_free"]) / sup, 4) if sup else None,
                 photo_bld_coverage=round(tot["matched"] / tot["photo_bld"], 4) if tot["photo_bld"] else None,
                 n_flagged=len(flagged), n_missing_clusters=len(clusters), **tot)
    return dict(scene=scene, flagged=flagged, missing_clusters=clusters, entities=rows, frames=perframe,
                _pts=np.concatenate(PTS) if PTS else np.zeros((0, 5), np.float32))

def cluster_missing(P, res=2.0, min_px=200):

    if not len(P):
        return []
    from scipy.ndimage import label
    q = np.floor(P[:, :2] / res).astype(int); lo = q.min(0); q -= lo
    Hg, Wg = q[:, 1].max() + 1, q[:, 0].max() + 1
    if Hg * Wg > 4e7:
        return []
    cnt = np.zeros((Hg, Wg), np.int32); np.add.at(cnt, (q[:, 1], q[:, 0]), 1)
    lab, n = label(cnt > 0, structure=np.ones((3, 3)))
    out = []
    li = lab[q[:, 1], q[:, 0]]
    for j in range(1, n + 1):
        s = li == j
        if s.sum() < min_px:
            continue
        pts = P[s]
        out.append(dict(px=int(s.sum()), xy=[round(float(v), 1) for v in pts[:, :2].mean(0)],
                        z_p90=round(float(np.percentile(pts[:, 2], 90)), 1),
                        area_m2=float((lab == j).sum() * res * res), frames=sorted(set(int(x) for x in pts[:, 3]))))
    out.sort(key=lambda c: -c["px"])
    return out

def save_viz(d, f, dp, dr, npn, nr, matched, bad, phantom, missing, Pb, Rb):
    os.makedirs(d, exist_ok=True)
    def nimg(n):
        return ((n * [1, -1, -1] + 1) * 127.5).clip(0, 255).astype(np.uint8)
    H, W = dp.shape
    ov = np.full((H, W, 3), 40, np.uint8)
    ov[Pb] = (90, 90, 90); ov[Rb & ~Pb] = (60, 60, 120)
    ov[matched & ~bad] = (0, 170, 0); ov[bad] = (230, 0, 0); ov[phantom] = (255, 0, 255); ov[missing] = (255, 200, 0)
    dd = lambda x: (255 * np.clip(1 - np.log1p(x) / np.log1p(120), 0, 1) * (x > 0)).astype(np.uint8)
    top = np.concatenate([nimg(npn), nimg(nr)], 1)
    bot = np.concatenate([np.repeat(dd(dp)[..., None], 3, 2), ov], 1)
    Image.fromarray(np.concatenate([top, bot], 0)).save(f"{d}/{f:05d}.png")

class Checker:
    def __init__(self, out, cache=None, device="cuda"):
        self.out = out; self.cache = cache or f"{OUT0}/photo_cache"
        self.photo = Photo(device); self.raster = GR.Raster(device)

    def run(self, scene, key=None, label=None, viz=False, scene_dir=None, force=False):
        key = key or key_from_path(scene)
        label = label or "default"
        op = f"{self.out}/{label}/{key}.json"
        if os.path.exists(op) and not force:
            return json.load(open(op))
        t0 = time.time()
        sc = json.load(open(scene))
        ph = self.photo.get(key, self.cache, sc)
        t1 = time.time()
        frames = [int(f) for f in ph["frames"]]
        rend = render(sc, frames, ph["W"] / sc["width"], self.raster, scene_dir or os.path.dirname(os.path.abspath(scene)))
        t2 = time.time()
        res = compare(sc, ph, rend, f"{self.out}/{label}/viz/{key}" if viz else None)
        t3 = time.time()
        res.update(key=key, label=label, scene_path=scene,
                   scene_sha=hashlib.sha1(open(scene, "rb").read()).hexdigest()[:16],
                   timing=dict(photo_s=round(t1 - t0, 2), render_s=round(t2 - t1, 2), compare_s=round(t3 - t2, 2), total_s=round(t3 - t0, 2)),
                   params=dict(NORMAL_MODE=NORMAL_MODE, MONO_DMAX=MONO_DMAX, N_FRAMES=N_FRAMES, WORK_W=WORK_W, ANG_T=ANG_T, TAU_D=TAU_D, TAU_L=TAU_L, GAP=GAP, GAP_L=GAP_L, DMIN=DMIN, DMAX=DMAX,
                               ATTR_R=ATTR_R, FLAG_RATIO=FLAG_RATIO, FLAG_MIN_PX=FLAG_MIN_PX, BLD_CATS=sorted(BLD_CATS)))
        os.makedirs(os.path.dirname(op), exist_ok=True)
        np.save(op[:-5] + "_pts.npy", res.pop("_pts"))
        json.dump(res, open(op, "w"), indent=1)
        return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene"); ap.add_argument("--key"); ap.add_argument("--label")
    ap.add_argument("--jobs", help="json list of {key, scene, label[, scene_dir]}")
    ap.add_argument("--out", default=f"{OUT0}/runs"); ap.add_argument("--cache")
    ap.add_argument("--viz", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ck = Checker(a.out, a.cache)
    jobs = json.load(open(a.jobs)) if a.jobs else [dict(scene=a.scene, key=a.key, label=a.label)]
    for j in jobs:
        try:
            r = ck.run(j["scene"], j.get("key"), j.get("label"), a.viz or j.get("viz", False), j.get("scene_dir"), a.force)
            s = r["scene"]
            print(f"[pc] {r['label']:>10s} {r['key'][:40]:40s} incons={s['incons']} nbad={s['normal_bad_rate']} "
                  f"dbad={s['depth_bad_rate']} ph={s['phantom_rate']} miss={s['missing_rate']} flagged={s['n_flagged']} "
                  f"mclu={s['n_missing_clusters']} t={r['timing']['total_s']}s", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[pc] FAIL {j} {e}", flush=True)

if __name__ == "__main__":
    main()
