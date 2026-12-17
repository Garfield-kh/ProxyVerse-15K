#!/usr/bin/env python3
"""humans_tc_v17b: temporal human layer. New file per clip  <clip>/humans_tc_v17b.json  (originals untouched).

Per person track (tc_v17 ids: objects_tc_v17.json + tc_v17_meta.inst_layer):
  relative trajectory  Human3R (temporal, multi-person) pelvis in ITS camera frame: 2D ray (projected with our camera) + its depth
                       d_h(f) (REL=raw: Human3R units; REL=scaled: x per-frame scene scale s_t).  Body = Human3R joints (its betas).
                       Scaling the Human3R body about OUR camera centre keeps it image-consistent:  X_j(f) = C(f) + lam(f) (d_h ray + rel_j)
  anchoring            pelvis camera depth D(f) = a * d_h(f) + b  (one similarity per track; piecewise 8 s windows, blended, when longer),
                       weighted IRLS (Tukey) on two anchor kinds, never raw per-frame mask depth as the answer:
                         mask   reliable frames only: mask bbox off the border, mask core (3x3-eroded) has >=20 px AND >=30 % with depth_conf>=2,
                                h_px>=40 -> D = median core depth(conf>=2) + 0.10 m  (allowing border-truncated frames was tried:
                                DL3DV init err_c 0.528 -> 0.542, so not default; env TC_v17B_BORDER_ANCHORS=1)
                         ground feet visible (mask bottom off the border, not occluded by a nearer instance just below), camera >=0.3 m above ground:
                                lam such that the Human3R sole (min SMPL-X vertex) touches the ground z at the person's xy
                                (Oxford/Waymo: structure layer; DL3DV/SpatialVID: ground-class instance depth, fallback z=0 plane)
                       b has a weak zero prior (sigma 1 m); residuals reported per anchor kind.
  gaps                 visible frames without Human3R: linear interpolation of the fitted pelvis if the gap <=1 s, else per-frame anchor
                       (ground-ray foot point if usable, else mask depth), 5-frame median inside such runs; pos_src says which.
  body height          median over reliable frames of lam * Human3R stature (CHAIN_K x joint chain, from ITS betas, scaled by the fit) ;
                       cross-check = mask px height x depth / fy.  Never the pose_v2 1.70 m template.  height_src recorded.
  pose                 every visible frame: tc_v17 pose v2 tiers A/B/C/S_mh (chosen), Human3R-only frames kept as tier S_h3r (lower),
                       short gaps (<=0.5 s) interpolated as tier "interp".  One body per person: every frame is retargeted to the same bone
                       lengths (median bones scaled to the track height); pelvis at the anchored position; feet snapped to ground
                       (lowest foot joint = ground + track foot-joint height measured from Human3R); pre-snap foot-ground residual reported.
python humans_tc_v17b.py --list LIST (ds clip per line) [--sim_weak] [--ground struct|depth] [--rel raw|scaled] [--out_name NAME]
  --sim_weak  (Waymo validation) drop LiDAR depth pixels (depth_lidar>0) so only pseudo depth is used, as in weak datasets.
"""
import os, sys, json, argparse, pickle, time, math
from collections import defaultdict
import numpy as np, cv2

P = (__import__("os").environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/labelpack/pose_v2"); sys.path.insert(0, f"{P}/code/labelpack/pose")
LB = f"{P}/labels"
INTER = f"{LB}/_tc_v17/pose/inter"
H3RAW = f"{LB}/_pose_v2_v16/h3r_raw"
VERSION = "humans_tc_v17b v1 temporal human layer"
PERSON = ('person', 'rider', 'pedestrian', 'bicyclist')
GROUND_KEYS = ('road', 'pavement', 'sidewalk', 'floor', 'ground', 'grass', 'dirt', 'sand', 'terrain', 'gravel',
               'playingfield', 'crosswalk', 'parking', 'path', 'platform', 'rug', 'lane', 'drivable')
CHAIN_K = 1.202
SURF = 0.10
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
FOOTJ = [7, 8, 10, 11]
# body-height calibration on Waymo GT (labels/_tc_v17/tc_v17b/height_calib_waymo.json, 6 pose-v2 clips, LiDAR removed):
# factor = median(GT box height / estimate); in-sample MAE after 0.08-0.09 m (before: anchored +0.25 m bias, mask -0.13 m bias)
HEIGHT_CALIB = {"anchored_h3r": 0.8793, "mask_px_x_depth": 1.0788, "mask_px_x_depth_loose": 1.0921}


def jload(p):
    return json.load(open(p))


def chain(J):
    n = lambda a, b: float(np.linalg.norm(J[a] - J[b]))
    return 0.5 * (n(1, 4) + n(4, 7) + n(2, 5) + n(5, 8)) + n(0, 3) + n(3, 6) + n(6, 9) + n(9, 12) + n(12, 15)


def medfilt(a, k=5):
    a = np.asarray(a, float); h = k // 2; out = a.copy()
    for i in range(len(a)):
        out[i] = np.median(a[max(0, i - h):i + h + 1], axis=0)
    return out


def runs_of(fr, maxgap=1):
    fr = sorted(fr); out = []
    for f in fr:
        if out and f - out[-1][-1] <= maxgap: out[-1].append(f)
        else: out.append([f])
    return out


class Clip:
    def __init__(self, ds, clip, sim_weak=False):
        self.ds, self.clip = ds, clip
        self.d = d = f"{LB}/{ds}/{clip}"
        self.meta = jload(f"{d}/meta.json"); self.cams = jload(f"{d}/cameras.json")
        ob = f"{d}/objects_tc_v17.json" if os.path.exists(f"{d}/objects_tc_v17.json") else f"{d}/objects.json"
        self.obj_file = os.path.basename(ob)
        o = jload(ob); self.objs = o if isinstance(o, list) else o.get("objects", [])
        self.inst_layer = "inst"
        if os.path.exists(f"{d}/tc_v17_meta.json"):
            self.inst_layer = jload(f"{d}/tc_v17_meta.json").get("inst_layer") or "inst"
        self.metric = ds in ("oxspires", "waymo", "nuscenes") or self.meta.get("metric") is True
        self.ms = 1.0 if self.metric else float(self.meta.get("scale_to_metric_est") or 1.0)
        self.dsc = self.meta.get("depth_scale") or 0.001
        self.fps = float(self.meta.get("fps") or 0) or None
        self.W, self.H = self.meta["W"], self.meta["H"]
        self.sim_weak = sim_weak
        self.gids = {x["id"] for x in self.objs if any(k in str(x.get("cls", "")) for k in GROUND_KEYS)}
        self._D, self._I, self._G = {}, {}, {}

    def depth(self, f):
        if f not in self._D:
            D = cv2.imread(f"{self.d}/depth/{f:05d}.png", cv2.IMREAD_UNCHANGED)
            cp = f"{self.d}/depth_conf/{f:05d}.png"
            C = cv2.imread(cp, cv2.IMREAD_UNCHANGED) if os.path.exists(cp) else None
            if D is not None:
                D = D.astype(np.float32) * self.dsc
                if self.sim_weak:
                    lp = f"{self.d}/depth_lidar/{f:05d}.png"
                    if os.path.exists(lp):
                        L = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
                        if L.shape != D.shape: L = cv2.resize(L, (D.shape[1], D.shape[0]), interpolation=cv2.INTER_NEAREST)
                        D = D.copy(); D[L > 0] = 0
            self._D[f] = (D, C)
        return self._D[f]

    def inst(self, f):
        if f not in self._I:
            I = cv2.imread(f"{self.d}/{self.inst_layer}/{f:05d}.png", cv2.IMREAD_UNCHANGED)
            D, _ = self.depth(f)
            if I is not None and D is not None and I.shape != D.shape:
                I = cv2.resize(I, (D.shape[1], D.shape[0]), interpolation=cv2.INTER_NEAREST)
            self._I[f] = I
        return self._I[f]

    def KC(self, f):
        K = np.array(self.cams[f]["K"], float); c2w = np.array(self.cams[f]["c2w"], float)
        return K, c2w

    def ray(self, f, uv):
        K, c2w = self.KC(f)
        return c2w[:3, :3] @ (np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]))   # world dir with camera-z = 1

    def project(self, f, X):
        K, c2w = self.KC(f); w2c = np.linalg.inv(c2w)
        Xc = w2c[:3, :3] @ X + w2c[:3, 3]
        return (K @ Xc)[:2] / Xc[2], Xc[2]

    def ground_pts(self, f):
        if f not in self._G:
            D, _ = self.depth(f); I = self.inst(f)
            if D is None or I is None or not self.gids:
                self._G[f] = np.zeros((0, 3)); return self._G[f]
            m = np.isin(I, list(self.gids)) & (D > 0)
            ii, jj = np.where(m)
            if len(ii) > 3000:
                s = np.random.default_rng(f).choice(len(ii), 3000, replace=False); ii, jj = ii[s], jj[s]
            sx, sy = self.W / D.shape[1], self.H / D.shape[0]
            K, c2w = self.KC(f)
            uv = np.stack([(jj + .5) * sx, (ii + .5) * sy, np.ones(len(ii))], 1)
            Xc = (uv @ np.linalg.inv(K).T) * D[ii, jj][:, None]
            self._G[f] = Xc @ c2w[:3, :3].T + c2w[:3, 3]
        return self._G[f]

    def depth_ground(self, f, xy):
        pts = [self.ground_pts(g) for g in range(max(0, f - 3), min(len(self.cams), f + 4))]
        X = np.concatenate(pts) if pts else np.zeros((0, 3))
        if not len(X): return None
        sel = np.linalg.norm(X[:, :2] - xy, axis=1) * self.ms < 1.5
        return float(np.median(X[sel, 2])) if sel.sum() >= 20 else None


class GroundQ:
    """ground z at (x, y) for frame f: structure layer (if present and mode struct) / ground-class depth / z=0 plane (non-metric worlds)."""
    def __init__(self, C, mode):
        self.C, self.mode = C, mode; self.G = None
        if mode == "struct" and C.meta.get("structure"):
            try:
                from pose_v2 import Ground
                self.G = Ground(C.d, C.meta)
            except Exception as e:
                print("ground load fail", e, flush=True)
        self.cache = {}

    def z(self, f, x, y, zref):
        k = (f, round(x * self.C.ms / 0.5), round(y * self.C.ms / 0.5))
        if k in self.cache: return self.cache[k]
        out = (None, None)
        if self.G is not None:
            gz, src = self.G.z_at(float(x), float(y), float(zref), f)
            if gz is not None: out = (float(gz), f"structure:{src}")
        if out[0] is None:
            dg = self.C.depth_ground(f, np.array([x, y]))
            if dg is not None: out = (dg, "ground_instance_depth")
        if out[0] is None and not self.C.metric:
            out = (0.0, "world_ground_plane_z0")
        self.cache[k] = out
        return out


# ------------------------------------------------------------------------------------------------ per-frame observations
def mask_obs(C, f, oid):
    D, Cf = C.depth(f); I = C.inst(f)
    if D is None or I is None: return None
    m = I == oid
    n = int(m.sum())
    if n < 6: return None
    ys, xs = np.where(m); h, w = I.shape
    sx, sy = C.W / w, C.H / h
    bb = np.array([xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy])
    border = bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2)
    core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if core.sum() < 6: core = m
    v = core & (D > 0)
    good = v & (Cf >= 2) if Cf is not None else v
    o = dict(f=f, bb=bb, h_px=float(bb[3] - bb[1]), border=border, n=n, n_core=int(v.sum()), n_good=int(good.sum()),
             frac_good=float(good.sum() / max(1, v.sum())))
    use = good if good.sum() >= 10 else v
    o["d_med"] = float(np.median(D[use])) if use.sum() >= 4 else None
    o["d_good"] = float(np.median(D[good])) if good.sum() >= 10 else None
    # feet occluded? row band just below the mask bottom, inside the mask columns: nearer instance pixels
    yb = ys.max(); x0, x1 = xs.min(), xs.max() + 1
    band = slice(min(h - 1, yb + 1), min(h, yb + 4))
    occ = False
    if o["d_med"] is not None and yb < h - 2:
        Ib = I[band, x0:x1]; Db = D[band, x0:x1]
        other = (Ib != oid) & (Ib > 0) & (Db > 0) & (Db < o["d_med"] - max(0.5 / C.ms, 0.1 * o["d_med"]))
        other &= ~np.isin(Ib, list(C.gids)) if C.gids else True
        occ = bool(other.mean() > 0.3) if other.size else False
    o["feet_occ"] = occ
    o["feet_vis"] = bool((not occ) and ys.max() < h - 2)
    # depth anchor eligibility: truncation at the image border does not bias the median depth of the visible part
    o["depth_ok"] = bool(o["n_good"] >= 20 and o["frac_good"] >= 0.3 and o["h_px"] >= 40)
    o["reliable"] = bool((not border) and o["n_good"] >= 20 and o["frac_good"] >= 0.3 and o["h_px"] >= 40
                         and bb[0] > 3 and bb[1] > 3 and bb[2] < C.W - 4 and bb[3] < C.H - 4)
    # mask pelvis 2D (fallback only): bbox centre x, 47 % from the top
    o["uv_mask"] = np.array([(bb[0] + bb[2]) / 2, bb[1] + 0.47 * (bb[3] - bb[1])])
    o["uv_bottom"] = np.array([(bb[0] + bb[2]) / 2, bb[3]])
    return o


def h3r_obs(C, r, z, rel_mode, geo):
    """Human3R record (inter pkl) -> pelvis ray, Human3R depth pz (its units), body (Human3R units = SMPL metres).
    Image-consistent body for a pelvis camera depth D (clip units): size_clip = size_h3r * (D / pz) * rho,
    rho = (Human3R focal at full res) / (our fx)."""
    J = np.asarray(r["J_h3r_raw"], float)
    f = r["f"]; uv, D0 = C.project(f, J[0])
    st = float(r.get("scale_t") or 1.0)
    pz = D0 / st                                         # Human3R's own pelvis depth (its units)
    d_h = pz if rel_mode == "raw" else D0                # relative-trajectory signal
    rel = (J - J[0]) * C.ms                              # metres-as-built (Human3R betas body)
    sole = (float(r["h3r_vmin_z"]) - J[0, 2]) * C.ms
    K, _ = C.KC(f)
    rho = 1.0
    if z is not None and geo is not None:
        rho = float(z["focal"][f]) / float(geo["s"]) / K[0, 0]
    i = r.get("h3r_i", r.get("det_i"))
    betas = z["shape"][i].tolist() if (z is not None and i is not None and i < len(z["shape"])) else None
    return dict(f=f, uv=uv, ray=C.ray(f, uv), d_h=d_h, pz=pz, D0=D0, st=st, rho=rho, rel=rel, sole=sole, betas=betas,
                track=r.get("h3r_track"), stature=CHAIN_K * chain(rel))


# ------------------------------------------------------------------------------------------------ fit
def irls(dh, Dobs, sig, b_sig, iters=8):
    """D = a dh + b, weighted Tukey IRLS, zero prior on b."""
    w = 1 / sig ** 2
    a, b = float(np.median(Dobs / dh)), 0.0
    for _ in range(iters):
        r = (Dobs - (a * dh + b)) / sig
        c = 4.685; u = np.clip(np.abs(r) / c, 0, 1); tw = (1 - u ** 2) ** 2
        ww = w * tw
        A = np.array([[np.sum(ww * dh * dh), np.sum(ww * dh)], [np.sum(ww * dh), np.sum(ww) + 1 / b_sig ** 2]])
        y = np.array([np.sum(ww * dh * Dobs), np.sum(ww * Dobs)])
        try:
            a, b = np.linalg.solve(A, y)
        except np.linalg.LinAlgError:
            break
    r = (Dobs - (a * dh + b)) / sig
    inl = np.abs(r) < 4.685 * 0.6
    return float(a), float(b), inl


def fit_track(C, GQ, oid, MO, HO, args):
    """MO: {f: mask obs}, HO: {f: h3r obs}. returns per-frame pelvis world, lam, report."""
    ms = C.ms
    fh = sorted(HO)
    rep = dict(n_vis=len(MO), n_h3r=len(fh))
    sig_g = (0.10 if (GQ.G is not None) else 0.15) / ms
    out = {}
    if len(fh) >= 3:
        # initial xy from mask depth on any frame with h3r
        lam0 = np.median([MO[f]["d_med"] / HO[f]["d_h"] for f in fh if f in MO and MO[f].get("d_med")] or [1.0])
        a, b = lam0, 0.0
        for it in range(3):
            obs = []   # (f, kind, Dobs, sig)
            for f in fh:
                h = HO[f]; m = MO.get(f)
                Dfit = a * h["d_h"] + b
                K, c2w = C.KC(f); cpos = c2w[:3, 3]
                if args.anchors in ("both", "mask", "auto") and m is not None and (m["depth_ok"] if os.environ.get("TC_v17B_BORDER_ANCHORS") else m["reliable"]) and m["d_good"] is not None:
                    Dm = m["d_good"] + SURF / ms
                    obs.append((f, "mask", Dm, max(0.08 * Dm, 0.15 / ms)))
                if args.anchors in ("both", "ground", "auto") and m is not None and m["feet_vis"] and not m["border"]:
                    X = cpos + Dfit * h["ray"]
                    sole_c = h["sole"] * h["rho"] * Dfit / h["pz"]           # sole offset (clip units, image-consistent body)
                    gz, gsrc = GQ.z(f, X[0], X[1], X[2] + sole_c)
                    if gz is None: continue
                    hc = cpos[2] - gz
                    den = h["ray"][2] + h["sole"] * h["rho"] / h["pz"]
                    if hc * ms < 0.3 or den > -1e-4: continue
                    Dg = (gz - cpos[2]) / den
                    if not np.isfinite(Dg) or Dg <= 0 or Dg > 4 * Dfit + 5 / ms: continue
                    fy = K[1, 1]
                    obs.append((f, "ground", Dg, math.hypot(Dg * sig_g / max(hc, 1e-3), Dg * Dg * 3.0 / fy / max(hc, 1e-3)) + 0.03 * Dg))
            if args.anchors == "auto":
                nm = sum(1 for o in obs if o[1] == "mask")
                if nm >= 3: obs = [o for o in obs if o[1] == "mask"]
                rep["anchor_mode"] = "mask (>=3 reliable mask frames)" if nm >= 3 else "ground+mask (<3 reliable mask frames)"
            if not obs: break
            # piecewise windows
            segs = [(fh[0], fh[-1])]
            if C.fps and (fh[-1] - fh[0]) / C.fps > args.seg_s:
                L = int(args.seg_s * C.fps); st_ = int(L / 2)
                segs = [(s, s + L) for s in range(fh[0], fh[-1] - st_ + 1, st_)] or segs
                segs[-1] = (segs[-1][0], fh[-1])
            fits = []
            for s0, s1 in segs:
                sel = [o for o in obs if s0 <= o[0] <= s1]
                if len(sel) < 3: sel = obs
                dh = np.array([HO[o[0]]["d_h"] for o in sel]); Do = np.array([o[2] for o in sel]); sg = np.array([o[3] for o in sel])
                aa, bb_, inl = irls(dh, Do, sg, 1.0 / ms)
                fits.append((s0, s1, aa, bb_, sel, inl))
            if len(fits) == 1:
                a, b = fits[0][2], fits[0][3]
            else:
                a = float(np.median([x[2] for x in fits])); b = float(np.median([x[3] for x in fits]))
        rep["segments"] = [dict(f0=int(s0), f1=int(s1), a=round(aa, 5), b_m=round(bb_ * ms, 3), n_obs=len(sel), n_inlier=int(inl.sum()))
                           for s0, s1, aa, bb_, sel, inl in fits] if obs else []
        rep["n_anchor"] = dict(mask=sum(1 for o in obs if o[1] == "mask"), ground=sum(1 for o in obs if o[1] == "ground")) if obs else {}

        def ab_at(f):
            if not obs or len(fits) == 1: return (fits[0][2], fits[0][3]) if obs else (lam0, 0.0)
            ws, A_, B_ = 0, 0, 0
            for s0, s1, aa, bb_, _, _ in fits:
                c = (s0 + s1) / 2; hw = max(1, (s1 - s0) / 2)
                wv = max(0.0, 1 - abs(f - c) / hw) + 1e-6
                ws += wv; A_ += wv * aa; B_ += wv * bb_
            return A_ / ws, B_ / ws
        for f in fh:
            aa, bb_ = ab_at(f); h = HO[f]
            Dfit = aa * h["d_h"] + bb_
            lam = Dfit / h["d_h"]
            K, c2w = C.KC(f)
            ray = C.ray(f, MO[f]["uv_mask"]) if (args.uv == "mask" and f in MO) else h["ray"]
            out[f] = dict(P=c2w[:3, 3] + Dfit * ray, lam=lam, D=Dfit, src="h3r_fit")
        # residuals
        res = defaultdict(list)
        for o in (obs or []):
            Dfit = out[o[0]]["D"]; res[o[1]].append((o[2] - Dfit) * ms)
        rep["resid_m"] = {k: dict(n=len(v), med_abs=round(float(np.median(np.abs(v))), 3), p90_abs=round(float(np.percentile(np.abs(v), 90)), 3),
                                  med_rel=round(float(np.median([abs(x) / max(out[o[0]]["D"] * ms, 1e-3) for x, o in zip(v, [oo for oo in obs if oo[1] == k])])), 4))
                          for k, v in res.items()}
        rep["model"] = "D = a*d_h + b (rel=%s), Tukey IRLS, b prior 1 m" % args.rel
    else:
        rep["model"] = "anchor_only (Human3R frames < 3)"
    # gaps / anchor-only frames
    vis = sorted(MO)
    gapmax = int(round((C.fps or 5.0) * 1.0))
    have = sorted(out)
    for f in vis:
        if f in out: continue
        prv = [g for g in have if g < f]; nxt = [g for g in have if g > f]
        if prv and nxt and nxt[0] - prv[-1] <= gapmax + 1:
            g0, g1 = prv[-1], nxt[0]; t = (f - g0) / (g1 - g0)
            out[f] = dict(P=(1 - t) * out[g0]["P"] + t * out[g1]["P"], lam=None, D=None, src="interp")
    ao = []; aobs = {}
    sig_g_ao = (0.10 if (GQ.G is not None) else 0.15) / ms
    for f in vis:
        if f in out: continue
        m = MO[f]; K, c2w = C.KC(f); cpos = c2w[:3, 3]
        cands = []   # (depth along camera z, sigma, src)
        if m["d_med"] is not None:
            Dm = m["d_med"] + SURF / ms
            cands.append((Dm, max(0.08 * Dm, 0.15 / ms) * (1.0 if m["reliable"] else 2.0), "mask_depth"))
        if m["feet_vis"] and not m["border"] and not (args.anchors == "auto" and m["reliable"] and m["d_good"] is not None):
            rb = C.ray(f, m["uv_bottom"])
            Dm0 = m["d_med"] or 5 / ms
            X0 = cpos + Dm0 * rb
            gz, gsrc = GQ.z(f, X0[0], X0[1], X0[2])
            if gz is not None and (cpos[2] - gz) * ms >= 0.3 and rb[2] < -1e-3:
                t = (gz - cpos[2]) / rb[2]
                if t > 0 and t < 4 * Dm0 + 5 / ms:
                    hc = cpos[2] - gz
                    cands.append((t, math.hypot(t * sig_g_ao / hc, t * t * 3.0 / K[1, 1] / hc) + 0.05 * t, "ground_ray"))
        if not cands: continue
        w = np.array([1 / c[1] ** 2 for c in cands]); Dv = np.array([c[0] for c in cands])
        if len(cands) == 2 and abs(Dv[0] - Dv[1]) > 3 * math.hypot(cands[0][1], cands[1][1]):
            k = int(np.argmin([c[1] for c in cands])); Df, sf, src = cands[k][0], cands[k][1], "anchor_" + cands[k][2]
        else:
            Df = float((w * Dv).sum() / w.sum()); sf = float(1 / math.sqrt(w.sum())); src = "anchor_" + ("fused" if len(cands) == 2 else cands[0][2])
        out[f] = dict(P=cpos + Df * C.ray(f, m["uv_mask"]), lam=None, D=None, src=src, sig=sf); ao.append(f)
    # robust local-linear smoothing of anchor-only runs (window +-2 s, Tukey on residual / sigma); gaps > 1 s split runs
    hw = max(2, int(round((C.fps or 5.0) * float(os.environ.get("TC_v17B_HW", "2.0")))))
    for run in runs_of(ao, maxgap=max(1, hw // 2)):
        if len(run) < 3 or os.environ.get("TC_v17B_NOSMOOTH"): continue
        F = np.array(run, float); X = np.array([out[f]["P"] for f in run]); S = np.array([out[f]["sig"] for f in run])
        Xs = X.copy()
        for i, f in enumerate(run):
            sel = np.abs(F - f) <= hw
            if sel.sum() < 3: continue
            ff = F[sel] - f; XX = X[sel]; ww = 1 / S[sel] ** 2
            A = np.stack([np.ones_like(ff), ff], 1)
            for _ in range(5):
                Wd = np.sqrt(ww)[:, None]
                coef, *_ = np.linalg.lstsq(A * Wd, XX * Wd, rcond=None)
                r = np.linalg.norm(XX - A @ coef, axis=1) / S[sel]
                u = np.clip(r / 4.685, 0, 1); ww = (1 / S[sel] ** 2) * (1 - u ** 2) ** 2 + 1e-12
            Xs[i] = coef[0]
        for i, f in enumerate(run):
            out[f]["P"] = Xs[i]; out[f]["src"] = out[f]["src"] + "+smooth"
    # final pass over the whole track: robust local-linear (+-1 s) with per-source sigma, so source switches do not jump
    fa = sorted(out)
    if len(fa) >= 5 and not os.environ.get("TC_v17B_NOSMOOTH"):
        def sig_of(f):
            v = out[f]; K, c2w = C.KC(f); Dz = float(np.linalg.inv(c2w)[2, :3] @ v["P"] + np.linalg.inv(c2w)[2, 3])
            if v["src"] == "h3r_fit": return max(0.03 * Dz, 0.05 / ms)
            if v["src"] == "interp": return max(0.06 * Dz, 0.08 / ms)
            return max(v.get("sig") or 0.1 * Dz, 0.1 / ms)
        F = np.array(fa, float); X = np.array([out[f]["P"] for f in fa]); S = np.array([sig_of(f) for f in fa])
        Xs = X.copy()
        for run in runs_of(fa, maxgap=hw):
            idx = np.array([fa.index(f) for f in run])
            for i in idx:
                sel = idx[np.abs(F[idx] - F[i]) <= hw]
                if len(sel) < 3: continue
                ff = F[sel] - F[i]; XX = X[sel]; w0 = 1 / S[sel] ** 2; ww = w0.copy()
                A = np.stack([np.ones_like(ff), ff], 1)
                for _ in range(5):
                    Wd = np.sqrt(ww)[:, None]
                    coef, *_ = np.linalg.lstsq(A * Wd, XX * Wd, rcond=None)
                    r = np.linalg.norm(XX - A @ coef, axis=1) / S[sel]
                    u = np.clip(r / 4.685, 0, 1); ww = w0 * (1 - u ** 2) ** 2 + 1e-12
                Xs[i] = coef[0]
        for i, f in enumerate(fa):
            out[f]["P"] = Xs[i]
        rep["final_smooth"] = "robust local-linear +-2 s (Waymo-validated: 0.5/1/2 s tried), sigma by source (h3r_fit 3 %, interp 6 %, anchors own)"
    rep["pos_src"] = {s: sum(1 for v in out.values() if v["src"] == s) for s in {v["src"] for v in out.values()}}
    return out, rep


# ------------------------------------------------------------------------------------------------ pose
def retarget(rel, L):
    """rel: 24x3 pelvis-relative (metres); L: 24 bone lengths (metres, L[0]=0)."""
    out = np.zeros_like(rel)
    for j in range(1, 24):
        p = PAR[j]; v = rel[j] - rel[p]; n = np.linalg.norm(v)
        out[j] = out[p] + (v / n * L[j] if n > 1e-6 else v)
    return out


def bones(rel):
    return np.array([0.0] + [np.linalg.norm(rel[j] - rel[PAR[j]]) for j in range(1, 24)])


def process_clip(ds, clip, args):
    t0 = time.time()
    C = Clip(ds, clip, sim_weak=args.sim_weak)
    GQ = GroundQ(C, args.ground)
    ms = C.ms
    pk = f"{INTER}/{ds}/{clip}.pkl"
    I = pickle.load(open(pk, "rb")) if os.path.exists(pk) else None
    zp = f"{H3RAW}/{ds}/{clip}.npz"
    z = dict(np.load(zp, allow_pickle=True)) if os.path.exists(zp) else None
    geo = json.loads(str(z["geo"])) if z is not None else None
    pp = f"{C.d}/humans_pose_v2_tc_v17.json"
    if not os.path.exists(pp): pp = f"{C.d}/humans_pose_v2.json"
    PJ = jload(pp) if os.path.exists(pp) else None
    poses = {}
    if PJ:
        for pr in PJ["persons"]:
            for x in pr["frames"]:
                J = None; tier = x.get("tier")
                ch = x.get("chosen")
                if ch and ch.get("kp3d_world"): J = np.array(ch["kp3d_world"], float)[:24]
                elif tier == "S_h3r" and x.get("human3r", {}).get("kp3d_world_anchored"):
                    J = np.array(x["human3r"]["kp3d_world_anchored"], float)[:24]
                if J is not None: poses[(pr["id"], x["f"])] = (tier, J)
    # Multi-HMR crops at hmin 40 px (tc_v17b GPU step): per-frame poses for frames neither pose v2 nor Human3R covers -> tier S_mh40
    mh40 = {}
    p40 = f"{LB}/_tc_v17/tc_v17b/mh_raw40/{ds}/{clip}.npz"
    if os.path.exists(p40):
        from pose_post import MAX_MATCH, MIN_SCORE
        R4 = dict(np.load(p40, allow_pickle=True))
        IB = {(int(r[1]), int(r[0])): r[2:6] for r in R4["inst_boxes"]}
        for i in range(len(R4["oid"])):
            oid_, f_ = int(R4["oid"][i]), int(R4["frame"][i]); bb = IB.get((oid_, f_))
            if bb is None or R4["match"][i] > MAX_MATCH or R4["score"][i] < MIN_SCORE: continue
            uv = R4["j2d_full"][i][:22]; w, h = bb[2] - bb[0], bb[3] - bb[1]
            ins = float(((uv[:, 0] >= bb[0] - .15 * w) & (uv[:, 0] <= bb[2] + .15 * w) & (uv[:, 1] >= bb[1] - .1 * h) & (uv[:, 1] <= bb[3] + .1 * h)).mean())
            if ins < 0.6: continue
            jc = R4["j3d_cam"][i].astype(np.float64)[:24]
            c2w = np.array(C.cams[f_]["c2w"], float)
            mh40[(oid_, f_)] = (jc - jc[0]) @ c2w[:3, :3].T      # metres, world-oriented
    persons = [o for o in C.objs if o.get("cls") in PERSON and o.get("kind", "dynamic") != "static"]
    nF = len(C.cams)
    recs = I["recs"] if I else {}
    out_p = []; summ = defaultdict(int)
    for o in persons:
        oid = o["id"]
        MO = {}
        for f in range(nF):
            m = mask_obs(C, f, oid)
            if m is not None: MO[f] = m
        if not MO: continue
        HO = {}
        for (rid, f), r in recs.items():
            if rid == oid and r.get("has_h3r") and f in MO:
                try:
                    HO[f] = h3r_obs(C, r, z, args.rel, geo)
                except Exception:
                    pass
        fit, rep = fit_track(C, GQ, oid, MO, HO, args)
        # height
        relf = [f for f in HO if f in fit and fit[f]["lam"] is not None and MO[f]["reliable"] and MO[f]["feet_vis"]]
        allf = [f for f in HO if f in fit and fit[f]["lam"] is not None]
        def H_anch(f):
            # image-consistent stature at the anchored depth: stature_h3r * (D / pz) * rho, in metres
            return HO[f]["stature"] * (fit[f]["D"] / HO[f]["pz"]) * HO[f]["rho"] * ms
        Hc = dict()
        ha = [H_anch(f) for f in (relf if len(relf) >= 3 else allf)]
        if ha: Hc["anchored_h3r"] = dict(med=float(np.median(ha)), n=len(ha), frames="reliable" if len(relf) >= 3 else "all_h3r",
                                         cv=float(np.std(ha) / max(np.mean(ha), 1e-6)))
        hb = []
        for f, m in MO.items():
            if m["reliable"] and m["feet_vis"] and f in fit:
                K, c2w = C.KC(f); _, dz = C.project(f, fit[f]["P"])
                hb.append(m["h_px"] * dz * ms / K[1, 1])
        if hb: Hc["mask_px_x_depth"] = dict(med=float(np.median(hb)), n=len(hb))
        hl = []
        for f, m in MO.items():
            if (not m["border"]) and m["feet_vis"] and f in fit and m["h_px"] >= 40:
                K, c2w = C.KC(f); _, dz = C.project(f, fit[f]["P"])
                hl.append(m["h_px"] * dz * ms / K[1, 1])
        if hl: Hc["mask_px_x_depth_loose"] = dict(med=float(np.median(hl)), n=len(hl), note="non-border, feet visible, h_px>=40 (no depth-conf requirement)")
        Hraw = [HO[f]["stature"] for f in HO]
        if Hraw: Hc["h3r_raw_stature_template_units"] = dict(med=float(np.median(Hraw)), note="Human3R stature from its betas in its own units, not used")
        tr = [t for t in (o.get("track") or []) if t.get("f", -1) >= 0]
        if tr: Hc["objects_tc_v17_box"] = dict(med=float(np.median([t["size"][2] for t in tr]) * ms), n=len(tr))
        # priority = measurement quality; a candidate is used only inside the physical range of adult+child stature [1.0, 2.2] m
        # (physical constraint, not a default value); if none is inside, the primary is kept and flagged.
        for k_, f_ in HEIGHT_CALIB.items():
            if k_ in Hc:
                Hc[k_]["med_raw"] = Hc[k_]["med"]; Hc[k_]["calib_factor_waymo"] = f_; Hc[k_]["med"] = Hc[k_]["med_raw"] * f_
        order = [("anchored_h3r", "anchored_h3r_" + Hc["anchored_h3r"]["frames"] if "anchored_h3r" in Hc else None),
                 ("mask_px_x_depth", "mask_px_x_depth"), ("mask_px_x_depth_loose", "mask_px_x_depth_loose"), ("objects_tc_v17_box", "objects_tc_v17_box")]
        avail = [(k, nm) for k, nm in order if k in Hc]
        Hm, hsrc, hflag = None, None, None
        for k, nm in avail:
            if 1.0 <= Hc[k]["med"] <= 2.2:
                Hm, hsrc = Hc[k]["med"], nm; break
        if Hm is None and avail:
            Hm, hsrc, hflag = Hc[avail[0][0]]["med"], avail[0][1], "implausible_no_candidate_in_1.0-2.2m"
        elif avail and hsrc != avail[0][1]:
            hflag = f"primary {avail[0][1]}={Hc[avail[0][0]]['med']:.2f} m outside 1.0-2.2 m -> next candidate"
        if Hm is None: continue
        # bones
        rels = []
        for f in MO:
            if (oid, f) in poses: rels.append((poses[(oid, f)][1] - poses[(oid, f)][1][0]) * ms)
            elif f in HO: rels.append(HO[f]["rel"])
            elif (oid, f) in mh40: rels.append(mh40[(oid, f)])
        Lb = np.median([bones(r) for r in rels], 0) if rels else None
        if Lb is not None:
            st0 = CHAIN_K * chain(retarget(rels[0], Lb)); Lb = Lb * Hm / max(st0, 1e-6)
        foot_off = np.median([(HO[f]["rel"][FOOTJ, 2].min() - HO[f]["sole"]) * Hm / max(HO[f]["stature"], 1e-6) for f in HO]) if HO else 0.04
        foot_off = float(np.clip(foot_off, 0.0, 0.15))
        frames = []; pf = sorted(fit)
        # pose per frame (+ interp of short gaps)
        posed = {f: poses[(oid, f)] for f in pf if (oid, f) in poses}
        for f in pf:
            if f in HO and f not in posed: posed[f] = ("S_h3r", None)
        gp = int(round((C.fps or 5.0) * 0.5))
        for f in pf:
            v = fit[f]; m = MO[f]
            tier = None; rel = None
            if (oid, f) in poses:
                tier, J = poses[(oid, f)]; rel = (J - J[0]) * ms
            elif f in HO:
                tier, rel = "S_h3r", HO[f]["rel"]
            elif (oid, f) in mh40:
                tier, rel = "S_mh40", mh40[(oid, f)]
            else:
                hasp = lambda g: (oid, g) in poses or g in HO or (oid, g) in mh40
                pv = [g for g in pf if g < f and hasp(g) and f - g <= gp]
                nx = [g for g in pf if g > f and hasp(g) and g - f <= gp]
                if pv and nx:
                    def rel_of(g):
                        if (oid, g) in poses: return (poses[(oid, g)][1] - poses[(oid, g)][1][0]) * ms
                        return HO[g]["rel"] if g in HO else mh40[(oid, g)]
                    t = (f - pv[-1]) / (nx[0] - pv[-1]); rel = (1 - t) * rel_of(pv[-1]) + t * rel_of(nx[0]); tier = "interp"
            P_ = v["P"].copy()
            gz, gsrc = GQ.z(f, P_[0], P_[1], P_[2] - 0.9 / ms)
            fr = dict(f=int(f), pos_src=v["src"], tier=tier or "none", h_px=round(m["h_px"], 1), reliable=m["reliable"])
            if rel is not None and Lb is not None:
                Jr = retarget(rel, Lb) / ms
                Jw = Jr + P_
                lowest = Jw[FOOTJ, 2].min()
                if gz is not None:
                    pre = (lowest - foot_off / ms) - gz
                    fr["foot_ground_pre_m"] = round(float(pre * ms), 3)
                    Jw[:, 2] -= pre; P_ = P_.copy(); P_[2] -= pre
                fr["kp3d_world"] = np.round(Jw, 4).tolist()
            elif gz is not None:
                # no pose: pelvis height from the track body proportion (pelvis at 0.53 H above the sole is NOT assumed: keep fitted z, report residual)
                fr["foot_ground_pre_m"] = None
            fr["pelvis_world"] = np.round(P_, 4).tolist()
            fr["ground_z"] = None if gz is None else round(float(gz), 4); fr["ground_src"] = gsrc
            if gz is not None:
                fr["box"] = dict(center=[float(P_[0]), float(P_[1]), float(gz + Hm / ms / 2)], size=[0.5 / ms, 0.35 / ms, Hm / ms])
            if v.get("lam") is not None: fr["fit_D"] = round(float(v["D"]), 4)
            frames.append(fr)
            summ["frames"] += 1; summ[f"tier_{fr['tier']}"] += 1; summ[f"pos_{fr['pos_src']}"] += 1
        betas = [HO[f]["betas"] for f in HO if HO[f]["betas"] is not None]
        out_p.append(dict(id=oid, cls=o.get("cls"), height_m=round(Hm, 3), height_src=hsrc, height_flag=hflag,
                          height_candidates={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in Hc.items()},
                          shape=dict(betas_median_h3r=np.round(np.median(betas, 0), 4).tolist() if betas else None,
                                     bone_lengths_m=None if Lb is None else np.round(Lb, 4).tolist(), foot_joint_height_m=round(foot_off, 3),
                                     note="one body per person: every frame retargeted to bone_lengths_m (median bones scaled to height_m)"),
                          fit=rep, h3r_tracks=sorted({int(HO[f]["track"]) for f in HO if HO[f]["track"] is not None}), frames=frames))
    res = dict(version=VERSION, dataset=ds, clip=clip, objects_file=C.obj_file, inst_layer=C.inst_layer, pose_file=os.path.basename(pp) if PJ else None,
               human3r_inter=pk if I else None, metric=C.metric, metric_scale_used=ms,
               units="clip world units (metres = units x metric_scale_used)", coords="clip world (same as cameras.json / objects)",
               options=dict(sim_weak=args.sim_weak, ground=args.ground, rel=args.rel, seg_s=args.seg_s, anchors=args.anchors, uv=args.uv),
               joint_names=['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
                            'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow',
                            'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand'], parents=PAR,
               tier_def="A/B/C/S_mh as humans_pose_v2_tc_v17 (calib_v2); S_h3r = Human3R only (kept, lower); S_mh40 = Multi-HMR crop only, 40-80 px frames (tc_v17b GPU step, lowest model tier); interp = <=0.5 s gap; none = no pose",
               summary=dict(summ), persons=out_p, sec=round(time.time() - t0, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--sim_weak", action="store_true")
    ap.add_argument("--ground", default="struct", choices=["struct", "depth"]); ap.add_argument("--rel", default="raw", choices=["raw", "scaled"])
    ap.add_argument("--seg_s", type=float, default=8.0)
    ap.add_argument("--anchors", default="auto", choices=["auto", "both", "mask", "ground"]); ap.add_argument("--uv", default="mask", choices=["mask", "h3r"]); ap.add_argument("--out_name", default="humans_tc_v17b.json")
    ap.add_argument("--out_dir", default=None, help="write to OUT_DIR/<ds>/<clip>.json instead of the clip dir (validation variants)")
    a = ap.parse_args()
    for l in open(a.list):
        if not l.strip(): continue
        ds, clip = l.split()[:2]
        try:
            R = process_clip(ds, clip, a)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", ds, clip, e, flush=True); continue
        if a.out_dir:
            os.makedirs(f"{a.out_dir}/{ds}", exist_ok=True); p = f"{a.out_dir}/{ds}/{clip}.json"
        else:
            p = f"{LB}/{ds}/{clip}/{a.out_name}"
        assert os.path.basename(p) not in ("humans_pose_v2.json", "humans_pose_v2_tc_v17.json", "objects.json", "objects_tc_v17.json")
        tmp = p + ".tmp"; json.dump(R, open(tmp, "w")); os.replace(tmp, p)
        print(ds, clip, "persons", len(R["persons"]), json.dumps(R["summary"]), R["sec"], "s", flush=True)


if __name__ == "__main__":
    main()
