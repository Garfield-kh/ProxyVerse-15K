#!/usr/bin/env python3
"""Clip-level object trajectory query head. One query = one object; the network outputs the
whole trajectory of the object inside a clip of N = 8 frames (gap 3): class score, one shared size, per-frame centre / yaw / visibility.
Input = the clip cache of proxyverse_v2p/infer/traj_cache.py (frozen Pi3X + frozen dense head: stride-14 features, Pi3X depth, dense peaks, labels).
Common frame = camera of the clip's middle frame (index N//2) as origin, gravity aligned (x = camera forward projected on the ground
plane, y = left, z = up); poses are the dataset poses.
  queries   = dense heat-map peaks of the anchor frames (default 0 / N//2 / N-1), per-class quota, no cross-frame de-duplication;
              initial trajectory = the peak's 3D centre (lifted into the common frame) held constant over the clip.
  dn group  = (training only) ground-truth objects with noise on the position (line of sight sigma = 7 % of the depth), separate group,
              no attention between the two groups, own losses. Diagnostic: can the head pull a perturbed position back.
  layer     = (a) trajectory-guided sampling: project the current per-frame centre into every frame, sample features + Pi3X depth on a
              3x3 neighbourhood at two scales; explicit inputs: sampled 3D point - predicted centre, viewing ray, time, valid mask
              (b) per-frame pooling + temporal encoder over the N frames (c) self-attention among queries (d) residuals.
  matching  = Hungarian per clip within the class; first --fixed_steps steps: fixed assignment from the initial positions.
  losses    = focal (score), per-frame centre Huber (kept frames 1, filtered frames 0.3, unlabelled frames 0), velocity difference Huber
              (0.01), size, yaw (double angle), visibility BCE. Deep supervision over the layers.
commands: cover (candidate coverage of gt trajectories), gate1 (gradient path self-check), train.  Inference / stitching: proxyverse_v2p/post/stitch_core.py
"""
import argparse, glob, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
A5 = ["vehicle", "person", "two_wheeler", "cone", "barrier"]
MEAN_LWH = [[4.6, 1.95, 1.7], [0.7, 0.6, 1.7], [1.8, 0.7, 1.5], [0.4, 0.4, 0.7], [2.0, 0.6, 1.0]]


# ------------------------------------------------------------------ data
def common_T(c2w, mid):
    """c2w [N,4,4] (world z up, OpenCV camera) -> T_c2m [N,4,4]: camera -> common frame (origin = camera `mid`, x = its forward on the ground)"""
    o = c2w[mid, :3, 3]; f = c2w[mid, :3, 2].copy(); f[2] = 0; f /= max(np.linalg.norm(f), 1e-9)
    Rm = np.stack([f, np.cross([0, 0, 1.0], f), [0, 0, 1.0]], 1)           # common -> world
    Tw2m = np.eye(4); Tw2m[:3, :3] = Rm.T; Tw2m[:3, 3] = -Rm.T @ o
    return Tw2m[None] @ c2w, Tw2m


class Bucket:
    pass


def load_cache(root, keys=None, max_clips=0, dev="cuda", seed=0, verbose=True):
    """-> list of buckets (one per feature-map shape) with everything on the GPU"""
    cfg = json.load(open(os.path.join(root, "cache_cfg.json"))); N = cfg["N"]; mid = N // 2
    cfg.setdefault("mean_lwh", MEAN_LWH[:len(cfg["cls"])]); cfg.setdefault("vis", [False] * len(cfg["cls"])); cfg.setdefault("word", ["car", "person", "bicycle", "traffic cone", "barrier"])
    ds = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isfile(os.path.join(d, "meta.npz")))
    if keys is not None: ds = [d for d in ds if os.path.basename(d) in keys]
    rng = np.random.default_rng(seed); per = {}
    sel = None
    if max_clips:      # a fixed small subset of clips, spread over the segments
        allc = [(d, ci) for d in ds for ci in range(len(np.load(os.path.join(d, "meta.npz"))["starts"]))]
        pick = rng.choice(len(allc), min(max_clips, len(allc)), replace=False); sel = {}
        for p in pick: sel.setdefault(allc[p][0], []).append(allc[p][1])
        ds = sorted(sel)
    t0 = time.time()
    for d in ds:
        m = np.load(os.path.join(d, "meta.npz")); key = os.path.basename(d)
        cl = np.array(sorted(sel[d])) if sel is not None else np.arange(len(m["starts"]))
        mem = np.load(os.path.join(d, "mem.npy"), mmap_mode="r"); z = np.load(os.path.join(d, "z.npy"), mmap_mode="r")
        hw = tuple(mem.shape[-2:]); b = per.setdefault(hw, dict(mem=[], z=[], K=[], T=[], trel=[], pk=[], gt=[], key=[], ci=[], Tw2m=[], fidx=[]))
        b["mem"].append(torch.from_numpy(np.ascontiguousarray(mem[cl]))); b["z"].append(torch.from_numpy(np.ascontiguousarray(z[cl])))
        b["K"].append(m["K"][cl]); fps = float(m["fps"]); gt = m["gt"]; order = np.argsort(gt[:, 0], kind="stable"); gt = gt[order]
        bounds = np.searchsorted(gt[:, 0], np.arange(len(m["starts"]) + 1))
        b["hw_in"] = tuple(int(x) for x in m["hw"])
        for ci in cl:
            T, Tw2m = common_T(m["c2w"][ci].astype(np.float64), mid); b["T"].append(T); b["Tw2m"].append(Tw2m)
            b["trel"].append((m["fidx"][ci] - m["fidx"][ci][mid]) / fps); b["fidx"].append(m["fidx"][ci])
            pk = m["pk"][ci].astype(np.float64)                         # [N,C,k,9]
            pos = np.einsum("nij,nckj->ncki", T[:, :3, :3], pk[..., 1:4]) + T[:, None, None, :3, 3]
            th = pk[..., 7]; dv = np.einsum("nij,nckj->ncki", T[:, :3, :3], np.stack([np.sin(th), 0 * th, np.cos(th)], -1))
            b["pk"].append(np.concatenate([pk[..., :1], pos, pk[..., 4:7], np.arctan2(dv[..., 1], dv[..., 0])[..., None]], -1))   # score pos lwh psi
            g = gt[bounds[ci]:bounds[ci + 1]]; ids, inv = np.unique(g[:, 11], return_inverse=True); G = len(ids)
            has = np.zeros((G, N), bool); reason = -np.ones((G, N)); gpos = np.zeros((G, N, 3)); psi = np.zeros((G, N)); lwh = np.zeros((G, 3)); cls = np.zeros(G)
            if G:
                n = g[:, 1].astype(int); Tn = T[n]
                has[inv, n] = True; reason[inv, n] = g[:, 3]
                gpos[inv, n] = np.einsum("rij,rj->ri", Tn[:, :3, :3], g[:, 4:7]) + Tn[:, :3, 3]
                dv = np.einsum("rij,rj->ri", Tn[:, :3, :3], np.stack([np.sin(g[:, 10]), 0 * g[:, 10], np.cos(g[:, 10])], -1)); psi[inv, n] = np.arctan2(dv[:, 1], dv[:, 0])
                for k in range(G): lwh[k] = np.median(g[inv == k, 7:10], 0)
                cls[inv] = g[:, 2]
            b["gt"].append(dict(pos=gpos, has=has, reason=reason, psi=psi, lwh=np.maximum(lwh, 0.05), cls=cls, id=ids))
            b["key"].append(key); b["ci"].append(int(ci))
    out = []
    for hw, b in sorted(per.items()):
        B = Bucket(); B.hw = hw; B.hw_in = b["hw_in"]; B.N = N; B.mid = mid; B.key = b["key"]; B.ci = b["ci"]; B.Tw2m = np.stack(b["Tw2m"]); B.fidx = np.stack(b["fidx"])
        B.mem = torch.cat(b["mem"]).to(dev); B.z = torch.cat(b["z"]).to(dev)
        B.K = torch.from_numpy(np.concatenate(b["K"])).float().to(dev); B.T = torch.from_numpy(np.stack(b["T"])).float().to(dev)
        B.trel = torch.from_numpy(np.stack(b["trel"])).float().to(dev); B.pk = torch.from_numpy(np.stack(b["pk"])).float().to(dev)
        B.gt = [{k: torch.from_numpy(np.asarray(v)).to(dev) for k, v in g.items()} for g in b["gt"]]
        for g in B.gt:
            for k in ("pos", "psi", "lwh"): g[k] = g[k].float()
            g["cls"] = g["cls"].long(); g["reason"] = g["reason"].long()
        B.n = len(B.key); B.vis = torch.tensor(cfg["vis"], device=dev); out.append(B)
        if verbose: print("bucket", hw, "clips", B.n, "segments", len(set(B.key)), f"{time.time() - t0:.0f}s", flush=True)
    return out, cfg


def pad_gt(bk, idx):
    gs = [bk.gt[i] for i in idx]; B = len(gs); G = max(1, max(len(g["cls"]) for g in gs)); N = bk.N; dev = bk.K.device
    o = dict(pos=torch.zeros(B, G, N, 3, device=dev), has=torch.zeros(B, G, N, dtype=torch.bool, device=dev), reason=-torch.ones(B, G, N, dtype=torch.long, device=dev),
             psi=torch.zeros(B, G, N, device=dev), lwh=torch.ones(B, G, 3, device=dev), cls=-torch.ones(B, G, dtype=torch.long, device=dev))
    for b, g in enumerate(gs):
        n = len(g["cls"])
        for k in o: o[k][b, :n] = g[k]
    o["kept"] = (o["reason"] == 0) | ((o["reason"] == 6) & bk.vis[o["cls"].clamp(min=0)][:, :, None])      # reason 6 (partly in frame) counts for the static classes
    o["pos_obj"] = o["kept"].any(2)                                  # positive target: at least one kept frame in the clip
    o["ign_obj"] = o["has"].any(2) & ~o["pos_obj"]
    # position at every frame, filled from the nearest labelled frame (for the initial / fixed assignment and the ignore test)
    t = torch.arange(N, device=dev); d = (t[None, None, :, None] - t[None, None, None, :]).abs().float() + (~o["has"])[:, :, None, :] * 1e3
    nn_ = d.argmin(3); o["fill"] = torch.gather(o["pos"], 2, nn_[..., None].expand(-1, -1, -1, 3))
    return o


def build_cand(bk, idx, anchors, quota):
    """-> dict of [B,Q,...]: initial position (common frame), yaw, size, score, class, anchor frame"""
    pk = bk.pk[idx]; B = len(idx); parts = []; cls = []; anc = []
    for a in anchors:
        for c, q in enumerate(quota):
            if q: parts.append(pk[:, a, c, :q]); cls += [c] * q; anc += [a] * q
    p = torch.cat(parts, 1); dev = p.device
    return dict(pos=p[..., 1:4], lwh=p[..., 4:7].clamp(min=0.05), psi=p[..., 7], logit=torch.logit(p[..., 0].clamp(1e-4, 1 - 1e-4)),
                cls=torch.tensor(cls, device=dev)[None].expand(B, -1), anc=torch.tensor(anc, device=dev)[None].expand(B, -1),
                valid=torch.ones(B, p.shape[1], dtype=torch.bool, device=dev))


def build_dn(bk, idx, gt, T, los=0.07, lat=0.3, gen=None):
    """ground truth + noise queries (one per positive object); -> dict like build_cand plus gi (index of the object)"""
    B, G, N = gt["has"].shape; dev = T.device
    kept = gt["kept"].float(); a = torch.multinomial((kept + 1e-6 * (kept.sum(2, keepdim=True) == 0)).reshape(B * G, N), 1, generator=gen).reshape(B, G)   # a random kept frame
    p = torch.gather(gt["pos"], 2, a[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
    o = torch.gather(T[:, :, :3, 3], 1, a[..., None].expand(-1, -1, 3)); r = p - o; dep = r.norm(dim=-1, keepdim=True).clamp(min=1.0)
    rn = lambda *s: torch.randn(*s, device=dev, generator=gen)
    p = p + r / dep * rn(B, G, 1) * los * dep + rn(B, G, 3) * (lat + 0.01 * dep)
    psi = torch.gather(gt["psi"], 2, a[..., None])[..., 0] + 0.3 * rn(B, G)
    return dict(pos=p, lwh=gt["lwh"] * torch.exp(0.15 * rn(B, G, 3)), psi=psi, logit=torch.zeros(B, G, device=dev), cls=gt["cls"].clamp(min=0), anc=a,
                valid=gt["pos_obj"], gi=torch.arange(G, device=dev)[None].expand(B, -1))


# ------------------------------------------------------------------ model
def mlp(i, h, o, zero=False):
    m = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero: nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


class TrajLayer(nn.Module):
    def __init__(self, c=256, cm=256, nh=8, N=8, scales=(14.0, 42.0), dscale=4.0, ev=0, nsa=0):
        super().__init__()
        self.ev = ev; self.nsa = nsa
        if nsa:      # v2 de-duplication block: per-frame regression first, then nsa self-attention blocks that see the REFINED trajectory (Fourier features) and the score
            self.register_buffer("freq", 2 * math.pi / torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]))
            self.pos2 = mlp(9 * 16 + 4, c, c)
            self.sa2 = nn.ModuleList([nn.MultiheadAttention(c, nh, batch_first=True) for _ in range(nsa)])
            self.sa2_n = nn.ModuleList([nn.LayerNorm(c) for _ in range(2 * nsa)]); self.sa2_f = nn.ModuleList([mlp(c, 2 * c, c) for _ in range(nsa)])
        if ev: self.ev_in = mlp(7, c, c); self.ev_emb = nn.Parameter(torch.zeros(c)); nn.init.normal_(self.ev_emb, std=0.02)
        off = [(dx * s, dy * s) for s in scales for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        self.register_buffer("off", torch.tensor(off)); ns = len(off); self.dscale = dscale
        self.feat_in = nn.Sequential(nn.LayerNorm(cm), nn.Linear(cm, c)); self.geo_in = mlp(11, c, c); self.off_emb = nn.Parameter(torch.zeros(ns, c)); nn.init.normal_(self.off_emb, std=0.02)
        self.time_in = mlp(1, c, c); self.pool_q = nn.LayerNorm(c); self.pool = nn.MultiheadAttention(c, nh, batch_first=True)
        self.inval = nn.Parameter(torch.zeros(c))
        self.temp = nn.TransformerEncoderLayer(c, nh, 2 * c, dropout=0.0, batch_first=True, norm_first=True)
        self.q_up = mlp(2 * c, c, c); self.n1 = nn.LayerNorm(c)
        self.pos_in = mlp(12, c, c); self.sa = nn.MultiheadAttention(c, nh, batch_first=True); self.n2 = nn.LayerNorm(c)
        self.ffn = mlp(c, 2 * c, c); self.n3 = nn.LayerNorm(c)
        self.out_frame = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, c), nn.GELU(), nn.Linear(c, 6)); nn.init.zeros_(self.out_frame[-1].weight); nn.init.zeros_(self.out_frame[-1].bias)
        self.out_q = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, c), nn.GELU(), nn.Linear(c, 4)); nn.init.zeros_(self.out_q[-1].weight); nn.init.zeros_(self.out_q[-1].bias)

    def sample(self, P, mem, z, K, T, hw_in, pk=None, cls=None):
        """P [B,Q,N,3] common frame -> per sample: feature [B,Q,N,S,cm], geometry [B,Q,N,S,11], valid [B,Q,N,S]"""
        B, Q, N, _ = P.shape; Hin, Win = hw_in; S = self.off.shape[0]
        Rc = T[:, :, :3, :3]; tc = T[:, :, :3, 3]                                           # camera -> common
        Xc = torch.einsum("bnji,bqnj->bqni", Rc, P - tc[:, None])                           # common -> camera (R^T)
        Z = Xc[..., 2]; front = Z > 0.3; Zs = Z.clamp(min=0.3)
        fx = K[:, None, :, 0, 0]; fy = K[:, None, :, 1, 1]; cx = K[:, None, :, 0, 2]; cy = K[:, None, :, 1, 2]
        u = fx * Xc[..., 0] / Zs + cx; v = fy * Xc[..., 1] / Zs + cy
        us = u[..., None] + self.off[:, 0]; vs = v[..., None] + self.off[:, 1]              # [B,Q,N,S]
        valid = front[..., None] & (us >= 0) & (us < Win) & (vs >= 0) & (vs < Hin)
        grid = torch.stack([us / Win * 2 - 1, vs / Hin * 2 - 1], -1)
        grid = torch.where(valid[..., None], grid, torch.full_like(grid, -2.0)).permute(0, 2, 1, 3, 4).reshape(B * N, Q, S, 2)
        f = F.grid_sample(mem.reshape(B * N, *mem.shape[2:]).float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        f = f.reshape(B, N, -1, Q, S).permute(0, 3, 1, 4, 2)                                # [B,Q,N,S,cm]
        zs = F.grid_sample(z.reshape(B * N, 1, *z.shape[2:]).float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        zs = zs.reshape(B, N, Q, S).permute(0, 2, 1, 3); valid = valid & (zs > 0.1); zc = zs.clamp(min=0.3)
        pc = torch.stack([(us - cx[..., None]) / fx[..., None] * zc, (vs - cy[..., None]) / fy[..., None] * zc, zc], -1)       # camera frame
        ps = torch.einsum("bnij,bqnsj->bqnsi", Rc, pc) + tc[:, None, :, None]
        ray = F.normalize(P - tc[:, None], dim=-1)
        geo = torch.cat([symlog(ps - P[..., None, :]), ray[..., None, :].expand(-1, -1, -1, S, -1),
                         ((torch.log(Zs) - 2.5) / 1.5)[..., None, None].expand(-1, -1, -1, S, -1), torch.log(zc / Zs[..., None]).clamp(-3, 3)[..., None],
                         (self.off / 42.0)[None, None, None].expand(B, Q, N, -1, -1), valid[..., None].float()], -1)
        if not self.ev: return f, geo * valid[..., None].float(), valid, None, None
        # reprojection evidence: the E dense peaks (same class, same frame) nearest in the image to the projected centre
        pp = pk[..., 1:4]; Xp = torch.einsum("bnji,bnckj->bncki", Rc, pp - tc[:, :, None, None]); Zp = Xp[..., 2].clamp(min=0.3)
        up = K[:, :, 0, 0, None, None] * Xp[..., 0] / Zp + K[:, :, 0, 2, None, None]; vp = K[:, :, 1, 1, None, None] * Xp[..., 1] / Zp + K[:, :, 1, 2, None, None]
        ok = (pk[..., 0] > 0.05) & (Xp[..., 2] > 0.3)
        bi = torch.arange(B, device=P.device)[:, None]
        sel = lambda x: x.transpose(1, 2)[bi, cls]                                          # [B,N,C,k,..] -> [B,Q,N,k,..]
        su, sv, sok, ssc, spos = sel(up), sel(vp), sel(ok), sel(pk[..., 0]), sel(pp)
        d2 = (su - u[..., None]) ** 2 + (sv - v[..., None]) ** 2 + (~sok).float() * 1e12
        _, ix = d2.topk(self.ev, dim=-1, largest=False)
        g = lambda x: torch.gather(x, 3, ix)
        eu, ev_, eok, esc = g(su), g(sv), g(sok) & front[..., None], g(ssc)
        epos = torch.gather(spos, 3, ix[..., None].expand(-1, -1, -1, -1, 3))
        egeo = torch.cat([symlog((eu - u[..., None]) / 14.0)[..., None], symlog((ev_ - v[..., None]) / 14.0)[..., None], esc[..., None], symlog(epos - P[..., None, :]),
                          eok[..., None].float()], -1) * eok[..., None].float()
        return f, geo * valid[..., None].float(), valid, egeo, eok

    def forward(self, q, st, mem, z, K, T, trel, hw_in, block, pk=None, cls=None):
        B, Q, c = q.shape; N = trel.shape[1]; P = st["P"]
        f, geo, valid, egeo, eok = self.sample(P, mem, z, K, T, hw_in, pk, cls); S = valid.shape[-1]
        te = self.time_in(trel[..., None])                                                  # [B,N,c]
        tok = (self.feat_in(f) + self.geo_in(geo) + self.off_emb).reshape(B * Q * N, S, c)
        if self.ev:
            tok = torch.cat([tok, (self.ev_in(egeo) + self.ev_emb).reshape(B * Q * N, self.ev, c)], 1); valid = torch.cat([valid, eok], -1); S = S + self.ev
        anyv = valid.any(-1).reshape(B * Q * N); kpm = ~valid.reshape(B * Q * N, S); kpm = kpm & anyv[:, None]         # rows without a valid sample: no mask (replaced below)
        qq = self.pool_q(q[:, :, None] + te[:, None]).reshape(B * Q * N, 1, c)
        fr = self.pool(qq, tok, tok, key_padding_mask=kpm, need_weights=False)[0][:, 0]
        fr = torch.where(anyv[:, None], fr, self.inval[None].expand_as(fr)).reshape(B, Q, N, c)
        fr = self.temp((fr + q[:, :, None] + te[:, None]).reshape(B * Q, N, c)).reshape(B, Q, N, c)
        q = q + self.q_up(torch.cat([fr.mean(2), fr.amax(2)], -1))
        x = self.n1(q) + self.pos_in(torch.cat([symlog(P[:, :, [0, N // 2, N - 1]].reshape(B, Q, 9) / 4.0), st["loglwh"]], -1))
        q = q + self.sa(x, x, x, attn_mask=block, need_weights=False)[0]
        q = q + self.ffn(self.n2(q)); qn = self.n3(q)
        of = self.out_frame(fr + qn[:, :, None]).float()
        if self.nsa:
            Pn = (P + self.dscale * of[..., :3]).detach()[:, :, [0, N // 2, N - 1]].reshape(B, Q, 9, 1) * self.freq
            pe = self.pos2(torch.cat([torch.sin(Pn).flatten(2), torch.cos(Pn).flatten(2), st["loglwh"], st["logit"][..., None] / 4.0], -1))
            for i in range(self.nsa):
                x = self.sa2_n[2 * i](q) + pe; q = q + self.sa2[i](x, x, x, attn_mask=block, need_weights=False)[0]; q = q + self.sa2_f[i](self.sa2_n[2 * i + 1](q))
            qn = self.n3(q)
        oq = self.out_q(qn).float()
        new = dict(P=P + self.dscale * of[..., :3], yaw2=st["yaw2"] + of[..., 3:5], vis=of[..., 5], logit=st["logit"] + oq[..., 0], loglwh=st["loglwh"] + oq[..., 1:4])
        return q, new


class TrajHead(nn.Module):
    def __init__(self, ncls=5, c=256, cm=256, layers=1, N=8, nh=8, ev=0, nsa=0, mean_lwh=None):
        super().__init__()
        self.N = N; self.nh = nh
        self.cls_emb = nn.Embedding(ncls, c); self.anc_emb = nn.Embedding(N, c); self.q_in = mlp(13, c, c)
        self.register_buffer("mean_lwh", torch.tensor(mean_lwh if mean_lwh is not None else MEAN_LWH[:ncls]).float())
        self.layers = nn.ModuleList([TrajLayer(c, cm, nh, N, ev=ev, nsa=nsa) for _ in range(layers)])

    def forward(self, qd, mem, z, K, T, trel, hw_in, n_cand):
        """qd: dict of [B,Q,..] (candidates first, then the dn group); -> list (per layer) of dicts P / yaw2 / vis / logit / loglwh"""
        B, Q = qd["cls"].shape; N = self.N
        ll = torch.log(qd["lwh"]) - torch.log(self.mean_lwh[qd["cls"]])
        ta = torch.gather(trel, 1, qd["anc"])
        x = torch.cat([qd["pos"] / 30.0, symlog(qd["pos"]) / 4.0, ll, torch.sin(2 * qd["psi"])[..., None], torch.cos(2 * qd["psi"])[..., None],
                       qd["logit"][..., None] / 4.0, ta[..., None]], -1)
        q = self.q_in(x) + self.cls_emb(qd["cls"]) + self.anc_emb(qd["anc"])
        grp = torch.arange(Q, device=q.device) >= n_cand
        block = (grp[:, None] != grp[None, :])[None] | ~qd["valid"][:, None, :]            # True = not allowed
        block = block & ~torch.eye(Q, dtype=torch.bool, device=q.device)[None]
        block = block.repeat_interleave(self.nh, 0)
        st = dict(P=qd["pos"][:, :, None].expand(-1, -1, N, -1), yaw2=torch.stack([torch.sin(2 * qd["psi"]), torch.cos(2 * qd["psi"])], -1)[:, :, None].expand(-1, -1, N, -1),
                  logit=qd["logit"], loglwh=torch.log(qd["lwh"]))
        outs = []
        for L in self.layers:
            q, st = L(q, st, mem, z, K, T, trel, hw_in, block, qd.get("pk"), qd["cls"]); outs.append(st)
            st = {k: v.detach() for k, v in st.items()}
        return outs


# ------------------------------------------------------------------ matching and losses
def wdist(P, gt, b):
    """P [Q,N,3] vs objects of clip b -> [Q,G] mean centre distance over labelled frames (kept 1, filtered 0.3)"""
    w = gt["kept"][b].float() + 0.3 * (gt["has"][b] & ~gt["kept"][b]).float()             # [G,N]
    d = (P[:, None] - gt["pos"][b][None]).norm(dim=-1)                                   # [Q,G,N]
    return (d * w[None]).sum(-1) / w.sum(-1).clamp(min=1e-6)[None]


def match(qd, out, gt, n_cand, fixed, gate=(3.0, 0.1)):
    """Hungarian per clip, candidates only. -> (b, q, g) index tensors, ignore mask [B,n_cand] for the score loss"""
    B = gt["cls"].shape[0]; dev = gt["cls"].device; bi, qi, gi = [], [], []
    P0 = qd["pos"][:, :n_cand]; anc = qd["anc"][:, :n_cand]; cls = qd["cls"][:, :n_cand]
    G = gt["cls"].shape[1]
    fa = torch.gather(gt["fill"][:, None].expand(-1, n_cand, -1, -1, -1), 3, anc[:, :, None, None, None].expand(-1, -1, G, 1, 3))[:, :, :, 0]    # [B,Q,G,3] object at the anchor frame
    d0 = (P0[:, :, None] - fa).norm(dim=-1); dep = fa.norm(dim=-1)
    near = d0 < 1.5 + 0.05 * dep
    ign = (near & gt["ign_obj"][:, None]).any(2)
    same = cls[:, :, None] == gt["cls"][:, None]
    for b in range(B):
        ok = gt["pos_obj"][b]
        if not ok.any(): continue
        if fixed:
            cost = d0[b]; dd = d0[b]
        else:
            dd = wdist(out["P"][b, :n_cand].detach(), gt, b); p = torch.sigmoid(out["logit"][b, :n_cand].detach()).clamp(1e-4, 1 - 1e-4)
            fc = -0.25 * (1 - p) ** 2 * torch.log(p) + 0.75 * p ** 2 * torch.log(1 - p)
            sz = (out["loglwh"][b, :n_cand].detach()[:, None] - torch.log(gt["lwh"][b])[None]).abs().sum(-1)
            cost = 2.0 * fc[:, None] + dd / gt["lwh"][b].mean(-1).clamp(min=0.5)[None] + 0.5 * sz
        bad = ~same[b] | ~ok[None] | (dd > gate[0] + gate[1] * dep[b])
        cost = torch.where(bad, torch.full_like(cost, 1e6), cost).cpu().numpy()
        r, c = linear_sum_assignment(cost)
        k = cost[r, c] < 1e5
        bi += [b] * int(k.sum()); qi += r[k].tolist(); gi += c[k].tolist()
    t = lambda x: torch.tensor(x, dtype=torch.long, device=dev)
    return (t(bi), t(qi), t(gi)), ign


def reg_losses(o, gt, trel, b, q, g, pre=""):
    """regression losses of matched (b, q, g) triples for one layer output"""
    if not len(b):
        zero = o["P"].sum() * 0
        return zero, {pre + "cen_m": 0.0, pre + "n": 0.0}
    P = o["P"][b, q]; G = gt["pos"][b, g]; kept = gt["kept"][b, g].float(); has = gt["has"][b, g]
    w = kept + 0.3 * (has & ~gt["kept"][b, g]).float(); wn = w.sum().clamp(min=1.0)
    e = P - G; wd = 1.0 / (1.0 + G.norm(dim=-1, keepdim=True) / 25.0)
    l_cen = (F.smooth_l1_loss(e * wd, torch.zeros_like(e), beta=0.5, reduction="none").sum(-1) * w).sum() / wn
    dt = (trel[b][:, 1:] - trel[b][:, :-1]).clamp(min=1e-3)[..., None]; pair = (has[:, 1:] & has[:, :-1]).float()
    dv = ((P[:, 1:] - P[:, :-1]) - (G[:, 1:] - G[:, :-1])) / dt
    l_vel = (F.smooth_l1_loss(dv, torch.zeros_like(dv), beta=1.0, reduction="none").sum(-1) * pair).sum() / pair.sum().clamp(min=1.0)
    l_size = (o["loglwh"][b, q] - torch.log(gt["lwh"][b, g])).abs().sum(-1).mean()
    psi = gt["psi"][b, g]; ty = torch.stack([torch.sin(2 * psi), torch.cos(2 * psi)], -1)
    l_yaw = ((o["yaw2"][b, q] - ty).abs().sum(-1) * has.float()).sum() / has.float().sum().clamp(min=1.0)
    rs = gt["reason"][b, g]; vm = ~((rs == 1) | (rs == 2))
    l_vis = (F.binary_cross_entropy_with_logits(o["vis"][b, q], kept, reduction="none") * vm.float()).sum() / vm.float().sum().clamp(min=1.0)
    loss = 5.0 * l_cen + 0.01 * l_vel + l_size + l_yaw + l_vis
    cen_m = ((e.norm(dim=-1) * kept).sum() / kept.sum().clamp(min=1.0)).item()
    big = torch.where(has[..., None], G, torch.full_like(G, -1e6)).amax(1) - torch.where(has[..., None], G, torch.full_like(G, 1e6)).amin(1)
    mov = (big.norm(dim=-1) > 1.0).float()[:, None] * kept; sta = kept - mov; en = e.norm(dim=-1)
    cen_mov = ((en * mov).sum() / mov.sum().clamp(min=1.0)).item(); cen_sta = ((en * sta).sum() / sta.sum().clamp(min=1.0)).item()
    return loss, {pre + "cen": l_cen.item(), pre + "vel": l_vel.item(), pre + "size": l_size.item(), pre + "yaw": l_yaw.item(), pre + "vis": l_vis.item(),
                  pre + "cen_m": cen_m, pre + "cen_mov": cen_mov, pre + "cen_sta": cen_sta, pre + "fmov": (mov.sum() / kept.sum().clamp(min=1.0)).item(), pre + "n": float(len(b))}


def total_loss(qd, outs, gt, trel, n_cand, fixed, use_dn=True, assign=None):
    (b, q, g), ign = assign if assign is not None else match(qd, outs[-1], gt, n_cand, fixed)
    loss = 0.0; parts = {}; n = max(len(b), 1)
    tgt = torch.zeros(qd["cls"].shape[0], n_cand, device=trel.device); tgt[b, q] = 1; neg = (1 - tgt) * (~ign).float()
    if use_dn:
        db, dq = qd["valid"][:, n_cand:].nonzero(as_tuple=True); dq = dq + n_cand; dg = qd["gi"][db, dq]
    for li, o in enumerate(outs):
        p = torch.sigmoid(o["logit"][:, :n_cand]).clamp(1e-4, 1 - 1e-4)
        l_cls = -(0.25 * tgt * (1 - p) ** 2 * torch.log(p) + 0.75 * neg * p ** 2 * torch.log(1 - p)).sum() / n
        lr_, pr = reg_losses(o, gt, trel, b, q, g, f"L{li}_")
        loss = loss + 2.0 * l_cls + lr_; parts.update(pr); parts[f"L{li}_cls"] = l_cls.item()
        if use_dn:
            ld, pd = reg_losses(o, gt, trel, db, dq, dg, f"L{li}_dn_"); loss = loss + ld; parts.update(pd)
    # reference: error of the initial (constant) trajectory of the same matched queries
    with torch.no_grad():
        N = trel.shape[1]; o0 = dict(P=qd["pos"][:, :, None].expand(-1, -1, N, -1))
        kept = gt["kept"][b, g].float(); parts["init_cen_m"] = (((o0["P"][b, q] - gt["pos"][b, g]).norm(dim=-1) * kept).sum() / kept.sum().clamp(min=1.0)).item() if len(b) else 0.0
        if use_dn:
            kept = gt["kept"][db, dg].float(); parts["init_dn_cen_m"] = (((o0["P"][db, dq] - gt["pos"][db, dg]).norm(dim=-1) * kept).sum() / kept.sum().clamp(min=1.0)).item() if len(db) else 0.0
        parts["npos_obj"] = float(gt["pos_obj"].sum()); parts["nmatch"] = float(len(b))
    return loss, parts, ((b, q, g), ign)


# ------------------------------------------------------------------ commands
def parse_quota(s): return [int(x) for x in s.split(",")]


def make_batch(bk, idx, a, dn, gen=None):
    gt = pad_gt(bk, idx); T = bk.T[idx]
    qd = build_cand(bk, idx, a.anchors, a.quota); n_cand = qd["cls"].shape[1]
    if dn:
        d = build_dn(bk, idx, gt, T, los=getattr(a, "dn_los", 0.07), lat=getattr(a, "dn_lat", 0.3), gen=gen); qd["gi"] = torch.zeros_like(qd["cls"])
        qd = {k: torch.cat([qd[k], d[k]], 1) for k in qd}
    qd["pk"] = bk.pk[idx]
    return qd, gt, n_cand, (bk.mem[idx], bk.z[idx], bk.K[idx], T, bk.trel[idx], bk.hw_in)


@torch.no_grad()
def cmd_cover(a):
    bks, cfg = load_cache(a.cache); N = cfg["N"]; res = {}
    sets = {"mid": [N // 2], "0_mid_last": [0, N // 2, N - 1], "all": list(range(N))}
    for nm, anc in sets.items():
        for k in (8, 16, 32):
            tot = np.zeros(5); cov = np.zeros(5); cov1 = np.zeros(5)
            for bk in bks:
                for i0 in range(0, bk.n, 64):
                    idx = list(range(i0, min(bk.n, i0 + 64))); gt = pad_gt(bk, idx); pk = bk.pk[idx]            # [B,N,C,k,8]
                    hit = torch.zeros_like(gt["pos_obj"]); hit1 = torch.zeros_like(hit)
                    for n in anc:
                        gp = gt["pos"][:, :, n]; dep = gp.norm(dim=-1)
                        for c in range(5):
                            cp = pk[:, n, c, :k, 1:4]; d = (gp[:, :, None] - cp[:, None]).norm(dim=-1).amin(-1)
                            m = gt["has"][:, :, n] & (gt["cls"] == c)
                            hit |= m & (d <= torch.clamp(0.1 * dep, min=2.0)); hit1 |= m & (d <= torch.clamp(0.05 * dep, min=1.0))
                    for c in range(5):
                        m = gt["pos_obj"] & (gt["cls"] == c); tot[c] += int(m.sum()); cov[c] += int((m & hit).sum()); cov1[c] += int((m & hit1).sum())
            res[f"{nm}_k{k}"] = dict(n=tot.tolist(), cover=(cov / np.maximum(tot, 1)).round(4).tolist(), cover_all=round(float(cov.sum() / tot.sum()), 4),
                                    cover_tight=(cov1 / np.maximum(tot, 1)).round(4).tolist(), cover_tight_all=round(float(cov1.sum() / tot.sum()), 4))
            print(f"{nm:12s} top{k:2d}/class/frame: cover(max(2m,10%)) all {res[f'{nm}_k{k}']['cover_all']:.4f} per class {res[f'{nm}_k{k}']['cover']} | "
                  f"tight(max(1m,5%)) all {res[f'{nm}_k{k}']['cover_tight_all']:.4f} {res[f'{nm}_k{k}']['cover_tight']} | n {tot.tolist()}", flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


def gradnorm(ps): return math.sqrt(sum(float((p.grad ** 2).sum()) for p in ps if p.grad is not None))


def cmd_gate1(a):
    """gradient path self-check: (A) the output tensor itself as the parameter (control), (B) only the last regression MLP is trained"""
    torch.manual_seed(a.seed); bks, cfg = load_cache(a.cache, max_clips=a.n_clips, seed=a.seed)
    model = TrajHead(ncls=len(cfg["cls"]), mean_lwh=cfg["mean_lwh"], layers=a.layers, N=cfg["N"], ev=a.ev, nsa=a.nsa).cuda()
    batches = []
    for bk in bks:
        for i0 in range(0, bk.n, a.B): batches.append((bk, list(range(i0, min(bk.n, i0 + a.B)))))
    print("gate1: clips", sum(b.n for b in bks), "batches", len(batches), flush=True)
    # (A) control: delta tensor as parameter, same loss function
    bk, idx = batches[0]; qd, gt, n_cand, inp = make_batch(bk, idx, a, False)
    N = cfg["N"]; delta = nn.Parameter(torch.zeros(*qd["pos"].shape[:2], N, 3, device="cuda")); opt = torch.optim.Adam([delta], lr=0.05); assign = None
    base = dict(yaw2=torch.zeros(*qd["pos"].shape[:2], N, 2, device="cuda"), vis=torch.zeros(*qd["pos"].shape[:2], N, device="cuda"), logit=qd["logit"], loglwh=torch.log(qd["lwh"]))
    for s in range(301):
        o = dict(base, P=qd["pos"][:, :, None] + delta); loss, parts, assign = total_loss(qd, [o], gt, inp[4], n_cand, True, use_dn=False, assign=assign)
        opt.zero_grad(); loss.backward(); g = float(delta.grad.norm()); opt.step()
        if s % 50 == 0: print(f"A control step {s} cen {parts['L0_cen']:.4f} cen_m {parts['L0_cen_m']:.3f} init_cen_m {parts['init_cen_m']:.3f} grad {g:.3e} matched {int(parts['nmatch'])}", flush=True)
    # (B) only the per-frame output MLP of the last layer
    for p in model.parameters(): p.requires_grad_(False)
    tr = list(model.layers[-1].out_frame.parameters())
    for p in tr: p.requires_grad_(True)
    p0 = [p.detach().clone() for p in tr]; opt = torch.optim.AdamW(tr, lr=1e-3); cache = {}
    for s in range(a.steps + 1):
        bi = s % len(batches); bk, idx = batches[bi]; qd, gt, n_cand, inp = make_batch(bk, idx, a, False)
        outs = model(qd, *inp, n_cand); assert outs[-1]["P"].requires_grad
        loss, parts, cache[bi] = total_loss(qd, outs, gt, inp[4], n_cand, True, use_dn=False, assign=cache.get(bi))
        opt.zero_grad(); loss.backward(); g = gradnorm(tr); opt.step()
        if s % 25 == 0:
            dp = math.sqrt(sum(float(((p - q) ** 2).sum()) for p, q in zip(tr, p0)))
            k = f"L{a.layers - 1}_"
            print(f"B out_frame-only step {s} batch {bi} cen {parts[k + 'cen']:.4f} cen_m {parts[k + 'cen_m']:.3f} init_cen_m {parts['init_cen_m']:.3f} grad {g:.3e} param_change {dp:.4f}", flush=True)
    print("GATE1_DONE", flush=True)


def cmd_train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    bks, cfg = load_cache(a.cache, max_clips=a.n_clips, seed=a.seed)
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    assert not glob.glob(os.path.join(a.out, "ckpt", "traj_step*.pt")), "output dir already has checkpoints"
    model = TrajHead(ncls=len(cfg["cls"]), mean_lwh=cfg["mean_lwh"], layers=a.layers, N=cfg["N"], ev=a.ev, nsa=a.nsa).cuda()
    if a.init:
        ck = torch.load(a.init, map_location="cpu"); model.load_state_dict(ck["model"]); print("INIT", a.init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    print("params M", sum(p.numel() for p in model.parameters()) / 1e6, "clips", sum(b.n for b in bks), "queries/clip", len(a.anchors) * sum(a.quota), "args", vars(a), flush=True)
    bw = np.array([b.n for b in bks], float); bw /= bw.sum(); rng = np.random.default_rng(a.seed)
    log = open(os.path.join(a.out, "train_log.tsv"), "a"); acc = {}; t0 = time.time(); fixed_assign = {}
    lr_at = lambda s: a.lr * min(1.0, s / max(1, a.warm)) * (1.0 if a.const_lr else (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    for step in range(1, a.steps + 1):
        for g in opt.param_groups: g["lr"] = lr_at(step)
        bk = bks[rng.choice(len(bks), p=bw)]
        if a.n_clips: i0 = int(rng.integers(0, max(1, math.ceil(bk.n / a.B)))) * a.B; idx = list(range(i0, min(bk.n, i0 + a.B)))       # fixed batches on the small subset
        else: idx = rng.choice(bk.n, a.B, replace=False).tolist()
        qd, gt, n_cand, inp = make_batch(bk, idx, a, a.dn)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp)):
            outs = model(qd, *inp, n_cand)
        fixed = a.fixed_all or step <= a.fixed_steps
        loss, parts, _ = total_loss(qd, outs, gt, inp[4], n_cand, fixed, use_dn=bool(a.dn))
        opt.zero_grad(set_to_none=True); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)); opt.step()
        if not math.isfinite(loss.item()): print("NONFINITE_LOSS step", step, flush=True); sys.exit(3)
        parts["loss"] = loss.item(); parts["gnorm"] = gn
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if step % a.log_every == 0 or step == 1:
            n = a.log_every if step > 1 else 1; kk = f"L{a.layers - 1}_"
            show = ["loss", kk + "cls", kk + "cen", kk + "cen_m", "init_cen_m", kk + "cen_sta", kk + "cen_mov", kk + "fmov", kk + "dn_cen_sta", kk + "dn_cen_mov", kk + "dn_cen", kk + "dn_cen_m", "init_dn_cen_m", kk + "vel", kk + "size", kk + "yaw", kk + "vis",
                    kk + "dn_size", kk + "dn_yaw", "nmatch", "npos_obj", "gnorm"] + ([f"L0_cen_m", "L0_dn_cen_m"] if a.layers > 1 else [])
            msg = f"step {step} " + " ".join(f"{k} {acc[k] / n:.4f}" for k in show if k in acc) + f" | fixed {int(fixed)} lr {opt.param_groups[0]['lr']:.2e} s/step {(time.time() - t0) / step:.3f} peakGB {torch.cuda.max_memory_allocated() / 2**30:.1f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = {}
        if step % a.ckpt_every == 0 or step == a.steps:
            p = os.path.join(a.out, "ckpt", f"traj_step{step:06d}.pt")
            torch.save(dict(model=model.state_dict(), step=step, args=vars(a), cache_cfg=cfg), p + ".tmp"); os.replace(p + ".tmp", p); print("CKPT", p, flush=True)
    print("TRAIN_DONE", a.steps, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cover"); c.add_argument("--cache", required=True); c.add_argument("--out", default="")
    for nm in ("gate1", "train"):
        t = sub.add_parser(nm); t.add_argument("--cache", required=True); t.add_argument("--out", default=""); t.add_argument("--steps", type=int, default=3000)
        t.add_argument("--B", type=int, default=8); t.add_argument("--lr", type=float, default=2e-4); t.add_argument("--layers", type=int, default=1)
        t.add_argument("--anchors", default="0,4,7"); t.add_argument("--quota", default="24,24,8,12,8"); t.add_argument("--n_clips", type=int, default=0)
        t.add_argument("--fixed_steps", type=int, default=500); t.add_argument("--fixed_all", type=int, default=0); t.add_argument("--dn", type=int, default=1)
        t.add_argument("--seed", type=int, default=0); t.add_argument("--log_every", type=int, default=50); t.add_argument("--ckpt_every", type=int, default=1000)
        t.add_argument("--warm", type=int, default=100); t.add_argument("--const_lr", type=int, default=0); t.add_argument("--clip", type=float, default=5.0)
        t.add_argument("--amp", type=int, default=0); t.add_argument("--init", default=""); t.add_argument("--ev", type=int, default=0); t.add_argument("--nsa", type=int, default=0)
        t.add_argument("--dn_los", type=float, default=0.07); t.add_argument("--dn_lat", type=float, default=0.3)
    a = ap.parse_args()
    if a.cmd != "cover":
        a.anchors = [int(x) for x in a.anchors.split(",")]; a.quota = parse_quota(a.quota)
        assert len(a.quota) == len(json.load(open(os.path.join(a.cache, "cache_cfg.json")))["cls"]), "--quota needs one number per class"
    dict(cover=cmd_cover, gate1=cmd_gate1, train=cmd_train)[a.cmd](a)
