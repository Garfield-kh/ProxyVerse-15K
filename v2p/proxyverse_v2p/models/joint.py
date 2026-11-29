#!/usr/bin/env python3
"""Switches (default off):
 --dom_w "ad:1,outdoor:0.25,indoor:1" (with --balance domain: total batch share of each domain = its weight / sum of weights; unnamed domains 1;
 domain name = label json "domain", else "ad" (= bev_label.dom_of)); --init_full <joint_step<N>.pt | last.pt of joint>: every tensor of the
 joint module (A, B, C, D, adapter), weights only (no optimizer, no step; the schedule follows the new --steps), strict key / shape check.
 Both enter the resume check (RK).
Heads: --heads abcd adds the BEV structure head D to the same optimisation (loss += bev_w * bev; ckpt/bev_step<N>.pt inside the joint_step
 transaction); --ground adds the ground head C (loss = dense + traj_w * traj + ground_w * ground; ckpt/ghead_step<N>.pt); --adapter 1 adds the
 optional shared adapter. --times gives the true frame times; matching is asserted.
JOINT online training: frozen Pi3X -> dense head (dense.Head; --percep) -> peaks -> trajectory query head (traj_head.TrajHead),
ONE optimisation, ONE loss = dense loss (per frame, percep loss_fn) + traj_w * trajectory loss (traj_clips.total_loss28 rules). Both heads
start from random initialisation (or --init_head / --init_traj). No existing file is modified; everything is imported:
  percep_r32c (class table, Seg, make_target with annotated_classes masking, loss_fn, lr_at, Head), traj_head (TrajHead, make_batch, common_T),
  traj_clips (match28, reg_losses28), pi3x_feat_r17 (frozen Pi3X). dense_forward / peaks are copies of traj_cache_r21b / traj_cache_r28
  (they import dense, which must not own the class table here) + gscale + px size mode.
Data  : the batch of step s of rank r is a pure function of (seed, r, s): B clips (N frames, gap g) of ONE resolution bucket (and one domain
        with --balance domain). Online: any start frame, optional horizontal flip (image, K, boxes, poses mirrored consistently).
        --cache_root <Pi3X feature cache dir>: the Pi3X outputs are read from disk (clip starts of the cache, no flip, Pi3X is not loaded).
Masks : dense = percep make_target (unannotated classes: no positive, no negative). Trajectory = boxes of unannotated classes dropped,
        candidates of unannotated classes take no score loss; segments with json flagged = true: vehicle / person / two_wheeler are treated
        as unannotated for the trajectory loss; label rows with object id < 0 are skipped.
Grad  : trajectory loss -> dense head through (1) the stride-14 feature map (grid_sample) and (2) the candidate position / size / yaw /
        score of the peaks. Before step --e2e_from both are detached (the dense head then only sees the dense loss). --cand_grad 0 keeps (1) only;
        --e2e_scale s multiplies the gradient of both paths by s (forward values unchanged).
DDP   : CUDA_VISIBLE_DEVICES=a,b,.. python -B -m torch.distributed.run --nproc_per_node n scripts/joint.py train ...  (single node; the whole
        joint module is wrapped, the frozen Pi3X is outside). Logged losses are the local values of rank 0.
Ckpt  : <out>/last.pt (rolling, every --save_every, tmp + rename) ; <out>/ckpt/joint_step<N>.pt (immutable, every --ckpt_every, an existing
        file is an error) + <out>/ckpt/head_step<N>.pt (dense head in the percep format: percep infer / run_valmon accept it)
        + <out>/ckpt/traj_step<N>.pt (trajectory head in the traj_clips format). Validation without new code: infer/traj_cache.py --percep r26 --ckpt head_step<N>.pt
        (label / label-free entry) -> infer/traj_infer.py infer --ckpt traj_step<N>.pt -> post/stitch.py.
        --resume continues from last.pt (weights, optimizer, step); data and dn noise are functions of the step -> same stream as an
        uninterrupted run. Learning rate = percep lr_at(step, total steps) (linear warm-up, cosine to the floor), no scheduler state.
commands: train | selftest (gradient paths, dense equivalence with percep Head.forward, optional comparison with a traj_cache_r28 cache and
        with the Pi3X cache). Training entry accepts split == train only; the test split is never read.
"""
import argparse, glob, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import proxyverse_v2p.models.dense_base as R
import proxyverse_v2p.models.traj_head as TR
import proxyverse_v2p.data.traj_clips as T28
import proxyverse_v2p.models.ground as GR          # ground head C (6 classes)
import proxyverse_v2p.models.adapter as AD         # optional shared layer on the frozen tokens
C = None
DYN = ("vehicle", "person", "two_wheeler")
BV = None; BL = None          # bevhead_r37, bevlabel_r38; imported only with head D (--heads abcd)
BEV_KEYS = ("b_occ", "b_dice", "b_bnd", "b_zb", "b_h", "b_scale", "b_n", "b_skip", "b_out", "b_okp", "b_fb", "b_pred", "b_cerr", "b_slog")


def use_bev():
    global BV, BL
    if BV is None:
        import proxyverse_v2p.models.bev_head as bevhead_r37, proxyverse_v2p.data.bev_label as bevlabel_r38
        BV = bevhead_r37; BL = bevlabel_r38
        assert BV.GRIDS == BL.GRIDS, "grid tables of bevhead_r37 and bevlabel_r38 differ"
    return BV, BL


def use_percep(name):
    global C
    import importlib
    C = importlib.import_module({"r32e": "proxyverse_v2p.models.dense"}[name]); return C


# ------------------------------------------------------------------ dense forward / peaks (torch, differentiable where possible)
def dense_forward(head, hid, z, K):
    """= percep Head.forward (incl. gscale), also returning the stride-14 feature map after b1"""
    BN, h, w, _ = hid.shape
    x = head.proj(hid).permute(0, 3, 1, 2)
    g1, _ = R.Head.geo_in(z, K, h, w, 14.0); g1 = g1.clone(); g1[:, 0] = (g1[:, 0] - 2.5) / 1.5
    mem = head.b1(x + head.geo(g1))
    x = head.up(mem)
    g2, lz = R.Head.geo_in(z, K, 2 * h, 2 * w, 7.0); g2n = g2.clone(); g2n[:, 0] = (g2n[:, 0] - 2.5) / 1.5
    x = head.b2(x + head.geo2(g2n))
    heat = head.heat(x); reg = head.reg(x).reshape(BN, head.ncls, 8, 2 * h, 2 * w)
    base = lz[:, None]
    if head.gs is not None: base = base + head.gs(torch.cat([mem.mean((2, 3)), mem.amax((2, 3))], 1).float()).reshape(BN, 1, 1, 1, 1)
    reg = torch.cat([reg[:, :, :2], reg[:, :, 2:3] + base, reg[:, :, 3:]], 2)
    return heat, reg, mem


def peaks(heat, reg, K, k):
    """= traj_cache_r28.peaks28 with the tables of the selected percep module (+ px size mode of r29). -> [BN,C,k,9]
    score, x, y, z (camera), L, W, H, theta, cell index. The top-k index is not differentiable, the gathered values are."""
    BN, Cn, gh, gw = heat.shape; STRIDE = C.STRIDE; sc_ = float(getattr(C, "SIZE_CLIP", 2)); dev = heat.device
    p = torch.sigmoid(heat.float()); p = p * (p == F.max_pool2d(p, 3, 1, 1))
    sc, idx = p.reshape(BN, Cn, -1).topk(k, dim=2)
    r = reg.float().reshape(BN, Cn, 8, gh * gw).gather(3, idx[:, :, None, :].expand(-1, -1, 8, -1)).permute(0, 1, 3, 2)
    j = idx // gw; i = idx % gw
    vis = torch.tensor(np.asarray(C.VIS), device=dev)[None, :, None]
    r = torch.cat([torch.where(vis[..., None], torch.sinh(r[..., :2].clamp(-8, 8)), r[..., :2]), r[..., 2:]], -1)
    u = (i + 0.5 + r[..., 0]) * STRIDE; v = (j + 0.5 + r[..., 1]) * STRIDE; zc = torch.exp(r[..., 2].clamp(-1, 6))
    fx = K[:, 0, 0, None, None]; fy = K[:, 1, 1, None, None]
    x = (u - K[:, 0, 2, None, None]) / fx * zc; y = (v - K[:, 1, 2, None, None]) / fy * zc
    mean = torch.tensor(np.asarray(C.MEAN_LWH), device=dev)[None, :, None, :]
    e = torch.exp(r[..., 3:6].clamp(-sc_, sc_)); lwh = e * mean
    if getattr(C, "SIZE_MODE", "log") == "px":          # = percep_r29m.size_dec
        sym = torch.tensor(np.asarray(C.SYMM), device=dev)[None, :, None] & vis
        Hm = e[..., 2] * C.PXREF * zc / fy; Dm = e[..., 0] * C.PXREF * zc / fx
        lwh = torch.stack([torch.where(sym, Dm, lwh[..., 0]), torch.where(sym, Dm, lwh[..., 1]), torch.where(vis, Hm, lwh[..., 2])], -1)
    th = 0.5 * torch.atan2(r[..., 6], r[..., 7]) + torch.atan2(x, zc)
    return torch.cat([sc[..., None], x[..., None], y[..., None], zc[..., None], lwh, th[..., None], idx[..., None].float()], -1)


def lift_pk(pk, T):
    """pk [B,N,C,k,9] camera frame, T [B,N,4,4] camera -> common  => [B,N,C,k,8] score, pos (common), lwh, psi  (= traj_clips.SegMeta.clip, in torch)"""
    Rm = T[:, :, :3, :3]
    pos = torch.einsum("bnij,bnckj->bncki", Rm, pk[..., 1:4]) + T[:, :, None, None, :3, 3]
    th = pk[..., 7]; dv = torch.einsum("bnij,bnckj->bncki", Rm, torch.stack([torch.sin(th), 0 * th, torch.cos(th)], -1))
    return torch.cat([pk[..., :1], pos, pk[..., 4:7], torch.atan2(dv[..., 1], dv[..., 0])[..., None]], -1)


# ------------------------------------------------------------------ data
def starts_of(nf, N, gap, stride):
    span = (N - 1) * gap
    if nf <= span: return []
    st = list(range(0, nf - span, stride))
    if st[-1] != nf - 1 - span: st.append(nf - 1 - span)
    return st


MIR = np.diag([-1.0, 1.0, 1.0, 1.0])


def gt_rows(s, fidx, flip, ann):
    """label rows of one clip: [n, cls, reason, x, y, z, L, W, H, theta, id] (camera frame of each frame; mirrored when flip)"""
    rows = []
    for n, i in enumerate(fidx):
        for b in s.by[int(i)]:
            c = int(b[1])
            if b[23] < 0 or (ann is not None and not ann[c]): continue
            L, Wd, H, th = R.box_to_param(b[3:6], b[6:9], b[9:18].reshape(3, 3), s.c2w[int(i)])
            x = float(b[3])
            if flip: x = -x; th = -th
            rows.append([n, c, b[2], x, b[4], b[5], L, Wd, H, th, b[23]])
    return np.array(rows, np.float64).reshape(-1, 11)


def gt_dict(g, T, N):
    """= the gt part of traj_clips.SegMeta.clip (columns shifted by one: no clip index)"""
    ids, inv = np.unique(g[:, 10], return_inverse=True); G = len(ids)
    has = np.zeros((G, N), bool); reason = -np.ones((G, N)); gpos = np.zeros((G, N, 3)); psi = np.zeros((G, N)); lwh = np.zeros((G, 3)); cls = np.zeros(G)
    if G:
        n = g[:, 0].astype(int); Tn = T[n]
        has[inv, n] = True; reason[inv, n] = g[:, 2]
        gpos[inv, n] = np.einsum("rij,rj->ri", Tn[:, :3, :3], g[:, 3:6]) + Tn[:, :3, 3]
        dv = np.einsum("rij,rj->ri", Tn[:, :3, :3], np.stack([np.sin(g[:, 9]), 0 * g[:, 9], np.cos(g[:, 9])], -1)); psi[inv, n] = np.arctan2(dv[:, 1], dv[:, 0])
        for k in range(G): lwh[k] = np.median(g[inv == k, 6:9], 0)
        cls[inv] = g[:, 1]
    gd = dict(pos=gpos, has=has, reason=reason, psi=psi, lwh=np.maximum(lwh, 0.05), cls=cls, id=ids)
    gd = {k: torch.from_numpy(np.asarray(v)) for k, v in gd.items()}
    for k in ("pos", "psi", "lwh"): gd[k] = gd[k].float()
    gd["cls"] = gd["cls"].long(); gd["reason"] = gd["reason"].long()
    return gd


class JointSet(torch.utils.data.Dataset):
    """item = training step -> one batch (B clips of one bucket). Deterministic in (seed, rank, step)."""
    def __init__(self, segs, info, a, rank, percep):
        self.segs = segs; self.info = info; self.B, self.N, self.gap = a.B, a.N, a.gap; self.seed = a.seed; self.rank = rank; self.percep = percep
        self.cfg = C.CFG; self.flip = bool(a.flip) and not a.cache_root; self.cache_root = a.cache_root; self.cache_stride = a.cache_stride; self.lru = 48; self.live = []
        self.ready = False; self.buckets = {}; self.gcache = {}; self.g_maxr = a.g_maxr; self.g_nc = a.g_nc
        self.bev_on = bool(getattr(a, "bev_on", False)); self.bev_lab = getattr(a, "bev_lab", ""); self.bev_check_T = bool(getattr(a, "bev_check_T", 1))      # r39
        self.bev_split = "train" if getattr(a, "split", "train") == "train" else "val"; self.bev_edge = dict(getattr(a, "bev_edge", None) or {})      # r41
        self.bev_outer = bool(getattr(a, "bev_outer_bnd", 0))
        for i, s in enumerate(segs):
            if s.nf > (self.N - 1) * self.gap: self.buckets.setdefault(((s.dom,) if a.balance == "domain" else ()) + (s.Wm, s.Hm), []).append(i)
        self.bk = sorted(self.buckets); self.bw = np.array([sum(segs[i].nf for i in self.buckets[k]) for k in self.bk], float)
        if a.balance == "domain":
            doms = sorted(set(k[0] for k in self.bk))
            for d in doms:
                m = np.array([k[0] == d for k in self.bk]); self.bw[m] /= self.bw[m].sum() * len(doms)
            # --dom_w rescales domain d from 1 / len(doms) to w_d / sum(w); the shares inside a domain stay those of r45
            if getattr(a, "dom_w", ""):
                wd = dom_weights(a.dom_w, a.dom_names); ws = sum(wd[d] for d in doms)
                assert ws > 0, ("--dom_w: every domain with sampleable segments has weight 0", a.dom_w)
                for d in doms:
                    m = np.array([k[0] == d for k in self.bk]); self.bw[m] *= len(doms) * wd[d] / ws
        self.bw /= self.bw.sum()
        # domain names for the start-up report
        self.dom_names = dict(getattr(a, "dom_names", None) or {}); self.dom_w = getattr(a, "dom_w", "")

    def dom_report(self):
        """per domain (s.dom): name, sampleable segments, frames, total probability of its batches, and the expected draws per segment
        (mean over the segments of the domain) relative to the reference domain (ad when present)"""
        doms = sorted(set(k[0] for k in self.bk)); st = {}
        for d in doms:
            ix = [j for j, k in enumerate(self.bk) if k[0] == d]; sg = [i for j in ix for i in self.buckets[self.bk[j]]]
            st[d] = (self.dom_names.get(d, str(d)), len(sg), sum(self.segs[i].nf for i in sg), float(self.bw[ix].sum()))
        pos = [d for d in doms if st[d][3] > 0]; ref = next((d for d in pos if st[d][0] == "ad"), pos[0])
        pr = st[ref][3] / st[ref][1]; out = []
        for d in doms:
            out.append(f"DOMAIN SAMPLING dom {d} ({st[d][0]}) segments {st[d][1]} frames {st[d][2]} p(batch) {st[d][3]:.5f} "
                       f"expected draws per segment relative to {st[ref][0]} {st[d][3] / st[d][1] / pr:.4f}")
        out.append(f"DOMAIN SAMPLING --dom_w [{self.dom_w}] (empty = r45 equal domain shares)")
        return "\n".join(out)

    def __len__(self): return 1 << 30

    def _init(self):
        if self.ready: return
        torch.set_num_threads(1); use_percep(self.percep); C.set_classes(self.cfg); self.ready = True
        self.dyn = np.array([c in DYN for c in C.CLS], bool)

    def traj_ann(self, s):
        am = C.ann_mask(s) if hasattr(C, "ann_mask") else None
        am = np.ones(len(C.CLS), bool) if am is None else am.copy()
        if self.info[s.key]["flagged"]: am[self.dyn] = False
        return am

    def clip(self, s, t0, flip, Hin, Win, ci=None):
        N = self.N; fidx = t0 + np.arange(N) * self.gap; o = dict(T5=[[] for _ in range(5)], K=[], im=[], G=[])
        for i in fidx:
            heat, ign, reg, aux, pos, K = C.make_target(s, int(i), Hin, Win, flip)
            o["G"].append(self.gtarget(s, int(i), Hin, Win, flip, K))          # K is still the unflipped intrinsics here
            if flip: K = K.copy(); K[0, 2] = Win - K[0, 2]
            o["K"].append(K)
            for a_, x in zip(o["T5"], (heat, ign, reg, aux, pos)): a_.append(x)
            if not self.cache_root:
                im = s.img(int(i), Hin, Win)
                o["im"].append(np.ascontiguousarray(im[:, ::-1] if flip else im))
        if self.cache_root:
            d = os.path.join(self.cache_root, s.key); m = np.load(os.path.join(d, "meta.npz"))
            assert np.array_equal(m["fidx"][ci], fidx) and tuple(m["hw"]) == (Hin, Win), ("cache / label mismatch", s.key, ci)
            assert np.allclose(m["K"][ci], np.stack(o["K"]), atol=1e-3), ("cache intrinsics differ", s.key)
            o["hid"] = np.array(np.load(os.path.join(d, "hid.npy"), mmap_mode="r")[ci]); o["z"] = np.array(np.load(os.path.join(d, "z.npy"), mmap_mode="r")[ci])
        c2w = np.asarray(s.c2w, np.float64)[fidx]
        if flip: c2w = MIR[None] @ c2w @ MIR[None]          # mirrored world (x -> -x) seen by the mirrored camera: a proper rigid pose, z stays up
        T, Tw2m = TR.common_T(c2w, N // 2); ann = self.traj_ann(s)
        tt = self.info[s.key]["tt"]          # r35 (P1-6): true time stamps of the label frames
        o["T"] = T; o["trel"] = tt[fidx] - tt[fidx[N // 2]]; o["ann"] = ann
        o["gt"] = gt_dict(gt_rows(s, fidx, flip, ann), T, N); o["fidx"] = fidx; o["Tw2m"] = Tw2m
        if self.bev_on: o["bev"] = self.bevlab(s, fidx, flip, T)          # r39
        return o

    def gtarget(self, s, i, Hin, Win, flip, K):
        """ground target of label row i on the stride-7 grid (= ground_r25_b.GTrainSet): cls uint8 [gh,gw] (0..g_nc-1, 255 ignore), h float32 [gh,gw]"""
        gh, gw = Hin // GR.STRIDE, Win // GR.STRIDE
        if getattr(s, "gnpz", None) is None: return np.full((gh, gw), GR.IGN, np.uint8), np.zeros((gh, gw), np.float32)      # only with --ground_allow_missing 1
        G = self.gcache.get(s.key)
        if G is None:
            if len(self.gcache) >= self.lru: self.gcache.pop(next(iter(self.gcache)))
            G = self.gcache[s.key] = GR.Ground(s.gnpz)
        cls, h, _ = GR.ground_target(G, np.asarray(s.c2w[i], float), K, gh, gw, int(s.frames[i]), maxr=self.g_maxr)
        mx = int(cls[cls != GR.IGN].max(initial=0)); assert mx < self.g_nc, ("ground label class outside --g_nc", s.key, mx, self.g_nc)
        if flip: cls = cls[:, ::-1]; h = h[:, ::-1]
        return np.ascontiguousarray(cls), np.ascontiguousarray(h)

    def bevlab(self, s, fidx, flip, T):
        """BEV structure label of the clip (bevlabel_r38.bev_label, raster computed here; flip = columns reversed). None = segment without structure
        file (only with --bev_allow_missing 1). The label's camera->common transform must be the joint one (checked on unflipped clips)."""
        if not getattr(s, "bev_ok", False): return None
        use_bev()
        if self.bev_outer: lab = use_r45()[0].bev_label45(s.key, fidx, flip, root=self.bev_lab, split=self.bev_split, edge=self.bev_edge)
        else: lab = BL.bev_label(s.key, fidx, flip, root=self.bev_lab, split=self.bev_split, edge=self.bev_edge)
        if self.bev_check_T and not flip:
            dT = np.abs(lab["T"].astype(np.float64) - T); assert dT[:, :3, 3].max() < 2e-3 and dT[:, :3, :3].max() < 1e-4, ("r39: BEV label frame != joint clip frame", s.key, fidx[0], float(dT.max()))
        return {k: lab[k] for k in ("occ", "valid", "bnd", "zb", "zt", "zt_ok", "valid_noocc", "valid_occ", "camh", "dom", "key")}

    def pack(self, items, Hin, Win, draws):
        b = dict(K=torch.from_numpy(np.concatenate([np.stack(i["K"]) for i in items])).float(),
                 tg=[torch.from_numpy(np.concatenate([np.stack(i["T5"][j]) for i in items])) for j in range(5)],
                 T=torch.from_numpy(np.stack([i["T"] for i in items])).float(), trel=torch.from_numpy(np.stack([i["trel"] for i in items])).float(),
                 ann=torch.from_numpy(np.stack([i["ann"] for i in items])), gt=[i["gt"] for i in items], hw_in=(Hin, Win), draws=draws,
                 gcls=torch.from_numpy(np.concatenate([np.stack([g_[0] for g_ in i["G"]]) for i in items])), gh=torch.from_numpy(np.concatenate([np.stack([g_[1] for g_ in i["G"]]) for i in items])))
        if self.bev_on:          # [(domain, clip indices of the batch, label dict [b,...])], one entry per domain present
            labs = [i["bev"] for i in items]; b["bev"] = []
            for d in sorted(set(l["dom"] for l in labs if l is not None)):
                ix = [k for k, l in enumerate(labs) if l is not None and l["dom"] == d]; b["bev"].append((d, ix, BL.collate([labs[k] for k in ix])))
        if self.cache_root:
            b["hid"] = torch.from_numpy(np.concatenate([i["hid"] for i in items])); b["z"] = torch.from_numpy(np.concatenate([i["z"] for i in items]))
        else: b["ims"] = torch.from_numpy(np.concatenate([np.stack(i["im"]) for i in items])).permute(0, 3, 1, 2)
        return b

    def __getitem__(self, step):
        self._init(); rng = np.random.default_rng([self.seed, self.rank, int(step)])
        k = self.bk[rng.choice(len(self.bk), p=self.bw)]; Hin, Win = C.in_hw(*k[-2:]); items = []; draws = []
        for _ in range(self.B):
            si = self.buckets[k][rng.integers(len(self.buckets[k]))]; s = self.segs[si]
            if si in self.live: self.live.remove(si)
            self.live.append(si)
            if len(self.live) > self.lru: self.segs[self.live.pop(0)].drop()
            if self.cache_root:
                st = starts_of(s.nf, self.N, self.gap, self.cache_stride); ci = int(rng.integers(len(st))); t0 = st[ci]; flip = False
            else:
                ci = None; t0 = int(rng.integers(s.nf - (self.N - 1) * self.gap)); flip = bool(rng.random() < 0.5) and self.flip
            draws.append(f"{s.key}:{t0}:{int(flip)}"); items.append(self.clip(s, t0, flip, Hin, Win, ci))
        return int(step), self.pack(items, Hin, Win, " ".join(draws))


def seg_info(segs, times):
    """r35 (P1-6): times = npz (key -> seconds of every label frame). Required; a missing / inconsistent segment is an error."""
    assert times and os.path.isfile(times), ("--times <npz of true frame times> is required (r35, P1-6); no fallback to index / fps", times)
    Z = np.load(times); have = set(Z.files); miss = [s.key for s in segs if s.key not in have]
    assert not miss, ("segments without time stamps in --times (count, first 5)", len(miss), miss[:5])
    info = {}
    for s in segs:
        m = json.load(open(s.npz[:-4] + ".json")); assert "fps" in m and float(m["fps"]) > 0, ("label json without fps", s.key)
        tt = np.asarray(Z[s.key], np.float64); assert tt.shape == (s.nf,) and np.isfinite(tt).all() and (np.diff(tt) > 0).all(), ("bad time stamps", s.key, tt.shape, s.nf)
        assert abs((tt[-1] - tt[0]) * float(m["fps"]) / max(s.nf - 1, 1) - 1) < 0.2, ("time stamps disagree with the label fps by more than 20 % over the segment", s.key)
        info[s.key] = dict(fps=float(m["fps"]), flagged=bool(m.get("flagged", False)), tt=tt)
    return info


def loader(ds, first, last, workers):
    kw = dict(num_workers=workers, prefetch_factor=int(os.environ.get("JOINT_PREFETCH", 2)), multiprocessing_context="spawn", persistent_workers=False) if workers > 0 else {}
    return torch.utils.data.DataLoader(ds, batch_size=None, sampler=range(first, last + 1), **kw)


def _r44_vel(w):
    """traj_head.reg_losses has 0.01 * l_vel hard coded; for another weight add (w - 0.01) * l_vel on top (same formula as traj_head.reg_losses)"""
    if w == 0.01: return
    orig = TR.reg_losses
    def reg_losses(o, gt, trel, b, q, g, pre=""):
        loss, parts = orig(o, gt, trel, b, q, g, pre)
        if not len(b): return loss, parts
        P = o["P"][b, q]; G = gt["pos"][b, g]; has = gt["has"][b, g]
        dt = (trel[b][:, 1:] - trel[b][:, :-1]).clamp(min=1e-3)[..., None]; pair = (has[:, 1:] & has[:, :-1]).float()
        dv = ((P[:, 1:] - P[:, :-1]) - (G[:, 1:] - G[:, :-1])) / dt
        l_vel = (F.smooth_l1_loss(dv, torch.zeros_like(dv), beta=1.0, reduction="none").sum(-1) * pair).sum() / pair.sum().clamp(min=1.0)
        assert abs(l_vel.item() - parts[pre + "vel"]) <= 1e-4 * max(1.0, abs(parts[pre + "vel"])), ("r44 vel recompute differs", l_vel.item(), parts[pre + "vel"])
        return loss + (w - 0.01) * l_vel, parts
    TR.reg_losses = reg_losses; print("velocity loss weight", w, "(patched traj_head.reg_losses)", flush=True)


def use_r45():
    """proxyverse_v2p/data/bev_label_outer.py (outer boundary) and the VGGT-Omega variant of head D (not in this release); imported only when a switch is on"""
    import proxyverse_v2p.data.bev_label_outer as bevlabel_r45
    return bevlabel_r45, None          # the VGGT-token variant of head D (--bev_vggt 1) is not part of this release


def dom_names_of(segs):
    """{s.dom: domain name}; name = "domain" of the label json, else "ad" (= bev_label.dom_of). One name per label root, else an error."""
    nm = {}
    for s in segs:
        n_ = json.load(open(s.npz[:-4] + ".json")).get("domain") or "ad"
        nm.setdefault(s.dom, set()).add(n_)
    bad = {d: sorted(v) for d, v in nm.items() if len(v) != 1}
    assert not bad, ("r57: a label root holds segments of several domain names", bad)
    return {d: next(iter(v)) for d, v in sorted(nm.items())}


def dom_weights(spec, names):
    """--dom_w "ad:1,outdoor:0.25,indoor:1" -> {s.dom: weight}; names = dom_names_of(); domains not named keep weight 1"""
    inv = {}
    for d, n_ in names.items():
        assert n_ not in inv, ("r57: two label roots carry the same domain name, --dom_w cannot tell them apart", n_)
        inv[n_] = d
    w = {d: 1.0 for d in names}; seen = set()
    for p_ in spec.split(","):
        n_, _, v_ = p_.partition(":"); n_ = n_.strip()
        assert n_ and v_.strip(), ("bad --dom_w item (name:weight)", p_)
        assert n_ in inv, ("--dom_w names a domain that no loaded segment has", n_, sorted(inv))
        assert n_ not in seen, ("--dom_w names a domain twice", n_)
        seen.add(n_); w[inv[n_]] = float(v_)
    assert all(math.isfinite(x) and x >= 0 for x in w.values()) and sum(w.values()) > 0, ("--dom_w: weights must be finite, >= 0 and not all 0", w)
    return w


def load_init_full(joint, path, main=True):
    """every tensor of the joint module (A, B, C, D, adapter) from a joint checkpoint (fmt joint_r39: ckpt/joint_step<N>.pt or last.pt).
    Weights only: optimizer state and step are NOT loaded (the run starts at step 1, its learning-rate schedule follows its own --steps).
    Other format / class table, a missing or an extra tensor, or a shape mismatch = error."""
    assert os.path.isfile(path), ("--init_full: file missing", path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("fmt") == "joint_r39", ("--init_full: not a joint_r45 checkpoint (fmt joint_r39)", ck.get("fmt"))
    assert ck["cfg"] == C.CFG, "--init_full: class table of the file differs from this run"
    sd = ck["joint"]; own = joint.state_dict()
    miss = sorted(set(own) - set(sd)); extra = sorted(set(sd) - set(own))
    assert not miss, ("--init_full: tensors of the model missing in the file (count, first 5)", len(miss), miss[:5])
    assert not extra, ("--init_full: tensors of the file unknown to the model (count, first 5)", len(extra), extra[:5])
    bad = [(k, tuple(sd[k].shape), tuple(own[k].shape)) for k in own if tuple(sd[k].shape) != tuple(own[k].shape)]
    assert not bad, ("--init_full: shape mismatch (count, first 5: key, file, model)", len(bad), bad[:5])
    r_ = joint.load_state_dict(sd, strict=True)
    assert not r_.missing_keys and not r_.unexpected_keys, ("--init_full: load_state_dict reports", r_)
    if main:
        print("INIT_FULL", path, "fmt", ck["fmt"], "saved at step", ck.get("step"), "| tensors loaded", len(sd), "missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys),
              "| optimizer and step NOT loaded: training starts at step 1 with the schedule of --steps", flush=True)
    return len(sd)


# ------------------------------------------------------------------ joint module
def total_loss_j(qd, outs, gt, trel, n_cand, fixed, Cn, use_dn, opt, unann):
    """= traj_clips.total_loss28; candidates of classes that are not annotated in their clip (unann [B,n_cand]) take no score loss"""
    qm = {k: qd[k].detach() for k in ("pos", "anc", "cls")}          # matching is not differentiable (match28 calls .numpy())
    (b, q, g), ign, st = T28.match28(qm, outs[-1], gt, n_cand, fixed, Cn, gate_size=opt.gate_size, ign_same=bool(opt.ign_same))
    assert not bool(unann[b, q].any()), ("r35 (P1-4): a candidate of a class that is not annotated in its clip was matched", int(unann[b, q].sum()))
    assert bool((qd["cls"][:, :n_cand][b, q] == gt["cls"][b, g]).all()) and bool(gt["pos_obj"][b, g].all()), "r35 (P1-4): matched pair of different classes / non-positive object"
    ign = ign | unann
    loss = 0.0; parts = {}; n = max(len(b), 1); vh = bool(opt.vis_has)
    tgt = torch.zeros(qd["cls"].shape[0], n_cand, device=trel.device); tgt[b, q] = 1; neg = (1 - tgt) * (~ign).float()
    if use_dn:
        db, dq = qd["valid"][:, n_cand:].nonzero(as_tuple=True); dq = dq + n_cand; dg = qd["gi"][db, dq]
    for li, o in enumerate(outs):
        p = torch.sigmoid(o["logit"][:, :n_cand]).clamp(1e-4, 1 - 1e-4)
        l_cls = -(0.25 * tgt * (1 - p) ** 2 * torch.log(p) + 0.75 * neg * p ** 2 * torch.log(1 - p)).sum() / n
        lr_, pr = T28.reg_losses28(o, gt, trel, b, q, g, f"L{li}_", vh)
        loss = loss + 2.0 * l_cls + lr_; parts.update(pr); parts[f"L{li}_cls"] = l_cls.item()
        if use_dn:
            ld, pd = T28.reg_losses28(o, gt, trel, db, dq, dg, f"L{li}_dn_", vh); loss = loss + ld; parts.update(pd)
    with torch.no_grad():
        N = trel.shape[1]; P0 = qd["pos"][:, :, None].expand(-1, -1, N, -1)
        kept = gt["kept"][b, g].float(); parts["init_cen_m"] = (((P0[b, q] - gt["pos"][b, g]).norm(dim=-1) * kept).sum() / kept.sum().clamp(min=1.0)).item() if len(b) else 0.0
        parts["npos_obj"] = float(gt["pos_obj"].sum()); parts["nmatch"] = float(len(b)); parts["n_ign_q"] = float(ign.sum()); parts["n_unann_q"] = float(unann.sum())
    return loss, parts, st


def ground_loss(lg, ph, t_cls, t_h, wts, h_w):
    """= the loss of ground_r25_b.cmd_train (class-weighted cross entropy with ignore 255 + h_w * L1 of the height on ground cells);
    written as sum / weight sum so that a batch without any valid cell gives 0 (F.cross_entropy(mean) would give nan)"""
    v = t_cls != GR.IGN; lgf = lg.float()
    den = (wts[t_cls.clamp(max=len(wts) - 1)] * v).sum().clamp(min=1e-6)
    l_cls = F.cross_entropy(lgf, t_cls, weight=wts, ignore_index=GR.IGN, reduction="sum") / den
    g = (t_cls > 0) & v; l_h = ((ph.float() - t_h).abs() * g).sum() / g.sum().clamp(min=1)
    with torch.no_grad():
        acc = ((lgf.argmax(1) == t_cls) & v).sum().item() / max(int(v.sum()), 1)
        parts = dict(g_cls=l_cls.item(), g_h=l_h.item(), g_acc=acc, g_ground_frac=g.float().mean().item(), g_ign_frac=1 - v.float().mean().item())
    return l_cls + h_w * l_h, parts


def attach_ground(segs, a, main, split):
    """s.gnpz = ground label of every segment (key in exactly one root of --ground). Missing = error unless --ground_allow_missing 1."""
    roots = [os.path.abspath(x) for x in a.ground.split(",") if x]; a.ground = ",".join(roots); miss = []; cnt = {r: 0 for r in roots}
    for r in roots: assert os.path.isdir(r), ("ground label root missing", r)
    for s in segs:
        hit = [r for r in roots if os.path.isfile(os.path.join(r, s.key + ".npz")) and os.path.isfile(os.path.join(r, s.key + ".json"))]
        assert len(hit) <= 1, ("segment key in several ground roots", s.key, hit)
        if not hit: s.gnpz = None; miss.append(s.key); continue
        gm = json.load(open(os.path.join(hit[0], s.key + ".json"))); assert gm["key"] == s.key and gm["split"] == split, ("ground label of another key / split", s.key, gm.get("key"), gm.get("split"))
        s.gnpz = os.path.join(hit[0], s.key + ".npz"); cnt[hit[0]] += 1
    if main: print("GROUND roots (segments found)", cnt, "| segments without ground label", len(miss), miss[:5], "| allow_missing", a.ground_allow_missing, "| classes", a.g_nc, GR.NAMES6[:a.g_nc], flush=True)
    assert a.ground_allow_missing or not miss, ("training segments without a ground label (count, first 5); give all ground roots with --ground or --ground_allow_missing 1", len(miss), miss[:5])
    wn = len(a.g_cls_w.split(",")); assert wn == a.g_nc, ("--g_cls_w needs one weight per ground class", wn, a.g_nc)


def sup_stat(ds, segs, a):
    """r39: share of effective supervision of heads C and D per domain, from --sup_stat random clips per domain (labels only, no image); printed at start-up.
    C: 2 frames per clip, cells with a class (not 255) and ground cells; D: valid cells, clips without any valid positive cell, clips whose label camera height is outside the range."""
    rng = np.random.default_rng(a.seed + 977); N, gap = a.N, a.gap
    for d in sorted(set(s.dom for s in segs)):
        ss = [s for s in segs if s.dom == d and s.nf > (N - 1) * gap]; pick = [ss[int(i)] for i in rng.choice(len(ss), min(a.sup_stat, len(ss)), replace=False)]; cv = []; cg = []; dv = []; dp = []; dc = []; dom = "-"; nog = 0
        for s in pick:
            fidx = int(rng.integers(s.nf - (N - 1) * gap)) + np.arange(N) * gap; Hin, Win = C.in_hw(s.Wm, s.Hm)
            if getattr(s, "gnpz", None) is None: nog += 1
            for i in (fidx[0], fidx[N // 2]):
                cls, _ = ds.gtarget(s, int(i), Hin, Win, False, s.Kin(int(i), Hin, Win)); cv.append(float((cls != GR.IGN).mean())); cg.append(float(((cls != GR.IGN) & (cls > 0)).mean()))
            if ds.bev_on:
                lab = ds.bevlab(s, fidx, False, TR.common_T(np.asarray(s.c2w, np.float64)[fidx], N // 2)[0])
                if lab is not None:
                    dom = lab["dom"]; dv.append(float(lab["valid"].mean())); dp.append(int((lab["occ"].any(0) & lab["valid"]).sum())); dc.append(dom != "indoor" and not (a.bev_camh_lo <= float(lab["camh"]) <= a.bev_camh_hi))
        msg = f"SUPERVISION domain {d} ({dom}) sampled clips {len(pick)} | C: cells with a class {np.mean(cv):.3f}, ground cells {np.mean(cg):.3f}, clips without ground file {nog}"
        if ds.bev_on: msg += f" | D: clips with label {len(dv)}, valid cells {np.mean(dv) if dv else 0:.3f}, clips without valid positive {sum(1 for x in dp if x == 0)}, positive cells per clip {np.mean(dp) if dp else 0:.0f}, camera height outside range {sum(dc)}"
        print(msg, flush=True)


def attach_bev(segs, a, main, split):
    """s.bev_ok = the segment has a structure file <bev_lab>/<train|val>/<key>.pkl of bevlabel_r38. Missing = error unless --bev_allow_missing 1."""
    use_bev(); a.bev_lab = os.path.abspath(a.bev_lab); sub = "train" if split == "train" else "val"; miss = []
    assert os.path.isdir(os.path.join(a.bev_lab, sub)), ("BEV label root missing", a.bev_lab, sub)
    for s in segs:
        s.bev_ok = os.path.isfile(os.path.join(a.bev_lab, sub, s.key + ".pkl"))
        if not s.bev_ok: miss.append(s.key)
    if main: print("BEV label root", a.bev_lab, sub, "| segments with structure file", len(segs) - len(miss), "of", len(segs), "| without", len(miss), miss[:5], "| allow_missing", a.bev_allow_missing, flush=True)
    assert a.bev_allow_missing or not miss, ("training segments without a BEV structure file (count, first 5); --bev_allow_missing 1 trains them without BEV loss", len(miss), miss[:5])
    if main:          # r41: every record that will be read is opened once and checked (key, split, frame count)
        t_ = time.time(); n_ = BL.preflight([(s.key, s.nf) for s in segs if s.bev_ok], a.bev_lab, sub); print("BEV preflight: records checked (key / split / frame count)", n_, "split dir", sub, f"{time.time() - t_:.0f}s", flush=True)


class Joint(nn.Module):
    def __init__(self, a, ncls, mean_lwh):
        super().__init__()
        self.a = a; self.head = C.Head(ncls, gscale=bool(a.gscale))
        self.traj = TR.TrajHead(ncls=ncls, mean_lwh=[list(map(float, x)) for x in mean_lwh], layers=a.layers, N=a.N, ev=a.ev, nsa=a.nsa)
        GR.set_nc(a.g_nc); self.ghead = GR.build()()                      # ground head C (ground_r25_b GHead, g_nc classes)
        self.adapter = AD.Adapter(2048, a.adapter_rank) if a.adapter else None      # optional shared layer in front of A (-> B) and C
        self.register_buffer("g_w", torch.tensor([float(x) for x in a.g_cls_w.split(",")]), persistent=False)
        self.bev = None
        if getattr(a, "bev_on", False): use_bev(); self.bev = use_r45()[1].BEVHead45(c=a.bev_c) if getattr(a, "bev_vggt", 0) else BV.BEVHead(c=a.bev_c, mode="given")      # head D, created LAST (the initial weights of A / B / C are those of r36)

    def ground2(self, hid, z, K, gg):
        """= ground(), also returning the class logits and the height map (for the predicted camera height)"""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, ph = self.ghead(hid, z, K)
        l, p = ground_loss(lg, ph, gg[0], gg[1], self.g_w, self.a.g_h_w)
        return l, p, lg, ph

    @torch.no_grad()
    def camh_pred(self, lg, ph):
        """metric camera height above the ground from the ground head C; ONE function for training and inference (with guards).
        Per frame: -median of the predicted ground height (relative to the camera) over the cells of the bottom 40 % rows (= near ground) with P(ground) > --bev_camh_pg;
        a frame needs >= --bev_camh_cells such cells. Per clip: median over its usable frames; the clip needs >= N // 2 usable frames and a value inside
        [--bev_camh_lo, --bev_camh_hi], otherwise nan = "not usable" (training: fall back to the label height; inference: scale 1, counted).
        lg [BN,nc,gh,gw], ph [BN,gh,gw] -> [B]. No gradient: the scale is a constant for head D and the BEV loss never reaches head C."""
        a = self.a; N = a.N; pg = 1 - torch.softmax(lg.float(), 1)[:, 0]; h = ph.float(); r0 = int(h.shape[1] * 0.6); out = []; nan = torch.tensor(float("nan"), device=h.device)
        for n in range(h.shape[0]):
            m = pg[n, r0:] > a.bev_camh_pg; out.append(-h[n, r0:][m].median() if int(m.sum()) >= a.bev_camh_cells else nan)
        v = torch.stack(out).reshape(-1, N); c = torch.nanmedian(v, 1).values; ok = (torch.isfinite(v).sum(1) >= max(1, N // 2)) & (c >= a.bev_camh_lo) & (c <= a.bev_camh_hi)
        return torch.where(ok, c, torch.full_like(c, float("nan")))

    def bev_fwd(self, hid, z, K, T, dom, camh=None, idx=None, vg=None):
        """head D on the clips idx (all if None) of ONE domain. hid [BN,h,w,2048] frozen tokens, z [BN,h,w], K [BN,3,3], T [B,N,4,4]; camh [b] metric camera
        height of these clips (training: label; inference: camh_pred). indoor or camh None: no scale (1)."""
        N = self.a.N; B = hid.shape[0] // N; r = lambda x: x.reshape(B, N, *x.shape[1:]); hid, z, K = r(hid), r(z), r(K)
        kw = {}
        if vg is not None: vg = r(vg); kw = dict(vg=vg if idx is None else vg[idx])
        if idx is not None: hid, z, K, T = hid[idx], z[idx], K[idx], T[idx]
        if dom == "indoor" or camh is None: return self.bev(hid, z, K, T, dom, None, **kw)
        camh = torch.where((camh >= self.a.bev_camh_lo) & (camh <= self.a.bev_camh_hi), camh, torch.full_like(camh, float("nan")))      # outside the plausible range -> scale 1 (scale_from_cam_height: nan -> 1)
        return self.bev(hid, z, K, T, dom, BV.scale_from_cam_height(z, K, T, dom, camh), **kw)

    @torch.no_grad()
    def infer_d(self, hid, z, K, T, dom, vg=None):
        """r39 inference / validation: ONE forward, ground head C -> predicted camera height -> clip scale -> head D. -> (out of BEVHead, camh [B], lg, ph)"""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, ph = self.ghead(AD.apply(self.adapter, hid), z, K)
        camh = self.camh_pred(lg, ph)
        return self.bev_fwd(hid, z, K, T, dom, camh, None, vg), camh, lg, ph

    def bev_losses(self, hid, z, K, tb, lg, ph, gen, step):
        """BEV loss of the batch (clip-weighted mean over its domains) + fixed set of logged parts.
        Scale source of a driving / outdoor clip: label camera height while step <= --bev_pred_from (warm-up) or with --bev_scale_src label; afterwards the height predicted
        by head C (camh_pred, no gradient) with probability --bev_pred_p (mix; "pred" = always), label height otherwise and whenever the prediction is not usable.
        Logged (sums per step, averaged over the log interval): b_out = driving / outdoor clips, b_okp = of these with a usable prediction, b_fb = not usable (fallback),
        b_pred = clips whose scale came from the prediction, b_cerr = sum |pred - label| m and b_slog = sum |log(pred / label)| (= scale error) over the b_okp clips."""
        a = self.a; dev = hid.device; loss = torch.zeros((), device=dev); nb = 0; pb = {k: 0.0 for k in BEV_KEYS}; camp = self.camh_pred(lg, ph)
        use_pred = a.bev_scale_src != "label" and step > a.bev_pred_from
        for dom, ix, lab in tb["bev"]:
            camh = lab["camh"]; n = len(ix)
            if dom != "indoor":
                okl = torch.isfinite(camh) & (camh >= a.bev_camh_lo) & (camh <= a.bev_camh_hi)      # label camera height usable (the clip is NOT dropped when it is not)
                cp = camp[ix]; okp = torch.isfinite(cp); both = okp & okl; pb["b_skip"] += float((~okl).sum()); pb["b_out"] += n; pb["b_okp"] += float(okp.sum())
                pb["b_cerr"] += float((cp - camh).abs()[both].sum()); pb["b_slog"] += float(torch.log(cp / camh).abs()[both].sum())
                if use_pred: choose = torch.ones(n, dtype=torch.bool, device=dev) if a.bev_scale_src == "pred" else (torch.rand(n, device=dev, generator=gen) < a.bev_pred_p)      # drawn first, NOT merged with okp
                else:
                    choose = torch.zeros(n, dtype=torch.bool, device=dev)
                    if a.bev_camh_jit > 0: camh = camh * torch.exp(a.bev_camh_jit * torch.randn(n, device=dev, generator=gen))
                choose = choose | ~okl          # no usable label height -> prediction path (as at inference)
                camh = torch.where(choose, cp, camh); pb["b_pred"] += float(choose.sum()); pb["b_fb"] += float((choose & ~okp).sum())      # nan -> bev_fwd -> scale_from_cam_height -> scale 1
            out = self.bev_fwd(hid, z, K, tb["T"], dom, camh, ix, tb.get("vg")); l, p = BV.bev_loss(out, lab, dom); loss = loss + l * n; nb += n
            for k in ("occ", "dice", "bnd", "zb", "h"): pb["b_" + k] += float(p[k]) * n
            pb["b_scale"] += float(out["scale"].sum())
        for k in ("b_occ", "b_dice", "b_bnd", "b_zb", "b_h", "b_scale"): pb[k] /= max(nb, 1)
        pb["b_n"] = float(nb)
        return loss / max(nb, 1), pb

    def ground(self, hid, z, K, gg):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, ph = self.ghead(hid, z, K)
        return ground_loss(lg, ph, gg[0], gg[1], self.g_w, self.a.g_h_w)

    def dense(self, hid, z, K):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return dense_forward(self.head, hid, z, K)

    def bucket(self, mem, z, K, pk, tb):
        a = self.a; N = a.N; B = mem.shape[0] // N; dev = mem.device
        bk = TR.Bucket(); bk.N = N; bk.mid = N // 2; bk.hw = tuple(mem.shape[-2:]); bk.hw_in = tuple(int(x) for x in tb["hw_in"]); bk.n = B
        bk.mem = mem.reshape(B, N, *mem.shape[1:]); bk.z = z.reshape(B, N, *z.shape[1:]); bk.K = K.reshape(B, N, 3, 3); bk.T = tb["T"]; bk.trel = tb["trel"]
        bk.pk = lift_pk(pk.reshape(B, N, *pk.shape[1:]), bk.T); bk.gt = tb["gt"]; bk.vis = torch.tensor(np.asarray(C.VIS), device=dev)
        return bk

    def forward(self, hid, z, K, tg, tb, step, rank=0, e2e=True, fixed=False, gen_seed=None, gg=None):
        a = self.a; Cn = self.head.ncls
        hid0 = hid          # head D reads the frozen tokens
        hid = AD.apply(self.adapter, hid)          # identity without --adapter
        heat, reg, mem = self.dense(hid, z, K)
        loss_d, pd = C.loss_fn(heat, reg, K, *tg, a.cen_w, a.norm)
        pk = peaks(heat, reg, K, a.k); memf = mem.float()
        if not e2e: pk = pk.detach(); memf = memf.detach()
        else:
            if a.e2e_scale != 1.0:                       # scale the gradient that the trajectory loss sends into the dense head (values unchanged)
                sc = a.e2e_scale; pk = pk.detach() + sc * (pk - pk.detach()); memf = memf.detach() + sc * (memf - memf.detach())
            if not a.cand_grad: pk = pk.detach()
        bk = self.bucket(memf, z, K, pk, tb)
        gen = torch.Generator(device=hid.device); gen.manual_seed((a.seed * 1000003 + step * 131 + rank) if gen_seed is None else gen_seed)
        qd, gt, n_cand, inp = TR.make_batch(bk, list(range(bk.n)), a, a.dn, gen=gen)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp_traj)):
            outs = self.traj(qd, *inp, n_cand)
        unann = ~torch.gather(tb["ann"], 1, qd["cls"][:, :n_cand])
        loss_t, pt, st = total_loss_j(qd, outs, gt, inp[4], n_cand, fixed, Cn, bool(a.dn), a, unann)
        if gg is None: return loss_d, loss_t, pd, pt, st          # r35 interface (selftest)
        if self.bev is not None:          # A, B, C, D on the same clips
            loss_g, pg, lg, ph = self.ground2(hid, z, K, gg); loss_b, pb = self.bev_losses(hid0, z, K, tb, lg, ph, gen, step)
            return loss_d, loss_t, loss_g, loss_b, pd, pt, pg, pb, st
        loss_g, pg = self.ground(hid, z, K, gg)                   # same clips, same (adapted) tokens
        return loss_d, loss_t, loss_g, pd, pt, pg, st


def to_gpu(b, dev="cuda"):
    o = dict(K=b["K"].to(dev, non_blocking=True), tg=[x.to(dev, non_blocking=True) for x in b["tg"]], hw_in=b["hw_in"])
    o["tb"] = dict(T=b["T"].to(dev), trel=b["trel"].to(dev), ann=b["ann"].to(dev), hw_in=b["hw_in"], gt=[{k: v.to(dev) for k, v in g.items()} for g in b["gt"]])
    o["gg"] = (b["gcls"].to(dev, non_blocking=True).long(), b["gh"].to(dev, non_blocking=True))          # ground target [BN,gh,gw]
    if "bev" in b: o["tb"]["bev"] = [(d, torch.tensor(ix, device=dev, dtype=torch.long), {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in lab.items()}) for d, ix, lab in b["bev"]]      # r39
    for k in ("ims", "hid", "z"):
        if k in b: o[k] = b[k].to(dev, non_blocking=True)
    return o


def backbone(bb, g, N):
    """-> hid [BN,h,w,2048] float32, z [BN,h,w] float32 (online Pi3X or the cached float16 tensors)"""
    if "hid" in g: return g["hid"].float(), g["z"].float()
    import proxyverse_v2p.models.backbone as PF
    ims = g["ims"].float().div(255); BN = ims.shape[0]; B = BN // N
    hid, z = PF.feats(bb, ims.reshape(B, N, *ims.shape[1:]), g["K"].reshape(B, N, 3, 3))
    assert not hid.requires_grad
    return hid.reshape(BN, *hid.shape[2:]), z.reshape(BN, *z.shape[2:])


# ------------------------------------------------------------------ train
RK = ("steps", "lr", "lr_traj", "B", "N", "gap", "seed", "labels", "cen_w", "gscale", "norm", "balance", "warm_frac", "lr_floor", "percep", "traj_w", "e2e_from",
      "cand_grad", "e2e_scale", "layers", "anchors", "quota", "fixed_steps", "dn", "dn_los", "dn_lat", "ev", "nsa", "gate_size", "ign_same", "vis_has", "k", "flip", "cache_root",
      "cache_stride", "amp_traj", "clip_head", "clip_traj", "size_mode", "keys_file", "data_sha", "ann_extra", "times",
      "ground", "ground_w", "g_nc", "g_cls_w", "g_h_w", "g_maxr", "lr_ground", "clip_ground", "ground_allow_missing", "adapter", "adapter_rank", "lr_adapter",
      "heads", "bev_lab", "bev_w", "lr_bev", "clip_bev", "bev_c", "bev_allow_missing", "bev_scale_src", "bev_pred_from", "bev_pred_p", "bev_camh_jit", "bev_camh_lo", "bev_camh_hi", "bev_camh_pg", "bev_camh_cells", "bev_edge_ign", "bev_outer_bnd", "bev_vggt", "vel_w",
      "dom_w", "init_full")
# dom_w / init_full = "" for files written before r57
RK45 = dict(bev_outer_bnd=0, bev_vggt=0, vel_w=0.01, dom_w="", init_full="")


def setup(a, main=True, need_split="train"):
    use_percep(a.percep)
    if a.cfg: C.set_classes(json.load(open(a.cfg)))
    if a.size_mode != "log": C.set_classes(dict(C.CFG, size_mode=a.size_mode))
    if a.ann_extra:           # = dense: "indoor:3,4,7" (ids of the class config) or names; these classes count as annotated (negatives) in segments of that subset
        assert hasattr(C, "ANN_EXTRA"), "--ann_extra needs --percep r32e"; ex = {}
        for p_ in a.ann_extra.split(";"):
            sub, _, cl = p_.partition(":"); assert sub and cl and sub not in ex, ("bad --ann_extra", a.ann_extra)
            ex[sub] = [C.CLS[int(x)] if x.strip().isdigit() else x.strip() for x in cl.split(",")]
        C.set_classes(dict(C.CFG, ann_extra=ex))
    a.labels = ",".join("@".join(os.path.abspath(y) for y in x.split("@")) for x in a.labels.split(","))      # a root may be "dir@keys.json"
    segs = C.load_segs(a.labels)
    for s in segs:
        if not hasattr(s, "dom"): s.dom = 0
    if a.keys_file:
        ks = json.load(open(a.keys_file)) if a.keys_file.endswith(".json") else [l.strip() for l in open(a.keys_file) if l.strip()]
        if isinstance(ks, dict):          # frozen list of the mixed labels ({"outdoor_train": [...], "indoor_train": [...], ..}): filters only the subsets it names
            al = {k[:-6]: set(v) for k, v in ks.items() if k.endswith("_train")}; n0 = len(segs)
            segs = [s for s in segs if s.subset not in al or s.key in al[s.subset]]
            have = {}
            for s in segs: have.setdefault(s.subset, set()).add(s.key)
            miss = {k: sorted(v - have[k])[:5] + [len(v - have[k])] for k, v in al.items() if k in have and v - have[k]}
            assert not miss, ("keys of the frozen list without a label file (first 5 + count)", miss)
            if main: print("FROZEN LIST", a.keys_file, {k: len(v) for k, v in al.items()}, "segments", n0, "->", len(segs), {k: sum(1 for s in segs if s.subset == k) for k in al}, flush=True)
        else:
            assert len(set(ks)) == len(ks), "duplicate keys in --keys_file"; ks = set(ks); segs = [s for s in segs if s.key in ks]
            assert len(segs) == len(ks), ("keys of --keys_file without a label file", len(ks) - len(segs), sorted(ks - set(s.key for s in segs))[:5])
    assert segs and all(s.split == need_split for s in segs), ("training entry: train segments only", set(s.split for s in segs))
    assert len(set(s.key for s in segs)) == len(segs), "duplicate segment keys across the label roots"
    assert len(a.quota) == len(C.CLS), ("--quota needs one number per class", len(a.quota), len(C.CLS)); assert max(a.quota) <= a.k
    if a.cache_root:
        cc = json.load(open(os.path.join(a.cache_root, "cache_cfg.json")))
        assert cc["fmt"] == "pi3x_cache_r31" and cc["N"] == a.N and cc["gap"] == a.gap and cc["stride"] == a.cache_stride and cc["split"] == need_split, ("cache config", cc)
        if not a.cache_partial:      # r33 (P1-7): a finished cache only
            cf = os.path.join(a.cache_root, "CACHE_COMPLETE.json"); assert os.path.isfile(cf), ("no CACHE_COMPLETE.json (unfinished cache?)", cf)
            cseg = json.load(open(cf))["clips_per_segment"]; missc = [s.key for s in segs if s.nf > (a.N - 1) * a.gap and s.key not in cseg]
            assert not missc, ("training segments missing in CACHE_COMPLETE.json", len(missc), missc[:5])
            if main: print("CACHE_COMPLETE.json ok: cache segments", len(cseg), "training segments", len(segs), flush=True)
        have = [s for s in segs if os.path.isfile(os.path.join(a.cache_root, s.key, "meta.npz"))]
        short = sum(1 for s in segs if s.nf <= (a.N - 1) * a.gap)
        if not a.cache_partial: assert len(have) + short == len(segs), ("cache incomplete (use --cache_partial 1 to train on what is there)", len(have), len(segs))
        if main: print("CACHE", a.cache_root, "segments with cache", len(have), "of", len(segs), flush=True)
        segs = have
    if a.ann_extra: assert all(any(s.subset == k for s in segs) for k in C.ANN_EXTRA), ("--ann_extra names a subset that no loaded segment has", sorted(C.ANN_EXTRA))
    if main and a.ann_extra: print("ann_extra (subset -> classes additionally treated as annotated, dense AND trajectory loss):", C.CFG.get("ann_extra"), flush=True)
    attach_ground(segs, a, main, need_split)          # r36
    if getattr(a, "bev_on", False): attach_bev(segs, a, main, need_split)          # r39
    info = seg_info(segs, a.times)
    # domain names of the label roots (--balance domain); --dom_w is checked here, before any GPU work
    if a.balance == "domain":
        a.dom_names = dom_names_of(segs)
        if main: print("r57 domain names (s.dom -> name)", a.dom_names, "| --dom_w", a.dom_w or "(not given)", flush=True)
        if a.dom_w: dom_weights(a.dom_w, a.dom_names)
    if main:
        import hashlib as _h
        dev = [float(np.abs((v["tt"] - v["tt"][0]) - np.arange(len(v["tt"])) / v["fps"]).max()) for v in info.values()]
        print("TIMES", a.times, "sha1", _h.sha1(open(a.times, "rb").read()).hexdigest(), "segments", len(info), "max |t - index / fps| s: median %.4f max %.4f, segments > 0.03 s: %d" % (float(np.median(dev)), max(dev), sum(d > 0.03 for d in dev)), flush=True)
    domc = [sum(1 for x in segs if x.dom == d) for d in sorted(set(x.dom for x in segs))]      # r33 (P1-8)
    if main: print("SEGMENTS PER DOMAIN", domc, "expected", a.expect_segs or "(not given)", flush=True)
    if a.expect_segs: assert domc == [int(x) for x in a.expect_segs.split(",")], ("segments per domain differ from --expect_segs", domc, a.expect_segs)
    import hashlib
    a.data_sha = hashlib.sha1("\n".join(sorted(f"{s.key}:{s.nf}:{s.dom}:{int(s.gnpz is not None)}" + (f":{int(s.bev_ok)}" if getattr(a, "bev_on", False) else "") for s in segs)).encode()).hexdigest()      # the actual training segments; checked on resume
    if main:
        print("segments", len(segs), "frames", sum(s.nf for s in segs), "classes", len(C.CLS), C.CLS, "| domains", {d: sum(1 for x in segs if x.dom == d) for d in sorted(set(x.dom for x in segs))},
              "with annotated_classes", sum(1 for x in segs if getattr(x, "ann_raw", None) is not None), "flagged (no dynamic trajectory loss)", sum(1 for v in info.values() if v["flagged"]),
              "size_mode", getattr(C, "SIZE_MODE", "log"), "percep", a.percep, flush=True)
    return segs, info


def committed(out):
    """steps with a commit marker ckpt/joint_step<N>.pt (written LAST and atomically; it holds both heads + optimizer)"""
    return sorted(int(os.path.basename(p)[10:16]) for p in glob.glob(os.path.join(out, "ckpt", "joint_step??????.pt")))


def quarantine(out):
    """head_step / traj_step files without the joint_step marker of the same step = leftovers of an interrupted save: renamed (never deleted, never reused)"""
    ok = set(committed(out)); n = 0
    for p in sorted(glob.glob(os.path.join(out, "ckpt", "head_step??????.pt")) + glob.glob(os.path.join(out, "ckpt", "traj_step??????.pt")) + glob.glob(os.path.join(out, "ckpt", "ghead_step??????.pt")) + glob.glob(os.path.join(out, "ckpt", "bev_step??????.pt"))):
        if int(os.path.basename(p)[-9:-3]) not in ok:
            q = p + ".orphan_" + time.strftime("%m%d_%H%M%S"); os.rename(p, q); n += 1; print("ORPHAN (no joint_step marker) renamed to", q, flush=True)
    return n


def fault(where, step):      # test hook: JOINT_R33_FAULT=after_head:<step> | after_traj:<step> | after_joint:<step>
    if os.environ.get("JOINT_R33_FAULT", "") == f"{where}:{step}": print("FAULT INJECTION", where, step, flush=True); os._exit(9)


def save(a, out, step, joint, opt, world, immutable):
    sd = dict(joint=joint.state_dict(), opt=opt.state_dict(), step=step, args=vars(a), world=world, cfg=C.CFG, fmt="joint_r39")
    last = os.path.join(out, "last.pt")
    if immutable:      # one transaction: head_step, traj_step, then joint_step (= commit). A resume starts from the newest committed step, so a committed step is never recomputed.
        p = os.path.join(out, "ckpt", f"joint_step{step:06d}.pt"); ph = os.path.join(out, "ckpt", f"head_step{step:06d}.pt"); pt = os.path.join(out, "ckpt", f"traj_step{step:06d}.pt")
        pg = os.path.join(out, "ckpt", f"ghead_step{step:06d}.pt"); hk = "head" if joint.adapter is None else "head_adapt"
        ad = {} if joint.adapter is None else dict(adapter=joint.adapter.state_dict(), adapter_rank=a.adapter_rank)
        assert not os.path.exists(p), ("committed checkpoint exists, refusing to overwrite", p)
        quarantine(out); sid = f"{step}:{time.time():.3f}:{os.getpid()}"; sd["save_id"] = sid
        torch.save(dict(**{hk: joint.head.state_dict()}, step=step, args=vars(a), cfg=C.CFG, save_id=sid, **ad), ph + ".tmp"); os.replace(ph + ".tmp", ph); fault("after_head", step)
        torch.save(dict(model=joint.traj.state_dict(), step=step, args=vars(a), fmt="traj_r28", extra=dict(joint=True, save_id=sid),
                        cache_cfg=dict(cls=list(C.CLS), mean_lwh=np.asarray(C.MEAN_LWH, float).round(4).tolist())), pt + ".tmp"); os.replace(pt + ".tmp", pt); fault("after_traj", step)
        torch.save(dict(**{hk: joint.ghead.state_dict()}, step=step, args=vars(a), names=list(GR.NAMES), fmt="ghead_r36", save_id=sid, **ad), pg + ".tmp"); os.replace(pg + ".tmp", pg); fault("after_ghead", step)
        if joint.bev is not None:          # head D file, before the commit marker
            pv = os.path.join(out, "ckpt", f"bev_step{step:06d}.pt")
            torch.save(dict(head=joint.bev.state_dict(), step=step, args=vars(a), c=a.bev_c, mode="given", fmt="bevhead_r37", save_id=sid), pv + ".tmp"); os.replace(pv + ".tmp", pv); fault("after_bev", step)
        torch.save(sd, p + ".tmp"); os.replace(p + ".tmp", p); print("CKPT", p, flush=True); fault("after_joint", step)
    torch.save(sd, last + ".tmp"); os.replace(last + ".tmp", last)


def cmd_train(a):
    rank = int(os.environ.get("LOCAL_RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1)); ddp = world > 1
    assert int(os.environ.get("RANK", rank)) == rank, "single node only"
    if ddp:
        if a.ddp_one_gpu: assert torch.cuda.device_count() == 1      # rehearsal: all ranks on the one visible GPU
        else: assert torch.cuda.device_count() == world, ("visible GPUs != ranks", torch.cuda.device_count(), world); torch.cuda.set_device(rank)
        torch.distributed.init_process_group("gloo" if a.ddp_one_gpu else "nccl")      # NCCL refuses two ranks on one GPU; gloo is for the one-GPU rehearsal only
    else: assert torch.cuda.device_count() == 1, "several GPUs visible but not launched through torch.distributed.run"
    main = rank == 0; torch.manual_seed(a.seed * 1000 + rank)
    segs, info = setup(a, main)
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True); last = os.path.join(a.out, "last.pt")
    joint = Joint(a, len(C.CLS), C.MEAN_LWH).cuda()
    opt = torch.optim.AdamW([dict(params=list(joint.head.parameters()), lr=a.lr), dict(params=list(joint.traj.parameters()), lr=a.lr_traj), dict(params=list(joint.ghead.parameters()), lr=a.lr_ground)]
                            + ([dict(params=list(joint.adapter.parameters()), lr=a.lr_adapter)] if joint.adapter is not None else [])
                            + ([dict(params=list(joint.bev.parameters()), lr=a.lr_bev)] if joint.bev is not None else []), weight_decay=0.01); step0 = 0      # head D = last group
    if a.resume:
        cs = committed(a.out); assert os.path.isfile(last) or cs, ("--resume but neither last.pt nor a committed joint_step checkpoint", a.out)      # a run with committed checkpoints but no last.pt can resume
        ck = torch.load(last, map_location="cpu", weights_only=False) if os.path.isfile(last) else dict(step=-1, fmt="joint_r39"); assert ck.get("fmt") == "joint_r39"
        if cs and cs[-1] > ck["step"]:
            pj = os.path.join(a.out, "ckpt", f"joint_step{cs[-1]:06d}.pt")
            if main: print("RESUME: last.pt (step", ck["step"], ") is older than the committed", pj, "-> resuming from the committed checkpoint", flush=True)
            ck = torch.load(pj, map_location="cpu", weights_only=False); assert ck.get("fmt") == "joint_r39" and ck["step"] == cs[-1]
            for nm_ in ("head", "traj", "ghead") + (("bev",) if a.bev_on else ()):          # the per-head files of the committed step must be there and carry the joint's save_id
                pf_ = os.path.join(a.out, "ckpt", f"{nm_}_step{cs[-1]:06d}.pt"); assert os.path.isfile(pf_), ("committed step without its per-head file", pf_)
                cf_ = torch.load(pf_, map_location="cpu", weights_only=False); assert (cf_.get("save_id") or cf_.get("extra", {}).get("save_id")) == ck["save_id"], ("per-head file of another save", pf_)
        if main: quarantine(a.out)
        assert ck["cfg"] == C.CFG and ck["world"] == world, "resume with a different class table / number of GPUs"
        bad = {k: (ck["args"].get(k, RK45.get(k)), getattr(a, k)) for k in RK if ck["args"].get(k, RK45.get(k)) != getattr(a, k)}
        assert not bad, ("resume with different training settings (saved, now)", bad)
        joint.load_state_dict(ck["joint"]); opt.load_state_dict(ck["opt"]); step0 = ck["step"]
        if main: print("RESUMED from", last, "step", step0, flush=True)
    else:
        if main: assert not os.path.isfile(last) and not glob.glob(os.path.join(a.out, "ckpt", "*_step*.pt")), ("output dir already holds a run; use --resume or a new --out", a.out)
        if a.init_head:
            ck = torch.load(a.init_head, map_location="cpu", weights_only=False); C.load_init(joint.head, ck, main)
        if a.init_traj:
            ck = torch.load(a.init_traj, map_location="cpu", weights_only=False); joint.traj.load_state_dict(ck["model"])
        if a.init_joint:          # A / B / C (+ adapter) from a joint_r36 / joint_r39 checkpoint; head D keeps its fresh initialisation unless the file has it
            ck = torch.load(a.init_joint, map_location="cpu", weights_only=False); assert ck.get("fmt") in ("joint_r36", "joint_r39") and ck["cfg"] == C.CFG, ("--init_joint: other format / class table", ck.get("fmt"))
            r_ = joint.load_state_dict({k_: v_ for k_, v_ in ck["joint"].items() if not k_.startswith("bev.")}, strict=False)      # head D is never taken from the file; assert not r_.unexpected_keys and all(k.startswith("bev.") for k in r_.missing_keys), ("--init_joint: keys do not fit", r_.unexpected_keys[:5], r_.missing_keys[:5])
            if main: print("INIT_JOINT", a.init_joint, "fmt", ck["fmt"], "step", ck.get("step"), "| tensors left at fresh initialisation (head D)", len(r_.missing_keys), flush=True)
        # whole joint module from a joint checkpoint, weights only
        if a.init_full:
            load_init_full(joint, a.init_full, main)
    model = torch.nn.parallel.DistributedDataParallel(joint, device_ids=[torch.cuda.current_device()], find_unused_parameters=True) if ddp else joint
    ds = JointSet(segs, info, a, rank, a.percep); dl = loader(ds, step0 + 1, a.steps, a.workers)
    # actual per-domain sampling probabilities
    if main and a.balance == "domain": print(ds.dom_report(), flush=True)
    bb = None
    if not a.cache_root:
        import proxyverse_v2p.models.backbone as PF
        bb = PF.load_pi3x(); assert not bb.training and not any(p.requires_grad for p in bb.parameters())
    vm = None
    if a.bev_on and a.bev_vggt:
        assert not a.cache_root, "--bev_vggt 1 needs the images: online Pi3X only (no --cache_root)"
        H45 = use_r45()[1]; vm = H45.load_vggt("cuda"); assert not vm.training and not any(p.requires_grad for p in vm.parameters())
        assert any(k.startswith("proj_v.") for k in joint.bev.state_dict()), "head D without proj_v"
    if main: print("r45 switches: bev_outer_bnd", a.bev_outer_bnd, "bev_vggt", a.bev_vggt, "vel_w", a.vel_w, "| lr dense / traj / ground / bev", a.lr, a.lr_traj, a.lr_ground, a.lr_bev, flush=True)
    hp = list(joint.head.parameters()); tp = list(joint.traj.parameters()); gp = list(joint.ghead.parameters()); apar = list(joint.adapter.parameters()) if joint.adapter is not None else []
    if main and a.sup_stat > 0:          # labels only; own random generator, nothing of the training stream is touched
        sup_stat(ds, segs, a); ds.gcache.clear()          # r41: nothing loaded for the statistics is carried into the workers
        for s_ in segs:
            if hasattr(s_, "drop"): s_.drop()
        if BL is not None: BL._CACHE.clear()
    bp = list(joint.bev.parameters()) if joint.bev is not None else []          # r39
    if main and bp: print("r39 params M: BEV head D", sum(p.numel() for p in bp) / 1e6, "| bev_w", a.bev_w, "lr_bev", a.lr_bev, "clip_bev", a.clip_bev, "scale source (training)", a.bev_scale_src, "label-only warm-up steps", a.bev_pred_from, "p(pred)", a.bev_pred_p, "camh jitter", a.bev_camh_jit, "| r41: labels bevlabel_r41 (single owner), split", ds.bev_split, "edge ignore band m", a.bev_edge or "off", flush=True)
    if main: print("r36 params M: ground head", sum(p.numel() for p in gp) / 1e6, "adapter", sum(p.numel() for p in apar) / 1e6, "| ground_w", a.ground_w, "lr_ground", a.lr_ground, "lr_adapter", a.lr_adapter, flush=True)
    if main: print("params M: dense head", sum(p.numel() for p in hp) / 1e6, "traj head", sum(p.numel() for p in tp) / 1e6, "| world", world, "clips/step", world * a.B, "frames/step", world * a.B * a.N,
                   "queries/clip", len(a.anchors) * sum(a.quota), "| lr", a.lr, a.lr_traj, "warm", a.warm_frac, "floor", a.lr_floor, "| logged losses are local values of rank 0 | args", vars(a), flush=True)
    log = open(os.path.join(a.out, "train_log.tsv"), "a") if main else None; acc = {}; cst = None; t0 = time.time(); tb_ = 0.0; tw = 0.0; nacc = 0
    dlog = open(os.path.join(a.out, f"draws_rank{rank}.tsv"), "a") if a.log_draws else None
    if main and step0: log.write(f"# RESUME from step {step0} {time.strftime('%H:%M:%S')}\n")
    stop_at = a.stop_at or a.steps; t1 = time.time(); kk = f"L{a.layers - 1}_"
    for step, cb in dl:
        tw += time.time() - t1
        opt.param_groups[0]["lr"] = C.lr_at(step, a.steps, a.lr, a.warm_frac, a.lr_floor); opt.param_groups[1]["lr"] = C.lr_at(step, a.steps, a.lr_traj, a.warm_frac, a.lr_floor)
        opt.param_groups[2]["lr"] = C.lr_at(step, a.steps, a.lr_ground, a.warm_frac, a.lr_floor)
        if apar: opt.param_groups[3]["lr"] = C.lr_at(step, a.steps, a.lr_adapter, a.warm_frac, a.lr_floor)
        if bp: opt.param_groups[-1]["lr"] = C.lr_at(step, a.steps, a.lr_bev, a.warm_frac, a.lr_floor)
        if dlog is not None and step - step0 <= a.log_draws: dlog.write(f"{step}\t{rank}\t{cb['draws']}\n"); dlog.flush()
        g = to_gpu(cb); t2 = time.time()
        hid, z = backbone(bb, g, a.N)
        if vm is not None:
            im_ = g["ims"].float().div(255); vg_ = H45.vg_feats(vm, im_.reshape(-1, a.N, *im_.shape[1:]), tuple(hid.shape[1:3]))
            assert not vg_.requires_grad; g["tb"]["vg"] = vg_.reshape(hid.shape[0], *vg_.shape[2:])
        torch.cuda.synchronize(); tb_ += time.time() - t2
        e2e = step >= a.e2e_from; fixed = step <= a.fixed_steps
        r_ = model(hid, z, g["K"], g["tg"], g["tb"], step, rank, e2e, fixed, None, g["gg"])
        if bp: loss_d, loss_t, loss_g, loss_b, pd, pt, pg, pb, st = r_
        else: loss_d, loss_t, loss_g, pd, pt, pg, st = r_
        loss = loss_d + a.traj_w * loss_t + a.ground_w * loss_g          # ONE loss for A, B and C
        if bp: loss = loss + a.bev_w * loss_b          # + D
        adiag = None      # r36 diagnostic (single GPU, --grad_diag 1, adapter on): gradient norm of each loss term on the shared adapter
        if main and (not ddp) and a.grad_diag and apar and step % a.log_every == 0:
            nrm = lambda gs: math.sqrt(sum(float((x.float() ** 2).sum()) for x in gs if x is not None))
            adiag = [nrm(torch.autograd.grad(x, apar, retain_graph=True, allow_unused=True)) for x in (loss_d, a.traj_w * loss_t, a.ground_w * loss_g)]
        gdiag = None      # r33 (P0-1): never under DDP (extra autograd.grad on the DDP graph); single GPU only with --grad_diag 1
        if main and (not ddp) and a.grad_diag and e2e and step % a.log_every == 0:      # diagnostic: size of the trajectory-loss gradient on the dense head (before clipping)
            gg = torch.autograd.grad(a.traj_w * loss_t, hp, retain_graph=True, allow_unused=True); gd_ = torch.autograd.grad(loss_d, hp, retain_graph=True, allow_unused=True)
            gdiag = (math.sqrt(sum(float((x.float() ** 2).sum()) for x in gg if x is not None)), math.sqrt(sum(float((x.float() ** 2).sum()) for x in gd_ if x is not None)))
        opt.zero_grad(set_to_none=True); loss.backward()
        gh = float(torch.nn.utils.clip_grad_norm_(hp, a.clip_head)); gt_ = float(torch.nn.utils.clip_grad_norm_(tp, a.clip_traj))
        gg_ = float(torch.nn.utils.clip_grad_norm_(gp, a.clip_ground)); ga_ = float(torch.nn.utils.clip_grad_norm_(apar, a.clip_head)) if apar else 0.0
        gb_ = float(torch.nn.utils.clip_grad_norm_(bp, a.clip_bev)) if bp else 0.0
        if not (math.isfinite(loss.item()) and math.isfinite(gh) and math.isfinite(gt_) and math.isfinite(gg_) and math.isfinite(ga_) and math.isfinite(gb_)):      # checked BEFORE the update: the weights / last.pt stay clean
            print("NONFINITE rank", rank, "step", step, "loss", loss.item(), "dense / traj / ground", loss_d.item(), loss_t.item(), loss_g.item(), "grad norms", gh, gt_, gg_, ga_, gb_, cb["draws"], flush=True); sys.exit(3)
        opt.step()
        if main:
            parts = dict(loss=loss.item(), dense=loss_d.item(), traj=loss_t.item(), ground=loss_g.item(), gn_head=gh, gn_traj=gt_, gn_ground=gg_, gn_adapter=ga_)
            parts.update({"d_" + k: v for k, v in pd.items()}); parts.update(pt); parts.update(pg)
            if bp: parts.update(pb); parts["bev"] = loss_b.item(); parts["gn_bev"] = gb_
            for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
            nacc += 1; cst = st if cst is None else {k: cst[k] + st[k] for k in st}
            if step % a.log_every == 0 or step == step0 + 1:
                show = ["loss", "dense", "traj", "ground", "g_cls", "g_h", "g_acc", "g_ign_frac", "gn_ground", "gn_adapter", "bev", "b_occ", "b_dice", "b_bnd", "b_zb", "b_h", "b_scale", "b_n", "b_skip", "b_out", "b_okp", "b_fb", "b_pred", "b_cerr", "b_slog", "gn_bev", "d_heat", "d_off", "d_z", "d_size", "d_yaw", "d_cen", "d_npos", kk + "cls", kk + "cen", kk + "cen_m", "init_cen_m", kk + "dn_cen_m",
                        kk + "size", kk + "yaw", kk + "vis", "nmatch", "npos_obj", "n_ign_q", "gn_head", "gn_traj"]
                n = step - step0; el = time.time() - t0
                msg = f"step {step} " + " ".join(f"{k} {acc[k] / nacc:.4f}" for k in show if k in acc) + \
                      f" | e2e {int(e2e)} fixed {int(fixed)} lr {opt.param_groups[0]['lr']:.2e} s/step {el / n:.3f} backbone {tb_ / n:.3f} wait_data {tw / n:.3f} peakGB {torch.cuda.max_memory_allocated() / 2**30:.1f}"
                if gdiag is not None: msg += f" | head grad norm from traj loss {gdiag[0]:.2f} from dense loss {gdiag[1]:.2f}"
                if adiag is not None: msg += f" | adapter grad norm from dense {adiag[0]:.3f} traj {adiag[1]:.3f} ground {adiag[2]:.3f}"
                print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = {}; nacc = 0
            if step % a.cls_log_every == 0:
                cfgl = dict(cls=C.CLS); msg = f"cls step {step} positives/unmatched_rate/no_candidate_in_gate_rate " + T28.cls_line(cfgl, cst); print(msg, flush=True); log.write(msg + "\n"); log.flush(); cst = None
            if step % a.save_every == 0 or step % a.ckpt_every == 0 or step == a.steps:
                save(a, a.out, step, joint, opt, world, step % a.ckpt_every == 0 or step == a.steps)
        if step >= stop_at and step < a.steps: print("STOP_AT", step, flush=True); os._exit(0)      # test hook: simulated interruption
        t1 = time.time()
    if main: print("TRAIN_DONE", a.steps, flush=True)
    if ddp: torch.distributed.destroy_process_group()


# ------------------------------------------------------------------ self tests
def gnorm(ps): return math.sqrt(sum(float((p.grad.float() ** 2).sum()) for p in ps if p.grad is not None))


def cmd_selftest(a):
    torch.manual_seed(0); ok = True
    segs, info = setup(a, True, a.split); joint = Joint(a, len(C.CLS), C.MEAN_LWH).cuda()
    import proxyverse_v2p.models.backbone as PF
    bb = PF.load_pi3x(); cr = a.cache_root; a.cache_root = ""
    ds = JointSet(segs, info, a, 0, a.percep); ds.flip = bool(a.flip)
    # --- (0) flip geometry: mirrored clip == mirror image of the unflipped clip in the common frame (y -> -y), boxes identical otherwise
    step, cb = ds[1]; s = next(x for x in segs if x.key == cb["draws"].split()[0].split(":")[0]); t0 = int(cb["draws"].split()[0].split(":")[1]); Hin, Win = cb["hw_in"]
    c0 = ds.clip(s, t0, False, Hin, Win); c1 = ds.clip(s, t0, True, Hin, Win); g0, g1 = c0["gt"], c1["gt"]
    m = torch.tensor([1.0, -1.0, 1.0]); dpos = float(((g0["pos"] * m - g1["pos"]).abs() * g0["has"][..., None]).max()) if len(g0["cls"]) else 0.0
    dpsi = float((torch.remainder(g0["psi"] + g1["psi"] + math.pi, 2 * math.pi) - math.pi).abs().mul(g0["has"]).max()) if len(g0["cls"]) else 0.0
    dT = float(np.abs(c0["T"][:, :3, 3] * np.array([1, -1, 1]) - c1["T"][:, :3, 3]).max())
    f0 = dpos < 1e-3 and dpsi < 1e-3 and dT < 1e-6 and torch.equal(g0["cls"], g1["cls"]) and len(g0["cls"]) > 0; ok &= f0
    print(f"[flip] objects {len(g0['cls'])} max |pos_flip - mirror(pos)| {dpos:.2e} m, |psi_flip + psi| {dpsi:.2e} rad, camera path {dT:.2e} m, heat target mirrored "
          f"{bool(np.array_equal(c0['T5'][0][0][:, :, ::-1], c1['T5'][0][0]))} -> {'OK' if f0 else 'FAILED'}", flush=True)
    # --- (a) gradient paths
    g = to_gpu(cb); hid, z = backbone(bb, g, a.N); HP = lambda: list(joint.head.parameters()); TP = lambda: list(joint.traj.parameters())
    for L in joint.traj.layers:        # the output layers of the trajectory head are zero-initialised (no gradient to its inputs at step 0): perturb them for this test
        nn.init.normal_(L.out_frame[-1].weight, std=0.02); nn.init.normal_(L.out_q[-1].weight, std=0.02)
    sub = dict(proj=joint.head.proj, geo=joint.head.geo, b1=joint.head.b1, up=joint.head.up, b2=joint.head.b2, heat=joint.head.heat, reg=joint.head.reg)

    def run(e2e, which):
        joint.zero_grad(set_to_none=True); ld, lt, pd, pt, st = joint(hid, z, g["K"], g["tg"], g["tb"], 1, 0, e2e, True)
        (ld if which == "dense" else lt).backward()
        return gnorm(HP()), gnorm(TP()), {k: gnorm(list(v.parameters())) for k, v in sub.items()}, float(ld), float(lt), pt
    hd, td, sd, ld, lt, pt = run(True, "dense"); ht, tt, st_, _, _, _ = run(True, "traj"); hx, tx, _, _, _, _ = run(False, "traj")
    a.cand_grad = 0; hm, _, sm, _, _, _ = run(True, "traj"); a.cand_grad = 1
    fa = hd > 0 and td == 0 and ht > 0 and tt > 0 and hx == 0 and tx > 0 and hm > 0 and all(st_[k] > 0 for k in sub) and sm["heat"] == 0 and sm["reg"] == 0 and sm["b1"] > 0; ok &= fa
    print(f"[grad] dense loss {ld:.4f} traj loss {lt:.4f} (matched {pt['nmatch']:.0f} of {pt['npos_obj']:.0f} objects) | dense loss -> head {hd:.3e}, traj head {td:.3e} | "
          f"traj loss, e2e: head {ht:.3e} traj {tt:.3e}, per block {({k: f'{v:.2e}' for k, v in st_.items()})} | traj loss, detached: head {hx:.3e} traj {tx:.3e} | "
          f"traj loss, cand_grad 0 (feature path only): head {hm:.3e}, heat {sm['heat']:.1e} reg {sm['reg']:.1e} b1 {sm['b1']:.2e} -> {'OK' if fa else 'FAILED'}", flush=True)
    # --- (b) dense output of the joint forward == percep Head.forward (same weights, same inputs), loss_fn equal; in eval and with a second batch
    with torch.no_grad():
        dm = 0.0; dl = 0.0
        for st_i in (1, 2, 3):
            _, cb2 = ds[st_i]; g2 = to_gpu(cb2); h2, z2 = backbone(bb, g2, a.N)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                heat1, reg1, _ = dense_forward(joint.head, h2, z2, g2["K"]); heat2, reg2 = joint.head(h2, z2, g2["K"])
            dm = max(dm, float((heat1.float() - heat2.float()).abs().max()), float((reg1.float() - reg2.float()).abs().max()))
            l1, _ = C.loss_fn(heat1, reg1, g2["K"], *g2["tg"], a.cen_w, a.norm); l2, _ = C.loss_fn(heat2, reg2, g2["K"], *g2["tg"], a.cen_w, a.norm); dl = max(dl, abs(float(l1) - float(l2)))
            ld3, _, _, _, _ = joint(h2, z2, g2["K"], g2["tg"], g2["tb"], st_i, 0, True, True); dl = max(dl, abs(float(ld3) - float(l2)))
        # the targets of the joint loader == percep make_target called directly (first frame of every clip of step 1)
        tgd = 0.0
        for bi, dr in enumerate(cb["draws"].split()):
            key, t0_, fl = dr.split(":"); s_ = next(x for x in segs if x.key == key); ref = C.make_target(s_, int(t0_), Hin, Win, bool(int(fl)))
            for j in range(5): tgd = max(tgd, float(np.abs(ref[j] - cb["tg"][j][bi * a.N].numpy()).max()))
    fb = dm < 1e-3 and dl < 1e-4 and tgd == 0.0; ok &= fb
    print(f"[dense eq] 3 batches: max |heat / reg difference| joint forward vs percep Head.forward {dm:.3e}; max |dense loss difference| {dl:.3e}; targets vs make_target {tgd:.3e} -> {'OK' if fb else 'FAILED'}", flush=True)
    # --- (e) annotated_classes masking of the trajectory loss (only if some segment carries annotated_classes)
    msegs = [x for x in segs if getattr(x, "ann_raw", None) is not None]
    if msegs:
        dsm = JointSet(msegs, info, a, 0, a.percep); dsm._init(); _, cbm = dsm[1]; gm = to_gpu(cbm); ann = gm["tb"]["ann"]
        with torch.no_grad():
            hm_, zm_ = backbone(bb, gm, a.N); heat, reg, mem = joint.dense(hm_, zm_, gm["K"]); bkm = joint.bucket(mem.float(), zm_, gm["K"], peaks(heat, reg, gm["K"], a.k), gm["tb"])
            gen = torch.Generator(device="cuda"); gen.manual_seed(3); qd, gt, n_cand, inp = TR.make_batch(bkm, list(range(bkm.n)), a, a.dn, gen=gen); outs = joint.traj(qd, *inp, n_cand)
            unann = ~torch.gather(ann, 1, qd["cls"][:, :n_cand]); none = torch.zeros_like(unann)
            l1, _, _ = total_loss_j(qd, outs, gt, inp[4], n_cand, True, len(C.CLS), bool(a.dn), a, unann)
            outs2 = [dict(o) for o in outs]
            for o in outs2: o["logit"] = o["logit"].clone(); o["logit"][:, :n_cand][unann] += 5.0
            l2, _, _ = total_loss_j(qd, outs2, gt, inp[4], n_cand, True, len(C.CLS), bool(a.dn), a, unann)
            l3, _, _ = total_loss_j(qd, outs2, gt, inp[4], n_cand, True, len(C.CLS), bool(a.dn), a, none)
            gtc = torch.cat([g_["cls"] for g_ in gm["tb"]["gt"]]); bidx = torch.cat([torch.full_like(g_["cls"], i_) for i_, g_ in enumerate(gm["tb"]["gt"])])
            gbad = int((~ann[bidx, gtc]).sum()) if len(gtc) else 0
            # dense side: changing the outputs of unannotated channels must not change the dense loss
            annf = ann.repeat_interleave(a.N, 0); h2 = heat.float().clone(); h2[~annf] += 3.0; r2 = reg.float().clone(); r2[~annf] += 1.0
            d1, _ = C.loss_fn(heat, reg, gm["K"], *gm["tg"], a.cen_w, a.norm); d2, _ = C.loss_fn(h2, r2, gm["K"], *gm["tg"], a.cen_w, a.norm)
        fe = abs(float(l1) - float(l2)) < 1e-5 * max(1.0, abs(float(l1))) and float(l3) > float(l1) and gbad == 0 and int(unann.sum()) > 0 and abs(float(d1) - float(d2)) < 1e-5 * max(1.0, abs(float(d1))); ok &= fe
        print(f"[mask] {cbm['draws']}: annotated classes per clip {ann.sum(1).tolist()} of {len(C.CLS)}; candidates of unannotated classes {int(unann.sum())} of {unann.numel()}; gt objects of unannotated classes {gbad}; "
              f"traj loss {float(l1):.5f}, after +5 on the score logits of unannotated candidates {float(l2):.5f} (without the mask {float(l3):.5f}); dense loss {float(d1):.5f}, after changing unannotated channels {float(d2):.5f} -> {'OK' if fe else 'FAILED'}", flush=True)
    # --- (c) against a traj_cache_r28 cache (frozen dense checkpoint of that cache): tensors and trajectory loss
    if a.cache_traj:
        cc = json.load(open(os.path.join(a.cache_traj, "cache_cfg.json"))); ck = torch.load(cc["ckpt"], map_location="cpu", weights_only=False)
        assert list(ck["cfg"]["cls"]) == list(C.CLS), "class table of the cache differs from --cfg"
        C.set_classes(ck["cfg"]); C.SIZE_CLIP = float(cc.get("size_clip", 2.0))     # the class sizes / size clip the cache was written with (test only)
        joint = Joint(a, len(C.CLS), C.MEAN_LWH).cuda(); C.load_head(joint.head, ck["head"]); joint.eval(); csegs, ccfg = T28.build_index(a.cache_traj, None)
        cs = next(c for c in csegs if any(x.key == c["key"] for x in segs)); si = csegs.index(cs); s = next(x for x in segs if x.key == cs["key"])
        pairs = [(si, ci) for ci in range(min(a.B, cs["n"]))]; cbk = T28.to_bucket(T28.load_clips(csegs, ccfg, pairs, True), ccfg)
        m = np.load(os.path.join(cs["dir"], "meta.npz")); Hin, Win = [int(x) for x in m["hw"]]
        items = [ds.clip(s, int(m["starts"][ci]), False, Hin, Win) for _, ci in pairs]; g = to_gpu(ds.pack(items, Hin, Win, ""))
        with torch.no_grad():
            hid, z = backbone(bb, g, a.N); heat, reg, mem = joint.dense(hid, z, g["K"]); pk = peaks(heat, reg, g["K"], a.k)
            bk = joint.bucket(mem.float(), z, g["K"], pk, g["tb"])
            d = {k: float((getattr(bk, k).float() - getattr(cbk, k).float()).abs().max()) for k in ("mem", "z", "K", "T", "trel")}
            d["z"] = float(((bk.z.float() - cbk.z.float()).abs() / bk.z.float().abs().clamp(min=1.0)).max())      # relative (the cache stores float16)
            sc_j, sc_c = bk.pk[..., 0], cbk.pk[..., 0]; d["pk_score"] = float((sc_j - sc_c).abs().max())
            strong = (sc_c > 0.1) & ((sc_j - sc_c).abs() < 0.02); d["pk_pos(m), score>0.1"] = float(((bk.pk[..., 1:4] - cbk.pk[..., 1:4]).norm(dim=-1) * strong).max()); d["n score>0.1"] = int(strong.sum())
            gd = 0.0
            for gj, gc in zip(bk.gt, cbk.gt):
                assert torch.equal(gj["id"].cpu(), gc["id"].cpu()) and torch.equal(gj["cls"], gc["cls"]) and torch.equal(gj["has"], gc["has"]) and torch.equal(gj["reason"], gc["reason"]), "gt differs"
                for k in ("pos", "psi", "lwh"): gd = max(gd, float((gj[k] - gc[k]).abs().max())) if gj[k].numel() else gd
            d["gt"] = gd
            # trajectory loss: joint tensors vs cached tensors, same trajectory weights, same dn noise
            res = []
            for b_ in (bk, cbk):
                gen = torch.Generator(device="cuda"); gen.manual_seed(7); qd, gt, n_cand, inp = TR.make_batch(b_, list(range(b_.n)), a, a.dn, gen=gen); outs = joint.traj(qd, *inp, n_cand)
                l, p, _ = T28.total_loss28(qd, outs, gt, inp[4], n_cand, True, len(C.CLS), use_dn=bool(a.dn), opt=a); res.append((float(l), p["nmatch"]))
            unann = torch.zeros(bk.n, n_cand, dtype=torch.bool, device="cuda")
            gen = torch.Generator(device="cuda"); gen.manual_seed(7); qd, gt, n_cand, inp = TR.make_batch(bk, list(range(bk.n)), a, a.dn, gen=gen); outs = joint.traj(qd, *inp, n_cand)
            lj, _, _ = total_loss_j(qd, outs, gt, inp[4], n_cand, True, len(C.CLS), bool(a.dn), a, unann)
        rel = abs(res[0][0] - res[1][0]) / max(abs(res[1][0]), 1e-6)
        fc = d["mem"] < 0.05 and d["z"] < 2e-3 and d["K"] < 1e-4 and d["T"] < 1e-4 and d["gt"] < 1e-3 and d["pk_score"] < 0.02 and rel < 0.01 and abs(float(lj) - res[0][0]) < 1e-4 * max(1.0, abs(res[0][0])); ok &= fc
        print(f"[vs traj cache] segment {cs['key']} clips {len(pairs)}: max abs differences {({k: (f'{v:.3e}' if isinstance(v, float) else v) for k, v in d.items()})} | trajectory loss joint tensors {res[0][0]:.5f} "
              f"(matched {res[0][1]:.0f}) vs cached tensors {res[1][0]:.5f} (matched {res[1][1]:.0f}), relative {rel:.2e}; total_loss_j vs total_loss28 on the same tensors {abs(float(lj) - res[0][0]):.2e} -> {'OK' if fc else 'FAILED'}", flush=True)
    # --- (d) Pi3X cache: cached float16 tensors vs the online Pi3X forward on the same clips
    if cr:
        a.cache_root = cr; dsc = JointSet([s for s in segs if os.path.isfile(os.path.join(cr, s.key, "meta.npz"))], info, a, 0, a.percep); dsc._init(); joint.train()
        with torch.no_grad():
            _, cbc = dsc[1]; gc_ = to_gpu(cbc); hc, zc = backbone(None, gc_, a.N)
            items = []
            for dr in cbc["draws"].split():
                key, t0_, _ = dr.split(":"); s_ = next(x for x in segs if x.key == key); items.append(ds.clip(s_, int(t0_), False, *cbc["hw_in"]))
            go = to_gpu(ds.pack(items, *cbc["hw_in"], "")); ho, zo = backbone(bb, go, a.N)
            dh = float((hc - ho).abs().max()); rh = float((hc - ho).abs().mean() / ho.abs().mean()); dz = float((zc - zo).abs().max())
            lc, ltc, _, _, _ = joint(hc, zc, gc_["K"], gc_["tg"], gc_["tb"], 1, 0, True, True); lo, lto, _, _, _ = joint(ho, zo, go["K"], go["tg"], go["tb"], 1, 0, True, True)
            teq = all(torch.equal(x, y) for x, y in zip(gc_["tg"], go["tg"]))
        fd = rh < 0.01 and teq and abs(float(lc) - float(lo)) < 0.01 * max(1.0, abs(float(lo))); ok &= fd
        print(f"[vs Pi3X cache] {cbc['draws']}: hid max abs diff {dh:.3e}, mean relative {rh:.2e}; z max abs diff {dz:.3e} m; targets identical {teq}; dense loss cached {float(lc):.5f} vs online {float(lo):.5f}; "
              f"traj loss cached {float(ltc):.4f} vs online {float(lto):.4f} -> {'OK' if fd else 'FAILED'}", flush=True)
    print("SELFTEST", "PASS" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "selftest"])
    ap.add_argument("--labels", required=True); ap.add_argument("--cfg", required=True); ap.add_argument("--out", default=""); ap.add_argument("--percep", default="r32e", choices=["r32e", "r32c", "r29m", "r29", "r26"])
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--B", type=int, default=4); ap.add_argument("--N", type=int, default=8); ap.add_argument("--gap", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--lr_traj", type=float, default=4e-4); ap.add_argument("--warm_frac", type=float, default=0.05); ap.add_argument("--lr_floor", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--log_every", type=int, default=50); ap.add_argument("--cls_log_every", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=500); ap.add_argument("--ckpt_every", type=int, default=4000); ap.add_argument("--resume", action="store_true"); ap.add_argument("--stop_at", type=int, default=0)
    ap.add_argument("--times", default="", help="r35 (P1-6): npz of true frame times (mk_times_r35.py); required"); ap.add_argument("--init_head", default=""); ap.add_argument("--init_traj", default=""); ap.add_argument("--log_draws", type=int, default=40); ap.add_argument("--keys_file", default="")
    # dense head (percep_r29m train arguments)
    ap.add_argument("--cen_w", type=float, default=0.2); ap.add_argument("--gscale", type=int, default=0); ap.add_argument("--norm", default="group", choices=["all", "group", "cw"])
    ap.add_argument("--size_mode", default="log", choices=["log", "px"]); ap.add_argument("--balance", default="seg", choices=["seg", "domain"]); ap.add_argument("--flip", type=int, default=1)
    ap.add_argument("--clip_head", type=float, default=5.0)
    # trajectory head (traj_clips train arguments; defaults as in proxyverse_v2p/data/traj_clips.py)
    ap.add_argument("--quota", required=True); ap.add_argument("--anchors", default="0,4,7"); ap.add_argument("--k", type=int, default=32); ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--ev", type=int, default=6); ap.add_argument("--nsa", type=int, default=2); ap.add_argument("--dn", type=int, default=1); ap.add_argument("--dn_los", type=float, default=0.15)
    ap.add_argument("--dn_lat", type=float, default=0.3); ap.add_argument("--fixed_steps", type=int, default=500); ap.add_argument("--gate_size", type=float, default=0.5)
    ap.add_argument("--ign_same", type=int, default=1); ap.add_argument("--vis_has", type=int, default=0); ap.add_argument("--clip_traj", type=float, default=50.0); ap.add_argument("--amp_traj", type=int, default=0)
    # joint
    ap.add_argument("--grad_diag", type=int, default=0); ap.add_argument("--expect_segs", default="", help="r33: segments per domain, e.g. 3193,1450,2115 (asserted)")
    ap.add_argument("--traj_w", type=float, default=1.0); ap.add_argument("--e2e_from", type=int, default=500, help="trajectory-loss gradient reaches the dense head from this step on")
    ap.add_argument("--cand_grad", type=int, default=1); ap.add_argument("--e2e_scale", type=float, default=0.1); ap.add_argument("--cache_root", default=""); ap.add_argument("--cache_stride", type=int, default=16); ap.add_argument("--cache_partial", type=int, default=0)
    # ground head C + optional shared adapter
    ap.add_argument("--ground", default="", help="ground label roots (comma separated; <root>/<key>.npz + .json)"); ap.add_argument("--ground_allow_missing", type=int, default=0)
    ap.add_argument("--ground_w", type=float, default=1.0); ap.add_argument("--g_nc", type=int, default=6, choices=[5, 6]); ap.add_argument("--g_cls_w", default="", help="default 1,1,1.5,1,3[,1] (= ground_r25_b, floor 1)")
    ap.add_argument("--g_h_w", type=float, default=2.0); ap.add_argument("--g_maxr", type=float, default=40.0); ap.add_argument("--lr_ground", type=float, default=4e-4); ap.add_argument("--clip_ground", type=float, default=5.0)
    ap.add_argument("--adapter", type=int, default=0); ap.add_argument("--adapter_rank", type=int, default=128); ap.add_argument("--lr_adapter", type=float, default=1e-4)
    # BEV structure head D
    ap.add_argument("--heads", default="abcd", choices=["abc", "abcd"], help="abc = joint_r36 (no head D)"); ap.add_argument("--bev_lab", default="")
    ap.add_argument("--bev_w", type=float, default=1.0); ap.add_argument("--lr_bev", type=float, default=4e-4); ap.add_argument("--clip_bev", type=float, default=5.0); ap.add_argument("--bev_c", type=int, default=128)
    ap.add_argument("--bev_allow_missing", type=int, default=0); ap.add_argument("--bev_scale_src", default="mix", choices=["label", "mix", "pred"]); ap.add_argument("--bev_pred_from", type=int, default=2000); ap.add_argument("--bev_pred_p", type=float, default=0.5)
    ap.add_argument("--bev_camh_pg", type=float, default=0.5); ap.add_argument("--bev_camh_cells", type=int, default=30); ap.add_argument("--sup_stat", type=int, default=6, help="clips per domain sampled at start-up for the supervision statistics of C / D (0 = off)"); ap.add_argument("--bev_camh_jit", type=float, default=0.0)
    ap.add_argument("--bev_camh_lo", type=float, default=0.8); ap.add_argument("--bev_camh_hi", type=float, default=3.0)
    ap.add_argument("--bev_check_T", type=int, default=1); ap.add_argument("--init_joint", default="")
    ap.add_argument("--bev_edge_ign", default="0", help="r41: edge ignore band of the occupancy loss of head D, metres: one number or ad,outdoor,indoor (0 = off)")
    ap.add_argument("--ddp_one_gpu", type=int, default=0); ap.add_argument("--ann_extra", default=""); ap.add_argument("--cache_traj", default=""); ap.add_argument("--split", default="train")
    ap.add_argument("--vel_w", type=float, default=0.01, help="weight of the velocity loss of the trajectory head (0.01 = original trajectory-head value, nothing patched)")
    ap.add_argument("--bev_outer_bnd", type=int, default=0, choices=[0, 1], help="r45: 1 = boundary label of head D is the full outer contour of every instance")
    ap.add_argument("--bev_vggt", type=int, default=0, choices=[0, 1], help="r45: 1 = head D also reads frozen VGGT-Omega tokens (online Pi3X only)")
    ap.add_argument("--dom_w", default="", help='r57: with --balance domain, "ad:1,outdoor:0.25,indoor:1" = relative total share of each domain (unnamed domains 1); empty = r45')
    ap.add_argument("--init_full", default="", help="r57: joint_step<N>.pt / last.pt of joint_r45: all weights (A, B, C, D, adapter), no optimizer, no step")
    a = ap.parse_args(); _r44_vel(a.vel_w); a.anchors = [int(x) for x in a.anchors.split(",")]; a.quota = TR.parse_quota(a.quota)
    if a.cache_root: a.cache_root = os.path.abspath(a.cache_root)
    a.bev_on = "d" in a.heads
    _e = [float(x) for x in str(a.bev_edge_ign).split(",")]; assert len(_e) in (1, 3) and min(_e) >= 0, "--bev_edge_ign: one number or ad,outdoor,indoor (metres)"          # r41
    a.bev_edge = dict(zip(("ad", "outdoor", "indoor"), _e if len(_e) == 3 else _e * 3)) if max(_e) > 0 else {}
    if not a.g_cls_w: a.g_cls_w = "1,1,1.5,1,3,1" if a.g_nc == 6 else "1,1,1.5,1,3"
    assert a.ground or a.ground_allow_missing, "--ground <ground label roots> is required (r36); --ground_allow_missing 1 trains segments without ground label with no ground loss"
    # argument checks of the two switches
    assert not a.dom_w or a.balance == "domain", "--dom_w needs --balance domain"
    assert not a.init_full or not (a.init_head or a.init_traj or a.init_joint), "--init_full excludes --init_head / --init_traj / --init_joint"
    if a.init_full: a.init_full = os.path.abspath(a.init_full)
    if a.cmd == "train": assert a.out, "--out"; cmd_train(a)
    else: cmd_selftest(a)
