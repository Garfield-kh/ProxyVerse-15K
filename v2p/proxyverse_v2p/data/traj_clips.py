#!/usr/bin/env python3
"""Full-scale training entry of the clip-level trajectory query head. Model, candidate construction and the dn
group are imported UNCHANGED from proxyverse_v2p/models/traj_head.py; this file replaces what proxyverse_v2p/models/traj_head.py could only do at smoke scale:
  a) disk loader   : nothing but a small index is kept in memory; every training batch is read from the cache on disk (np.load mmap of
                     mem.npy / z.npy, meta.npz members) by DataLoader workers and moved to the GPU as a mini "bucket" of B clips that
                     traj_head.make_batch accepts as is. The batch of step s depends only on (seed, s) -> identical after a resume.
  b) full resume   : checkpoints hold model + optimizer + step + torch / cuda / numpy RNG states + args + cache config. They are written
                     as ckpt/traj_step<N>.pt (tmp + os.replace, never overwritten: an existing file is an error) and ckpt/last.json points
                     to the newest one. `--resume 1` continues from last.json; the dn noise of step s uses a generator seeded by (seed, s).
  c) split / config: every cached segment carries its split (meta.npz 'split' in r28 caches, the label json for the r21 caches); the
                     training entry asserts that ALL segments are `train`; cache_cfg.json is validated (cls / word / mean_lwh / vis of the
                     same length, quota length, N, peak tensor shape).
  d) label-free    : load_clips(..., with_gt=False) never touches meta.npz['gt'] (npz members are read lazily); infer/traj_infer.py uses it.
  e) matching      : optional size-aware hard gate (--gate_size s: gate = max(3 m, s * max(L, W) of the object) + 10 % range), per class
                     counters of positives / matched / "no candidate inside the gate" (logged every --cls_log_every steps),
                     --ign_same (ignore rule restricted to the same class), --vis_has (visibility loss only on frames with a label row).
                     With the defaults (0 / 0 / 0) the losses are the ones of proxyverse_v2p/models/traj_head.py.
commands: train | selftest (r28 loader == traj_head.load_cache, bit for bit, on a small cache) | gatestat (matching statistics per class
with a checkpoint) | speed (loader throughput).   Validation / training caches only; a test cache is refused here.
"""
import argparse, glob, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import linear_sum_assignment
import proxyverse_v2p.models.traj_head as TR


# ------------------------------------------------------------------ cache index / validation
def check_cfg(cfg, quota=None):
    C = len(cfg["cls"])
    for k in ("word", "mean_lwh", "vis"):
        assert k in cfg, f"cache_cfg.json has no '{k}' (15-class caches must store it; no silent 5-class default)"
        assert len(cfg[k]) == C, (k, len(cfg[k]), C)
    assert all(len(x) == 3 and min(x) > 0 for x in cfg["mean_lwh"]), "mean_lwh"
    assert all(isinstance(v, bool) for v in cfg["vis"]), "vis"
    assert cfg["N"] >= 2 and cfg["k"] >= 1
    if quota is not None:
        assert len(quota) == C, ("--quota needs one number per class", len(quota), C)
        assert max(quota) <= cfg["k"], ("quota larger than the cached top-k", max(quota), cfg["k"])
    return C


def _seg_info(args):
    d, cfg = args; key = os.path.basename(d)
    m = np.load(os.path.join(d, "meta.npz")); n = len(m["starts"])
    mem = np.load(os.path.join(d, "mem.npy"), mmap_mode="r"); z = np.load(os.path.join(d, "z.npy"), mmap_mode="r")
    assert mem.shape[0] == n and mem.shape[1] == cfg["N"] and z.shape[:2] == mem.shape[:2] and z.shape[2:] == mem.shape[3:], (key, mem.shape, z.shape, n)
    if "split" in m.files: split = str(m["split"])
    else:                                              # r21 caches: the split is in the label json next to the label npz
        split = json.load(open(os.path.join(cfg["labels"], key + ".json")))["split"]
    return dict(dir=d, key=key, n=n, hw=[int(x) for x in mem.shape[-2:]], hw_in=[int(x) for x in m["hw"]], split=split)


def build_index(root, need_split, keys=None, threads=16, verbose=True):
    """-> (segments [dict dir key n hw hw_in split], cfg). need_split: 'train' / 'val_holdout' / None (inference: any but must be given by the caller)"""
    cfg = json.load(open(os.path.join(root, "cache_cfg.json"))); C = check_cfg(cfg)
    ds = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isfile(os.path.join(d, "meta.npz")))
    if keys is not None: ds = [d for d in ds if os.path.basename(d) in keys]
    assert ds, ("empty cache", root)
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex: segs = list(ex.map(_seg_info, [(d, cfg) for d in ds]))
    sp = {}
    for s in segs: sp[s["split"]] = sp.get(s["split"], 0) + 1
    if need_split is not None:
        bad = [s["key"] for s in segs if s["split"] != need_split]
        assert not bad, (f"cache holds segments that are not '{need_split}'", len(bad), bad[:5])
    pk = np.load(os.path.join(segs[0]["dir"], "meta.npz"))["pk"]
    assert pk.shape[1] == cfg["N"] and pk.shape[2] == C and pk.shape[3] == cfg["k"] and pk.shape[4] == 9, ("peak tensor", pk.shape, C, cfg["k"])
    if verbose: print("INDEX", root, "segments", len(segs), "clips", sum(s["n"] for s in segs), "splits", sp, f"{time.time() - t0:.0f}s", flush=True)
    return segs, cfg


# ------------------------------------------------------------------ per clip loading (CPU)
class SegMeta:
    """small arrays of one cached segment; 'gt' is only read when with_gt (np.load reads npz members lazily)"""
    def __init__(self, seg, cfg, with_gt):
        m = np.load(os.path.join(seg["dir"], "meta.npz")); self.N = cfg["N"]; self.mid = self.N // 2; self.C = len(cfg["cls"])
        self.K = m["K"]; self.c2w = m["c2w"]; self.fidx = m["fidx"]; self.fps = float(m["fps"]); self.pk = m["pk"]; n = len(m["starts"])
        assert self.pk.shape[1:] == (self.N, self.C, cfg["k"], 9), (seg["key"], self.pk.shape)
        self.gt = None
        if with_gt:
            gt = m["gt"]; order = np.argsort(gt[:, 0], kind="stable"); self.gt = gt[order]
            self.bounds = np.searchsorted(self.gt[:, 0], np.arange(n + 1))
            assert not len(gt) or (gt[:, 2].min() >= 0 and gt[:, 2].max() < self.C), (seg["key"], "class id outside the class table")
        self.mem = np.load(os.path.join(seg["dir"], "mem.npy"), mmap_mode="r"); self.z = np.load(os.path.join(seg["dir"], "z.npy"), mmap_mode="r")

    def clip(self, ci):
        """= the per-clip part of traj_head.load_cache (same formulas, same dtypes)"""
        N = self.N; mid = self.mid
        T, Tw2m = TR.common_T(self.c2w[ci].astype(np.float64), mid)
        o = dict(mem=torch.from_numpy(np.array(self.mem[ci])), z=torch.from_numpy(np.array(self.z[ci])), K=self.K[ci],
                 T=T, Tw2m=Tw2m, trel=(self.fidx[ci] - self.fidx[ci][mid]) / self.fps, fidx=self.fidx[ci])
        pk = self.pk[ci].astype(np.float64)
        pos = np.einsum("nij,nckj->ncki", T[:, :3, :3], pk[..., 1:4]) + T[:, None, None, :3, 3]
        th = pk[..., 7]; dv = np.einsum("nij,nckj->ncki", T[:, :3, :3], np.stack([np.sin(th), 0 * th, np.cos(th)], -1))
        o["pk"] = np.concatenate([pk[..., :1], pos, pk[..., 4:7], np.arctan2(dv[..., 1], dv[..., 0])[..., None]], -1)
        if self.gt is not None:
            g = self.gt[self.bounds[ci]:self.bounds[ci + 1]]; ids, inv = np.unique(g[:, 11], return_inverse=True); G = len(ids)
            has = np.zeros((G, N), bool); reason = -np.ones((G, N)); gpos = np.zeros((G, N, 3)); psi = np.zeros((G, N)); lwh = np.zeros((G, 3)); cls = np.zeros(G)
            if G:
                n = g[:, 1].astype(int); Tn = T[n]
                has[inv, n] = True; reason[inv, n] = g[:, 3]
                gpos[inv, n] = np.einsum("rij,rj->ri", Tn[:, :3, :3], g[:, 4:7]) + Tn[:, :3, 3]
                dv = np.einsum("rij,rj->ri", Tn[:, :3, :3], np.stack([np.sin(g[:, 10]), 0 * g[:, 10], np.cos(g[:, 10])], -1)); psi[inv, n] = np.arctan2(dv[:, 1], dv[:, 0])
                for k in range(G): lwh[k] = np.median(g[inv == k, 7:10], 0)
                cls[inv] = g[:, 2]
            gd = dict(pos=gpos, has=has, reason=reason, psi=psi, lwh=np.maximum(lwh, 0.05), cls=cls, id=ids)
            gd = {k: torch.from_numpy(np.asarray(v)) for k, v in gd.items()}
            for k in ("pos", "psi", "lwh"): gd[k] = gd[k].float()
            gd["cls"] = gd["cls"].long(); gd["reason"] = gd["reason"].long(); o["gt"] = gd
        return o


_LRU = {}


def load_clips(segs, cfg, pairs, with_gt, lru=24):
    """pairs = [(segment index, clip index)] of ONE feature-map shape -> CPU batch dict"""
    items = []
    for si, ci in pairs:
        k = (si, with_gt); sm = _LRU.pop(k, None)
        if sm is None: sm = SegMeta(segs[si], cfg, with_gt)
        _LRU[k] = sm
        while len(_LRU) > lru: _LRU.pop(next(iter(_LRU)))
        items.append(sm.clip(ci))
    s0 = segs[pairs[0][0]]; assert all(segs[si]["hw"] == s0["hw"] and segs[si]["hw_in"] == s0["hw_in"] for si, _ in pairs)
    b = dict(mem=torch.stack([i["mem"] for i in items]), z=torch.stack([i["z"] for i in items]),
             K=torch.from_numpy(np.stack([i["K"] for i in items])).float(), T=torch.from_numpy(np.stack([i["T"] for i in items])).float(),
             trel=torch.from_numpy(np.stack([i["trel"] for i in items])).float(), pk=torch.from_numpy(np.stack([i["pk"] for i in items])).float(),
             Tw2m=np.stack([i["Tw2m"] for i in items]), fidx=np.stack([i["fidx"] for i in items]),
             key=[segs[si]["key"] for si, _ in pairs], ci=[int(ci) for _, ci in pairs], hw=tuple(s0["hw"]), hw_in=tuple(s0["hw_in"]))
    if with_gt: b["gt"] = [i["gt"] for i in items]
    return b


def to_bucket(b, cfg, dev="cuda"):
    """CPU batch -> an object with the fields of traj_head.Bucket for exactly these clips (index them with range(B))"""
    B = TR.Bucket(); B.hw = b["hw"]; B.hw_in = b["hw_in"]; B.N = cfg["N"]; B.mid = B.N // 2; B.key = b["key"]; B.ci = b["ci"]; B.Tw2m = np.asarray(b["Tw2m"]); B.fidx = np.asarray(b["fidx"])      # the DataLoader turns numpy arrays into tensors
    for k in ("mem", "z", "K", "T", "trel", "pk"): setattr(B, k, b[k].to(dev, non_blocking=True))
    if "gt" in b: B.gt = [{k: v.to(dev, non_blocking=True) for k, v in g.items()} for g in b["gt"]]
    B.n = len(B.key); B.vis = torch.tensor(cfg["vis"], device=dev)
    return B


class Plan:
    """which clips form the batch of step s: a function of (seed, s) only"""
    def __init__(self, segs, B, seed, max_clips=0):
        self.B = B; self.seed = seed; per = {}
        for si, s in enumerate(segs):
            for ci in range(s["n"]): per.setdefault(tuple(s["hw"]), []).append((si, ci))
        if max_clips:                                    # a fixed small subset (debug / over-fit), spread over the segments
            allc = [p for hw in sorted(per) for p in per[hw]]; pick = np.random.default_rng(seed).choice(len(allc), min(max_clips, len(allc)), replace=False)
            per = {}
            for p in sorted(pick):
                si, ci = allc[p]; per.setdefault(tuple(segs[si]["hw"]), []).append((si, ci))
        self.hws = sorted(per); self.per = [np.array(per[h]) for h in self.hws]
        n = np.array([len(p) for p in self.per], float); self.bw = n / n.sum(); self.n_clips = int(n.sum())

    def batch(self, step):
        rng = np.random.default_rng([self.seed, step]); p = self.per[rng.choice(len(self.per), p=self.bw)]
        idx = rng.choice(len(p), min(self.B, len(p)), replace=False)
        return [(int(a), int(b)) for a, b in p[idx]]


class StepData(torch.utils.data.Dataset):
    def __init__(self, segs, cfg, plan, with_gt=True): self.segs = segs; self.cfg = cfg; self.plan = plan; self.with_gt = with_gt
    def __len__(self): return 1 << 30
    def __getitem__(self, step): return step, load_clips(self.segs, self.cfg, self.plan.batch(step), self.with_gt)


def step_loader(segs, cfg, plan, first, last, workers):
    torch.set_num_threads(1)
    return torch.utils.data.DataLoader(StepData(segs, cfg, plan), batch_size=None, sampler=range(first, last + 1), num_workers=workers,
                                       prefetch_factor=4 if workers else None, pin_memory=True, persistent_workers=False,
                                       worker_init_fn=lambda _: (torch.set_num_threads(1), os.environ.__setitem__("OMP_NUM_THREADS", "1")))


# ------------------------------------------------------------------ matching and losses (traj_head + options)
def match28(qd, out, gt, n_cand, fixed, C, gate=(3.0, 0.1), gate_size=0.0, ign_same=False):
    """= traj_head.match plus: size-aware gate, same-class ignore rule (optional), per-class counters.
    -> (b, q, g), ignore mask, stats dict of [C] arrays: c_np positives, c_nm matched, c_ng positives without ANY same-class candidate inside the gate"""
    B = gt["cls"].shape[0]; dev = gt["cls"].device; bi, qi, gi = [], [], []
    P0 = qd["pos"][:, :n_cand]; anc = qd["anc"][:, :n_cand]; cls = qd["cls"][:, :n_cand]
    G = gt["cls"].shape[1]
    fa = torch.gather(gt["fill"][:, None].expand(-1, n_cand, -1, -1, -1), 3, anc[:, :, None, None, None].expand(-1, -1, G, 1, 3))[:, :, :, 0]
    d0 = (P0[:, :, None] - fa).norm(dim=-1); dep = fa.norm(dim=-1)
    near = d0 < 1.5 + 0.05 * dep
    same = cls[:, :, None] == gt["cls"][:, None]
    ign = ((near & same) if ign_same else near) & gt["ign_obj"][:, None]
    ign = ign.any(2)
    g0 = torch.clamp(gate_size * gt["lwh"][:, :, :2].amax(-1), min=gate[0]) if gate_size > 0 else torch.full_like(gt["lwh"][:, :, 0], gate[0])      # [B,G]
    np_c = np.zeros(C); nm_c = np.zeros(C); ng_c = np.zeros(C)
    for b in range(B):
        ok = gt["pos_obj"][b]
        if not ok.any(): continue
        if fixed:
            cost = d0[b]; dd = d0[b]
        else:
            dd = TR.wdist(out["P"][b, :n_cand].detach(), gt, b); p = torch.sigmoid(out["logit"][b, :n_cand].detach()).clamp(1e-4, 1 - 1e-4)
            fc = -0.25 * (1 - p) ** 2 * torch.log(p) + 0.75 * p ** 2 * torch.log(1 - p)
            sz = (out["loglwh"][b, :n_cand].detach()[:, None] - torch.log(gt["lwh"][b])[None]).abs().sum(-1)
            cost = 2.0 * fc[:, None] + dd / gt["lwh"][b].mean(-1).clamp(min=0.5)[None] + 0.5 * sz
        bad = ~same[b] | ~ok[None] | (dd > g0[b][None] + gate[1] * dep[b])
        cost = torch.where(bad, torch.full_like(cost, 1e6), cost).cpu().numpy()
        r, c = linear_sum_assignment(cost)
        k = cost[r, c] < 1e5
        bi += [b] * int(k.sum()); qi += r[k].tolist(); gi += c[k].tolist()
        gc = gt["cls"][b][ok].cpu().numpy(); np.add.at(np_c, gc, 1)
        np.add.at(nm_c, gt["cls"][b].cpu().numpy()[c[k]], 1)
        nog = bad.all(0)[ok].cpu().numpy(); np.add.at(ng_c, gc[nog], 1)
    t = lambda x: torch.tensor(x, dtype=torch.long, device=dev)
    return (t(bi), t(qi), t(gi)), ign, dict(c_np=np_c, c_nm=nm_c, c_ng=ng_c)


def reg_losses28(o, gt, trel, b, q, g, pre="", vis_has=False):
    """= traj_head.reg_losses; vis_has: the visibility loss only counts frames that have a label row"""
    if not len(b) or not vis_has: return TR.reg_losses(o, gt, trel, b, q, g, pre)
    loss, parts = TR.reg_losses(o, gt, trel, b, q, g, pre)
    kept = gt["kept"][b, g].float(); has = gt["has"][b, g]; rs = gt["reason"][b, g]; vm = ~((rs == 1) | (rs == 2))
    bce = F.binary_cross_entropy_with_logits(o["vis"][b, q], kept, reduction="none")
    old = (bce * vm.float()).sum() / vm.float().sum().clamp(min=1.0); vm2 = vm & has
    new = (bce * vm2.float()).sum() / vm2.float().sum().clamp(min=1.0)
    parts[pre + "vis"] = new.item()
    return loss - old + new, parts


def total_loss28(qd, outs, gt, trel, n_cand, fixed, C, use_dn=True, opt=None):
    """= traj_head.total_loss with match28 / reg_losses28"""
    gs = getattr(opt, "gate_size", 0.0); isame = bool(getattr(opt, "ign_same", 0)); vh = bool(getattr(opt, "vis_has", 0))
    (b, q, g), ign, st = match28(qd, outs[-1], gt, n_cand, fixed, C, gate_size=gs, ign_same=isame)
    loss = 0.0; parts = {}; n = max(len(b), 1)
    tgt = torch.zeros(qd["cls"].shape[0], n_cand, device=trel.device); tgt[b, q] = 1; neg = (1 - tgt) * (~ign).float()
    if use_dn:
        db, dq = qd["valid"][:, n_cand:].nonzero(as_tuple=True); dq = dq + n_cand; dg = qd["gi"][db, dq]
    for li, o in enumerate(outs):
        p = torch.sigmoid(o["logit"][:, :n_cand]).clamp(1e-4, 1 - 1e-4)
        l_cls = -(0.25 * tgt * (1 - p) ** 2 * torch.log(p) + 0.75 * neg * p ** 2 * torch.log(1 - p)).sum() / n
        lr_, pr = reg_losses28(o, gt, trel, b, q, g, f"L{li}_", vh)
        loss = loss + 2.0 * l_cls + lr_; parts.update(pr); parts[f"L{li}_cls"] = l_cls.item()
        if use_dn:
            ld, pd = reg_losses28(o, gt, trel, db, dq, dg, f"L{li}_dn_", vh); loss = loss + ld; parts.update(pd)
    with torch.no_grad():
        N = trel.shape[1]; o0 = dict(P=qd["pos"][:, :, None].expand(-1, -1, N, -1))
        kept = gt["kept"][b, g].float(); parts["init_cen_m"] = (((o0["P"][b, q] - gt["pos"][b, g]).norm(dim=-1) * kept).sum() / kept.sum().clamp(min=1.0)).item() if len(b) else 0.0
        if use_dn:
            kept = gt["kept"][db, dg].float(); parts["init_dn_cen_m"] = (((o0["P"][db, dq] - gt["pos"][db, dg]).norm(dim=-1) * kept).sum() / kept.sum().clamp(min=1.0)).item() if len(db) else 0.0
        parts["npos_obj"] = float(gt["pos_obj"].sum()); parts["nmatch"] = float(len(b)); parts["n_ign_q"] = float(ign.sum())
    return loss, parts, st


def cls_line(cfg, st):
    return " ".join(f"{nm}:{int(st['c_np'][c])}/{1 - st['c_nm'][c] / max(st['c_np'][c], 1):.2f}/{st['c_ng'][c] / max(st['c_np'][c], 1):.2f}" for c, nm in enumerate(cfg["cls"]))


# ------------------------------------------------------------------ checkpoints
def save_ckpt(out, step, model, opt, a, cfg, extra=None):
    p = os.path.join(out, "ckpt", f"traj_step{step:06d}.pt")
    assert not os.path.exists(p), ("refusing to overwrite a step checkpoint", p)
    tmp = p + f".tmp{os.getpid()}"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, args=vars(a), cache_cfg=cfg, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(), np_rng=np.random.get_state(), fmt="traj_r28", extra=extra or {}), tmp)
    with open(tmp, "rb") as f: os.fsync(f.fileno())
    os.replace(tmp, p)
    lj = os.path.join(out, "ckpt", "last.json"); t2 = lj + f".tmp{os.getpid()}"
    json.dump(dict(step=step, file=os.path.basename(p), time=time.strftime("%Y-%m-%d %H:%M:%S")), open(t2, "w")); os.replace(t2, lj)
    return p


RESUME_SAME = ("cache", "B", "lr", "layers", "anchors", "quota", "n_clips", "fixed_steps", "fixed_all", "dn", "seed", "warm", "const_lr", "clip", "amp", "ev", "nsa",
               "dn_los", "dn_lat", "steps", "gate_size", "ign_same", "vis_has")


# ------------------------------------------------------------------ commands
def cmd_train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    segs, cfg = build_index(a.cache, "train"); C = check_cfg(cfg, a.quota)           # training entry: train segments only
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    have = sorted(glob.glob(os.path.join(a.out, "ckpt", "traj_step*.pt"))); lj = os.path.join(a.out, "ckpt", "last.json")
    model = TR.TrajHead(ncls=C, mean_lwh=cfg["mean_lwh"], layers=a.layers, N=cfg["N"], ev=a.ev, nsa=a.nsa).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); start = 0
    if a.resume:
        assert os.path.isfile(lj), "--resume 1 but no ckpt/last.json"
        last = json.load(open(lj)); ck = torch.load(os.path.join(a.out, "ckpt", last["file"]), map_location="cpu", weights_only=False)
        assert ck["step"] == last["step"] and ck.get("fmt") == "traj_r28"
        diff = {k: (ck["args"].get(k), getattr(a, k)) for k in RESUME_SAME if ck["args"].get(k) != getattr(a, k)}
        assert not diff, ("resume with different arguments", diff)
        assert ck["cache_cfg"] == cfg, "resume with another cache config"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["step"]
        torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state_all(ck["cuda_rng"]); np.random.set_state(ck["np_rng"])
        print("RESUME from", last["file"], "step", start, flush=True)
    else:
        assert not have, "output dir already has checkpoints (use --resume 1)"
        if a.init:
            ck = torch.load(a.init, map_location="cpu", weights_only=False); model.load_state_dict(ck["model"]); print("INIT", a.init, flush=True)
    plan = Plan(segs, a.B, a.seed, a.n_clips)
    print("params M", sum(p.numel() for p in model.parameters()) / 1e6, "clips", plan.n_clips, "segments", len(segs), "queries/clip", len(a.anchors) * sum(a.quota), "args", vars(a), flush=True)
    log = open(os.path.join(a.out, "train_log.tsv"), "a"); acc = {}; cst = None; t0 = time.time(); tw = 0.0
    if start: log.write(f"# RESUME from step {start} {time.strftime('%H:%M:%S')}\n")
    lr_at = lambda s: a.lr * min(1.0, s / max(1, a.warm)) * (1.0 if a.const_lr else (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    gen = torch.Generator(device="cuda"); stop_at = a.stop_at or a.steps; t1 = time.time()
    for step, cb in step_loader(segs, cfg, plan, start + 1, a.steps, a.workers):
        tw += time.time() - t1
        for g in opt.param_groups: g["lr"] = lr_at(step)
        bk = to_bucket(cb, cfg); gen.manual_seed(a.seed * 1000003 + step)
        qd, gt, n_cand, inp = TR.make_batch(bk, list(range(bk.n)), a, a.dn, gen=gen)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp)):
            outs = model(qd, *inp, n_cand)
        fixed = a.fixed_all or step <= a.fixed_steps
        loss, parts, st = total_loss28(qd, outs, gt, inp[4], n_cand, fixed, C, use_dn=bool(a.dn), opt=a)
        opt.zero_grad(set_to_none=True); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)); opt.step()
        if not math.isfinite(loss.item()): print("NONFINITE_LOSS step", step, flush=True); sys.exit(3)
        parts["loss"] = loss.item(); parts["gnorm"] = gn
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        cst = st if cst is None else {k: cst[k] + st[k] for k in st}
        if step % a.log_every == 0 or step == start + 1:
            n = a.log_every if step % a.log_every == 0 and step - start >= a.log_every else max(1, (step - start) % a.log_every or 1); kk = f"L{a.layers - 1}_"
            show = ["loss", kk + "cls", kk + "cen", kk + "cen_m", "init_cen_m", kk + "cen_sta", kk + "cen_mov", kk + "fmov", kk + "dn_cen_sta", kk + "dn_cen_mov", kk + "dn_cen", kk + "dn_cen_m", "init_dn_cen_m", kk + "vel", kk + "size", kk + "yaw", kk + "vis",
                    kk + "dn_size", kk + "dn_yaw", "nmatch", "npos_obj", "n_ign_q", "gnorm"]
            msg = f"step {step} " + " ".join(f"{k} {acc[k] / n:.4f}" for k in show if k in acc) + f" | fixed {int(fixed)} lr {opt.param_groups[0]['lr']:.2e} s/step {(time.time() - t0) / (step - start):.3f} wait_data {tw / (step - start):.3f} peakGB {torch.cuda.max_memory_allocated() / 2**30:.1f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = {}
        if step % a.cls_log_every == 0:
            msg = f"cls step {step} positives/unmatched_rate/no_candidate_in_gate_rate " + cls_line(cfg, cst); print(msg, flush=True); log.write(msg + "\n"); log.flush(); cst = None
        if step % a.ckpt_every == 0 or step == a.steps:
            print("CKPT", save_ckpt(a.out, step, model, opt, a, cfg), flush=True)
        if step >= stop_at and step < a.steps:           # test hook: simulate an interruption right after a checkpoint boundary or anywhere
            print("STOP_AT", step, flush=True); os._exit(0)
        t1 = time.time()
    print("TRAIN_DONE", a.steps, flush=True)


def cmd_selftest(a):
    """r28 disk loader vs traj_head.load_cache on the same (small) cache: every tensor of every clip must be identical"""
    sp = a.split or None
    segs, cfg = build_index(a.cache, sp, keys=set(a.keys.split(",")) if a.keys else None); C = check_cfg(cfg)
    bks, cfg0 = TR.load_cache(a.cache, keys=set(s["key"] for s in segs), verbose=False)
    look = {(s["key"], ci): (si, ci) for si, s in enumerate(segs) for ci in range(s["n"])}; nchk = 0; bad = 0
    for bk in bks:
        for i0 in range(0, bk.n, 8):
            idx = list(range(i0, min(bk.n, i0 + 8))); pairs = [look[(bk.key[i], bk.ci[i])] for i in idx]
            mb = to_bucket(load_clips(segs, cfg, pairs, True), cfg)
            for k in ("mem", "z", "K", "T", "trel", "pk"):
                if not torch.equal(getattr(mb, k), getattr(bk, k)[idx]): bad += 1; print("DIFF", k, bk.key[i0], flush=True)
            for j, i in enumerate(idx):
                for k in bk.gt[i]:
                    if not torch.equal(mb.gt[j][k], bk.gt[i][k]): bad += 1; print("DIFF gt", k, bk.key[i], bk.ci[i], flush=True)
            if not (np.array_equal(mb.Tw2m, bk.Tw2m[idx]) and np.array_equal(mb.fidx, bk.fidx[idx]) and tuple(mb.hw_in) == tuple(bk.hw_in) and bool((mb.vis == bk.vis).all())): bad += 1; print("DIFF aux", flush=True)
            nchk += len(idx)
    # the label-free path must give the same non-label tensors and must not have 'gt'
    b0 = load_clips(segs, cfg, [(0, 0)], False); b1 = load_clips(segs, cfg, [(0, 0)], True)
    assert "gt" not in b0 and all(torch.equal(b0[k], b1[k]) for k in ("mem", "z", "K", "T", "trel", "pk"))
    print("SELFTEST", "OK" if not bad else "FAILED", "clips compared", nchk, "differences", bad, flush=True)


@torch.no_grad()
def cmd_gatestat(a):
    """per class: positives, unmatched rate, 'no same-class candidate inside the gate' rate, for the initial positions and for the refined
    trajectories of a checkpoint, with the r21 gate and with size-aware gates"""
    segs, cfg = build_index(a.cache, a.split or None); C = check_cfg(cfg)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); ta = ck["args"]
    model = TR.TrajHead(ncls=C, mean_lwh=cfg["mean_lwh"], layers=ta["layers"], N=cfg["N"], ev=ta.get("ev", 0), nsa=ta.get("nsa", 0)).cuda(); model.load_state_dict(ck["model"]); model.eval()
    A = argparse.Namespace(anchors=ta["anchors"], quota=ta["quota"]); plan = Plan(segs, 8, 0, a.n_clips)
    variants = [("r21 gate 3m+10%", 0.0, False), ("size 0.5", 0.5, False), ("size 1.0", 1.0, False), ("r21 gate, same-class ignore", 0.0, True)]
    tot = {(v[0], f): None for v in variants for f in (True, False)}; nign = {v[0]: 0.0 for v in variants}; nq = 0
    for hw_i in range(len(plan.per)):
        p = plan.per[hw_i]
        for i0 in range(0, len(p), 8):
            bk = to_bucket(load_clips(segs, cfg, [(int(x), int(y)) for x, y in p[i0:i0 + 8]], True), cfg)
            qd, gt, n_cand, inp = TR.make_batch(bk, list(range(bk.n)), A, False)
            out = model(qd, *inp, n_cand)[-1]; nq += qd["cls"].numel()
            for nm, gs, isame in variants:
                for fixed in (True, False):
                    _, ign, st = match28(qd, out, gt, n_cand, fixed, C, gate_size=gs, ign_same=isame)
                    tot[(nm, fixed)] = st if tot[(nm, fixed)] is None else {k: tot[(nm, fixed)][k] + st[k] for k in st}
                nign[nm] += float(ign.sum())
    print("clips", plan.n_clips, "queries", nq, "| format per class = positives/unmatched_rate/no_candidate_in_gate_rate")
    for nm, gs, isame in variants:
        for fixed in (True, False):
            print(f"[{nm} | {'initial positions' if fixed else 'refined (Hungarian cost)'}] ignored queries {nign[nm] / max(nq, 1):.4f} | " + cls_line(cfg, tot[(nm, fixed)]), flush=True)
    if a.out: json.dump({f"{k[0]}|{'init' if k[1] else 'refined'}": {kk: vv.tolist() for kk, vv in v.items()} for k, v in tot.items()}, open(a.out, "w"), indent=1)


def cmd_speed(a):
    segs, cfg = build_index(a.cache, a.split or None); plan = Plan(segs, a.B, 0); t0 = time.time(); nb = 0
    for step, cb in step_loader(segs, cfg, plan, 1, a.steps, a.workers):
        bk = to_bucket(cb, cfg); nb += bk.mem.numel() * 2 + bk.z.numel() * 2
        if step % 50 == 0: print(f"step {step} batches/s {step / (time.time() - t0):.2f} MB/s {nb / 2**20 / (time.time() - t0):.0f}", flush=True)
    print("SPEED_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--cache", required=True); t.add_argument("--out", required=True); t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--B", type=int, default=8); t.add_argument("--lr", type=float, default=2e-4); t.add_argument("--layers", type=int, default=1)
    t.add_argument("--anchors", default="0,4,7"); t.add_argument("--quota", required=True); t.add_argument("--n_clips", type=int, default=0)
    t.add_argument("--fixed_steps", type=int, default=500); t.add_argument("--fixed_all", type=int, default=0); t.add_argument("--dn", type=int, default=1)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--log_every", type=int, default=50); t.add_argument("--ckpt_every", type=int, default=1000)
    t.add_argument("--warm", type=int, default=100); t.add_argument("--const_lr", type=int, default=0); t.add_argument("--clip", type=float, default=5.0)
    t.add_argument("--amp", type=int, default=0); t.add_argument("--init", default=""); t.add_argument("--ev", type=int, default=0); t.add_argument("--nsa", type=int, default=0)
    t.add_argument("--dn_los", type=float, default=0.07); t.add_argument("--dn_lat", type=float, default=0.3)
    t.add_argument("--workers", type=int, default=8); t.add_argument("--resume", type=int, default=0); t.add_argument("--stop_at", type=int, default=0)
    t.add_argument("--gate_size", type=float, default=0.0); t.add_argument("--ign_same", type=int, default=0); t.add_argument("--vis_has", type=int, default=0)
    t.add_argument("--cls_log_every", type=int, default=500)
    s = sub.add_parser("selftest"); s.add_argument("--cache", required=True); s.add_argument("--keys", default=""); s.add_argument("--split", default="")
    g = sub.add_parser("gatestat"); g.add_argument("--cache", required=True); g.add_argument("--ckpt", required=True); g.add_argument("--n_clips", type=int, default=600)
    g.add_argument("--split", default=""); g.add_argument("--out", default="")
    p = sub.add_parser("speed"); p.add_argument("--cache", required=True); p.add_argument("--steps", type=int, default=300); p.add_argument("--B", type=int, default=8)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--split", default="")
    a = ap.parse_args()
    if a.cmd == "train":
        a.anchors = [int(x) for x in a.anchors.split(",")]; a.quota = TR.parse_quota(a.quota); a.cache = os.path.abspath(a.cache)
    dict(train=cmd_train, selftest=cmd_selftest, gatestat=cmd_gatestat, speed=cmd_speed)[a.cmd](a)
