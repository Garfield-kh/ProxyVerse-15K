#!/usr/bin/env python3
"""Static classes for the scene output:
  a class config may carry "vis_anchor" (class names; default = every class outside the A group). For these classes a label of reason 6
    (partly in frame) is a positive, and when the projected 3D centre is outside the image (or reason 6) the heat-map
    positive sits at the centre of the clipped 2D box (= in-frame extent of the projected box, always inside the image). The regression
    target is still the FULL box: the two offset channels hold asinh(full-centre grid offset from the anchor cell) for these classes
    (decode: sinh), so the centre may lie far outside the image; depth / size / yaw targets are those of the full box. A-group classes are
    encoded exactly as in r19c.
  b --init maps the heat / regression output channels by class name (r17 shared 8-channel regression is tiled over all classes; classes
    absent from the init checkpoint keep their fresh initialisation, heat bias -4.6).
  c infer writes method v2p_percep_r23.
Training / inference safeguards:
  a DataLoader workers use the spawn context (CUDA / NCCL are initialised before the workers start); the class table travels inside the
    dataset object and is restored in every worker; segments are loaded lazily (only meta at start, boxes on demand with a small cache) so
    that the pickled dataset is small; --workers 0 works (no prefetch_factor).
  b output dir / resume protection: --resume without <out>/last.pt is an error; a non-resume start into a dir that already has last.pt or
    numbered checkpoints is refused; on resume steps / lr / B / N / gap / seed / labels / cen_w / gscale / class table / number of GPUs must
    equal the saved ones. Single node only (LOCAL_RANK must equal RANK). The logged loss is the LOCAL loss of rank 0, not an all-rank mean.
    Resume restores weights + optimizer + step; the data stream is re-seeded (seed, rank, resume step, worker), not replayed.
  c inference: only immutable ckpt/head_step<N>.pt files are accepted; --items checks duplicate keys and missing frames (error unless
    --allow_missing, list written to the meta); a missing c2w is exported as null (the scorer uses the reference pose, never this field);
    infer_meta.json also fingerprints the inputs (keys, frame lists, intrinsics), the code files and the Pi3X weights.
Feed-forward perception baseline (frozen Pi3X + dense centre head).
proxyverse_v2p/models/dense_base.py is NOT modified; unchanged helpers (box parametrisation, clip layout, Res block, Gaussian radius) are imported from it.
Design:
  1 real multi-GPU training: DistributedDataParallel over the head, one frozen Pi3X per rank, only rank 0 logs / saves.
  2 data seed includes the rank (and the resume step); the first --log_draws steps of every rank are written to <out>/draws_rank<r>.tsv.
  3 regression is per class (C x 8 channels) and positives are per class: a car and a person in one cell no longer share one target.
    Same class + same cell: the nearer object keeps the cell (the other one is counted by the `stats` command).
  4 checkpoints: <out>/last.pt (head + optimizer + step, for --resume) and immutable <out>/ckpt/head_step<NNNNNN>.pt. The learning rate is a
    pure function of the step (linear warm-up 5 % then cosine to 1 %), so there is no scheduler state.
  5 inference writes <out>/infer_meta.json (checkpoint sha1, step, thr, top-k); an existing output dir with a different meta is refused.
  6 inference has an image + calibration only entry (--items <table> [--keys ..], test split needs --allow_test); it never opens a scene /
    gold file. Training still accepts label dirs of split == train only.
Other: per-class top-k at decoding; class table is a config (--cfg json: cls / word / mean_lwh; label files may carry their own cls_names);
  optional box-size-normalised 3D centre loss (--cen_w); optional per-frame global log-scale correction (--gscale 1);
  `t2p` = full-chain self-check (labels -> heat / regression maps -> decode -> pred.json); `stats` = label statistics.
Launch N GPUs: CUDA_VISIBLE_DEVICES=a,b python -B -m torch.distributed.run --nproc_per_node N scripts/infer_dense.py train ...
"""
import argparse, glob, hashlib, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import proxyverse_v2p.models.dense_base as R
STRIDE = R.STRIDE; in_hw = R.in_hw
A5 = ["vehicle", "person", "two_wheeler", "cone", "barrier"]
CFG = dict(cls=A5, word=["car", "person", "bicycle", "traffic cone", "barrier"],
           mean_lwh=[[4.6, 1.95, 1.7], [0.7, 0.6, 1.7], [1.8, 0.7, 1.5], [0.4, 0.4, 0.7], [2.0, 0.6, 1.0]])
CLS = WORD = MEAN_LWH = None
A5_MEAN = [list(x) for x in CFG["mean_lwh"]]       # size means of checkpoints saved without a class table (r17 / smoke1)


SIZE_CLIP = 4.0     # decode clip of log(size / mean); r23 used 2, which cut 17% of building / 27% of traffic light targets
VIS = None
SIZE_MODE = "log"   # "log" (= r26) | "px" (visible-anchor classes: height / symmetric footprint from the 2D box extent and depth)
PXREF = 64.0        # pixel unit of the px size targets
SYM_NAMES = ("tree", "bush", "pole", "street lamp", "traffic light", "plant")
SYMM = None
ANN_EXTRA = {}      # subset -> class names treated as annotated in addition (see --ann_extra)
C15 = ["vehicle", "person", "two_wheeler", "cone", "barrier", "tree", "bush", "pole", "street lamp", "traffic light", "traffic sign", "building", "fence", "guardrail", "railing"]
C27 = C15 + ["wall", "door", "window", "stairs", "storage", "seat", "table", "bed", "appliance", "sanitary", "decor", "plant"]      # expected class tables (--expect_classes)
GRP = None          # [2, C] float masks (A group = classes without visible-part anchor, static group = the others)


def set_classes(cfg):
    global CFG, CLS, WORD, MEAN_LWH, VIS, GRP, SIZE_MODE, SYMM, ANN_EXTRA
    va = list(cfg["vis_anchor"]) if "vis_anchor" in cfg else [c for c in cfg["cls"] if c not in A5]
    CFG = dict(cls=list(cfg["cls"]), word=list(cfg["word"]), mean_lwh=[list(map(float, x)) for x in cfg["mean_lwh"]], vis_anchor=va)
    CLS, WORD, MEAN_LWH = CFG["cls"], CFG["word"], np.array(CFG["mean_lwh"], np.float32)
    VIS = np.array([c in va for c in CLS], bool)
    if "pos_count" in cfg: CFG["pos_count"] = [float(x) for x in cfg["pos_count"]]     # per-class positives (reason 0 + 6) of the training labels
    GRP = np.stack([~VIS, VIS]).astype(np.float32)
    SIZE_MODE = cfg.get("size_mode", "log"); assert SIZE_MODE in ("log", "px"), SIZE_MODE              # r29
    if SIZE_MODE != "log": CFG["size_mode"] = SIZE_MODE                                                # key absent in log mode -> cfg identical to r26
    SYMM = np.array([c in SYM_NAMES for c in CLS], bool)
    ANN_EXTRA = {str(k): [str(c) for c in v] for k, v in cfg.get("ann_extra", {}).items()}                 # r32e
    if ANN_EXTRA: CFG["ann_extra"] = ANN_EXTRA; assert all(c in CLS for v in ANN_EXTRA.values() for c in v), ("ann_extra: unknown class", ANN_EXTRA)
    assert len(CLS) == len(WORD) == len(MEAN_LWH) and set(va) <= set(CLS)
    assert len(set(CLS)) == len(CLS) and len(set(WORD)) == len(WORD), "duplicate class names / words in the class config"                     # r32
    assert MEAN_LWH.shape == (len(CLS), 3) and np.isfinite(MEAN_LWH).all() and (MEAN_LWH > 0).all(), "mean_lwh must be [C, 3], finite and > 0"   # r32
    if "pos_count" in CFG: assert len(CFG["pos_count"]) == len(CLS) and all(math.isfinite(x) and x >= 0 for x in CFG["pos_count"]), "pos_count"  # r32


set_classes(CFG)


# ------------------------------------------------------------------ data
def ann_mask(seg):
    """[C] bool, True = class annotated in this segment (its heat channel takes part in the loss); None = all classes"""
    raw = getattr(seg, "ann_raw", None)
    if raw is None:                                                          # own class table = what is annotated (old driving labels)
        own = set(seg.cls_names) | set(ANN_EXTRA.get(seg.subset, ()))       # r32e
        return None if all(c in own for c in CLS) else np.array([c in own for c in CLS], bool)
    names = set(ANN_EXTRA.get(seg.subset, ()))                               # r32e
    for x in raw:                                                            # validated (a negative id used to index from the end)
        if isinstance(x, str): assert x in seg.cls_names, ("annotated_classes: unknown class name", seg.key, x); names.add(x)
        else:
            assert isinstance(x, int) and not isinstance(x, bool) and 0 <= x < len(seg.cls_names), ("annotated_classes: bad class id", seg.key, x)
            names.add(seg.cls_names[x])
    return np.array([c in names for c in CLS], bool)


def size_dec(k, r3, zc, K):
    """3 raw size channels of class k -> (L, W, H) metres; log mode = r26 formula"""
    e = np.exp(np.clip(r3, -SIZE_CLIP, SIZE_CLIP))
    if SIZE_MODE == "px" and VIS[k]:
        H = e[2] * PXREF * zc / float(K[1, 1])
        if SYMM[k]: D = e[0] * PXREF * zc / float(K[0, 0]); return D, D, H
        return e[0] * MEAN_LWH[k][0], e[1] * MEAN_LWH[k][1], H
    return e * MEAN_LWH[k]


class Seg:
    """a labelled segment (train / val_holdout only)"""
    def __init__(self, npz, need_box=True):
        m = json.load(open(npz[:-4] + ".json"))
        self.npz = npz; self.need_box = need_box; self.cls_names = m.get("cls_names", A5)
        self.key = m["key"]; self.subset = m["subset"]; self.fd = m["frames_dir"]; self.split = m["split"]
        assert self.split in ("train", "val_holdout", "test_holdout"), self.split
        self.Wm, self.Hm = map(int, m["model_wh"]); self.nf = int(m["n_frames"])
        self.ann_raw = m.get("annotated_classes")       # None = every class annotated (pure driving mode); ids index this segment's cls_names, names are accepted too

    _LAZY = ("frames", "K", "c2w", "by")

    def __getattr__(self, name):                       # lazy: the npz is read on first use (in whichever process needs it)
        if name in Seg._LAZY and "npz" in self.__dict__:
            d = np.load(self.npz)
            self.frames = d["frames"]; self.K = d["K"]; self.c2w = d["c2w"]; self.by = None
            assert len(self.frames) == self.nf and tuple(map(int, d["wh"])) == (self.Wm, self.Hm), self.npz
            if self.need_box:
                box = d["box"].copy()
                mp = np.array([CLS.index(n) if n in CLS else -1 for n in self.cls_names]); box[:, 1] = mp[box[:, 1].astype(int)]
                box = box[box[:, 1] >= 0]
                self.by = [box[box[:, 0] == i] for i in range(len(self.frames))]
            return self.__dict__[name]
        raise AttributeError(name)

    def drop(self):
        for k in Seg._LAZY: self.__dict__.pop(k, None)

    def img(self, i, Hin, Win):
        p = os.path.join(self.fd, f"{int(self.frames[i]):05d}.jpg")
        if not os.path.isfile(p): p = p[:-3] + "png"
        im = cv2.imread(p); assert im is not None, p
        return cv2.resize(im, (Win, Hin), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    def Kin(self, i, Hin, Win):
        K = self.K[i].copy(); K[0] *= Win / self.Wm; K[1] *= Hin / self.Hm
        return K


class ImgSeg(Seg):
    """images + calibration only (inference; the only way a test segment can be read). Never opens a scene / gold file."""
    def __init__(self, row, allow_test):
        self.key = row["key"]; self.subset = row["subset"]; self.fd = row["frames_dir"]; self.split = row["split"]
        assert self.split in ("train", "val_holdout") or (self.split == "test_holdout" and allow_test), ("refused", self.key, self.split)
        d = json.load(open(row["cams_json"])); cw, ch = int(d["width"]), int(d["height"])
        st, n = int(row["start"]), int(row["n"]); fr = sorted([f for f in d["frames"] if st <= int(f["frame"]) < st + n], key=lambda f: int(f["frame"]))
        ex = lambda f: os.path.isfile(os.path.join(self.fd, f"{f:05d}.jpg")) or os.path.isfile(os.path.join(self.fd, f"{f:05d}.png"))
        self.missing = [int(f["frame"]) for f in fr if not ex(int(f["frame"]))]       # calibrated frames without an image (reported, see cmd_infer)
        fr = [f for f in fr if ex(int(f["frame"]))]; assert fr, ("no frames", self.key)
        self.frames = np.array([int(f["frame"]) for f in fr], np.int32); self.nf = len(fr)
        im0 = self.img(0, None, None); self.Hm, self.Wm = im0.shape[:2]
        K = np.array([f["K"] for f in fr], float); K[:, 0] *= self.Wm / cw; K[:, 1] *= self.Hm / ch; self.K = K
        self.c2w = [f.get("c2w") for f in fr]; self.by = None        # metadata only (may be None); never replaced by an identity

    def img(self, i, Hin, Win):
        p = os.path.join(self.fd, f"{int(self.frames[i]):05d}.jpg")
        if not os.path.isfile(p): p = p[:-3] + "png"
        im = cv2.imread(p); assert im is not None, p
        return im if Hin is None else cv2.resize(im, (Win, Hin), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def make_target(seg, i, Hin, Win, flip, stat=None):
    """targets of one frame on the stride-7 grid; everything is per class:
    heat [C,gh,gw], ign [C,gh,gw], reg [C,8,gh,gw], aux [C,7,gh,gw] (centre xyz, yaw about camera y, L W H), pos [C,gh,gw]"""
    C = len(CLS); gh, gw = Hin // STRIDE, Win // STRIDE
    heat = np.zeros((C, gh, gw), np.float32); ign = np.zeros((C, gh, gw), np.float32)
    reg = np.zeros((C, 8, gh, gw), np.float32); aux = np.zeros((C, 7, gh, gw), np.float32); pos = np.zeros((C, gh, gw), np.float32)
    K = seg.Kin(i, Hin, Win); sx, sy = Win / seg.Wm, Hin / seg.Hm
    best = {}; am = ann_mask(seg)                                            # r29
    for b in seg.by[i]:
        c = int(b[1]); reason = int(b[2]); cc = b[3:6]; s = b[6:9]; Rc = b[9:18].reshape(3, 3)
        if am is not None and not am[c]: continue                            # class not annotated in this segment -> neither positive nor ignore box
        x1, y1, x2, y2 = b[18] * sx, b[19] * sy, b[20] * sx, b[21] * sy
        u = K[0, 0] * cc[0] / cc[2] + K[0, 2]; v = K[1, 1] * cc[1] / cc[2] + K[1, 2]
        if flip: u = Win - u; x1, x2 = Win - x2, Win - x1
        inside = 0 <= u < Win and 0 <= v < Hin
        if stat is not None and reason == 0:
            stat["kept"][c] += 1; stat["centre_out"][c] += (not inside)
        ua, va_ = u, v                                                       # heat-map anchor (= projected centre for A classes)
        if VIS[c] and reason in (0, 6) and (reason == 6 or not inside):
            ua, va_ = 0.5 * (x1 + x2), 0.5 * (y1 + y2); reason = 0
            ua = min(max(ua, 0.0), Win - 1e-3); va_ = min(max(va_, 0.0), Hin - 1e-3); inside = True
        if reason != 0 or not inside:      # ignore region: no positive, no negative loss for this class inside the 2D box
            a0, b0 = int(max(0, math.floor(x1 / STRIDE))), int(max(0, math.floor(y1 / STRIDE)))
            a1, b1 = int(min(gw, math.ceil(x2 / STRIDE))), int(min(gh, math.ceil(y2 / STRIDE)))
            ign[c, b0:max(b1, b0 + 1), a0:max(a1, a0 + 1)] = 1; continue
        L, Wd, H, th = R.box_to_param(cc, s, Rc, seg.c2w[i])
        al = th - math.atan2(cc[0], cc[2]); x3 = float(cc[0])
        if flip: al = -al; th = -th; x3 = -x3
        gx, gy = u / STRIDE, v / STRIDE; ci, cj = int(ua / STRIDE), int(va_ / STRIDE)
        r = max(1.0, R.gauss_radius((y2 - y1) / STRIDE, (x2 - x1) / STRIDE)); sg = (2 * int(r) + 1) / 6.0; Rr = int(r)
        ys = np.arange(max(0, cj - Rr), min(gh, cj + Rr + 1)); xs = np.arange(max(0, ci - Rr), min(gw, ci + Rr + 1))
        g = np.exp(-((ys[:, None] - cj) ** 2 + (xs[None] - ci) ** 2) / (2 * sg * sg))
        heat[c, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = np.maximum(heat[c, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], g)
        k = (c, cj, ci)
        if k in best:
            if stat is not None: stat["same_cls_cell"][c] += 1
            if best[k] <= cc[2]: continue                            # same class, same cell: keep the nearer object
        best[k] = cc[2]; pos[c, cj, ci] = 1
        ox, oy = gx - ci - 0.5, gy - cj - 0.5
        if VIS[c]: ox, oy = math.asinh(ox), math.asinh(oy)
        reg[c, :, cj, ci] = [ox, oy, math.log(cc[2]), *(np.log(np.maximum([L, Wd, H], 0.05)) - np.log(MEAN_LWH[c])),
                             math.sin(2 * al), math.cos(2 * al)]
        if SIZE_MODE == "px" and VIS[c]:                                     # 2D extent of the (visible) box instead of metric size
            wpx = max(min(x2, Win) - max(x1, 0.0), 2.0); hpx = max(min(y2, Hin) - max(y1, 0.0), 2.0)
            reg[c, 5, cj, ci] = math.log(hpx / PXREF)
            if SYMM[c]: reg[c, 3, cj, ci] = math.log(wpx / PXREF); reg[c, 4, cj, ci] = 0.0
        aux[c, :, cj, ci] = [x3, cc[1], cc[2], th, max(L, 0.05), max(Wd, 0.05), max(H, 0.05)]
    for (c, cj, ci) in best: heat[c, cj, ci] = 1.0
    if am is not None: ign[~am] = 1.0                                        # whole channel out of the heat loss (pos is 0 there, so out of every regression term and of the normalisers)
    if stat is not None:
        cells = {}
        for (c, cj, ci), z in best.items(): cells.setdefault((cj, ci), []).append((z, c))
        for v_ in cells.values():
            if len(v_) > 1:
                zmin = min(v_)[0]
                for z, c in v_:
                    stat["cross_cls_cell"][c] += 1; stat["cross_cls_lost_r17"][c] += (z > zmin)
    return heat, ign, reg, aux, pos, K


class TrainSet(torch.utils.data.IterableDataset):
    def __init__(self, segs, B, N, gap, seed=0, balance="seg"):
        self.segs = segs; self.B, self.N, self.gap = B, N, gap; self.seed = list(seed); self.cfg = CFG; self.cache = 48
        self.buckets = {}
        for i, s in enumerate(segs):
            if s.nf > (N - 1) * gap: self.buckets.setdefault(((s.dom,) if balance == "domain" else ()) + (s.Wm, s.Hm), []).append(i)   # r29
        self.bk = sorted(self.buckets); self.bw = np.array([sum(segs[i].nf for i in self.buckets[k]) for k in self.bk], float)
        if balance == "domain":                                             # every domain (label root) gets the same share of the batches
            doms = sorted(set(k[0] for k in self.bk))
            for d in doms:
                m = np.array([k[0] == d for k in self.bk]); self.bw[m] /= self.bw[m].sum() * len(doms)
        self.bw /= self.bw.sum()

    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); wid = wi.id if wi else 0
        set_classes(self.cfg)                                       # spawn workers start from the module default: restore the class table
        rng = np.random.default_rng(self.seed + [wid])              # seed = [seed, rank, resume step] (see cmd_train) + worker id
        live = []
        while True:
            k = self.bk[rng.choice(len(self.bk), p=self.bw)]; Hin, Win = in_hw(*k[-2:])
            ims, Ks, T, draws = [], [], [[] for _ in range(5)], []
            for _ in range(self.B):
                si = self.buckets[k][rng.integers(len(self.buckets[k]))]; s = self.segs[si]
                if si in live: live.remove(si)
                live.append(si)
                if len(live) > self.cache: self.segs[live.pop(0)].drop()
                t0 = int(rng.integers(s.nf - (self.N - 1) * self.gap)); flip = bool(rng.random() < 0.5)
                draws.append(f"w{wid}:{s.key}:{t0}:{int(flip)}")
                for n in range(self.N):
                    i = t0 + n * self.gap; im = s.img(i, Hin, Win)
                    heat, ign, reg, aux, pos, K = make_target(s, i, Hin, Win, flip)
                    if flip: im = im[:, ::-1]; K = K.copy(); K[0, 2] = Win - K[0, 2]
                    ims.append(np.ascontiguousarray(im)); Ks.append(K)
                    for a, x in zip(T, (heat, ign, reg, aux, pos)): a.append(x)
            yield (torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(Ks)).float(),
                   *[torch.from_numpy(np.stack(x)) for x in T], " ".join(draws))


# ------------------------------------------------------------------ head
class Head(nn.Module):
    def __init__(self, ncls, cin=2048, c=256, gscale=False):
        super().__init__()
        self.ncls = ncls
        self.proj = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, c))
        self.geo = nn.Conv2d(3, c, 1)
        self.b1 = nn.Sequential(*[R.Res(c) for _ in range(4)])
        self.up = nn.ConvTranspose2d(c, c, 2, stride=2)
        self.geo2 = nn.Conv2d(3, c, 1)
        self.b2 = nn.Sequential(*[R.Res(c) for _ in range(2)])
        mk = lambda o: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, o, 1))
        self.heat = mk(ncls); self.reg = mk(8 * ncls)
        self.heat[-1].bias.data.fill_(-4.6)
        self.gs = None
        if gscale:      # one log-scale correction per frame from globally pooled features (Pi3X metric scale drifts per clip)
            self.gs = nn.Sequential(nn.Linear(2 * c, c), nn.GELU(), nn.Linear(c, 1)); nn.init.zeros_(self.gs[-1].weight); nn.init.zeros_(self.gs[-1].bias)

    def forward(self, hid, z, K):
        """hid [BN,h,w,2048], z [BN,h,w] metres, K [BN,3,3] of the network input image -> heat [BN,C,gh,gw], reg [BN,C,8,gh,gw]"""
        BN, h, w, _ = hid.shape
        x = self.proj(hid).permute(0, 3, 1, 2)
        g1, _ = R.Head.geo_in(z, K, h, w, 14.0); g1 = g1.clone(); g1[:, 0] = (g1[:, 0] - 2.5) / 1.5
        x = self.b1(x + self.geo(g1))
        xg = x
        x = self.up(x)
        g2, lz = R.Head.geo_in(z, K, 2 * h, 2 * w, 7.0); g2n = g2.clone(); g2n[:, 0] = (g2n[:, 0] - 2.5) / 1.5
        x = self.b2(x + self.geo2(g2n))
        heat = self.heat(x); reg = self.reg(x).reshape(BN, self.ncls, 8, 2 * h, 2 * w)
        base = lz[:, None]                                            # [BN,1,1,gh,gw]
        if self.gs is not None:
            base = base + self.gs(torch.cat([xg.mean((2, 3)), xg.amax((2, 3))], 1).float()).reshape(BN, 1, 1, 1, 1)
        reg = torch.cat([reg[:, :, :2], reg[:, :, 2:3] + base, reg[:, :, 3:]], 2)   # channel 2 = log depth (Pi3X log depth + residual)
        return heat, reg


def load_head(head, sd, verbose=True):
    """load a state dict; a shared-regression r17 checkpoint (8 output channels) is tiled over the classes"""
    own = head.state_dict(); sd = dict(sd)
    for k in ("reg.2.weight", "reg.2.bias"):
        if k in sd and sd[k].shape[0] == 8 and own[k].shape[0] != 8:
            sd[k] = sd[k].repeat(own[k].shape[0] // 8, *([1] * (sd[k].dim() - 1)))
            if verbose: print("load_head: tiled", k, "to", tuple(sd[k].shape), flush=True)
    miss, unexp = head.load_state_dict(sd, strict=False)
    assert not unexp and all(k.startswith("gs.") for k in miss), (miss, unexp)


def load_init(head, ck, verbose=True):
    """warm start whose class table may differ: output channels mapped by class name"""
    scfg = ck.get("cfg") or {}; src = list(scfg.get("cls", A5)); sd = dict(ck["head"]); own = head.state_dict()
    smean = scfg.get("mean_lwh", A5_MEAN); svis = scfg.get("vis_anchor", [c for c in src if c not in A5])
    # a class is copied only if its offset parametrisation is the same on both sides (linear for A, asinh for visible-anchor classes);
    #      classes that are new or whose parametrisation changed keep the fresh initialisation (heat bias -4.6, default regression init)
    use = [c for c in CLS if c in src and ((c in svis) == bool(VIS[CLS.index(c)]))]
    for k in ("heat.2.weight", "heat.2.bias", "reg.2.weight", "reg.2.bias"):
        w = sd[k]; o = own[k].clone(); per = 1 if k.startswith("heat") else 8
        shared = per == 8 and w.shape[0] == 8                # r17 shared regression: the same 8 channels for every source class
        assert shared or w.shape[0] == per * len(src), (k, w.shape, src)
        for ci_, c in enumerate(CLS):
            if c not in use: continue
            j = 0 if shared else src.index(c); o[ci_ * per:(ci_ + 1) * per] = w[j * per:(j + 1) * per]
            if k == "reg.2.bias":       # size residual = log(size / mean): a changed mean shifts the bias by log(old mean / new mean)
                o[ci_ * 8 + 3:ci_ * 8 + 6] += torch.log(torch.tensor(smean[src.index(c)], dtype=o.dtype) / torch.tensor(MEAN_LWH[ci_], dtype=o.dtype)).to(o.device)
        sd[k] = o
    miss, unexp = head.load_state_dict(sd, strict=False)
    assert not unexp and all(k.startswith("gs.") for k in miss), (miss, unexp)
    if verbose: print("load_init: src classes", src, "-> new", CLS, "copied (size bias shifted by log(old mean / new mean)):", use,
                      "fresh:", [c for c in CLS if c not in use], flush=True)


def class_weights():
    """r26 (--norm cw): fixed class weight = sqrt(most frequent count / count), capped at 4 (counts = positives incl. reason 6, from the cfg)"""
    assert "pos_count" in CFG, "--norm cw needs pos_count in the class config (cfg_r26.py)"
    n = np.maximum(np.array(CFG["pos_count"], np.float64), 1.0)
    return np.minimum(np.sqrt(n.max() / n), 4.0).astype(np.float32)


def loss_fn(heat, reg, K, t_heat, t_ign, t_reg, t_aux, t_pos, cen_w=0.0, norm="all"):
    """every term is sum_c w_c * (class sum). norm = all: w_c = 1 / (all positives)  (= r23);
    group: w_c = 1 / (positives of the class's group; A group and static group each normalised by its own count, then added);
    cw: w_c = cw_c / sum_c(cw_c * positives_c) with the fixed class weights of class_weights()."""
    p = torch.sigmoid(heat.float()).clamp(1e-4, 1 - 1e-4)
    posm = t_pos; negm = (1 - posm) * (1 - t_ign)                   # positives = exactly the cells that own a regression target
    hc = (-(torch.log(p) * (1 - p) ** 2 * posm) - torch.log(1 - p) * p ** 2 * (1 - t_heat) ** 4 * negm).sum((0, 2, 3))      # [C]
    nc = posm.sum((0, 2, 3)); n = nc.sum().clamp(min=1.0)
    if norm == "all": w = torch.ones_like(nc) / n
    elif norm == "group":
        g = torch.from_numpy(GRP).to(nc.device); w = (g / (g * nc[None]).sum(1, keepdim=True).clamp(min=1.0)).sum(0)
    elif norm == "cw":
        cw = torch.from_numpy(class_weights()).to(nc.device); w = cw / (cw * nc).sum().clamp(min=1.0)
    else: raise ValueError(norm)
    l_heat = (hc * w).sum()
    reg = reg.float()
    dc = ((reg - t_reg).abs() * t_pos[:, :, None]).sum((0, 3, 4))                                                          # [C,8]
    l_off = (dc[:, 0:2].sum(1) * w).sum(); l_z = (dc[:, 2] * w).sum(); l_size = (dc[:, 3:6].sum(1) * w).sum(); l_yaw = (dc[:, 6:8].sum(1) * w).sum()
    loss = l_heat + l_off + l_z + 0.5 * l_size + 0.5 * l_yaw
    va = torch.from_numpy(VIS).to(nc.device)
    parts = dict(heat=l_heat.item(), off=l_off.item(), z=l_z.item(), size=l_size.item(), yaw=l_yaw.item(), npos=float(n),
                 nA=float(nc[~va].sum()), heatA=float((hc * w)[~va].sum()), heatS=float((hc * w)[va].sum()))
    if cen_w > 0:
        b, c, j, i = t_pos.nonzero(as_tuple=True)
        if len(b):
            r = reg[b, c, :, j, i]; a = t_aux[b, c, :, j, i]; Kb = K[b]
            vm = torch.from_numpy(VIS).to(r.device)[c]
            ox = torch.where(vm, torch.sinh(r[:, 0].clamp(-8, 8)), r[:, 0]); oy = torch.where(vm, torch.sinh(r[:, 1].clamp(-8, 8)), r[:, 1])
            u = (i + 0.5 + ox) * STRIDE; v = (j + 0.5 + oy) * STRIDE; z = torch.exp(r[:, 2].clamp(-1, 6))
            pc = torch.stack([(u - Kb[:, 0, 2]) / Kb[:, 0, 0] * z, (v - Kb[:, 1, 2]) / Kb[:, 1, 1] * z, z], 1)
            e = pc - a[:, 0:3]; s, co = torch.sin(a[:, 3]), torch.cos(a[:, 3])
            en = torch.stack([(e[:, 0] * s + e[:, 2] * co) / a[:, 4], (-e[:, 0] * co + e[:, 2] * s) / a[:, 5], e[:, 1] / a[:, 6]], 1)
            l_cen = (F.smooth_l1_loss(en, torch.zeros_like(en), beta=1.0, reduction="none").sum(1) * w[c]).sum()
            loss = loss + cen_w * l_cen; parts["cen"] = l_cen.item()
        else: parts["cen"] = 0.0
    return loss, parts


def decode(heat, reg, K_in, thr, topk=40):
    """one frame: heat [C,gh,gw] logits, reg [C,8,gh,gw] -> list of (cls, score, center_cam, L, W, H, theta); top-k is per class"""
    p = torch.sigmoid(heat.float()); mx = F.max_pool2d(p[None], 3, 1, 1)[0]
    p = p * (p == mx); C, gh, gw = p.shape; out = []
    sc, idx = p.reshape(C, -1).topk(min(topk, gh * gw), dim=1)
    for k in range(C):
        keep = sc[k] >= thr
        if not keep.any(): continue
        s_k = sc[k][keep].cpu().numpy(); id_k = idx[k][keep]; cj = (id_k // gw); ci = id_k % gw
        r = reg[k].float()[:, cj, ci].T.cpu().numpy(); cj = cj.cpu().numpy(); ci = ci.cpu().numpy()
        if VIS[k]: r = r.copy(); r[:, 0:2] = np.sinh(np.clip(r[:, 0:2], -8, 8))
        for n in range(len(s_k)):
            u = (int(ci[n]) + 0.5 + r[n, 0]) * STRIDE; v = (int(cj[n]) + 0.5 + r[n, 1]) * STRIDE; zc = float(np.exp(np.clip(r[n, 2], -1, 6)))
            x = (u - K_in[0, 2]) / K_in[0, 0] * zc; y = (v - K_in[1, 2]) / K_in[1, 1] * zc
            L, Wd, H = size_dec(k, r[n, 3:6], zc, K_in)             # r29
            al = 0.5 * math.atan2(r[n, 6], r[n, 7]); th = al + math.atan2(x, zc)
            out.append((k, float(s_k[n]), [float(x), float(y), zc], float(L), float(Wd), float(H), th))
    return out


# ------------------------------------------------------------------ commands
def load_segs(labels, need_box=True):
    out = []; seen = {}                                                 # "rootA,rootB,..." ; Seg.dom = index of its root
    for di, d in enumerate(labels.split(",")):                          # "root@keys.json" keeps only the listed segment keys of that root
        d, _, kf = d.partition("@"); keys = None
        assert os.path.isdir(d), ("label root missing", d)
        if kf:
            kj = json.load(open(kf)); kl = kj if isinstance(kj, list) else [x for v in kj.values() if isinstance(v, list) for x in v]
            assert kl and all(isinstance(x, str) for x in kl) and len(set(kl)) == len(kl), ("key list must hold distinct segment keys (json list, or dict of lists)", kf)
            keys = set(kl); seen.setdefault(kf, [keys, set()])
        fs = sorted(glob.glob(os.path.join(d, "*.npz")))
        for f in fs:
            if f.endswith("tmp.npz") or (keys is not None and os.path.basename(f)[:-4] not in keys): continue
            s = Seg(f, need_box); s.dom = di
            assert s.key == os.path.basename(f)[:-4], ("file name and json key differ", f, s.key)
            if keys is not None: seen[kf][1].add(s.key)
            out.append(s)
    for kf, (want, got) in seen.items():                                # one list may span several roots; every key must exist in one of them
        assert want == got, ("keys of the list were not found in any label root given with it", kf, len(want - got), sorted(want - got)[:5])
    assert len(set(s.key for s in out)) == len(out), "the same segment key was loaded from two label roots"
    return out


def lr_at(step, total, base, warm_frac=0.05, floor=0.01):
    w = max(1, int(total * warm_frac))
    if step <= w: return base * step / w
    p = (step - w) / max(1, total - w)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def cmd_train(a):
    import proxyverse_v2p.models.backbone as PF
    rank = int(os.environ.get("LOCAL_RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1)); ddp = world > 1
    assert int(os.environ.get("RANK", rank)) == rank, "single node only"
    if ddp:
        torch.cuda.set_device(rank); torch.distributed.init_process_group("nccl")
    else: assert torch.cuda.device_count() == 1, "several GPUs visible but not launched through torch.distributed.run"
    main = rank == 0
    torch.manual_seed(a.seed * 1000 + rank)
    if a.cfg: set_classes(json.load(open(a.cfg)))
    if a.size_mode != "log": set_classes(dict(CFG, size_mode=a.size_mode))                # travels inside CFG (workers, checkpoints, infer)
    if a.ann_extra:                                                                       # "indoor:3,4,7" or names; ids index the class config
        ex = {}
        for p in a.ann_extra.split(";"):
            sub, _, cl = p.partition(":"); assert sub and cl and sub not in ex, ("bad --ann_extra", a.ann_extra)
            ex[sub] = [CLS[int(x)] if x.strip().isdigit() else x.strip() for x in cl.split(",")]
        set_classes(dict(CFG, ann_extra=ex))
    if main: print("r32e ann_extra (subset -> classes additionally treated as annotated = negatives):", CFG.get("ann_extra"), flush=True)
    a.labels = ",".join("@".join(os.path.abspath(y) for y in x.split("@")) for x in a.labels.split(","))      # r29
    segs = load_segs(a.labels)
    assert segs and all(s.split == "train" for s in segs)
    if a.expect_classes: assert CLS == {15: C15, 27: C27}[a.expect_classes], ("class config does not match --expect_classes (names and order)", a.expect_classes, CLS)      # r32
    for s in segs: assert set(s.cls_names) <= set(CLS), ("segment has classes that the class config would drop (wrong cfg for these labels?)", s.key, sorted(set(s.cls_names) - set(CLS)))
    ndom = len(a.labels.split(",")); loaded = {str(d): sorted(s.key for s in segs if s.dom == d) for d in range(ndom)}
    if a.ann_extra: assert all(any(s.subset == k for s in segs) for k in ANN_EXTRA), ("--ann_extra names a subset that no loaded segment has", sorted(ANN_EXTRA))
    for d in range(ndom):
        assert sum(1 for s in segs if s.dom == d and s.nf > (a.N - 1) * a.gap) > 0, ("label root without any segment that can be sampled", d, a.labels.split(",")[d])
    lsf = os.path.join(a.out, "loaded_segments.json")
    if a.resume and os.path.isfile(lsf): assert json.load(open(lsf))["keys"] == loaded, "resume loads a different set of segments than the original start (see loaded_segments.json)"
    elif main:
        os.makedirs(a.out, exist_ok=True); json.dump(dict(labels=a.labels, ann_extra=CFG.get("ann_extra"), n={d: len(v) for d, v in loaded.items()}, keys=loaded), open(lsf + ".tmp", "w")); os.replace(lsf + ".tmp", lsf)
    if main: print("train segments", len(segs), {s: sum(1 for x in segs if x.subset == s) for s in sorted(set(x.subset for x in segs))},
                   "frames", sum(s.nf for s in segs), "world", world, "classes", CLS,
                   "| r29 domains (label roots)", {d: sum(1 for x in segs if x.dom == d) for d in sorted(set(x.dom for x in segs))}, "balance", a.balance, "size_mode", SIZE_MODE,
                   "segments with annotated_classes", sum(1 for x in segs if x.ann_raw is not None), flush=True)
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    head = Head(len(CLS), gscale=bool(a.gscale)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    step0 = 0; last = os.path.join(a.out, "last.pt"); RK = ("steps", "lr", "B", "N", "gap", "seed", "labels", "cen_w", "gscale", "norm", "balance", "warm_frac", "lr_floor")
    if a.resume:
        assert os.path.isfile(last), ("--resume but no last.pt", last)
        ck = torch.load(last, map_location="cpu"); load_head(head, ck["head"], main); opt.load_state_dict(ck["opt"]); step0 = ck["step"]
        if main and step0 > 0 and (step0 % a.ckpt_every == 0 or step0 == a.steps):      # interrupted between the two writes -> publish the missing numbered checkpoint
            p = os.path.join(a.out, "ckpt", f"head_step{step0:06d}.pt")
            if not os.path.exists(p):
                torch.save(dict(head=ck["head"], step=step0, args=ck["args"], cfg=ck["cfg"]), p + ".tmp"); os.replace(p + ".tmp", p)
                print("CKPT", p, "(re-published from last.pt)", flush=True)
        assert ck["cfg"] == CFG and ck["world"] == world, "resume with a different class table / number of GPUs"
        bad = {k: (ck["args"].get(k), getattr(a, k)) for k in RK if ck["args"].get(k) != getattr(a, k)}
        assert not bad, ("resume with different training settings (saved, now)", bad)
        if main: print("RESUMED from", last, "step", step0, "next lr", lr_at(step0 + 1, a.steps, a.lr, a.warm_frac, a.lr_floor), "opt steps of first param",
                       int(next(iter(opt.state.values()))["step"]) if opt.state else None, flush=True)
    else:
        if main:        # rank 0 decides before anything is written; the other ranks never write
            assert not os.path.isfile(last) and not glob.glob(os.path.join(a.out, "ckpt", "head_step*.pt")), \
                ("output dir already holds a training run; use --resume or a new --out", a.out)
    if not a.resume and a.init:
        ck = torch.load(a.init, map_location="cpu"); load_init(head, ck, main)
        if main: print("INIT from", a.init, "step", ck.get("step"), flush=True)
    model = torch.nn.parallel.DistributedDataParallel(head, device_ids=[rank]) if ddp else head
    ds = TrainSet(segs, a.B, a.N, a.gap, seed=[a.seed, rank, step0], balance=a.balance)       # distinct stream per (seed, rank, resume step, worker)
    kw = dict(num_workers=a.workers, prefetch_factor=4, multiprocessing_context="spawn", persistent_workers=True) if a.workers > 0 else {}
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=None, **kw))
    bb = PF.load_pi3x()
    assert not bb.training and not any(p.requires_grad for p in bb.parameters())
    if main: print("head params M", sum(p.numel() for p in head.parameters()) / 1e6, "frames/step", world * a.B * a.N,
                   "lr: linear warm-up 5% then cosine to 1%, peak", a.lr, "cen_w", a.cen_w, "gscale", a.gscale, "norm", a.norm,
                   "class weights", ([round(float(x), 2) for x in class_weights()] if a.norm == "cw" else None),
                   "| logged losses are the local values of rank 0", flush=True)
    log = open(os.path.join(a.out, "train_log.tsv"), "a") if main else None; acc = {}; t0 = time.time(); tb = 0.0
    dlog = open(os.path.join(a.out, f"draws_rank{rank}.tsv"), "a") if a.log_draws else None
    dom_of = {s.key: s.dom for s in segs}; dmlog = open(os.path.join(a.out, "dom_log.tsv"), "a") if main else None      # r32
    for step in range(step0 + 1, a.steps + 1):
        for g in opt.param_groups: g["lr"] = lr_at(step, a.steps, a.lr, a.warm_frac, a.lr_floor)
        ims, K, t_heat, t_ign, t_reg, t_aux, t_pos, draws = next(dl)
        if dlog is not None and step - step0 <= a.log_draws: dlog.write(f"{step}\t{rank}\t{draws}\n"); dlog.flush()
        ims = ims.cuda(non_blocking=True).float().div(255); K = K.cuda()
        BN = ims.shape[0]; B = BN // a.N
        t1 = time.time()
        hid, z = PF.feats(bb, ims.reshape(B, a.N, *ims.shape[1:]), K.reshape(B, a.N, 3, 3))
        assert not hid.requires_grad and not z.requires_grad
        torch.cuda.synchronize(); tb += time.time() - t1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            heat, reg = model(hid.reshape(BN, *hid.shape[2:]), z.reshape(BN, *z.shape[2:]), K)
        loss, parts = loss_fn(heat, reg, K, t_heat.cuda(), t_ign.cuda(), t_reg.cuda(), t_aux.cuda(), t_pos.cuda(), a.cen_w, a.norm)
        if not math.isfinite(loss.item()): print("NONFINITE_LOSS rank", rank, "step", step, "draws", draws, flush=True); sys.exit(3)       # before backward / update
        opt.zero_grad(set_to_none=True); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0))
        if not math.isfinite(gn): print("NONFINITE_LOSS (gradient norm) rank", rank, "step", step, "draws", draws, flush=True); sys.exit(3)
        opt.step()
        if not main: continue
        parts["loss"] = loss.item(); parts["gnorm"] = gn
        dmlog.write(f"{step}\t{dom_of[draws.split(' ')[0].split(':', 1)[1].rsplit(':', 2)[0]]}\t" + "\t".join(f"{k}={v:.5f}" for k, v in parts.items()) + "\n")     # r32
        if step % a.log_every == 0: dmlog.flush()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if step % a.log_every == 0:
            n = step - step0; el = time.time() - t0
            msg = f"step {step} " + " ".join(f"{k} {v / a.log_every:.4f}" for k, v in acc.items()) + \
                  f" | lr {opt.param_groups[0]['lr']:.2e} s/step {el / n:.3f} backbone s/step {tb / n:.3f} peakGB {torch.cuda.max_memory_allocated() / 2**30:.1f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = {}
        if step % a.save_every == 0 or step % a.ckpt_every == 0 or step == a.steps:
            sd = dict(head=head.state_dict(), opt=opt.state_dict(), step=step, args=vars(a), world=world, cfg=CFG)
            if step % a.ckpt_every == 0 or step == a.steps:              # numbered checkpoint first, then last.pt
                p = os.path.join(a.out, "ckpt", f"head_step{step:06d}.pt")
                if os.path.exists(p):
                    assert a.resume, ("checkpoint exists, refusing to overwrite", p)
                    print("CKPT", p, "exists (published before an interruption): kept, not overwritten", flush=True)
                else:
                    torch.save(dict(head=sd["head"], step=step, args=vars(a), cfg=CFG), p + ".tmp"); os.replace(p + ".tmp", p)
                    print("CKPT", p, flush=True)
            torch.save(sd, last + ".tmp"); os.replace(last + ".tmp", last)
    if main: print("TRAIN_DONE", a.steps, flush=True)
    if ddp: torch.distributed.destroy_process_group()


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""): h.update(ch)
    return h.hexdigest()


def frame_rec(s, i, boxes):
    c = s.c2w[i]
    return dict(frame=int(s.frames[i]), W=s.Wm, H=s.Hm, K_used=s.K[i].tolist(), K_calib=s.K[i].tolist(), K_pred=None,
                c2w=None if c is None else np.asarray(c).tolist(), boxes=boxes)


def to_boxes(dets, s, i):
    boxes = []
    for (k, sc, cc, L, Wd, H, th) in dets:
        Rm, size = R.param_to_box(cc, L, Wd, H, th)
        b2 = R.box2d_of(cc, size, Rm, s.K[i], s.Wm, s.Hm)
        if b2 is None: continue
        boxes.append(dict(label=WORD[k], score=sc, box2d_xyxy=b2, center_cam=cc, size_whl=size, R_cam=Rm.tolist()))
    return boxes


@torch.no_grad()
def cmd_infer(a):
    import proxyverse_v2p.models.backbone as PF
    import re
    assert re.fullmatch(r"head_step\d{6}\.pt", os.path.basename(a.ckpt)), ("only immutable numbered checkpoints are accepted", a.ckpt)
    ck = torch.load(a.ckpt, map_location="cpu"); N, gap = ck["args"]["N"], ck["args"]["gap"]
    set_classes(ck["cfg"])
    if a.items:                                        # images + calibration only
        import csv
        rows = list(csv.DictReader(open(a.items), delimiter="\t"))
        keys = [k for k in a.keys.split(",") if k] if a.keys else ([l.strip() for l in open(a.keys_file) if l.strip()] if a.keys_file else None)
        if keys is not None:
            assert set(keys) <= set(r["key"] for r in rows); rows = [r for r in rows if r["key"] in set(keys)]
        assert len(set(r["key"] for r in rows)) == len(rows), "duplicate keys in the item table"
        segs = [ImgSeg(r, a.allow_test) for r in rows]
        miss = {s.key: s.missing for s in segs if s.missing}
        if miss: print("MISSING_FRAMES (calibrated but no image):", {k: len(v) for k, v in miss.items()}, flush=True)
        assert not miss or a.allow_missing, "frames without image; inspect the list above, then pass --allow_missing if that is the expected frame set"
    else:
        segs = load_segs(a.labels, need_box=False); miss = {}
    assert len(set(s.key for s in segs)) == len(segs)
    h = hashlib.sha1()
    for s in segs: h.update(s.key.encode()); h.update(np.asarray(s.frames, np.int64).tobytes()); h.update(np.round(np.asarray(s.K, np.float64), 6).tobytes())
    code = {f: sha1_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)) for f in ("dense.py", "dense_base.py", "backbone.py")}
    bbf = PF.CKPT; sz = os.path.getsize(bbf)
    with open(bbf, "rb") as f:
        hb = hashlib.sha1(f.read(1 << 24)); f.seek(max(0, sz - (1 << 24))); hb.update(f.read(1 << 24))
    print("infer segments", len(segs), {sp: sum(1 for s in segs if s.split == sp) for sp in sorted(set(s.split for s in segs))}, flush=True)
    meta = dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha1=sha1_file(a.ckpt), step=ck["step"], thr=a.thr, topk=a.topk, N=N, gap=gap, cfg=CFG,
                entry="items" if a.items else "labels", n_segments=len(segs), input_sha1=h.hexdigest(), missing_frames=miss, code_sha1=code,
                backbone=dict(path=bbf, size=sz, sha1_first_last_16MB=hb.hexdigest()))
    os.makedirs(a.out, exist_ok=True); mp = os.path.join(a.out, "infer_meta.json")
    if os.path.isfile(mp):
        old = json.load(open(mp)); assert old == meta, ("output dir was written with a different checkpoint / config; use a new dir", a.out)
    else:
        assert not glob.glob(os.path.join(a.out, "*", "pred.json")), ("output dir has predictions but no infer_meta.json", a.out)
        tmp = mp + f".tmp{os.getpid()}"; json.dump(meta, open(tmp, "w"), indent=1); os.replace(tmp, mp)
    si, sn = map(int, a.shard.split("/")); segs = segs[si::sn]
    bb = PF.load_pi3x(); head = Head(len(CLS), gscale=bool(ck["args"].get("gscale", 0))).cuda(); head.load_state_dict(ck["head"]); head.eval()
    t0 = time.time(); nfr = 0
    for s in segs:
        od = os.path.join(a.out, s.key)
        if os.path.isfile(os.path.join(od, "pred.json")): continue     # same checkpoint + config (checked above): resume
        Hin, Win = in_hw(s.Wm, s.Hm); res = {}; zd = {}
        cl = R.clips_of(len(s.frames), N, gap)
        for b0 in range(0, len(cl), a.B):
            chunk = cl[b0:b0 + a.B]; idx = [i for ch in chunk for i in ch]
            ims = torch.from_numpy(np.stack([np.ascontiguousarray(s.img(i, Hin, Win)) for i in idx])).permute(0, 3, 1, 2).cuda().float().div(255)
            Ks = np.stack([s.Kin(i, Hin, Win) for i in idx]); K = torch.from_numpy(Ks).float().cuda(); B = len(chunk)
            hid, z = PF.feats(bb, ims.reshape(B, N, *ims.shape[1:]), K.reshape(B, N, 3, 3))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                heat, reg = head(hid.reshape(B * N, *hid.shape[2:]), z.reshape(B * N, *z.shape[2:]), K)
            if a.dump_z:
                zz = z.reshape(B * N, *z.shape[2:]).half().cpu().numpy()
                for n, i in enumerate(idx): zd.setdefault(i, (zz[n], Ks[n]))
            for n, i in enumerate(idx):
                if i in res: continue
                res[i] = frame_rec(s, i, to_boxes(decode(heat[n], reg[n], Ks[n], a.thr, a.topk), s, i))
        os.makedirs(od, exist_ok=True); nfr += len(res)
        if a.dump_z:       # Pi3X metric Z depth per 14x14 patch (median), for the ground estimate
            ks_ = sorted(zd); np.savez_compressed(os.path.join(od, "zmap.npz"), frames=np.asarray(s.frames, np.int64)[ks_], z=np.stack([zd[k][0] for k in ks_]),
                                                  K_in=np.stack([zd[k][1] for k in ks_]), in_hw=np.array([Hin, Win]), patch=14)
        tmp = os.path.join(od, f"pred.tmp{si}.json")
        json.dump(dict(meta=dict(method="v2p_percep_r26", key=s.key, split=s.split, **{k: meta[k] for k in ("ckpt", "ckpt_sha1", "step", "thr", "topk")}),
                       frames=[res[i] for i in sorted(res)]), open(tmp, "w"))
        os.replace(tmp, os.path.join(od, "pred.json"))
        print(s.key, "frames", len(res), "boxes", sum(len(r["boxes"]) for r in res.values()), f"{time.time() - t0:.0f}s", flush=True)
    print("INFER_DONE", len(segs), "frames", nfr, "sec/frame", (time.time() - t0) / max(nfr, 1), flush=True)


def cmd_t2p(a):
    """full-chain self-check without a model: labels -> make_target (heat / per-class regression maps on the stride-7 grid of the network
    input) -> decode -> pred.json. Exercises grid assignment, offsets, log depth, size / yaw encoding, per-class top-k and the export."""
    if a.cfg: set_classes(json.load(open(a.cfg)))
    for s in load_segs(a.labels):
        Hin, Win = in_hw(s.Wm, s.Hm); frames = []
        for i in range(len(s.frames)):
            heat, ign, reg, aux, pos, K = make_target(s, i, Hin, Win, False)
            lg = torch.from_numpy(np.where(pos > 0, 10.0, -10.0).astype(np.float32))
            frames.append(frame_rec(s, i, to_boxes(decode(lg, torch.from_numpy(reg), K, 0.5, a.topk), s, i)))
        od = os.path.join(a.out, s.key); os.makedirs(od, exist_ok=True)
        json.dump(dict(meta=dict(SELFTEST_TARGETS_AS_PRED=True), frames=frames), open(os.path.join(od, "pred.json"), "w"))
        print(s.key, len(frames), sum(len(f["boxes"]) for f in frames), flush=True)


def cmd_stats(a):
    """label statistics on the training grid: kept boxes whose centre projects outside the image (become ignore), same-class same-cell
    collisions (the farther one has no positive), cross-class same-cell cases shared regression -> the farther class got a wrong target)"""
    if a.cfg: set_classes(json.load(open(a.cfg)))
    C = len(CLS); st = {k: [0] * C for k in ("kept", "centre_out", "same_cls_cell", "cross_cls_cell", "cross_cls_lost_r17")}
    segs = load_segs(a.labels)
    over = [0, 0]
    for s in segs:
        Hin, Win = in_hw(s.Wm, s.Hm)
        for i in range(0, len(s.frames), a.every):
            _, _, _, _, pos, _ = make_target(s, i, Hin, Win, False, st); n = pos.reshape(C, -1).sum(1); over[0] += 1; over[1] += int((n > 40).any())
        s.drop()
    print("frames", over[0], "frames with more than 40 positives in one class", over[1])
    print("segments", len(segs), "every", a.every)
    for c in range(C):
        k = max(st["kept"][c], 1)
        print(f"{CLS[c]:12s} kept {st['kept'][c]:7d} | centre outside image {st['centre_out'][c]:6d} ({st['centre_out'][c] / k:.4f}) | same-class same-cell "
              f"{st['same_cls_cell'][c]:6d} ({st['same_cls_cell'][c] / k:.4f}) | cross-class same-cell {st['cross_cls_cell'][c]:6d} ({st['cross_cls_cell'][c] / k:.4f})"
              f", of which farther one (wrong regression target in r17) {st['cross_cls_lost_r17'][c]:6d} ({st['cross_cls_lost_r17'][c] / k:.4f})")
    json.dump(dict(cls=CLS, segments=len(segs), every=a.every, **{k: [int(x) for x in v] for k, v in st.items()}), open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--labels", required=True); t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=20000); t.add_argument("--B", type=int, default=4); t.add_argument("--N", type=int, default=4)
    t.add_argument("--gap", type=int, default=3); t.add_argument("--lr", type=float, default=4e-4); t.add_argument("--workers", type=int, default=10)
    t.add_argument("--log_every", type=int, default=25); t.add_argument("--save_every", type=int, default=500); t.add_argument("--ckpt_every", type=int, default=2000)
    t.add_argument("--resume", action="store_true"); t.add_argument("--init", default=""); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--cfg", default=""); t.add_argument("--cen_w", type=float, default=0.0); t.add_argument("--gscale", type=int, default=0)
    t.add_argument("--log_draws", type=int, default=40); t.add_argument("--norm", default="all", choices=["all", "group", "cw"])
    t.add_argument("--size_mode", default="log", choices=["log", "px"]); t.add_argument("--balance", default="seg", choices=["seg", "domain"])
    t.add_argument("--warm_frac", type=float, default=0.05); t.add_argument("--lr_floor", type=float, default=0.01)
    t.add_argument("--ann_extra", default="")      # r32e
    t.add_argument("--expect_classes", type=int, default=0, choices=[0, 15, 27])      # 15 / 27 = the cfg must be exactly that class table
    i = sub.add_parser("infer"); i.add_argument("--labels", default=""); i.add_argument("--items", default=""); i.add_argument("--keys", default="")
    i.add_argument("--keys_file", default=""); i.add_argument("--allow_test", action="store_true"); i.add_argument("--allow_missing", action="store_true")
    i.add_argument("--ckpt", required=True); i.add_argument("--out", required=True)
    i.add_argument("--thr", type=float, default=0.05); i.add_argument("--topk", type=int, default=40); i.add_argument("--B", type=int, default=4)
    i.add_argument("--shard", default="0/1"); i.add_argument("--dump_z", type=int, default=0)
    g = sub.add_parser("t2p"); g.add_argument("--labels", required=True); g.add_argument("--out", required=True); g.add_argument("--cfg", default="")
    g.add_argument("--topk", type=int, default=40)
    s = sub.add_parser("stats"); s.add_argument("--labels", required=True); s.add_argument("--out", required=True); s.add_argument("--cfg", default="")
    s.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "infer": assert bool(a.labels) != bool(a.items), "give exactly one of --labels / --items"
    dict(train=cmd_train, infer=cmd_infer, t2p=cmd_t2p, stats=cmd_stats)[a.cmd](a)
