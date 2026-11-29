#!/usr/bin/env python3
"""Feed-forward perception baseline trained on ProxyVerse: frozen Pi3X + dense centre head.
Sub-commands:
  train  --labels <dir> --out <run> [--steps 3000 --B 4 --N 4 --gap 3]
  infer  --labels <dir (npz of the segments to run; boxes are NOT read)> --ckpt <run>/head.pt --out <pred_raw_dir> [--thr 0.05]
  g2g    --labels <dir> --out <pred_dir>   labels -> (our parametrisation) -> pred.json; self-check, no model
Labels come from label dirs of split train / val_holdout (never a test entry). Run with python -B. Single GPU only (smoke test).
"""
import argparse, glob, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
CLS = ["vehicle", "person", "two_wheeler", "cone", "barrier"]
WORD = ["car", "person", "bicycle", "traffic cone", "barrier"]            # label written to pred.json (scorer merges)
MEAN_LWH = np.array([[4.6, 1.95, 1.7], [0.7, 0.6, 1.7], [1.8, 0.7, 1.5], [0.4, 0.4, 0.7], [2.0, 0.6, 1.0]], np.float32)
WIN = 518; STRIDE = 7


def in_hw(Wm, Hm):
    return int(round(WIN * Hm / Wm / 14)) * 14, WIN


# ------------------------------------------------------------------ parametrisation
def box_to_param(cc, s, Rc, c2w):
    """camera-frame oriented box -> (L, W, H, theta): theta = rotation about the camera y axis of the length axis."""
    Rw = c2w[:3, :3] @ Rc
    k_up = int(np.argmax(np.abs(Rw[2, :]))); hor = [k for k in range(3) if k != k_up]
    kl = hor[0] if s[hor[0]] >= s[hor[1]] else hor[1]; kw = hor[1] if kl == hor[0] else hor[0]
    ax = Rc[:, kl]
    return float(s[kl]), float(s[kw]), float(s[k_up]), float(math.atan2(ax[0], ax[2]))


def param_to_box(cc, L, Wd, H, theta):
    l = np.array([math.sin(theta), 0, math.cos(theta)]); u = np.array([0, -1.0, 0]); w = np.cross(u, l)
    return np.stack([l, w, u], 1), [float(L), float(Wd), float(H)]            # R_cam (columns l, w, u), size


OFF = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])


def box2d_of(cc, size, R, K, Wm, Hm):
    P = np.asarray(cc) + (OFF * np.asarray(size)) @ np.asarray(R).T
    P = P[P[:, 2] > 0.1]
    if not len(P): return None
    uv = P @ K.T; uv = uv[:, :2] / uv[:, 2:3]
    x1, y1, x2, y2 = max(0, uv[:, 0].min()), max(0, uv[:, 1].min()), min(Wm, uv[:, 0].max()), min(Hm, uv[:, 1].max())
    return [float(x1), float(y1), float(x2), float(y2)] if x2 > x1 and y2 > y1 else None


# ------------------------------------------------------------------ data
class Seg:
    def __init__(self, npz, need_box=True):
        d = np.load(npz); m = json.load(open(npz[:-4] + ".json"))
        self.key = m["key"]; self.subset = m["subset"]; self.fd = m["frames_dir"]; self.split = m["split"]
        assert self.split in ("train", "val_holdout"), self.split
        self.frames = d["frames"]; self.K = d["K"]; self.c2w = d["c2w"]; self.Wm, self.Hm = map(int, d["wh"])
        self.box = d["box"] if need_box else None
        if need_box:
            self.by = [self.box[self.box[:, 0] == i] for i in range(len(self.frames))]

    def img(self, i, Hin, Win):
        p = os.path.join(self.fd, f"{int(self.frames[i]):05d}.jpg")
        if not os.path.isfile(p): p = p[:-3] + "png"
        im = cv2.imread(p); assert im is not None, p
        return cv2.resize(im, (Win, Hin), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    def Kin(self, i, Hin, Win):
        K = self.K[i].copy(); K[0] *= Win / self.Wm; K[1] *= Hin / self.Hm
        return K


def gauss_radius(h, w, min_overlap=0.7):
    a1 = 1; b1 = h + w; c1 = w * h * (1 - min_overlap) / (1 + min_overlap); r1 = (b1 - math.sqrt(max(b1 * b1 - 4 * a1 * c1, 0))) / 2
    a2 = 4; b2 = 2 * (h + w); c2 = (1 - min_overlap) * w * h; r2 = (b2 - math.sqrt(max(b2 * b2 - 4 * a2 * c2, 0))) / 2
    a3 = 4 * min_overlap; b3 = -2 * min_overlap * (h + w); c3 = (min_overlap - 1) * w * h; r3 = (b3 + math.sqrt(max(b3 * b3 - 4 * a3 * c3, 0))) / 2
    return max(0.0, min(r1, r2, r3))


def make_target(seg, i, Hin, Win, flip):
    """targets of one frame on the stride-7 grid"""
    gh, gw = Hin // STRIDE, Win // STRIDE
    heat = np.zeros((len(CLS), gh, gw), np.float32); ign = np.zeros((len(CLS), gh, gw), np.float32)
    reg = np.zeros((8, gh, gw), np.float32); pos = np.zeros((gh, gw), np.float32); cls_at = np.zeros((gh, gw), np.int64)
    K = seg.Kin(i, Hin, Win); sx, sy = Win / seg.Wm, Hin / seg.Hm
    best = {}
    for b in seg.by[i]:
        c = int(b[1]); reason = int(b[2]); cc = b[3:6]; s = b[6:9]; Rc = b[9:18].reshape(3, 3)
        x1, y1, x2, y2 = b[18] * sx, b[19] * sy, b[20] * sx, b[21] * sy
        u = K[0, 0] * cc[0] / cc[2] + K[0, 2]; v = K[1, 1] * cc[1] / cc[2] + K[1, 2]
        if flip: u = Win - u; x1, x2 = Win - x2, Win - x1
        inside = 0 <= u < Win and 0 <= v < Hin
        if reason != 0 or not inside:      # ignore region: no positive, no negative loss for this class inside the 2D box
            a0, b0 = int(max(0, math.floor(x1 / STRIDE))), int(max(0, math.floor(y1 / STRIDE)))
            a1, b1 = int(min(gw, math.ceil(x2 / STRIDE))), int(min(gh, math.ceil(y2 / STRIDE)))
            ign[c, b0:max(b1, b0 + 1), a0:max(a1, a0 + 1)] = 1; continue
        L, Wd, H, th = box_to_param(cc, s, Rc, seg.c2w[i])
        al = th - math.atan2(cc[0], cc[2])
        if flip: al = -al
        gx, gy = u / STRIDE, v / STRIDE; ci, cj = int(gx), int(gy)
        r = max(1.0, gauss_radius((y2 - y1) / STRIDE, (x2 - x1) / STRIDE)); sg = (2 * int(r) + 1) / 6.0; R = int(r)
        ys = np.arange(max(0, cj - R), min(gh, cj + R + 1)); xs = np.arange(max(0, ci - R), min(gw, ci + R + 1))
        g = np.exp(-((ys[:, None] - cj) ** 2 + (xs[None] - ci) ** 2) / (2 * sg * sg))
        heat[c, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = np.maximum(heat[c, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], g)
        if (cj, ci) in best and best[(cj, ci)] <= cc[2]: continue     # two centres in one cell: keep the nearer object
        best[(cj, ci)] = cc[2]; pos[cj, ci] = 1; cls_at[cj, ci] = c
        reg[:, cj, ci] = [gx - ci - 0.5, gy - cj - 0.5, math.log(cc[2]), *(np.log(np.maximum([L, Wd, H], 0.05)) - np.log(MEAN_LWH[c])),
                          math.sin(2 * al), math.cos(2 * al)]
    for (cj, ci) in best: heat[int(cls_at[cj, ci]), cj, ci] = 1.0
    return heat, ign, reg, pos, cls_at, K


class TrainSet(torch.utils.data.IterableDataset):
    def __init__(self, segs, B, N, gap, seed=0):
        self.segs = segs; self.B, self.N, self.gap = B, N, gap; self.seed = seed
        self.buckets = {}
        for i, s in enumerate(segs):
            if len(s.frames) > (N - 1) * gap: self.buckets.setdefault((s.Wm, s.Hm), []).append(i)
        self.bk = list(self.buckets); self.bw = np.array([sum(len(segs[i].frames) for i in self.buckets[k]) for k in self.bk], float)
        self.bw /= self.bw.sum()

    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed + 1000 * (wi.id if wi else 0))
        while True:
            k = self.bk[rng.choice(len(self.bk), p=self.bw)]; Hin, Win = in_hw(*k)
            ims, Ks, T = [], [], [[] for _ in range(5)]
            for _ in range(self.B):
                s = self.segs[self.buckets[k][rng.integers(len(self.buckets[k]))]]
                t0 = rng.integers(len(s.frames) - (self.N - 1) * self.gap); flip = rng.random() < 0.5
                for n in range(self.N):
                    i = t0 + n * self.gap; im = s.img(i, Hin, Win)
                    heat, ign, reg, pos, cls_at, K = make_target(s, i, Hin, Win, flip)
                    if flip: im = im[:, ::-1]; K = K.copy(); K[0, 2] = Win - K[0, 2]
                    ims.append(np.ascontiguousarray(im)); Ks.append(K)
                    for a, x in zip(T, (heat, ign, reg, pos, cls_at)): a.append(x)
            yield (torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(Ks)).float(),
                   *[torch.from_numpy(np.stack(x)) for x in T])


# ------------------------------------------------------------------ head
class Res(nn.Module):
    def __init__(self, c):
        super().__init__(); self.a = nn.Conv2d(c, c, 3, padding=1); self.b = nn.Conv2d(c, c, 3, padding=1)
        self.n1 = nn.GroupNorm(32, c); self.n2 = nn.GroupNorm(32, c)

    def forward(self, x):
        return x + self.b(F.gelu(self.n2(self.a(F.gelu(self.n1(x))))))


class Head(nn.Module):
    def __init__(self, cin=2048, c=256, ncls=len(CLS)):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, c))
        self.geo = nn.Conv2d(3, c, 1)
        self.b1 = nn.Sequential(*[Res(c) for _ in range(4)])
        self.up = nn.ConvTranspose2d(c, c, 2, stride=2)
        self.geo2 = nn.Conv2d(3, c, 1)
        self.b2 = nn.Sequential(*[Res(c) for _ in range(2)])
        mk = lambda o: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, o, 1))
        self.heat = mk(ncls); self.reg = mk(8)
        self.heat[-1].bias.data.fill_(-4.6)

    @staticmethod
    def geo_in(z, K, gh, gw, stride_px):
        """[BN,3,gh,gw]: log metric depth of Pi3X (resampled), ray x/z, y/z at the cell centres"""
        BN = z.shape[0]
        lz = F.interpolate(torch.log(z.clamp(0.3, 400.0))[:, None], size=(gh, gw), mode="bilinear", align_corners=False)
        ys = (torch.arange(gh, device=z.device) + 0.5) * stride_px; xs = (torch.arange(gw, device=z.device) + 0.5) * stride_px
        rx = (xs[None, None, :] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]; ry = (ys[None, :, None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
        return torch.cat([lz, rx.expand(BN, gh, gw)[:, None], ry.expand(BN, gh, gw)[:, None]], 1), lz

    def forward(self, hid, z, K):
        """hid [BN,h,w,2048], z [BN,h,w] metres, K [BN,3,3] of the network input image"""
        BN, h, w, _ = hid.shape
        x = self.proj(hid).permute(0, 3, 1, 2)
        g1, _ = self.geo_in(z, K, h, w, 14.0); g1 = g1.clone(); g1[:, 0] = (g1[:, 0] - 2.5) / 1.5
        x = self.b1(x + self.geo(g1))
        x = self.up(x)
        g2, lz = self.geo_in(z, K, 2 * h, 2 * w, 7.0); g2n = g2.clone(); g2n[:, 0] = (g2n[:, 0] - 2.5) / 1.5
        x = self.b2(x + self.geo2(g2n))
        heat = self.heat(x); reg = self.reg(x)
        reg = torch.cat([reg[:, :2], reg[:, 2:3] + lz, reg[:, 3:]], 1)        # channel 2 = log depth (Pi3X log depth + residual)
        return heat, reg


def loss_fn(heat, reg, t_heat, t_ign, t_reg, t_pos):
    p = torch.sigmoid(heat.float()).clamp(1e-4, 1 - 1e-4)
    posm = (t_heat == 1).float(); negm = (1 - posm) * (1 - t_ign)
    lp = -(torch.log(p) * (1 - p) ** 2 * posm).sum(); ln = -(torch.log(1 - p) * p ** 2 * (1 - t_heat) ** 4 * negm).sum()
    npos = posm.sum().clamp(min=1.0)
    l_heat = (lp + ln) / npos
    m = t_pos[:, None]; n = t_pos.sum().clamp(min=1.0)
    d = (reg.float() - t_reg).abs() * m
    l_off = d[:, 0:2].sum() / n; l_z = d[:, 2].sum() / n; l_size = d[:, 3:6].sum() / n; l_yaw = d[:, 6:8].sum() / n
    return l_heat + l_off + l_z + 0.5 * l_size + 0.5 * l_yaw, dict(heat=l_heat.item(), off=l_off.item(), z=l_z.item(), size=l_size.item(), yaw=l_yaw.item(), npos=float(npos))


# ------------------------------------------------------------------ commands
def load_segs(labels, need_box=True):
    fs = sorted(glob.glob(os.path.join(labels, "*.npz")))
    return [Seg(f, need_box) for f in fs if not f.endswith(".tmp.npz")]


def cmd_train(a):
    import proxyverse_v2p.models.backbone as PF
    torch.manual_seed(0)
    segs = load_segs(a.labels); print("train segments", len(segs), {s: sum(1 for x in segs if x.subset == s) for s in ("physai", "waymo", "nuscenes")}, flush=True)
    assert all(s.split == "train" for s in segs)
    os.makedirs(a.out, exist_ok=True)
    ds = TrainSet(segs, a.B, a.N, a.gap); dl = iter(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=a.workers, prefetch_factor=4))
    bb = PF.load_pi3x(); head = Head().cuda()
    print("head params M", sum(p.numel() for p in head.parameters()) / 1e6, flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    log = open(os.path.join(a.out, "train_log.tsv"), "a"); acc = {}; t0 = time.time(); tb = 0.0
    for step in range(1, a.steps + 1):
        ims, K, t_heat, t_ign, t_reg, t_pos, _ = next(dl)
        ims = ims.cuda(non_blocking=True).float().div(255); K = K.cuda()
        BN = ims.shape[0]; B = BN // a.N
        torch.cuda.synchronize(); t1 = time.time()
        hid, z = PF.feats(bb, ims.reshape(B, a.N, *ims.shape[1:]), K.reshape(B, a.N, 3, 3))
        torch.cuda.synchronize(); tb += time.time() - t1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            heat, reg = head(hid.reshape(BN, *hid.shape[2:]), z.reshape(BN, *z.shape[2:]), K)
        loss, parts = loss_fn(heat, reg, t_heat.cuda(), t_ign.cuda(), t_reg.cuda(), t_pos.cuda())
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step(); sched.step()
        parts["loss"] = loss.item()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if step % a.log_every == 0:
            el = time.time() - t0
            msg = f"step {step} " + " ".join(f"{k} {v / a.log_every:.4f}" for k, v in acc.items()) + \
                  f" | s/step {el / step:.3f} backbone s/step {tb / step:.3f} peakGB {torch.cuda.max_memory_allocated() / 2**30:.1f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = {}
        if step % a.save_every == 0 or step == a.steps:
            torch.save(dict(head=head.state_dict(), step=step, args=vars(a)), os.path.join(a.out, "head.tmp.pt"))
            os.replace(os.path.join(a.out, "head.tmp.pt"), os.path.join(a.out, "head.pt"))
    print("TRAIN_DONE", a.steps, flush=True)


def decode(heat, reg, K_in, thr, topk=100):
    """one frame: heat [C,gh,gw] logits, reg [8,gh,gw] -> list of (cls, score, center_cam, L, W, H, theta)"""
    p = torch.sigmoid(heat.float()); mx = F.max_pool2d(p[None], 3, 1, 1)[0]
    p = p * (p == mx); C, gh, gw = p.shape
    sc, idx = p.reshape(-1).topk(min(topk, p.numel())); keep = sc >= thr; sc, idx = sc[keep], idx[keep]
    c = idx // (gh * gw); cj = (idx % (gh * gw)) // gw; ci = idx % gw
    r = reg.float()[:, cj, ci].T.cpu().numpy(); out = []
    for n in range(len(sc)):
        k = int(c[n]); u = (int(ci[n]) + 0.5 + r[n, 0]) * STRIDE; v = (int(cj[n]) + 0.5 + r[n, 1]) * STRIDE; zc = float(np.exp(np.clip(r[n, 2], -1, 6)))
        x = (u - K_in[0, 2]) / K_in[0, 0] * zc; y = (v - K_in[1, 2]) / K_in[1, 1] * zc
        L, Wd, H = np.exp(np.clip(r[n, 3:6], -2, 2)) * MEAN_LWH[k]
        al = 0.5 * math.atan2(r[n, 6], r[n, 7]); th = al + math.atan2(x, zc)
        out.append((k, float(sc[n]), [float(x), float(y), zc], float(L), float(Wd), float(H), th))
    return out


def clips_of(F_, N, gap):
    out = []
    for r in range(gap):
        rows = list(range(r, F_, gap))
        for i in range(0, len(rows), N):
            ch = rows[i:i + N]
            if len(ch) < N: ch = (rows[-N:] if len(rows) >= N else (rows + [rows[-1]] * N)[:N])
            out.append(ch)
    return out


@torch.no_grad()
def cmd_infer(a):
    import proxyverse_v2p.models.backbone as PF
    segs = load_segs(a.labels, need_box=False)
    assert all(s.split in ("train", "val_holdout") for s in segs)
    ck = torch.load(a.ckpt, map_location="cpu"); N, gap = ck["args"]["N"], ck["args"]["gap"]
    bb = PF.load_pi3x(); head = Head().cuda(); head.load_state_dict(ck["head"]); head.eval()
    t0 = time.time(); nfr = 0
    for s in segs:
        od = os.path.join(a.out, s.key)
        if os.path.isfile(os.path.join(od, "pred.json")): continue
        Hin, Win = in_hw(s.Wm, s.Hm); res = {}
        cl = clips_of(len(s.frames), N, gap)
        for b0 in range(0, len(cl), a.B):
            chunk = cl[b0:b0 + a.B]
            ims = torch.from_numpy(np.stack([np.ascontiguousarray(s.img(i, Hin, Win)) for ch in chunk for i in ch])).permute(0, 3, 1, 2).cuda().float().div(255)
            Ks = np.stack([s.Kin(i, Hin, Win) for ch in chunk for i in ch]); K = torch.from_numpy(Ks).float().cuda()
            B = len(chunk)
            hid, z = PF.feats(bb, ims.reshape(B, N, *ims.shape[1:]), K.reshape(B, N, 3, 3))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                heat, reg = head(hid.reshape(B * N, *hid.shape[2:]), z.reshape(B * N, *z.shape[2:]), K)
            for n, i in enumerate([i for ch in chunk for i in ch]):
                if i in res: continue
                boxes = []
                for (k, sc, cc, L, Wd, H, th) in decode(heat[n], reg[n], Ks[n], a.thr):
                    R, size = param_to_box(cc, L, Wd, H, th)
                    b2 = box2d_of(cc, size, R, s.K[i], s.Wm, s.Hm)
                    if b2 is None: continue
                    boxes.append(dict(label=WORD[k], score=sc, box2d_xyxy=b2, center_cam=cc, size_whl=size, R_cam=R.tolist()))
                res[i] = dict(frame=int(s.frames[i]), W=s.Wm, H=s.Hm, K_used=s.K[i].tolist(), K_calib=s.K[i].tolist(), K_pred=None, c2w=s.c2w[i].tolist(), boxes=boxes)
        os.makedirs(od, exist_ok=True); nfr += len(res)
        json.dump(dict(meta=dict(method="v2p_percep_r17", ckpt=a.ckpt, step=ck["step"], thr=a.thr, key=s.key), frames=[res[i] for i in sorted(res)]),
                  open(os.path.join(od, "pred.tmp.json"), "w"))
        os.replace(os.path.join(od, "pred.tmp.json"), os.path.join(od, "pred.json"))
        print(s.key, "frames", len(res), "boxes", sum(len(r["boxes"]) for r in res.values()), f"{time.time() - t0:.0f}s", flush=True)
    print("INFER_DONE", len(segs), "frames", nfr, "sec/frame", (time.time() - t0) / max(nfr, 1), flush=True)


def cmd_g2g(a):
    """labels (kept only) -> our parametrisation (L, W, H, yaw about camera y) -> pred.json. Upper bound of the parametrisation."""
    for s in load_segs(a.labels):
        frames = []
        for i in range(len(s.frames)):
            boxes = []
            for b in s.by[i]:
                if int(b[2]) != 0: continue
                cc = b[3:6]; sz = b[6:9]; Rc = b[9:18].reshape(3, 3)
                if a.exact: R, size = Rc, sz.tolist()
                else:
                    L, Wd, H, th = box_to_param(cc, sz, Rc, s.c2w[i]); R, size = param_to_box(cc, L, Wd, H, th)
                b2 = box2d_of(cc, size, R, s.K[i], s.Wm, s.Hm)
                if b2 is None: continue
                boxes.append(dict(label=WORD[int(b[1])], score=1.0, box2d_xyxy=b2, center_cam=cc.tolist(), size_whl=size, R_cam=np.asarray(R).tolist()))
            frames.append(dict(frame=int(s.frames[i]), W=s.Wm, H=s.Hm, K_used=s.K[i].tolist(), K_calib=s.K[i].tolist(), K_pred=None, c2w=s.c2w[i].tolist(), boxes=boxes))
        od = os.path.join(a.out, s.key); os.makedirs(od, exist_ok=True)
        json.dump(dict(meta=dict(SELFTEST_LABELS_AS_PRED=True, exact=a.exact), frames=frames), open(os.path.join(od, "pred.json"), "w"))
        print(s.key, len(frames), sum(len(f["boxes"]) for f in frames), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--labels", required=True); t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=3000); t.add_argument("--B", type=int, default=4); t.add_argument("--N", type=int, default=4)
    t.add_argument("--gap", type=int, default=3); t.add_argument("--lr", type=float, default=2e-4); t.add_argument("--workers", type=int, default=10)
    t.add_argument("--log_every", type=int, default=25); t.add_argument("--save_every", type=int, default=500)
    i = sub.add_parser("infer"); i.add_argument("--labels", required=True); i.add_argument("--ckpt", required=True); i.add_argument("--out", required=True)
    i.add_argument("--thr", type=float, default=0.05); i.add_argument("--B", type=int, default=4)
    g = sub.add_parser("g2g"); g.add_argument("--labels", required=True); g.add_argument("--out", required=True); g.add_argument("--exact", action="store_true")
    a = ap.parse_args()
    assert torch.cuda.device_count() <= 1, "single GPU only (smoke test); set CUDA_VISIBLE_DEVICES"
    dict(train=cmd_train, infer=cmd_infer, g2g=cmd_g2g)[a.cmd](a)
