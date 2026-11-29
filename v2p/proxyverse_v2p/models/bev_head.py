#!/usr/bin/env python3
"""Depth mask: finite + positive depth (where) before the geometry MLP, same mask for hits and free space, float32 accumulators;
bev_loss occupancy terms use lab['valid_occ'] when present.
BEV structure head (head D) as an importable module. Self-contained (torch / numpy / cv2 only).
  head = BEVHead(c=128, mode="given"|"multi")
  out  = head(hid, z, K, T, dom, scale)      # one domain (= one grid) per call
  loss, parts = bev_loss(out, lab, dom)       # lab = dict of grid label tensors (format below)
  ents = decode(out, dom, b=0)                # connected components -> extruded polygons in the clip's common frame
Inputs (all of ONE clip batch of the same domain and image size):
  hid [B,N,h,w,2048] frozen Pi3X decoder tokens, z [B,N,h,w] Pi3X patch depth in Pi3X metres (pi3x_feat_r17.feats), K [B,N,3,3] intrinsics of
  the network input image, T [B,N,4,4] camera -> clip common frame (traj_head.common_T: origin = middle camera, x forward on the ground, y left,
  z up, metres), dom in ("ad","outdoor","indoor"), scale [B] = metres per Pi3X metre of this clip (mode "given"; None = 1).
  mode "multi": the head splats at NS scale hypotheses and weights them with its own softmax (scale argument unused; out["scale_logit"]).
Labels: occ [B,3,H,W] bool (building, wall, fence-like; valid positives only), valid [B,H,W] bool (cell seen by some frame and not inside an
  imagined instance), bnd [B,H,W] bool (instance boundary), zb / zt [B,H,W] float (base / top z in the common frame, metres), zt_ok [B,H,W] bool.
Grid: row i <- x (forward), col j <- y (left); cell (i, j) covers x0 + i * res .. , y0 + j * res .. ."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DOMS = ["ad", "outdoor", "indoor"]; SCLS = ["building", "wall", "fence"]
GRIDS = {"ad": dict(x0=0.0, x1=64.0, y0=-32.0, y1=32.0, res=0.5), "outdoor": dict(x0=0.0, x1=48.0, y0=-24.0, y1=24.0, res=0.25), "indoor": dict(x0=-1.6, x1=11.2, y0=-6.4, y1=6.4, res=0.1)}
HS = {"ad": 5.0, "outdoor": 5.0, "indoor": 1.0}            # height unit of the regression outputs
LOSS_W = dict(occ=1.0, dice=1.0, bnd=0.5, zb=0.5, h=0.5)


def grid_hw(dom):
    g = GRIDS[dom]; return int(round((g["x1"] - g["x0"]) / g["res"])), int(round((g["y1"] - g["y0"]) / g["res"]))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__(); self.a = nn.Conv2d(c, c, 3, padding=1); self.b = nn.Conv2d(c, c, 3, padding=1); self.n1 = nn.GroupNorm(8, c); self.n2 = nn.GroupNorm(8, c)
    def forward(self, x): return x + self.n2(self.b(F.gelu(self.n1(self.a(x)))))


def _rays(z, K, T, sub=1):
    """-> rel [B,N,h*sub,w*sub,3] patch points relative to their own camera, rotated into the common frame (Pi3X scale), zz"""
    B, Nn, h, w = z.shape
    v, u = torch.meshgrid((torch.arange(h * sub, device=z.device) + 0.5) * 14 / sub, (torch.arange(w * sub, device=z.device) + 0.5) * 14 / sub, indexing="ij")
    zz = z.repeat_interleave(sub, 2).repeat_interleave(sub, 3) if sub > 1 else z
    fx = K[..., 0, 0].view(B, Nn, 1, 1); fy = K[..., 1, 1].view(B, Nn, 1, 1); cx = K[..., 0, 2].view(B, Nn, 1, 1); cy = K[..., 1, 2].view(B, Nn, 1, 1)
    pc = torch.stack([(u - cx) / fx * zz, (v - cy) / fy * zz, zz], -1)
    return torch.einsum("bnij,bnhwj->bnhwi", T[..., :3, :3].float(), pc.float()), zz


@torch.no_grad()
def pi3x_cam_height(z, K, T, dom):
    """camera height above the ground measured in the Pi3X points (Pi3X metres), no label needed: mode of -(point height relative to its own
    camera) over near points below the camera. -> [B] (nan where not measurable). clip scale = metric camera height / this."""
    rel, zz = _rays(z.float(), K.float(), T.float()); B = z.shape[0]; rmax = 4.0 if dom == "indoor" else 20.0; out = []
    hh = -rel[..., 2]; m = (hh > 0.3) & (rel[..., :2].norm(dim=-1) < rmax) & (zz > 0.1) & (hh < 4.0)
    for b in range(B):
        x = hh[b][m[b]]
        if x.numel() < 50: out.append(float("nan")); continue
        hist = torch.histc(x, bins=93, min=0.3, max=4.02); hs = F.conv1d(hist.view(1, 1, -1), torch.tensor([[[1.0, 2.0, 1.0]]], device=x.device), padding=1).view(-1)
        c = 0.3 + (hs.argmax().float() + 0.5) * 0.04; near = x[(x > 0.9 * c) & (x < 1.1 * c)]
        out.append(float(near.median()) if near.numel() >= 20 else float("nan"))
    return torch.tensor(out, device=z.device)


def scale_from_cam_height(z, K, T, dom, camh_m, lo=0.5, hi=2.5):
    """camh_m [B] metric camera height above the ground (training: dataset value; inference: ground head C, -median predicted near-ground height
    relative to the camera, averaged over the clip frames). -> scale [B] (1.0 where not measurable)"""
    s = camh_m.to(z.device).float() / pi3x_cam_height(z, K, T, dom); return torch.where(torch.isfinite(s), s, torch.ones_like(s)).clamp(lo, hi)


class BEVHead(nn.Module):
    def __init__(self, cin=2048, c=128, mode="given", ns=7, smin=0.7, smax=1.75, sub=2):
        super().__init__(); self.c = c; self.mode = "multi" if mode == "multi" else "given"; self.sub = sub
        self.register_buffer("scales", torch.exp(torch.linspace(math.log(smin), math.log(smax), ns)))
        self.proj = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, c)); self.geo = nn.Sequential(nn.Linear(4, c), nn.GELU(), nn.Linear(c, c))
        self.smlp = nn.Sequential(nn.Linear(2 * c, c), nn.GELU(), nn.Linear(c, ns)); nn.init.zeros_(self.smlp[-1].weight); nn.init.zeros_(self.smlp[-1].bias)
        self.demb = nn.Embedding(3, c); self.stem = nn.Conv2d(c + 2, c, 3, padding=1)
        self.e1 = nn.Sequential(Res(c), Res(c)); self.down = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1); self.e2 = nn.Sequential(Res(2 * c), Res(2 * c), Res(2 * c))
        self.down2 = nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1); self.e3 = nn.Sequential(Res(2 * c), Res(2 * c)); self.up2 = nn.ConvTranspose2d(2 * c, 2 * c, 2, stride=2)
        self.up = nn.ConvTranspose2d(2 * c, c, 2, stride=2); self.d1 = nn.Sequential(Res(c), Res(c))
        self.out = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, 6, 1)); self.out[-1].bias.data[:4].fill_(-3.0)

    def splat(self, f, o, rel, s, dom, good=None):
        g = GRIDS[dom]; H, W = grid_hw(dom); hs = HS[dom]; B, P, c = f.shape; p = o + s.view(B, 1, 1) * rel; rng = s.view(B, 1) * rel[..., :2].norm(dim=-1)
        ge = torch.stack([p[..., 2] / hs, torch.log1p(rng) - 2.0, (rel[..., 2] / rel[..., :2].norm(dim=-1).clamp(min=1e-3)).clamp(-3, 3), o[..., 2] / hs], -1)
        x = f + self.geo(ge)
        def cell(q):
            i = torch.floor((q[..., 0] - g["x0"]) / g["res"]).long(); j = torch.floor((q[..., 1] - g["y0"]) / g["res"]).long(); ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            return (torch.arange(B, device=q.device).view(B, 1) * H * W + i * W + j), ok
        gm = torch.ones(B, P, dtype=torch.bool, device=f.device) if good is None else good.reshape(B, P)          # one validity mask for hits and free space
        idx, ok = cell(p); ok = ok & gm; bev = torch.zeros(B * H * W, c, device=f.device, dtype=torch.float32); cnt = torch.zeros(B * H * W, device=f.device, dtype=torch.float32)
        bev.index_add_(0, idx[ok], x[ok].float()); cnt.index_add_(0, idx[ok], torch.ones(int(ok.sum()), device=f.device, dtype=torch.float32))
        bev = bev / cnt.clamp(min=1).unsqueeze(1); free = torch.zeros(B * H * W, device=f.device, dtype=torch.float32)
        for t in torch.linspace(0.08, 0.92, 12, device=f.device):
            ii, oo = cell(o + t * s.view(B, 1, 1) * rel); oo = oo & gm; free.index_add_(0, ii[oo], torch.ones(int(oo.sum()), device=f.device, dtype=torch.float32))
        rs = lambda a: a.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return rs(bev), rs(torch.log1p(cnt)), rs(torch.log1p(free))

    def forward(self, hid, z, K, T, dom, scale=None):
        B, Nn, h, w, _ = hid.shape; sb = self.sub; hs = HS[dom]
        f = self.proj(hid.float()); slog = self.smlp(torch.cat([f.mean((1, 2, 3)), f.amax((1, 2, 3))], -1))
        rel, zz = _rays(z.float(), K.float(), T.float(), sb); ff = f.repeat_interleave(sb, 2).repeat_interleave(sb, 3)
        o = T[..., :3, 3].float().view(B, Nn, 1, 1, 3).expand_as(rel); rel = rel.reshape(B, -1, 3)
        good = (torch.isfinite(zz) & (zz > 0.1)).reshape(B, -1, 1) & torch.isfinite(rel).all(-1, keepdim=True)          # finite AND positive depth
        rel = torch.where(good, rel, torch.full_like(rel, 1e6)); o = o.reshape(B, -1, 3); ff = ff.reshape(B, -1, self.c)
        if self.mode == "multi":
            wgt = slog.softmax(-1); acc = None
            for k in range(len(self.scales)):
                parts = [a * wgt[:, k].view(B, 1, 1, 1) for a in self.splat(ff, o, rel, self.scales[k].expand(B), dom, good)]; acc = parts if acc is None else [a + b for a, b in zip(acc, parts)]
            bev, lc, lf = acc; es = (wgt * self.scales).sum(-1)
        else:
            es = torch.ones(B, device=z.device) if scale is None else scale.to(z.device).float(); bev, lc, lf = self.splat(ff, o, rel, es, dom, good)
        x = self.stem(torch.cat([bev, lc, lf], 1)) + self.demb.weight[DOMS.index(dom)].view(1, -1, 1, 1)
        x1 = self.e1(x); x2 = self.e2(self.down(x1)); x3 = self.e3(self.down2(x2)); x2 = x2 + self.up2(x3); y = self.out(self.d1(x1 + self.up(x2)))
        zb = y[:, 4] * hs; return dict(raw=y, occ_logit=y[:, :3], bnd_logit=y[:, 3], zb=zb, h=torch.exp(y[:, 5].clamp(max=6)) * hs, scale_logit=slog, scale=es, dom=dom)


def bev_loss(out, lab, dom, w=LOSS_W, scale_target=None, aux_w=0.2):
    """-> (total, dict of parts). Only valid cells count; heights only on valid positive cells (top only where zt_ok).
    scale_target [B] (optional, mode multi): auxiliary cross-entropy of the scale logits to the nearest hypothesis (nan = skip)."""
    y = out["raw"]; hs = HS[dom]; valid = lab.get("valid_occ", lab["valid"]).unsqueeze(1).float(); tgt = lab["occ"].float(); lo = y[:, :3]          # occupancy terms may use the edge-ignore mask
    bce = F.binary_cross_entropy_with_logits(lo, tgt, pos_weight=torch.tensor(3.0, device=lo.device), reduction="none"); P = {}
    P["occ"] = (bce * valid).sum() / valid.sum().clamp(min=1) / 3
    p = lo.sigmoid() * valid; inter = (p * tgt).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + (tgt * valid).sum((0, 2, 3)); has = (tgt * valid).sum((0, 2, 3)) > 0
    P["dice"] = ((1 - (2 * inter + 1) / (den + 1)) * has).sum() / has.sum().clamp(min=1)
    v2 = lab["valid"].float(); bb = F.binary_cross_entropy_with_logits(y[:, 3], lab["bnd"].float(), pos_weight=torch.tensor(5.0, device=lo.device), reduction="none")
    P["bnd"] = (bb * v2).sum() / v2.sum().clamp(min=1)
    pos = (lab["occ"].any(1) & lab["valid"]).float(); P["zb"] = ((y[:, 4] - lab["zb"] / hs).abs() * pos).sum() / pos.sum().clamp(min=1)
    pt = pos * lab["zt_ok"].float(); lh = torch.log((lab["zt"] - lab["zb"]).clamp(min=0.05) / hs); P["h"] = ((y[:, 5] - lh).abs() * pt).sum() / pt.sum().clamp(min=1)
    total = sum(w[k] * P[k] for k in w)
    if scale_target is not None and "scale_logit" in out:
        ok = torch.isfinite(scale_target)
        if ok.any():
            sc = torch.exp(torch.linspace(math.log(0.7), math.log(1.75), out["scale_logit"].shape[1], device=lo.device))
            tk = (torch.log(scale_target.clamp(0.5, 2.5)).view(-1, 1) - torch.log(sc).view(1, -1)).abs().argmin(1); P["saux"] = F.cross_entropy(out["scale_logit"][ok], tk[ok]); total = total + aux_w * P["saux"]
    return total, P


@torch.no_grad()
def decode(out, dom, b=0, thr=0.5, min_cells=4, mask=None):
    """connected components per class (instance-boundary cells cut first, then given back) -> list of dict(cls, category, poly [k,2] common-frame xy
    in metres, z0, z1, cells). mask [H,W] bool (optional) restricts the cells (e.g. the neighbourhood of the cells seen by the clip)."""
    import cv2
    g = GRIDS[dom]; prob = torch.cat([out["occ_logit"][b].sigmoid(), out["bnd_logit"][b:b + 1].sigmoid()], 0).float().cpu().numpy(); zb = out["zb"][b].float().cpu().numpy(); hh = out["h"][b].float().cpu().numpy()
    if mask is not None: prob = prob * np.asarray(mask)[None]
    ents = []
    for c in range(3):
        on = prob[c] > thr; m = on & (prob[c] >= prob[:3].max(0) - 1e-6) & ~(prob[3] > 0.5); n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            mk = lab == k
            if mk.sum() < min_cells: continue
            mk2 = cv2.dilate(mk.astype(np.uint8), np.ones((3, 3), np.uint8)) & on.astype(np.uint8); cs, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cn = max(cs, key=cv2.contourArea)
            ap = cv2.approxPolyDP(cn, 1.0, True).reshape(-1, 2).astype(float)
            if len(ap) < 3: ap = cv2.boxPoints(cv2.minAreaRect(cn)).astype(float)
            xy = np.stack([g["x0"] + (ap[:, 1] + 0.5) * g["res"], g["y0"] + (ap[:, 0] + 0.5) * g["res"]], 1); z0 = float(np.median(zb[mk]))
            ents.append(dict(cls=c, category=SCLS[c], poly=xy, z0=z0, z1=z0 + float(np.median(hh[mk])), cells=int(mk.sum())))
    return ents


if __name__ == "__main__":      # self-test: python -B -m proxyverse_v2p.models.bev_head [head.pt]  (random inputs; with a checkpoint: weights load strictly)
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
    for mode in ("given", "multi"):
        hd = BEVHead(mode=mode).to(dev)
        if len(sys.argv) > 1 and mode == "given": print("load", hd.load_state_dict(torch.load(sys.argv[1], map_location="cpu")["head"], strict=True))
        for dom, (h, w) in (("ad", (21, 37)), ("outdoor", (21, 37)), ("indoor", (28, 37))):
            B, Nn = 2, 8; H, W = grid_hw(dom); hid = torch.randn(B, Nn, h, w, 2048, device=dev); z = torch.rand(B, Nn, h, w, device=dev) * 20 + 1
            K = torch.tensor([[400.0, 0, 259], [0, 400, 14 * h / 2], [0, 0, 1]], device=dev).expand(B, Nn, 3, 3); T = torch.eye(4, device=dev).repeat(B, Nn, 1, 1)
            T[..., :3, :3] = torch.tensor([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]], device=dev)       # camera (x right, y down, z fwd) -> common (x fwd, y left, z up)
            s = scale_from_cam_height(z, K, T, dom, torch.full((B,), 1.5)); out = hd(hid, z, K, T, dom, s)
            lab = dict(occ=torch.rand(B, 3, H, W, device=dev) > 0.97, valid=torch.rand(B, H, W, device=dev) > 0.4, bnd=torch.rand(B, H, W, device=dev) > 0.99, zb=torch.full((B, H, W), -1.5, device=dev),
                       zt=torch.full((B, H, W), 6.0, device=dev), zt_ok=torch.ones(B, H, W, dtype=torch.bool, device=dev))
            loss, parts = bev_loss(out, lab, dom, scale_target=torch.tensor([1.2, float("nan")], device=dev) if mode == "multi" else None); loss.backward()
            print(mode, dom, "out", tuple(out["occ_logit"].shape), "scale", [round(float(v), 2) for v in out["scale"]], "loss %.3f" % float(loss), {k: round(float(v), 3) for k, v in parts.items()}, "entities", len(decode(out, dom)), flush=True)
    print("SELFTEST_OK")
