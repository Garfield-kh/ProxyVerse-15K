#!/usr/bin/env python3
"""Clip cache for the 15-class dense head (proxyverse_v2p/models/dense.py: static classes, anchor inside the
image, asinh centre offsets, label reason 6 = partly in frame). cache_cfg.json also stores word / mean_lwh / vis.
Clip cache for the clip-level object trajectory query head.
Frozen Pi3X + frozen dense head (percep_r19c.Head) are run ONCE per clip of N frames (gap g); what the trajectory head needs is stored:
  <out>/<key>/mem.npy   [nc,N,256,h,w] float16   stride-14 features of the frozen dense head (after its b1 block)
  <out>/<key>/z.npy     [nc,N,h,w]     float16   Pi3X metric depth (camera Z) per patch
  <out>/<key>/heat.npy  [nc,N,C,2h,2w] float16   dense heat-map logits (stride 7)
  <out>/<key>/meta.npz  starts [nc], fidx [nc,N] (row index into the segment), K [nc,N,3,3] (network input pixels), c2w [nc,N,4,4],
                        pk [nc,N,C,k,9] = per class top-k peaks: score, centre cam xyz, L, W, H, theta (about camera y), cell index
                        gt [M,17] = clip, n, class, reason, centre cam xyz, L, W, H, theta, object id, 2D box (model pixels), frame row
                        fps, hw (Hin, Win), key
Labels come from label dirs of split train / val_holdout only (percep_r19c.Seg asserts it). Never a test entry.
usage: CUDA_VISIBLE_DEVICES=g python -B -m proxyverse_v2p.infer.traj_cache_base --labels <dir> --ckpt <dense head> --out <cache dir> [--stride 8] [--shard i/n]
"""
import argparse, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
import proxyverse_v2p.models.dense as C
import proxyverse_v2p.models.dense_base as R
STRIDE = C.STRIDE


def dense_forward(head, hid, z, K):
    """= percep_r19c.Head.forward, also returning the stride-14 feature map"""
    BN, h, w, _ = hid.shape
    x = head.proj(hid).permute(0, 3, 1, 2)
    g1, _ = R.Head.geo_in(z, K, h, w, 14.0); g1 = g1.clone(); g1[:, 0] = (g1[:, 0] - 2.5) / 1.5
    mem = head.b1(x + head.geo(g1))
    x = head.up(mem)
    g2, lz = R.Head.geo_in(z, K, 2 * h, 2 * w, 7.0); g2n = g2.clone(); g2n[:, 0] = (g2n[:, 0] - 2.5) / 1.5
    x = head.b2(x + head.geo2(g2n))
    heat = head.heat(x); reg = head.reg(x).reshape(BN, head.ncls, 8, 2 * h, 2 * w)
    reg = torch.cat([reg[:, :, :2], reg[:, :, 2:3] + lz[:, None], reg[:, :, 3:]], 2)
    return heat, reg, mem


def peaks(heat, reg, K, k):
    """per class top-k peaks -> [BN,C,k,9] score, x, y, z (camera), L, W, H, theta, cell index"""
    BN, Cn, gh, gw = heat.shape
    p = torch.sigmoid(heat.float()); p = p * (p == F.max_pool2d(p, 3, 1, 1))
    sc, idx = p.reshape(BN, Cn, -1).topk(k, dim=2)
    r = reg.float().reshape(BN, Cn, 8, gh * gw).gather(3, idx[:, :, None, :].expand(-1, -1, 8, -1)).permute(0, 1, 3, 2)   # [BN,C,k,8]
    j = idx // gw; i = idx % gw
    vis = torch.tensor(C.VIS, device=heat.device)[None, :, None]
    r = torch.cat([torch.where(vis[..., None], torch.sinh(r[..., :2].clamp(-8, 8)), r[..., :2]), r[..., 2:]], -1)      # asinh offsets of the static classes
    u = (i + 0.5 + r[..., 0]) * STRIDE; v = (j + 0.5 + r[..., 1]) * STRIDE; zc = torch.exp(r[..., 2].clamp(-1, 6))
    x = (u - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * zc; y = (v - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * zc
    mean = torch.tensor(C.MEAN_LWH, device=heat.device)[None, :, None, :]
    lwh = torch.exp(r[..., 3:6].clamp(-2, 2)) * mean
    th = 0.5 * torch.atan2(r[..., 6], r[..., 7]) + torch.atan2(x, zc)
    return torch.cat([sc[..., None], x[..., None], y[..., None], zc[..., None], lwh, th[..., None], idx[..., None].float()], -1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--N", type=int, default=8); ap.add_argument("--gap", type=int, default=3); ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--pi_n", type=int, default=8, help="frames per Pi3X forward (8 = whole clip; 4 = two halves)")
    ap.add_argument("--k", type=int, default=32); ap.add_argument("--B", type=int, default=4); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--keys", default=""); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--max_segs", type=int, default=0)
    a = ap.parse_args()
    import proxyverse_v2p.models.backbone as PF
    ck = torch.load(a.ckpt, map_location="cpu")
    if "cfg" in ck: C.set_classes(ck["cfg"])
    segs = C.load_segs(a.labels); assert all(s.split in ("train", "val_holdout") for s in segs)
    if a.keys: ks = set(a.keys.split(",")); segs = [s for s in segs if s.key in ks]
    if a.max_segs: segs = segs[:a.max_segs]
    si, sn = map(int, a.shard.split("/")); segs = segs[si::sn]
    os.makedirs(a.out, exist_ok=True)
    cfgp = os.path.join(a.out, "cache_cfg.json")
    cfg = dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha1=C.sha1_file(a.ckpt), N=a.N, gap=a.gap, pi_n=a.pi_n, k=a.k, cls=C.CLS, word=C.WORD, mean_lwh=np.asarray(C.MEAN_LWH, float).round(4).tolist(), vis=[bool(v) for v in C.VIS], labels=os.path.abspath(a.labels), stride=a.stride)
    if os.path.isfile(cfgp): assert json.load(open(cfgp)) == cfg, "cache dir written with another config"
    else:
        tmp = cfgp + f".tmp{os.getpid()}"; json.dump(cfg, open(tmp, "w"), indent=1); os.replace(tmp, cfgp)
    bb = PF.load_pi3x(); head = C.Head(len(C.CLS), gscale=bool(ck.get("args", {}).get("gscale", 0))).cuda(); C.load_head(head, ck["head"]); head.eval()
    pool = ThreadPoolExecutor(a.threads); t0 = time.time(); ncl = 0; N = a.N; span = (N - 1) * a.gap
    for s in segs:
        od = os.path.join(a.out, s.key)
        if os.path.isfile(os.path.join(od, "meta.npz")): continue
        if s.nf <= span: print("SKIP short", s.key, s.nf, flush=True); continue
        Hin, Win = C.in_hw(s.Wm, s.Hm)
        starts = list(range(0, s.nf - span, a.stride))
        if starts[-1] != s.nf - 1 - span: starts.append(s.nf - 1 - span)
        ims = list(pool.map(lambda i: np.ascontiguousarray(s.img(i, Hin, Win)), range(s.nf)))
        ims = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).cuda()                # uint8 [nf,3,H,W]
        Kall = torch.from_numpy(np.stack([s.Kin(i, Hin, Win) for i in range(s.nf)])).float().cuda()
        mem_l, z_l, heat_l, pk_l = [], [], [], []
        for b0 in range(0, len(starts), a.B):
            st = starts[b0:b0 + a.B]; idx = torch.tensor([[t + n * a.gap for n in range(N)] for t in st]).cuda()
            B = len(st); im = ims[idx.reshape(-1)].float().div(255); K = Kall[idx.reshape(-1)]
            pn = a.pi_n; nb = B * N // pn
            hid, z = PF.feats(bb, im.reshape(nb, pn, *im.shape[1:]), K.reshape(nb, pn, 3, 3))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                heat, reg, mem = dense_forward(head, hid.reshape(B * N, *hid.shape[2:]), z.reshape(B * N, *z.shape[2:]), K)
            pk = peaks(heat, reg, K, a.k)
            mem_l.append(mem.float().reshape(B, N, *mem.shape[1:]).half().cpu()); z_l.append(z.reshape(B, N, *z.shape[2:]).half().cpu())
            heat_l.append(heat.float().reshape(B, N, *heat.shape[1:]).half().cpu()); pk_l.append(pk.reshape(B, N, *pk.shape[1:]).cpu())
        fidx = np.array([[t + n * a.gap for n in range(N)] for t in starts])
        gt = []
        for ci, row in enumerate(fidx):
            for n, i in enumerate(row):
                for b in s.by[i]:
                    L, Wd, H, th = R.box_to_param(b[3:6], b[6:9], b[9:18].reshape(3, 3), s.c2w[i])
                    gt.append([ci, n, b[1], b[2], b[3], b[4], b[5], L, Wd, H, th, b[23], b[18], b[19], b[20], b[21], i])
        os.makedirs(od, exist_ok=True)
        np.save(os.path.join(od, "mem.npy"), torch.cat(mem_l).numpy()); np.save(os.path.join(od, "z.npy"), torch.cat(z_l).numpy())
        np.save(os.path.join(od, "heat.npy"), torch.cat(heat_l).numpy())
        tmp = os.path.join(od, "meta.tmp.npz")
        np.savez(tmp, starts=np.array(starts), fidx=fidx, K=Kall.cpu().numpy()[fidx], c2w=np.asarray(s.c2w)[fidx], pk=torch.cat(pk_l).numpy(),
                 gt=np.array(gt, np.float64).reshape(-1, 17), fps=float(json.load(open(s.npz[:-4] + ".json"))["fps"]), hw=np.array([Hin, Win]),
                 frames=np.asarray(s.frames), wh=np.array([s.Wm, s.Hm]))
        os.replace(tmp, os.path.join(od, "meta.npz"))
        ncl += len(starts); s.drop(); del ims
        print(s.key, "clips", len(starts), "gt rows", len(gt), f"{time.time() - t0:.0f}s", flush=True)
    print("CACHE_DONE segs", len(segs), "clips", ncl, flush=True)


if __name__ == "__main__":
    main()
