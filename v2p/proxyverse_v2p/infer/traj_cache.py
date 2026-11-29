#!/usr/bin/env python3
"""Clip cache for the trajectory head, full-scale version of proxyverse_v2p/infer/traj_cache_base.py (dense_forward / peaks are imported
from it unchanged; same tensors, same file layout). Changes:
  * two SEPARATE entries:
      --labels <label dir> --split train|val_holdout : training / validation cache. Every segment must have exactly that split (assert);
                        the split is stored per segment (meta.npz 'split') and in cache_cfg.json; label rows are stored in meta.npz 'gt'.
      --items <tsv> [--allow_test 1]                 : LABEL-FREE cache (dense.ImgSeg: images + calibration + poses of cameras.json
                        only; never opens a label / scene / gold file). meta.npz has an empty 'gt' and labelfree = 1. This is the only
                        entry a test segment may use.
  * heat.npy is not written unless --heat 1 (nothing reads it; 18 % of the cache size).
  * mem.npy / z.npy are written to temporary names and renamed; meta.npz stays the last file (= the "segment done" mark).
  * --shard i/n for parallel building (cache_cfg.json must be identical across shards); per shard status file with DONE / FAILED.
usage: CUDA_VISIBLE_DEVICES=g python -B infer/traj_cache.py --labels <dir> --split train --ckpt <dense head> --out <cache dir> --stride 6 --shard i/n
"""
import argparse, csv, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import proxyverse_v2p.infer.traj_cache_base as CB
C = CB.C; R = CB.R                                # default module = dense; --percep r26 switches to proxyverse_v2p/models/dense.py (same Head)
import torch.nn.functional as F


def peaks28(heat, reg, K, k):
    """= traj_cache_r21b.peaks with the class tables / size clip of the selected percep module"""
    BN, Cn, gh, gw = heat.shape; STRIDE = C.STRIDE; sc_ = float(getattr(C, "SIZE_CLIP", 2))
    p = torch.sigmoid(heat.float()); p = p * (p == F.max_pool2d(p, 3, 1, 1))
    sc, idx = p.reshape(BN, Cn, -1).topk(k, dim=2)
    r = reg.float().reshape(BN, Cn, 8, gh * gw).gather(3, idx[:, :, None, :].expand(-1, -1, 8, -1)).permute(0, 1, 3, 2)
    j = idx // gw; i = idx % gw
    vis = torch.tensor(C.VIS, device=heat.device)[None, :, None]
    r = torch.cat([torch.where(vis[..., None], torch.sinh(r[..., :2].clamp(-8, 8)), r[..., :2]), r[..., 2:]], -1)
    u = (i + 0.5 + r[..., 0]) * STRIDE; v = (j + 0.5 + r[..., 1]) * STRIDE; zc = torch.exp(r[..., 2].clamp(-1, 6))
    x = (u - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * zc; y = (v - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * zc
    mean = torch.tensor(C.MEAN_LWH, device=heat.device)[None, :, None, :]
    lwh = torch.exp(r[..., 3:6].clamp(-sc_, sc_)) * mean
    th = 0.5 * torch.atan2(r[..., 6], r[..., 7]) + torch.atan2(x, zc)
    return torch.cat([sc[..., None], x[..., None], y[..., None], zc[..., None], lwh, th[..., None], idx[..., None].float()], -1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=""); ap.add_argument("--split", default=""); ap.add_argument("--items", default=""); ap.add_argument("--allow_test", type=int, default=0)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--N", type=int, default=8); ap.add_argument("--gap", type=int, default=3); ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--pi_n", type=int, default=8); ap.add_argument("--k", type=int, default=32); ap.add_argument("--B", type=int, default=4); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--keys", default=""); ap.add_argument("--keys_file", default=""); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--max_segs", type=int, default=0)
    ap.add_argument("--heat", type=int, default=0); ap.add_argument("--percep", default="r26", choices=["r23", "r26"]); ap.add_argument("--cls_cfg", default="")
    a = ap.parse_args()
    global C
    if a.percep == "r26":
        import proxyverse_v2p.models.dense as percep_r26; C = percep_r26
        assert os.path.basename(a.ckpt).startswith("head_step"), "only immutable numbered dense checkpoints (ckpt/head_step<N>.pt)"
    assert bool(a.labels) != bool(a.items), "give exactly one of --labels (with --split) / --items"
    import proxyverse_v2p.models.backbone as PF
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if "cfg" in ck: C.set_classes(ck["cfg"])
    if a.cls_cfg:                                   # the class table given on the command line must be the one the dense head was trained with
        cc = json.load(open(a.cls_cfg)); assert list(cc["cls"]) == list(C.CLS), ("--cls_cfg differs from the class table inside the dense checkpoint", cc["cls"], C.CLS)
        assert np.allclose(np.asarray(cc["mean_lwh"], float), np.asarray(C.MEAN_LWH, float), atol=1e-3), "--cls_cfg mean sizes differ from the dense checkpoint"
    if a.labels:
        assert a.split in ("train", "val_holdout", "test_holdout"), "--labels needs --split train | val_holdout | test_holdout"
        segs = [s for d in a.labels.split(",") for s in C.load_segs(d)]          # one or several label roots (e.g. driving, outdoor, indoor)
        assert segs, ("no label files", a.labels); assert len(set(s.key for s in segs)) == len(segs), "duplicate segment keys across the label roots"
        bad = [s.key for s in segs if s.split != a.split]
        assert not bad, ("label dir holds segments of another split", len(bad), bad[:5])
        fps_of = lambda s: float(json.load(open(s.npz[:-4] + ".json"))["fps"])
    else:
        rows = list(csv.DictReader(open(a.items), delimiter="\t")); assert len(set(r["key"] for r in rows)) == len(rows), "duplicate keys in the items table"
        segs = [C.ImgSeg(r, bool(a.allow_test)) for r in rows]; fps = {r["key"]: float(r["fps"]) for r in rows}; fps_of = lambda s: fps[s.key]
        miss = {s.key: len(s.missing) for s in segs if s.missing}
        if miss: print("MISSING_FRAMES (calibrated but no image):", miss, flush=True)
    ks = set(a.keys.split(",")) if a.keys else (set(l.strip() for l in open(a.keys_file) if l.strip()) if a.keys_file else None)
    if ks is not None: segs = [s for s in segs if s.key in ks]
    if a.max_segs: segs = segs[:a.max_segs]
    si, sn = map(int, a.shard.split("/")); segs = segs[si::sn]
    os.makedirs(a.out, exist_ok=True)
    cfgp = os.path.join(a.out, "cache_cfg.json")
    cfg = dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha1=C.sha1_file(a.ckpt), N=a.N, gap=a.gap, pi_n=a.pi_n, k=a.k, cls=C.CLS, word=C.WORD, mean_lwh=np.asarray(C.MEAN_LWH, float).round(4).tolist(),
               vis=[bool(v) for v in C.VIS], labels=",".join(os.path.abspath(d) for d in a.labels.split(",")) if a.labels else "", items=os.path.abspath(a.items) if a.items else "",
               split=a.split if a.labels else "labelfree", labelfree=not a.labels, stride=a.stride, fmt="traj_cache_r28", percep=a.percep, size_clip=float(getattr(C, "SIZE_CLIP", 2)))
    assert len(cfg["cls"]) == len(cfg["word"]) == len(cfg["mean_lwh"]) == len(cfg["vis"])
    if os.path.isfile(cfgp): assert json.load(open(cfgp)) == cfg, "cache dir written with another config"
    else:
        tmp = cfgp + f".tmp{os.getpid()}"; json.dump(cfg, open(tmp, "w"), indent=1)
        try: os.link(tmp, cfgp)                    # first shard wins; never replaces an existing file
        except FileExistsError: pass
        os.unlink(tmp); assert json.load(open(cfgp)) == cfg, "cache dir written with another config"
    bb = PF.load_pi3x(); head = C.Head(len(C.CLS), gscale=bool(ck.get("args", {}).get("gscale", 0))).cuda(); C.load_head(head, ck["head"]); head.eval()
    pool = ThreadPoolExecutor(a.threads); t0 = time.time(); ncl = 0; nseg = 0; N = a.N; span = (N - 1) * a.gap
    for s in segs:
        od = os.path.join(a.out, s.key)
        if os.path.isfile(os.path.join(od, "meta.npz")): continue
        if s.nf <= span: print("SKIP short", s.key, s.nf, flush=True); continue
        assert all(c is not None for c in s.c2w), ("segment without poses", s.key)
        Hin, Win = C.in_hw(s.Wm, s.Hm)
        starts = list(range(0, s.nf - span, a.stride))
        if starts[-1] != s.nf - 1 - span: starts.append(s.nf - 1 - span)
        ims = list(pool.map(lambda i: np.ascontiguousarray(s.img(i, Hin, Win)), range(s.nf)))
        ims = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).cuda()
        Kall = torch.from_numpy(np.stack([s.Kin(i, Hin, Win) for i in range(s.nf)])).float().cuda()
        mem_l, z_l, heat_l, pk_l = [], [], [], []
        for b0 in range(0, len(starts), a.B):
            st = starts[b0:b0 + a.B]; idx = torch.tensor([[t + n * a.gap for n in range(N)] for t in st]).cuda()
            B = len(st); im = ims[idx.reshape(-1)].float().div(255); K = Kall[idx.reshape(-1)]
            pn = a.pi_n; nb = B * N // pn
            hid, z = PF.feats(bb, im.reshape(nb, pn, *im.shape[1:]), K.reshape(nb, pn, 3, 3))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                heat, reg, mem = CB.dense_forward(head, hid.reshape(B * N, *hid.shape[2:]), z.reshape(B * N, *z.shape[2:]), K)
            pk = peaks28(heat, reg, K, a.k)
            mem_l.append(mem.float().reshape(B, N, *mem.shape[1:]).half().cpu()); z_l.append(z.reshape(B, N, *z.shape[2:]).half().cpu())
            if a.heat: heat_l.append(heat.float().reshape(B, N, *heat.shape[1:]).half().cpu())
            pk_l.append(pk.reshape(B, N, *pk.shape[1:]).cpu())
        fidx = np.array([[t + n * a.gap for n in range(N)] for t in starts])
        gt = []
        if a.labels:
            for ci, row in enumerate(fidx):
                for n, i in enumerate(row):
                    for b in s.by[i]:
                        L, Wd, H, th = R.box_to_param(b[3:6], b[6:9], b[9:18].reshape(3, 3), s.c2w[i])
                        gt.append([ci, n, b[1], b[2], b[3], b[4], b[5], L, Wd, H, th, b[23], b[18], b[19], b[20], b[21], i])
        os.makedirs(od, exist_ok=True)

        def put(name, arr):
            tmp = os.path.join(od, name + f".tmp{os.getpid()}.npy"); np.save(tmp, arr); os.replace(tmp, os.path.join(od, name + ".npy"))
        put("mem", torch.cat(mem_l).numpy()); put("z", torch.cat(z_l).numpy())
        if a.heat: put("heat", torch.cat(heat_l).numpy())
        tmp = os.path.join(od, f"meta.tmp{os.getpid()}.npz")
        np.savez(tmp, starts=np.array(starts), fidx=fidx, K=Kall.cpu().numpy()[fidx], c2w=np.asarray(s.c2w, np.float64)[fidx], pk=torch.cat(pk_l).numpy(),
                 gt=np.array(gt, np.float64).reshape(-1, 17), fps=fps_of(s), hw=np.array([Hin, Win]),
                 frames=np.asarray(s.frames), wh=np.array([s.Wm, s.Hm]), split=np.array(s.split), labelfree=np.array(int(not a.labels)))
        os.replace(tmp, os.path.join(od, "meta.npz"))
        ncl += len(starts); nseg += 1; s.drop(); del ims
        print(s.key, "clips", len(starts), "gt rows", len(gt), f"{time.time() - t0:.0f}s", flush=True)
    print("CACHE_DONE segs", len(segs), "new", nseg, "clips", ncl, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
