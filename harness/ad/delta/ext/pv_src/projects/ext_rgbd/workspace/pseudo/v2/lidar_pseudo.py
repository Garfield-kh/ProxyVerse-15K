"""LiDAR route for dense depth pseudo labels (no COLMAP): dataset poses + metric LiDAR anchoring + LiDAR pixel check.
Per clip of up to CLIP consecutive frames (full frame rate):
  1. Mask2Former dynamic / sky masks; DA3-Giant, VGGT-Omega, Pi3X, MoGe-2 depths at the working resolution (long side 512)
  2. LiDAR -> sparse metric depth per frame (z-buffer + occlusion clean-up: drop points far behind their 5x5 neighbourhood)
  3. align every model to LiDAR: multi-view models one scale per frame (RANSAC, scale only), MoGe scale+shift per frame
  4. dense label = per-pixel median of aligned DA3 / VGGT-O / pi3 (metres); sky = 0
  5. confidence (uint8): 3 = static & >=2 of {VGGT-O, pi3, MoGe} within 5% & multi-view consistent (dataset poses, >=2 of
     +-a, +-2a frames within 3%) & not contradicted by LiDAR;  2 = models agree but only one of: dynamic object, or multi-view
     check failed;  1 = models disagree, or LiDAR contradicts the label by >5%;  0 = sky / no value.  strict mask = conf==3.
With HOLDOUT=1 half of the LiDAR pixels are hidden from steps 3/5 and used only to score the result (validation).
Writes OUT/<dataset>/<seq>/clip_XXX.npz (depth f16 m, conf u8, K, c2w, frame ids/timestamps) + clip_XXX.json (stats).
usage: lidar_pseudo.py DATASET WORKER_ID N_WORKERS [SEQ ...]"""
import json, os, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 6)))
from PIL import Image
from scipy.ndimage import minimum_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_models import Models, work_hw, rs, dev
from adapters import ADAPTERS

OUT = Path(os.environ.get('OUT', (os.environ["PV_EXT"] + '/ext_rgbd/data/pseudo_v2')))
CLIP = int(os.environ.get('CLIP', 40)); IMG_LONG = 768
TAU_M, TAU_G, TAU_L, INL = 0.05, 0.03, 0.05, 0.05
HOLDOUT = os.environ.get('HOLDOUT') == '1'
ALIGN = os.environ.get('ALIGN', 'frame')  # 'frame' (one scale per frame) or 'clip' (one scale per clip)


def ransac(pred, z, shift, iters=200, seed=0):
    rng = np.random.default_rng(seed); n = len(z)
    if n < 20:
        return None
    if n > 6000:  # hypotheses scored on a fixed random subset (dense anchors such as CA-1M laser depth have ~50k px/frame)
        k = rng.choice(n, 6000, replace=False); pred, z = pred[k], z[k]; n = 6000
    best, bi = None, -1
    for _ in range(iters):
        idx = rng.choice(n, 2 if shift else 1, replace=False)
        if shift:
            try:
                s, t = np.linalg.lstsq(np.stack([pred[idx], np.ones(2)], 1), z[idx], rcond=None)[0]
            except Exception:
                continue
        else:
            s, t = z[idx[0]] / max(pred[idx[0]], 1e-6), 0.
        if s <= 0:
            continue
        inl = np.abs(s * pred + t - z) / z <= INL
        if inl.sum() > bi:
            bi, best = inl.sum(), inl
    A = np.stack([pred[best], np.ones(best.sum())], 1) if shift else pred[best, None]
    sol = np.linalg.lstsq(A, z[best], rcond=None)[0]
    return float(sol[0]), (float(sol[1]) if shift else 0.), float(best.mean())


def lidar_depth(P, w2c, K, H, W):
    """world points -> (H,W) metric depth, nearest wins, then drop points >15% behind the 5x5 local minimum (see-through)"""
    pc = P @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]; ok = z > 0.5; pc, z = pc[ok], z[ok]
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]; v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H); u, v, z = u[inb].astype(int), v[inb].astype(int), z[inb]
    o = np.argsort(-z); g = np.zeros((H, W), np.float32); g[v[o], u[o]] = z[o]
    big = np.where(g > 0, g, 1e9); mn = minimum_filter(big, 5)
    g[(g > 0) & (g > 1.15 * mn)] = 0
    return g


def warp_check(D, K, w2c, nb):
    """count of neighbour frames (offsets nb) whose depth agrees within TAU_G after reprojection with the given poses"""
    N, H, W = D.shape
    Dt = torch.from_numpy(D).to(dev)
    v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
    pix = torch.stack([u + .5, v + .5, torch.ones_like(u)], -1).float().reshape(-1, 3)
    Kt = torch.from_numpy(K).float().to(dev); Ki = torch.inverse(Kt)
    W2C = torch.from_numpy(w2c).float().to(dev); C2W = torch.inverse(W2C)
    good = torch.zeros((N, H, W), device=dev)
    for i in range(N):
        d = Dt[i].reshape(-1); Xw = ((pix @ Ki.T) * d[:, None]) @ C2W[i, :3, :3].T + C2W[i, :3, 3]
        for o in nb:
            j = i + o
            if j < 0 or j >= N:
                continue
            Xj = Xw @ W2C[j, :3, :3].T + W2C[j, :3, 3]; zj = Xj[:, 2]
            uv = Xj @ Kt.T; uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
            inb = (zj > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (d > 0)
            g = torch.stack([uv[:, 0] / W * 2 - 1, uv[:, 1] / H * 2 - 1], -1).reshape(1, H, W, 2)
            dj = F.grid_sample(Dt[j][None, None], g, mode='nearest', align_corners=False).reshape(-1)
            good[i] += (inb & (dj > 0) & ((zj - dj).abs() / dj < TAU_G)).reshape(H, W).float()
    return good.cpu().numpy()


def metr(p, g):
    if len(g) < 50:
        return None
    q = np.maximum(p / g, g / p)
    return dict(absrel=float(np.mean(np.abs(p - g) / g)), d103=float(np.mean(q < 1.03)), d1=float(np.mean(q < 1.25)), n=int(len(g)))


def process(M, frames, fps, tmp):
    t0 = time.time()
    # images -> long side 768 jpgs in tmp (DA3 / VGGT-O loaders take paths); K scaled accordingly
    paths, ims, Ks = [], [], []
    for i, f in enumerate(frames):
        im = Image.fromarray(f['img']()) if callable(f['img']) else Image.open(f['img']).convert('RGB')
        s = IMG_LONG / max(im.size); im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
        p = f'{tmp}/{i:03d}.jpg'; im.save(p, quality=95); paths.append(p); ims.append(im)
        K = f['K'].astype(float).copy(); K[:2] *= s; Ks.append(K)
    hw = work_hw(*ims[0].size); H, W = hw; sw = W / ims[0].width
    Kw = Ks[0].copy(); Kw[:2] *= sw
    c2w = np.stack([f['c2w'] for f in frames]); w2c = np.linalg.inv(c2w)
    dyn, sky, _ = M.masks(ims, hw)
    pred = {}
    for name, fn, arg in [('da3', M.run_da3, paths), ('vo', M.run_vo, paths), ('pi3', M.run_pi3, ims), ('moge', M.run_moge, ims)]:
        d = fn(arg, hw)['depth'].astype(np.float32); d[~np.isfinite(d)] = 0; pred[name] = d
    t_models = time.time() - t0
    N = len(frames)
    Lz = np.stack([lidar_depth(f['pts'](), w2c[i], Kw, H, W) for i, f in enumerate(frames)])
    rng = np.random.default_rng(1)
    hold = (rng.random(Lz.shape) < 0.5) & (Lz > 0) if HOLDOUT else np.zeros(Lz.shape, bool)
    anchor = (Lz > 0) & ~hold
    static = ~(dyn | sky)
    # --- align to LiDAR
    al, fit = {}, {}
    for m, D in pred.items():
        A = np.zeros_like(D); sc = []
        if ALIGN == 'clip' and m != 'moge':
            mk = anchor & static & (D > 0); r = ransac(D[mk], Lz[mk], False)
            A = D * r[0] if r else A; sc = [r[0] if r else np.nan] * N
        else:
            for i in range(N):
                mk = anchor[i] & static[i] & (D[i] > 0)
                r = ransac(D[i][mk], Lz[i][mk], m == 'moge', seed=i)
                if r is None:
                    sc.append(np.nan); continue
                A[i] = np.maximum(r[0] * D[i] + r[1], 0); sc.append(r[0])
        sc = np.array(sc, float); al[m] = A
        fit[m] = dict(scale_cv=float(np.nanstd(sc) / np.nanmean(sc)) if np.isfinite(sc).any() else None)
    L = np.median(np.stack([al['da3'], al['vo'], al['pi3']]), 0)
    L[sky] = 0
    agree = np.zeros(L.shape, np.int8)
    for m in ('vo', 'pi3', 'moge'):
        agree += ((np.abs(al[m] - L) / np.maximum(L, 1e-6)) < TAU_M) & (al[m] > 0)
    a = max(1, round(fps * 0.25)); nb = [-2 * a, -a, a, 2 * a]
    mv = warp_check(L, Kw, w2c, nb)
    lerr = np.where(anchor & (L > 0), np.abs(L - Lz) / np.maximum(Lz, 1e-6), 0)
    lbad = anchor & (lerr > TAU_L)
    lbad = torch.from_numpy(lbad.astype(np.float32))[:, None]
    lbad = (F.max_pool2d(lbad, 3, 1, 1)[:, 0].numpy() > 0)  # a contradicted LiDAR pixel also taints its 3x3 neighbours
    ok_m = agree >= 2; ok_v = mv >= 2
    conf = np.ones(L.shape, np.uint8)
    conf[ok_m & ~sky] = 2                              # models agree (dynamic object, or multi-view check failed)
    conf[ok_m & static & ok_v] = 3
    conf[lbad] = 1
    conf[sky | (L <= 0)] = 0
    st = dict(n=N, hw=[H, W], t_models=round(t_models, 1), fit=fit, nb=nb,
              frac={k: float((conf == k).mean()) for k in range(4)}, static_frac=float(static.mean()),
              lidar_px=int((Lz > 0).sum()), lidar_err_conf3=metr(L[anchor & (conf == 3)], Lz[anchor & (conf == 3)]))
    if HOLDOUT:  # score on hidden LiDAR pixels only
        ev = {}
        for nm, m in dict(conf3=conf == 3, conf2=conf == 2, conf1=conf == 1, conf23=conf >= 2, all=conf >= 1,
                          dyn=(conf >= 1) & dyn, da3=None, vo=None, pi3=None, moge=None).items():
            if m is None:
                k = hold & (al[nm] > 0); ev[nm] = metr(al[nm][k], Lz[k])
            else:
                k = hold & m & (L > 0); ev[nm] = metr(L[k], Lz[k])
                if ev[nm]: ev[nm]['cov'] = float(k.sum() / max(1, (hold & ~sky).sum()))
        st['holdout'] = ev
    st['t_total'] = round(time.time() - t0, 1)
    if os.environ.get('SAVE_ARRAYS', '1') == '1':  # keep per-model aligned depths + masks + LiDAR so label rules can be re-derived on CPU
        extra = {f'raw_{m}': pred[m].astype(np.float16) for m in pred} | {f'al_{m}': al[m].astype(np.float16) for m in al}
        extra.update(dyn=dyn, sky=sky, lidar=Lz.astype(np.float16), hold=hold, w2c=w2c)
        return dict(depth=L.astype(np.float16), conf=conf, K=Kw, c2w=c2w, t=np.array([f['t'] for f in frames]), **extra), st
    return dict(depth=L.astype(np.float16), conf=conf, K=Kw, c2w=c2w, t=np.array([f['t'] for f in frames])), st


def main():
    ds, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    A = ADAPTERS[ds](); seqs = sys.argv[4:] or A.seqs()
    # QUEUE=1 (default): every worker walks the whole list and claims a sequence with an O_EXCL lock file,
    # so workers on several nodes can share a dataset; a dir without LOCK was started by an old-style worker -> skip.
    queue = os.environ.get('QUEUE', '1') == '1'
    if not queue:
        seqs = [s for i, s in enumerate(seqs) if i % nw == wid]
    if os.environ.get('ORDER') == 'rev':
        seqs = seqs[::-1]
    M = Models()
    for s in seqs:
        od = OUT / ds / s
        if (od / 'DONE').exists():
            continue
        if queue:
            if od.exists() and not (od / 'LOCK').exists():
                continue
            od.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(od / 'LOCK', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f'{os.uname().nodename} {wid} {os.getpid()}'.encode()); os.close(fd)
            except FileExistsError:
                continue
        od.mkdir(parents=True, exist_ok=True)
        try:
            fr = A.frames(s)
        except Exception:
            print(s, 'ADAPTER FAILED', traceback.format_exc()[-400:], flush=True); continue
        # clips: consecutive frames, split where the image size changes (e.g. iPad rotated), at most CLIP frames each
        runs, cur = [], []
        for k, f in enumerate(fr):
            if cur and f.get('size') != fr[cur[-1]].get('size'):
                runs.append(cur); cur = []
            cur.append(k)
        runs.append(cur)
        spans = [r[i:i + CLIP] for r in runs if r for i in range(0, len(r), CLIP)]
        nclip = len(spans)
        for c, span in enumerate(spans):
            out = od / f'clip_{c:03d}.npz'
            if out.exists():
                continue
            chunk = [fr[k] for k in span]
            if len(chunk) < 8:  # tiny tail: merge into the previous clip is not possible after the fact -> skip, recorded
                json.dump(dict(skipped=len(chunk)), open(od / f'clip_{c:03d}.json', 'w')); continue
            try:
                with tempfile.TemporaryDirectory(dir=os.environ.get('PV_LOCAL_DIR') or '/dev/shm') as tmp:
                    arr, st = process(M, chunk, A.fps, tmp)
                st['frame_index'] = [span[0], span[-1] + 1]
                np.savez_compressed(str(out) + '.tmp.npz', **arr); os.replace(str(out) + '.tmp.npz', out)
                json.dump(st, open(od / f'clip_{c:03d}.json', 'w'))
                h = st.get('holdout', {})
                print(s, c, 'ok', st['t_total'], 's', 'conf3 %.2f' % st['frac'][3],
                      'hold conf3', h.get('conf3') and round(h['conf3']['absrel'], 4), 'all', h.get('all') and round(h['all']['absrel'], 4), flush=True)
            except Exception:
                print(s, c, 'FAILED', traceback.format_exc()[-800:], flush=True)
            torch.cuda.empty_cache()
        (od / 'DONE').write_text(str(nclip))


if __name__ == '__main__':
    main()
