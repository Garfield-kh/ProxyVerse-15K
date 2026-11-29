"""Shared per-frame / camera helpers for the proxy-to-video metrics.

Pi3X (feed-forward camera + depth estimator) is used to estimate camera poses and depth of a video. Set
  PI3_REPO  path of a checkout of the Pi3 repository (provides pi3.models.pi3x)
  PI3_CKPT  path of the Pi3X checkpoint directory (loaded with Pi3X.from_pretrained)
and call init() once before run_pi3().
"""
import os, sys, numpy as np, torch, cv2

pi3 = None
dev = None


def init(device="cuda"):
    global pi3, dev
    repo, ck = os.environ.get("PI3_REPO", ""), os.environ.get("PI3_CKPT", "")
    assert repo and ck, "set PI3_REPO (Pi3 repository checkout) and PI3_CKPT (Pi3X checkpoint directory)"
    sys.path.insert(0, repo)
    from pi3.models.pi3x import Pi3X
    dev = torch.device(device)
    pi3 = Pi3X.from_pretrained(ck).to(dev).eval()
    return pi3


def read(path):
    import decord
    vr = decord.VideoReader(path); return vr.get_batch(list(range(len(vr)))).asnumpy()


@torch.no_grad()
def run_pi3(frames):
    """frames uint8 [N,H,W,3] -> (camera-to-world poses [N,4,4], per-frame depth [N,h,w]); input resized to ~255k pixels, multiple of 14."""
    H, W = frames.shape[1:3]; s = (255000 / (W * H)) ** .5
    w14, h14 = round(W * s / 14) * 14, round(H * s / 14) * 14
    x = torch.stack([torch.from_numpy(cv2.resize(f, (w14, h14), interpolation=cv2.INTER_AREA)).permute(2, 0, 1) for f in frames]).float().div(255).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = pi3(x[None])
    d = o["local_points"][0, ..., 2].float().cpu().numpy()
    return o["camera_poses"][0].float().cpu().numpy(), d


def umeyama(src, dst):
    """Sim(3) alignment src -> dst: returns scale c, rotation R, translation t."""
    mu_s, mu_d = src.mean(0), dst.mean(0); s0, d0 = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; var = (s0 ** 2).sum() / len(src)
    c = (S * np.diag(D)).sum() / max(var, 1e-12); t = mu_d - c * R @ mu_s
    return c, R, t


def absrel(d, g):
    """Mean over frames of the AbsRel between depth d and reference g after per-frame median scale alignment."""
    v = []
    for a, b in zip(d, g):
        m = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
        if m.sum() < 100: continue
        s = np.median(b[m]) / np.median(a[m]); v.append(np.mean(np.abs(a[m] * s - b[m]) / b[m]))
    return float(np.mean(v)) if v else float("nan")


def psnr(a, b): return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2), 1e-6)))


def ssim(a, b):
    """SSIM on the grey image, 11x11 Gaussian window, sigma 1.5."""
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64); b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225; k = (11, 11); s = 1.5
    ma, mb = cv2.GaussianBlur(a, k, s), cv2.GaussianBlur(b, k, s)
    va = cv2.GaussianBlur(a * a, k, s) - ma ** 2; vb = cv2.GaussianBlur(b * b, k, s) - mb ** 2; cov = cv2.GaussianBlur(a * b, k, s) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())


K = np.ones((5, 5), np.uint8)
def edge_f1(x, y):
    """F1 of Canny(60,120) edges with a 2-pixel tolerance (5x5 dilation)."""
    ex = cv2.Canny(cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY), 60, 120) > 0
    ey = cv2.Canny(cv2.cvtColor(np.ascontiguousarray(y), cv2.COLOR_RGB2GRAY), 60, 120) > 0
    if ex.sum() == 0 or ey.sum() == 0: return float(ex.sum() == ey.sum())
    p = (ex & (cv2.dilate(ey.astype(np.uint8), K) > 0)).sum() / ex.sum(); r = (ey & (cv2.dilate(ex.astype(np.uint8), K) > 0)).sum() / ey.sum()
    return float(2 * p * r / max(p + r, 1e-9))
