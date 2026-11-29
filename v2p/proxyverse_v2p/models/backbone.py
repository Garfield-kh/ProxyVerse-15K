#!/usr/bin/env python3
"""Frozen Pi3X wrapper: clip of N frames (+ calibrated intrinsics) -> per-frame patch features and
Pi3X's own metric depth. No training of Pi3X. Used by the train / infer scripts of v2p.
  feats(imgs[B,N,3,H,W] in 0..1, K[B,N,3,3] in pixels of the H x W input) ->
     hid   [B,N,h,w,2048]  decoder tokens (last two decoder layers concatenated, register tokens removed)
     zmap  [B,N,h,w]       Pi3X metric depth (local_points z * metric), averaged (median) per 14x14 patch
"""
import os, sys, torch, torch.nn.functional as F
sys.dont_write_bytecode = True

def _find_weight(env, rel):
    """Value of the environment variable `env` if set; otherwise <weights dir>/<rel>, where the weights dir is tried in
    this order: $PV_WEIGHTS, $PV_ROOT/weights, <repository root>/weights (repository root located from this file:
    <repository root>/v2p/proxyverse_v2p/models/backbone.py). Returns None if nothing is found (load_pi3x then raises)."""
    v = os.environ.get(env)
    if v: return v
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    cands = [os.environ.get("PV_WEIGHTS"),
             os.path.join(os.environ["PV_ROOT"], "weights") if os.environ.get("PV_ROOT") else None,
             os.path.join(root, "weights")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, rel)): return os.path.join(c, rel)
    return None


PI3 = _find_weight("PI3_ROOT", "Pi3_code")                          # Pi3 code checkout (contains the package "pi3"); weights/Pi3_code.tar unpacked
CKPT = _find_weight("PI3X_CKPT", os.path.join("Pi3X", "model.safetensors"))   # Pi3X weights; weights/Pi3X.tar unpacked
if PI3 and PI3 not in sys.path: sys.path.insert(0, PI3)


def load_pi3x(device="cuda"):
    if not PI3 or not CKPT:
        raise RuntimeError(
            "Pi3 code / Pi3X weights not found. Unpack weights/Pi3_code.tar and weights/Pi3X.tar, then set "
            "PI3_ROOT=<unpack dir>/Pi3_code and PI3X_CKPT=<unpack dir>/Pi3X/model.safetensors "
            "(or set PV_WEIGHTS=<unpack dir>, or PV_ROOT=<data root> if unpacked into <data root>/weights). "
            "Currently PI3_ROOT -> %r, PI3X_CKPT -> %r." % (PI3, CKPT))
    from pi3.models.pi3x import Pi3X
    from safetensors.torch import load_file
    m = Pi3X(use_multimodal=True)
    sd = load_file(CKPT)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print("pi3x load: missing", len(missing), "unexpected", len(unexpected), flush=True)
    assert not missing, missing[:5]
    m = m.to(device).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


@torch.no_grad()
def feats(m, imgs, K, amp_dtype=torch.bfloat16, want_z=True):
    B, N, _, H, W = imgs.shape
    ph, pw = H // 14, W // 14
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        x = (imgs - m.image_mean) / m.image_std
        hidden, poses_, use_depth_mask, use_pose_mask, norm_factor = m.encode(x, with_prior=True, intrinsics=K)
        hidden = hidden.reshape(B, N, -1, m.dec_embed_dim)
        hidden, pos = m.decode(hidden, N, H, W, poses_, use_pose_mask)
        hid = hidden[:, m.patch_start_idx:].reshape(B, N, ph, pw, -1)
        zmap = None
        if want_z:
            hw = ph * pw + m.patch_start_idx
            ret_point = m.point_decoder(hidden, xpos=pos)
            pos_hw = pos.reshape(B, N * hw, -1)
            ret_metric = m.metric_decoder(m.metric_token.repeat(B, 1, 1), hidden.reshape(B, N * hw, -1), xpos=pos_hw[:, 0:1], ypos=pos_hw)
    if want_z:
        with torch.amp.autocast("cuda", enabled=False):
            xy, z = m._chunked_conv_head(m.point_head, ret_point[:, m.patch_start_idx:].float(), ph, pw)
            z = torch.exp(z.clamp(max=15.0))                       # [B*N,1,H,W]
            metric = m.metric_head(ret_metric.float()).reshape(B).exp()
            z = z.reshape(B, N, H, W) * metric.view(B, 1, 1, 1)
            zp = z.reshape(B, N, ph, 14, pw, 14).permute(0, 1, 2, 4, 3, 5).reshape(B, N, ph, pw, 196)
            zmap = zp.median(dim=-1).values
    return hid.float(), zmap


if __name__ == "__main__":   # bench: python -B proxyverse_v2p/models/backbone.py <frames_dir> <fx_at_1024> <cx> <cy> [B] [N] [Hin] [Win]
    import time, glob, numpy as np, cv2
    fd = sys.argv[1]; fx, cx, cy = map(float, sys.argv[2:5])
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 4; N = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    Hin = int(sys.argv[7]) if len(sys.argv) > 7 else 294; Win = int(sys.argv[8]) if len(sys.argv) > 8 else 518
    fs = sorted(glob.glob(fd + "/*.jpg") + glob.glob(fd + "/*.png"))[:B * N * 3:3]
    ims = []
    for f in fs:
        im = cv2.imread(f)[:, :, ::-1]; h0, w0 = im.shape[:2]
        ims.append(cv2.resize(im, (Win, Hin), interpolation=cv2.INTER_AREA))
    print("src", w0, h0, "->", Win, Hin, "frames", len(fs))
    imgs = torch.from_numpy(np.stack(ims).copy()).permute(0, 3, 1, 2).float().div(255).reshape(B, N, 3, Hin, Win).cuda()
    sx, sy = Win / w0, Hin / h0
    K = torch.tensor([[fx * sx, 0, cx * sx], [0, fx * sy, cy * sy], [0, 0, 1]]).float().cuda().expand(B, N, 3, 3).contiguous()
    m = load_pi3x()
    print("params M", sum(p.numel() for p in m.parameters()) / 1e6)
    for it in range(4):
        torch.cuda.synchronize(); t = time.time()
        hid, z = feats(m, imgs, K)
        torch.cuda.synchronize(); print("iter", it, "sec", round(time.time() - t, 3), "hid", tuple(hid.shape), "z", tuple(z.shape),
                                        "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    print("z stats (m): min/med/max", z.min().item(), z.median().item(), z.max().item())
    print("z centre column, rows top->bottom, clip0 frame0:", [round(v, 1) for v in z[0, 0, :, z.shape[3] // 2].tolist()])
    print("hid mean/std", hid.mean().item(), hid.std().item())
    torch.cuda.synchronize(); t = time.time(); hid, _ = feats(m, imgs, K, want_z=False); torch.cuda.synchronize(); print("no-z sec", round(time.time() - t, 3))
