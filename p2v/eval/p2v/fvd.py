"""FVD with the StyleGAN-V I3D TorchScript detector (i3d_torchscript.pt, Kinetics-400, sha256 checked below).
Preprocessing as in common_metrics_on_video_quality (styleganv): per clip --nframes frames from --start with --stride, [0,1] ->
short side bilinear to 224 (align_corners=False) -> centre crop 224 -> [-1,1]; 400-d features; Frechet distance (scipy sqrtm, real part).
Paper setting: --start 1 --nframes 16 --clips_per_video 1 --bootstrap 1000 (one 16-frame window per clip, starting after the given first frame).
With fewer than 400 clips the covariance is singular; values are only comparable between methods on the same clip set.
  python fvd.py --real inputs:<inputs> --gen_dirs name=dir[,name=dir] --start 1 --out fvd.json [--keys k1,k2,...] --weights i3d_torchscript.pt
"""
import os, sys, json, math, argparse
import numpy as np, torch, torch.nn.functional as F, cv2
from scipy import linalg
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--real", required=True, help="inputs:<dir> (real frames from <key>/arrays.npz) or a directory of <key>.mp4")
ap.add_argument("--gen_dirs", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--weights", default=f"{HERE}/weights/i3d_torchscript.pt")
ap.add_argument("--nframes", type=int, default=16); ap.add_argument("--start", type=int, default=0); ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--clips_per_video", type=int, default=1, help="number of non-overlapping windows per clip (paper: 1)")
ap.add_argument("--bootstrap", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--keys", default=""); ap.add_argument("--selftest", action="store_true")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--unpaired_bootstrap", action="store_true", help="default: paired bootstrap over clips; with this flag real and generated sets are resampled independently")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SHA = "bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2"

def read_mp4(p):
    c = cv2.VideoCapture(p); fr = []
    while True:
        ok, im = c.read()
        if not ok: break
        fr.append(im[:, :, ::-1])
    return np.stack(fr)

def load_set(spec, keys=None):
    out = {}
    if spec.startswith("inputs:"):
        d = spec[7:]
        for k in sorted(os.listdir(d)):
            if os.path.exists(f"{d}/{k}/arrays.npz") and (keys is None or k in keys): out[k] = np.load(f"{d}/{k}/arrays.npz")["ref"]
    else:
        for f in sorted(os.listdir(spec)):
            k = f[:-4]
            if f.endswith(".mp4") and (keys is None or k in keys): out[k] = read_mp4(f"{spec}/{f}")
    return out

def clips(v):
    """[T,H,W,3] uint8 → list of [T',H,W,3]"""
    span = (a.nframes - 1) * a.stride + 1; res = []
    for c in range(a.clips_per_video):
        s = a.start + c * span
        if s + span > len(v): break
        res.append(v[s:s + span:a.stride])
    return res

def preprocess_single(video, resolution=224):
    c, t, h, w = video.shape
    scale = resolution / min(h, w)
    size = (resolution, math.ceil(w * scale)) if h < w else (math.ceil(h * scale), resolution)
    video = F.interpolate(video, size=size, mode="bilinear", align_corners=False)
    c, t, h, w = video.shape
    w0, h0 = (w - resolution) // 2, (h - resolution) // 2
    video = video[:, :, h0:h0 + resolution, w0:w0 + resolution]
    return ((video - 0.5) * 2).contiguous()

DET = None
@torch.no_grad()
def feats(vids):
    global DET
    if DET is None:
        import hashlib
        h = hashlib.sha256(open(a.weights, "rb").read()).hexdigest(); assert h == SHA, h
        DET = torch.jit.load(a.weights).eval().to(dev)
    X = [torch.from_numpy(np.ascontiguousarray(v)).permute(3, 0, 1, 2).float().div(255) for v in vids]
    out = []
    for i in range(0, len(X), a.bs):
        x = torch.stack([preprocess_single(v) for v in X[i:i + a.bs]]).to(dev)
        out.append(DET(x, rescale=False, resize=False, return_features=True).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)

def fd(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0); s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    m = np.square(mu1 - mu2).sum(); sq, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(np.real(m + np.trace(s1 + s2 - sq * 2)))

def fvd_with_ci(fr, fg, grp=None):
    if len(fr) < 2 or len(fg) < 2: return dict(fvd=float("nan"), n_real=len(fr), n_gen=len(fg), error="fewer than 2 samples, covariance undefined")
    r = dict(fvd=fd(fr, fg), n_real=len(fr), n_gen=len(fg))
    if a.bootstrap > 0:
        rng = np.random.default_rng(a.seed); bs = []
        paired = (len(fr) == len(fg)) and not a.unpaired_bootstrap
        if grp is not None:
            assert len(fr) == len(fg) and not a.unpaired_bootstrap
            for _ in range(a.bootstrap):
                c = rng.integers(0, len(grp), len(grp)); i = np.concatenate([grp[j] for j in c])
                bs.append(fd(fr[i], fg[i]))
        else:
          for _ in range(a.bootstrap):
            i = rng.integers(0, len(fr), len(fr))
            bs.append(fd(fr[i], fg[i if paired else rng.integers(0, len(fg), len(fg))]))
        bs = np.array(bs); r.update(boot_paired=bool(paired), boot_n=a.bootstrap, boot_p2_5=float(np.percentile(bs, 2.5)), boot_p97_5=float(np.percentile(bs, 97.5)),
                                    boot_mean=float(bs.mean()), boot_std=float(bs.std()))
    return r

keys = set(a.keys.split(",")) if a.keys else None
real = load_set(a.real, keys)
res = {"_meta": dict(weights=a.weights, sha256=SHA, nframes=a.nframes, start=a.start, stride=a.stride, clips_per_video=a.clips_per_video,
                     resize="short side 224 bilinear + center crop 224, [-1,1]", detector_kwargs="rescale=False, resize=False, return_features=True",
                     real=a.real, bootstrap=a.bootstrap)}
if a.selftest:
    rv = [c for k in sorted(real) for c in clips(real[k])]
    fr = feats(rv)
    rng = np.random.default_rng(0)
    shuf = [c[rng.permutation(len(c))] for c in rv]
    noise = [np.clip(c.astype(np.float32) + rng.normal(0, 25.5, c.shape), 0, 255).astype(np.uint8) for c in rv]
    blur = [np.stack([cv2.GaussianBlur(x, (0, 0), 3) for x in c]) for c in rv]
    tests = {"real_vs_real_same": rv, "real_vs_frame_shuffled": shuf, "real_vs_noise_sigma0.1": noise, "real_vs_blur_sigma3": blur}
    if a.real.startswith("inputs:"):
        d = a.real[7:]; ctl = {k: np.load(f"{d}/{k}/arrays.npz")["ctrl"] for k in sorted(real)}
        tests["real_vs_blockout"] = [c for k in sorted(ctl) for c in clips(ctl[k])]
    res["n_videos"] = len(real); res["n_clips"] = len(rv)
    for nm, vs in tests.items():
        res[nm] = fvd_with_ci(fr, feats(vs)); print(nm, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res[nm].items()}), flush=True)
else:
    fr_all = {k: feats(clips(v)) for k, v in real.items()}
    for kv in a.gen_dirs.split(","):
        name, d = kv.split("=", 1)
        gen = load_set(d, keys)
        ks = sorted(set(gen) & set(fr_all))
        miss = sorted(set(fr_all) - set(gen))
        if not ks: print(name, "no common clips", flush=True); continue
        fr = np.concatenate([fr_all[k] for k in ks]); gl = [feats(clips(gen[k])) for k in ks]
        for k, g in zip(ks, gl): assert len(g) == len(fr_all[k]), (name, k, len(g), len(fr_all[k]))
        fg = np.concatenate(gl); grp = None
        if a.clips_per_video > 1:
            o = np.cumsum([0] + [len(fr_all[k]) for k in ks]); grp = [np.arange(o[j], o[j + 1]) for j in range(len(ks))]
        res[name] = fvd_with_ci(fr, fg, grp); res[name]["keys_missing_in_gen"] = len(miss); res[name]["n_clips"] = len(ks); res[name]["boot_unit"] = "clip" if grp is not None else "sample(=clip)"
        print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res[name].items()}), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
