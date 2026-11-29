"""Proxy-to-video baseline: shared code (data reading, text-embedding cache, control-branch model, sampler).

Base model: Wan2.2-TI2V-5B (diffusers), frozen. Control: the proxy video is VAE-encoded with the same VAE and fed to a VACE-style
control branch (a trainable copy of every 3rd DiT block). Optional LoRA adapters on the backbone are in lora.py.

Environment variables:
  P2V_BASE   path of the Wan2.2-TI2V-5B-Diffusers directory (required)
  P2V_CACHE  directory for the text-embedding cache (default: ./cache next to this file)
  FFMPEG     ffmpeg binary used to write mp4 files (default: ffmpeg on PATH)

Index entry fields used here: key, domain, rgb | frames | frames_dir (+frames_pat), ctl (proxy mp4, frame-aligned with the input),
n, fps, W, H, crop (optional [top,bottom,left,right] fractions), ctl_cell (optional), stride (optional), caption (optional).
"""
import os, json, math, copy, random, hashlib
import numpy as np, cv2, torch, torch.nn as nn
import torch.utils.checkpoint as tckpt

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.environ.get("P2V_BASE", "")   # Wan2.2-TI2V-5B-Diffusers directory (required)
CACHE = os.environ.get("P2V_CACHE", f"{HERE}/cache")
# Wan2.2 default negative prompt (kept verbatim; the text-embedding cache is keyed by it)
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
       "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
TEMPLATE = "A dashcam video driving through a street, realistic, natural lighting."
TEMPLATES = {"ad": TEMPLATE,
             "outdoor": "A video walking through an outdoor urban scene, realistic, natural lighting.",
             "indoor": "A first-person video moving through an indoor home scene, realistic, natural lighting."}
def entry_caption(e, caps=None):
    """Caption of an index entry: its own "caption", else captions.json, else the per-domain template."""
    return e.get("caption") or (caps or {}).get(e["key"]) or TEMPLATES.get(e.get("domain", "ad"), TEMPLATE)


_maps = {}
def undist_map(K, dist, wh):
    key = (tuple(np.round(np.array(K).ravel(), 4)), tuple(sorted(dist.items())), wh)
    if key not in _maps:
        K = np.array(K, np.float64); d = np.array([dist["k1"], dist["k2"], dist["p1"], dist["p2"], dist.get("k3", 0)])
        _maps[key] = cv2.initUndistortRectifyMap(K, d, None, K, wh, cv2.CV_16SC2)
        if len(_maps) > 64: _maps.pop(next(iter(_maps)))
    return _maps[key]

def _crop(im, e):
    c = e.get("crop") if e else None
    if not c: return im
    H, W = im.shape[-3], im.shape[-2]
    t, b, l, r = round(c[0] * H), round(c[1] * H), round(c[2] * W), round(c[3] * W)
    return im[..., t:H - b, l:W - r, :]

def frame_path(e, i):
    if e.get("frames_dir"): return os.path.join(e["frames_dir"], e.get("frames_pat", "{:05d}.jpg").format(i))
    return e["frames"][i]

def read_rgb(e, idxs, out_wh):
    fr = []
    for i in idxs:
        im = cv2.imread(frame_path(e, i))
        if im is None: raise IOError("cannot read " + frame_path(e, i))
        if e.get("dist"):
            map1, map2 = undist_map(e["K"], e["dist"], (im.shape[1], im.shape[0]))
            im = cv2.remap(im, map1, map2, cv2.INTER_LINEAR)
        fr.append(cv2.resize(_crop(im, e), out_wh, interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return np.stack(fr)

def read_video(path, idxs, out_wh, e=None, cell=None):
    import decord
    vr = decord.VideoReader(path, num_threads=1)
    a = vr.get_batch(list(idxs)).asnumpy()
    if cell:
        H, W = a.shape[1:3]; a = a[:, round(cell[1] * H):round(cell[3] * H), round(cell[0] * W):round(cell[2] * W)]
    a = _crop(a, e)
    if (a.shape[2], a.shape[1]) != out_wh:
        a = np.stack([cv2.resize(x, out_wh, interpolation=cv2.INTER_AREA) for x in a])
    return a

def target_size(W, H, h=480):
    w = int(round(W * h / H)); return w, h, (w // 32) * 32

def span(e, nf): return (nf - 1) * e.get("stride", 1) + 1

def load_sample(e, start, nf=49, stride=None, crop_x=None):
    """Returns rgb, ctrl: uint8 [F,H,W,3] with the same crop; crop_x=None = centre crop."""
    stride = stride or e.get("stride", 1)
    w, h, wc = target_size(e["W"], e["H"])
    idxs = list(range(start, start + nf * stride, stride))
    rgb = read_video(e["rgb"], idxs, (w, h), e) if e.get("rgb") else read_rgb(e, idxs, (w, h))
    ctl = read_video(e.get("ctl") or e["d43"], idxs, (w, h), e, e.get("ctl_cell"))
    x0 = (w - wc) // 2 if crop_x is None else crop_x
    return rgb[:, :, x0:x0 + wc], ctl[:, :, x0:x0 + wc]


class TrainSet(torch.utils.data.IterableDataset):
    """domain_weights=None: every clip equally likely; {"ad":1,"indoor":1,...}: draw a domain by weight, then a clip uniformly (domains with weight 0 or not listed are not trained)."""
    def __init__(self, entries, nf=49, seed=0, domain_weights=None):
        self.E, self.nf, self.seed, self.dw = entries, nf, seed, domain_weights
        self.by = {}
        for e in entries: self.by.setdefault(e.get("domain", "ad"), []).append(e)
        if self.dw:
            self.doms = [d for d in sorted(self.by) if self.dw.get(d, 0) > 0]
            assert self.doms, "domain_weights contains no domain present in the index"
    def pick(self, rng):
        if not self.dw: return rng.choice(self.E)
        d = rng.choices(self.doms, [self.dw[x] for x in self.doms])[0]
        return rng.choice(self.by[d])
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            e = self.pick(rng)
            try:
                s = rng.randint(0, e["n"] - span(e, self.nf))
                w, h, wc = target_size(e["W"], e["H"])
                rgb, ctl = load_sample(e, s, self.nf, None, rng.randint(0, w - wc))
                yield dict(key=e["key"], rgb=torch.from_numpy(np.ascontiguousarray(rgb)), ctl=torch.from_numpy(np.ascontiguousarray(ctl)))
            except Exception as ex:
                print("data error", e["key"], ex, flush=True)


def to_video_tensor(a, dev):
    return (a.to(dev).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1)


def text_cache_path(): return f"{CACHE}/umt5_embeds.pt"

def build_text_cache(prompts, dev):
    """Encode all prompts with UMT5 and cache them on disk (valid tokens only, bf16)."""
    from transformers import UMT5EncoderModel, AutoTokenizer
    path = text_cache_path()
    cache = torch.load(path) if os.path.exists(path) else {}
    todo = sorted({p for p in prompts if p not in cache})
    if todo:
        tok = AutoTokenizer.from_pretrained(f"{_base()}/tokenizer")
        te = UMT5EncoderModel.from_pretrained(f"{_base()}/text_encoder", torch_dtype=torch.bfloat16).to(dev).eval()
        for i in range(0, len(todo), 32):
            b = todo[i:i + 32]
            t = tok(b, padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            with torch.no_grad():
                hs = te(t.input_ids.to(dev), t.attention_mask.to(dev)).last_hidden_state
            L = t.attention_mask.sum(1)
            for p, h, l in zip(b, hs, L): cache[p] = h[:l].cpu().clone()
        del te; torch.cuda.empty_cache()
        tmp = f"{path}.tmp{os.getpid()}"; torch.save(cache, tmp); os.replace(tmp, path)
    return cache

def pad512(h, dev):
    out = torch.zeros(1, 512, h.shape[-1], dtype=torch.bfloat16, device=dev); out[0, :h.shape[0]] = h.to(dev); return out


def _base():
    assert CK and os.path.isdir(CK), "set P2V_BASE to the Wan2.2-TI2V-5B-Diffusers directory"
    return CK

def load_vae(dev):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(f"{_base()}/vae", torch_dtype=torch.float32).to(dev).eval().requires_grad_(False)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    return vae, mean, std

@torch.no_grad()
def vae_encode(vae, mean, std, v):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = vae.encode(v).latent_dist.mode()
    return ((z.float() - mean) / std)

@torch.no_grad()
def vae_decode(vae, mean, std, z):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = vae.decode(z * std + mean).sample
    return x.float().clamp(-1, 1)


class Ref2V(nn.Module):
    """inject='vace': frozen backbone; every k-th DiT block is copied into a control branch (initialised from the backbone), whose
       outputs are added back to the backbone through zero-initialised projections.
       inject='concat': the patch embedding gets extra input channels for the control latent (zero-initialised).
       inject='none': plain TI2V. First-frame conditioning is TI2V-native in all cases (clean first-frame latent, timestep 0 on that frame)."""
    def __init__(self, base, inject="vace", vace_layers=None, ctx_ch=48):
        super().__init__()
        self.base, self.inject = base, inject
        dim = base.config.num_attention_heads * base.config.attention_head_dim
        if inject == "vace":
            base.requires_grad_(False)
            self.vace_layers = list(vace_layers)
            self.vmap = {l: i for i, l in enumerate(self.vace_layers)}
            pe = base.patch_embedding
            self.vace_patch = nn.Conv3d(ctx_ch, dim, pe.kernel_size, pe.stride)
            with torch.no_grad():
                self.vace_patch.weight.copy_(pe.weight.float()); self.vace_patch.bias.copy_(pe.bias.float())
            self.vace_blocks = nn.ModuleList([copy.deepcopy(base.blocks[l]).float().requires_grad_(True) for l in self.vace_layers])
            self.before_proj = nn.Linear(dim, dim)
            self.after_proj = nn.ModuleList([nn.Linear(dim, dim) for _ in self.vace_layers])
            for m in [self.before_proj, *self.after_proj]:
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        elif inject == "concat":
            pe = base.patch_embedding
            new = nn.Conv3d(pe.in_channels + ctx_ch, pe.out_channels, pe.kernel_size, pe.stride)
            with torch.no_grad():
                new.weight.zero_(); new.weight[:, :pe.in_channels] = pe.weight; new.bias.copy_(pe.bias)
            base.patch_embedding = new
            base.register_to_config(in_channels=pe.in_channels + ctx_ch)
        self.gc = True

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _ck(self, f, *a):
        if self.gc and torch.is_grad_enabled():
            return tckpt.checkpoint(f, *a, use_reentrant=False)
        return f(*a)

    def forward(self, x, ctrl, timestep, enc, hint_scale=1.0):
        b = self.base
        B, C, F, H, W = x.shape
        pt, ph, pw = b.config.patch_size
        if self.inject == "concat":
            x = torch.cat([x, ctrl if ctrl is not None else torch.zeros_like(x)], 1)
        rope = b.rope(x)
        h = b.patch_embedding(x).flatten(2).transpose(1, 2)
        ts_seq = None
        if timestep.ndim == 2:
            ts_seq = timestep.shape[1]; timestep = timestep.flatten()
        temb, tproj, enc, _ = b.condition_embedder(timestep, enc, None, timestep_seq_len=ts_seq)
        tproj = tproj.unflatten(2, (6, -1)) if ts_seq is not None else tproj.unflatten(1, (6, -1))
        hints = None
        if self.inject == "vace" and ctrl is not None:
            c = self.vace_patch(ctrl).flatten(2).transpose(1, 2)
            c = self.before_proj(c) + h
            hints = []
            for blk, aft in zip(self.vace_blocks, self.after_proj):
                c = self._ck(blk, c, enc, tproj, rope)
                hints.append(aft(c))
        for i, blk in enumerate(b.blocks):
            h = self._ck(blk, h, enc, tproj, rope)
            if hints is not None and i in self.vmap:
                h = h + hint_scale * hints[self.vmap[i]].to(h.dtype)
        if temb.ndim == 3:
            shift, scale = (b.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift, scale = shift.squeeze(2), scale.squeeze(2)
        else:
            shift, scale = (b.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
        h = (b.norm_out(h.float()) * (1 + scale) + shift).type_as(h)
        h = b.proj_out(h)
        h = h.reshape(B, F // pt, H // ph, W // pw, pt, ph, pw, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return h.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def load_model(inject, vace_every=3, dev="cuda", ckpt=None):
    from diffusers import WanTransformer3DModel
    dt = torch.bfloat16 if inject in ("vace", "none") else torch.float32
    base = WanTransformer3DModel.from_pretrained(f"{_base()}/transformer", torch_dtype=dt)
    layers = list(range(0, base.config.num_layers, vace_every))
    m = Ref2V(base, inject, layers)
    if inject == "none": m.requires_grad_(False)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected[:5]
    return m.to(dev)

def trainable_state(m):
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    return {k: v.detach().to(torch.bfloat16).cpu() for k, v in m.state_dict().items() if k in names}


USE_FF = True
PROXY_PROMPT = "A flat-shaded 3D blockout proxy render of the scene: simple untextured solid-color boxes and primitive shapes for buildings, vehicles, people and furniture, plain ground, no texture."
def ff_mask(z):
    m = torch.ones_like(z[:, :1])
    if USE_FF: m[:, :, 0] = 0
    return m

def token_timesteps(t, z, patch=(1, 2, 2)):
    """Per-token timestep: 0 on the first latent frame, t elsewhere. t: [B]"""
    B, C, F, H, W = z.shape
    m = torch.ones(B, F, H // patch[1], W // patch[2], device=z.device)
    if USE_FF: m[:, 0] = 0
    return (m * t.view(B, 1, 1, 1)).flatten(1)


@torch.no_grad()
def sample(model, vae, mean, std, first_rgb, ctrl_lat, emb, neg, F_lat, steps=40, cfg=5.0, seed=0, shift=5.0, hint_scale=1.0):
    """first_rgb: [1,3,1,H,W] in [-1,1]; ctrl_lat: [1,48,F,h,w] or None; returns [1,3,T,H,W]."""
    from diffusers import UniPCMultistepScheduler
    sch = UniPCMultistepScheduler.from_pretrained(f"{_base()}/scheduler"); sch.set_timesteps(steps, device=first_rgb.device)
    z0 = vae_encode(vae, mean, std, first_rgb) if USE_FF else torch.zeros_like(ctrl_lat[:, :, :1])
    shape = (1, z0.shape[1], F_lat, z0.shape[3], z0.shape[4])
    g = torch.Generator(device=first_rgb.device).manual_seed(seed)
    lat = torch.randn(shape, generator=g, device=first_rgb.device)
    cond = torch.zeros(shape, device=first_rgb.device); cond[:, :, :1] = z0
    m = ff_mask(lat)
    for t in sch.timesteps:
        xin = (1 - m) * cond + m * lat
        ts = token_timesteps(t.float().view(1).to(lat.device), lat)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vc = model(xin, ctrl_lat, ts, emb, hint_scale).float()
            vu = model(xin, ctrl_lat, ts, neg, hint_scale).float() if cfg != 1 else vc
        v = vu + cfg * (vc - vu)
        lat = sch.step(v, t, lat, return_dict=False)[0]
    lat = (1 - m) * cond + m * lat
    return vae_decode(vae, mean, std, lat)


def write_mp4(path, frames_u8, fps=10):
    """frames_u8: [T,H,W,3] RGB uint8 -> h264 mp4"""
    import subprocess
    T, H, W, _ = frames_u8.shape
    ff = os.environ.get("FFMPEG", "ffmpeg")
    p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                          "-threads", "4", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames_u8).tobytes()); p.stdin.close(); p.wait()

def to_u8(x):
    return ((x[0].permute(1, 2, 3, 0).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
