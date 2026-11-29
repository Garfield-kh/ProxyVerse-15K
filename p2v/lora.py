"""LoRA adapters on the frozen Wan2.2-TI2V-5B backbone of common.Ref2V.

Targets: the linear layers of the 30 backbone blocks model.base.blocks[i] (the control-branch copies are not touched):
  attn1: attn1.to_q / to_k / to_v / to_out.0    attn2: the same four of attn2    ffn: ffn.net.0.proj / ffn.net.2
The nn.Linear objects are kept (same weight/bias keys); two parameters are added: <name>.lora_A [rank, in], <name>.lora_B [out, rank],
float32. y = W x + b + (alpha / rank) * B (A x). A is drawn from a private generator with a fixed seed (identical on every DDP rank),
B = 0, so the model right after injection equals the model without LoRA. Checkpoints store lora_A / lora_B next to the control branch
plus ckpt["lora"] = {rank, alpha, targets, n_modules, n_params}, which load_ckpt() needs to rebuild the adapters.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

LORA_INIT_SEED_OFFSET = 11_160_000   # private generator seed for the A matrices (identical on all ranks)

TARGETS = {"attn1": ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"],
           "attn2": ["attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0"],
           "ffn": ["ffn.net.0.proj", "ffn.net.2"]}


class LoRALinear(nn.Linear):
    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.lora_on:
            y = y + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.lora_scale
        return y


def _get(root, path):
    for p in path.split("."):
        root = root[int(p)] if p.isdigit() else getattr(root, p)
    return root


def _add(lin, rank, alpha, g=None, A=None, B=None):
    assert type(lin) is nn.Linear, type(lin)
    dev = lin.weight.device
    if A is None:
        bound = 1.0 / math.sqrt(lin.in_features)
        A = torch.empty(rank, lin.in_features).uniform_(-bound, bound, generator=g)
        B = torch.zeros(lin.out_features, rank)
    assert tuple(A.shape) == (rank, lin.in_features) and tuple(B.shape) == (lin.out_features, rank), (A.shape, B.shape)
    lin.__class__ = LoRALinear
    lin.lora_A = nn.Parameter(A.float().to(dev)); lin.lora_B = nn.Parameter(B.float().to(dev))
    lin.lora_scale = float(alpha) / rank; lin.lora_on = True


def inject(model, rank, alpha=None, groups=("attn1", "attn2", "ffn"), seed=1234):
    """Add LoRA to model.base.blocks. Returns the meta dict that goes into the checkpoint."""
    alpha = float(alpha or rank); g = torch.Generator().manual_seed(LORA_INIT_SEED_OFFSET + int(seed)); n = 0
    for i, blk in enumerate(model.base.blocks):
        for grp in groups:
            for t in TARGETS[grp]:
                _add(_get(blk, t), rank, alpha, g); n += 1
    return dict(rank=int(rank), alpha=alpha, targets=list(groups), n_modules=n, n_params=sum(p.numel() for p in lora_params(model)))


def lora_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def lora_params(model):
    return [p for n, p in model.named_parameters() if n.endswith(".lora_A") or n.endswith(".lora_B")]


def remove(model):
    """Undo inject(): drop the adapters, the layers are plain nn.Linear again (base weights untouched)."""
    for n, m in lora_modules(model):
        del m.lora_A, m.lora_B, m.lora_scale, m.lora_on
        m.__class__ = nn.Linear


def checksum(model):
    return float(sum(m.lora_A.detach().double().abs().sum() for _, m in lora_modules(model)))


def b_norm(model):
    return float(torch.sqrt(sum((m.lora_B.detach().float() ** 2).sum() for _, m in lora_modules(model))))


def load_ckpt(model, ck):
    """ck = torch.load(<stepXXXXXX.pt>). If it holds LoRA keys, inject adapters of the stored rank/scale first, then load everything (control branch + LoRA).
    Returns (missing_keys, n_lora_modules). Plain control-branch checkpoints and merged exports (no LoRA keys) load as plain state dicts."""
    sd = ck.get("model", ck)
    lk = [k for k in sd if k.endswith(".lora_A")]
    if lk:
        meta = ck.get("lora"); assert meta, "checkpoint has lora_A keys but no 'lora' meta (rank/alpha): refusing to guess the scale"
        assert not lora_modules(model), "model already has LoRA"
        for k in lk:
            name = k[:-len(".lora_A")]; A = sd[k]; B = sd[name + ".lora_B"]
            assert A.shape[0] == meta["rank"], (k, A.shape, meta)
            _add(_get(model, name), A.shape[0], meta["alpha"], A=A, B=B)
        assert len(lk) == meta["n_modules"], (len(lk), meta)
    miss, unexp = model.load_state_dict(sd, strict=False); assert not unexp, unexp[:3]
    return miss, len(lk)


def merge_state(ck, base_weight):
    """Fold the adapters into the backbone weights. base_weight(name) -> the frozen bf16 weight of 'base.blocks.i.….weight' exactly as common.load_model holds it.
    Returns (state dict = control branch + merged 'base.….weight' in bf16, per-layer stats). The result loads into an un-modified Ref2V with strict=False and no
    unexpected keys, i.e. through the shared generator. Rounding W+dW back to bf16 is the only difference from the un-merged model; stats quantify it."""
    sd = ck["model"]; meta = ck["lora"]; scale = meta["alpha"] / meta["rank"]
    out = {k: v for k, v in sd.items() if not (k.endswith(".lora_A") or k.endswith(".lora_B"))}; stats = []
    for k in [k for k in sd if k.endswith(".lora_A")]:
        name = k[:-len(".lora_A")]; W = base_weight(name + ".weight"); assert W.dtype == torch.bfloat16, W.dtype
        D = (sd[name + ".lora_B"].float() @ sd[k].float()) * scale
        exact = W.float() + D; m = exact.to(torch.bfloat16)
        dn = float(D.norm()); wn = float(W.float().norm())
        stats.append(dict(name=name, d_over_w=dn / wn, round_err_over_d=(float((m.float() - exact).norm()) / dn) if dn > 0 else 0.0,
                          round_err_over_w=float((m.float() - exact).norm()) / wn, frac_changed=float((m != W).float().mean())))
        assert name + ".weight" not in out; out[name + ".weight"] = m
    return out, stats
