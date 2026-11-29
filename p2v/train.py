"""Training of the proxy-to-video baseline (control branch + optional backbone LoRA) with torchrun / DDP.

  torchrun --nproc_per_node 8 train.py --index train_index.json --out runs/<name> [options]   (see scripts/ for the two baselines)

Each step and card: read 49 frames of one clip (random start, random horizontal crop at height 480) and the aligned proxy frames,
VAE-encode both, one flow-matching forward/backward on the control branch (+ LoRA). The first latent frame is the given clean first
frame (TI2V-native conditioning) and is excluded from the loss. Captions are dropped with probability --cap_drop; with --ctl_drop the
control video is replaced by an all-zero video with that probability. "step" counts forward passes; with --accum N the optimizer steps
every N passes. Text embeddings are cached once in $P2V_CACHE/umt5_embeds.pt.
Outputs in --out: train.log, loss.jsonl, loss_subset.jsonl, samples_log/rankNNN.tsv (every drawn sample), samples/, ckpt/stepXXXXXX.pt
(control branch + LoRA, bf16) and ckpt/latest.pt (with optimizer state, for --resume).
"""
import os, sys, json, time, math, random, argparse, datetime
import numpy as np, torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import common
import lora
import ctl_crop; ctl_crop.install(common)

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True, help="index json (see README); several comma-separated files are concatenated, keys must be unique")
ap.add_argument("--sample_train_fallback", type=int, default=0, help="1 = for in-training preview samples, a domain without --sample_split entries uses its first training clip (preview only)")
ap.add_argument("--captions", default="", help="optional {key: caption} json; an entry's own caption takes precedence")
ap.add_argument("--task", default="p2v", choices=["p2v", "v2p"], help="p2v = proxy-to-video (first frame given); v2p = experimental reverse direction, not used for the released baselines")
ap.add_argument("--ctl_mode", default="real", choices=["real", "blank"], help="blank = no-proxy control run (the control video is replaced by an all-zero video)")
ap.add_argument("--inject", default="vace", choices=["vace", "concat"])
ap.add_argument("--vace_every", type=int, default=3)
ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--max_steps", type=int, default=100000)
ap.add_argument("--stop_at", default="", help="local time 'YYYY-MM-DD HH:MM' or 'MM-DD HH:MM': save and exit at this time")
ap.add_argument("--nf", type=int, default=49)
ap.add_argument("--shift", type=float, default=5.0)
ap.add_argument("--cap_drop", type=float, default=0.1)
ap.add_argument("--save_min", type=float, default=60)
ap.add_argument("--sample_steps", default="200")
ap.add_argument("--sample_min", type=float, default=60)
ap.add_argument("--resume", default="", help="resume: restore weights + step counter (latest.pt also holds the optimizer state)")
ap.add_argument("--init", default="", help="load control-branch weights only, step counter starts at 0")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--log_every", type=int, default=20)
ap.add_argument("--group_sampling", type=int, default=0, help="1 = hierarchical sampling domain -> subset -> group -> clip (sampler.py); 0 = uniform over clips within a domain")
ap.add_argument("--subset_log_every", type=int, default=200, help="log the per-subset loss every N steps (mean over all ranks)")
ap.add_argument("--group_power", default="indoor=0.5", help="with --group_sampling 1: group weight = (clips in group)^p per domain, e.g. indoor=0.75; empty = uniform over groups")
ap.add_argument("--subset_weights", default="", help="with --group_sampling 1: subset weights, e.g. physai=1,waymo=1,nuscenes=1; unlisted = 1")
ap.add_argument("--sample_split", default="val", help="split prefix of the clips used for in-training preview samples (default val)")
ap.add_argument("--save_steps", default="", help="save stepXXXXXX.pt (and latest.pt) at these steps, e.g. 2000,4000,8000")
ap.add_argument("--save_every", type=int, default=0, help="update latest.pt (with optimizer state) every N steps; 0 = off")
ap.add_argument("--no_save", action="store_true", help="do not save the final weights (for smoke tests)")
ap.add_argument("--domain_weights", default="", help="e.g. ad=1,indoor=1,outdoor=0.25: draw a domain by weight, then a clip; empty = all clips equally likely")
ap.add_argument("--accum", type=int, default=1, help="gradient accumulation: optimizer step (clip + AdamW) every N forward passes, loss scaled by 1/N; step still counts forward passes. 1 = original behaviour")
ap.add_argument("--weight_decay", type=float, default=None, help="AdamW weight decay for all trainable parameters; set on the param groups AFTER the optimizer state is restored. Not given = 0.0 as before, restored state untouched")
ap.add_argument("--ctl_drop", type=float, default=0.0, help="per sample, with this probability feed the blank control (zeros in [-1,1], same as --ctl_mode blank) instead of the real control video. 0 = off")
ap.add_argument("--ctl_drop_force", default="", help="smoke test only: comma list of step numbers (as logged, i.e. the pass that ends with this step count) at which every rank drops the control")
ap.add_argument("--v_debug", type=int, default=0, help="smoke test only: 1 = rank 0 logs one line per pass (optimizer stepped or not, probe parameters changed or not, control dropped, weight decay, lr)")
ap.add_argument("--dry_args", action="store_true", help="print the parsed arguments and exit (CPU check)")
ap.add_argument("--lora_rank", type=int, default=0, help=">0: LoRA of this rank on the 30 backbone blocks (lora.py); 0 = off")
ap.add_argument("--lora_alpha", type=float, default=0.0, help="LoRA alpha; 0 = same as rank (scale 1)")
ap.add_argument("--lora_lr", type=float, default=0.0, help="LR of the LoRA param group; 0 = same as --lr. Same warmup factor (by step counter) as the branch")
ap.add_argument("--lora_targets", default="attn1,attn2,ffn", help="linear groups that get LoRA: attn1 / attn2 = to_q,to_k,to_v,to_out.0 ; ffn = net.0.proj, net.2")
args = ap.parse_args()
if args.dry_args: print("dry_args", json.dumps(vars(args), ensure_ascii=False)); sys.exit(0)
assert args.accum >= 1 and 0.0 <= args.ctl_drop < 1.0
ACC = args.accum; FORCE = {int(x) for x in args.ctl_drop_force.split(",") if x}; DROP_ON = args.ctl_drop > 0 or bool(FORCE)
V_ON = ACC > 1 or args.weight_decay is not None or DROP_ON or bool(args.v_debug)
V2P = args.task == "v2p"
if V2P: common.USE_FF = False; assert args.ctl_mode == "real"
assert not (V2P and DROP_ON), "--ctl_drop is for p2v only"
assert args.inject == "vace" or args.weight_decay is None, "--weight_decay is implemented for the vace branch optimizer only"
assert args.lora_rank == 0 or (args.inject == "vace" and not V2P), "LoRA is implemented for p2v with the vace branch only"
LLR = args.lora_lr or args.lr
F0 = 0 if V2P else 1

dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
rank, world = dist.get_rank(), dist.get_world_size()
lr_ = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr_); dev = torch.device("cuda", lr_)
torch.manual_seed(args.seed + rank); random.seed(args.seed + rank)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
OUT = args.out if args.out.startswith("/") else f"{HERE}/{args.out}"
os.makedirs(f"{OUT}/samples", exist_ok=True); os.makedirs(f"{OUT}/ckpt", exist_ok=True); os.makedirs(CACHE, exist_ok=True)
TZ = datetime.datetime.now().astimezone().tzinfo   # local time zone (log stamps, --stop_at)
def now(): return datetime.datetime.now(TZ).strftime("%m-%d %H:%M:%S")
def log(*a):
    if rank == 0:
        s = f"[{now()}] " + " ".join(str(x) for x in a); print(s, flush=True)
        open(f"{OUT}/train.log", "a").write(s + "\n")
log("cards CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"), "world", world)
log("args", vars(args), "world", world)

idx = []
for _p in [x for x in args.index.split(",") if x]:
    _a = json.load(open(_p)); log("index", _p, len(_a), "entries"); idx += _a
_keys = [e["key"] for e in idx]; assert len(_keys) == len(set(_keys)), "duplicate keys across the index files"
train = [e for e in idx if e["split"] == "train" and span(e, args.nf) <= e["n"]]
tests = [e for e in idx if e["split"].startswith(args.sample_split) and span(e, args.nf) <= e["n"]]
assert train, "no usable train entries in the index"
if args.sample_train_fallback:
    _have = {t.get("domain") or t.get("ds") or "x" for t in tests}
    for _d in sorted({e.get("domain") or e.get("ds") or "x" for e in train} - _have):
        _e = min((e for e in train if (e.get("domain") or e.get("ds") or "x") == _d), key=lambda e: e["key"])
        tests.append(_e); log(f"domain {_d} has no {args.sample_split} clip; preview samples use training clip {_e['key']}")
by = {}
for t in tests: by.setdefault(t.get("domain") or t.get("ds") or "x", []).append(t)
qtest = []
while len(qtest) < min(world, 4) and any(by.values()):
    for k in sorted(by):
        if by[k] and len(qtest) < min(world, 4): qtest.append(by[k].pop(0))
caps = json.load(open(args.captions)) if args.captions else {}
DW = {k: float(v) for k, v in (x.split("=") for x in args.domain_weights.split(",") if x)} or None
def cap(e): return PROXY_PROMPT if V2P else entry_caption(e, caps)
from collections import Counter
log(f"train {len(train)} segs {dict(Counter(e.get('domain') or e.get('ds') for e in train))}, captions given {sum(bool(e.get('caption')) or e['key'] in caps for e in train)}/{len(train)}; "
    f"ctl_mode {args.ctl_mode}; domain_weights {DW}; quick tests", [t["key"] for t in qtest])
CAPS = {e["key"]: cap(e) for e in idx}
prompts = list(CAPS.values()) + ["", NEG]
if rank == 0: build_text_cache(prompts, dev)
dist.barrier()
TC = torch.load(text_cache_path())
EMPTY, NEGE = pad512(TC[""], dev), pad512(TC[NEG], dev)

model = load_model(args.inject, args.vace_every, dev)
LORA = None; P_LO = []
if args.lora_rank > 0:
    LORA = lora.inject(model, args.lora_rank, args.lora_alpha or args.lora_rank, [x for x in args.lora_targets.split(",") if x], seed=args.seed)
    _c = torch.tensor([lora.checksum(model)], device=dev, dtype=torch.float64); _a = _c.clone(); _b = _c.clone()
    dist.all_reduce(_a, op=dist.ReduceOp.MAX); dist.all_reduce(_b, op=dist.ReduceOp.MIN)
    assert _a.item() == _b.item(), "LoRA init differs between ranks"
    log("LoRA", LORA, "lora_lr", LLR, "init checksum", _c.item(), "|B|", lora.b_norm(model))
vae, mean, std = load_vae(dev)
params = model.trainable()
n_tr = sum(p.numel() for p in params); log(f"trainable {n_tr/1e9:.3f} B, total {sum(p.numel() for p in model.parameters())/1e9:.3f} B")
step = 0
if args.init:
    sd0 = torch.load(args.init, map_location="cpu"); sd0 = sd0.get("model", sd0)
    miss, unexp = model.load_state_dict(sd0, strict=False); assert not unexp, unexp[:3]
    log("init from", args.init); del sd0
if args.resume:
    sd = torch.load(args.resume, map_location="cpu"); _ld = model.load_state_dict(sd["model"], strict=False); step = sd["step"]
    if LORA:
        assert not _ld.unexpected_keys, _ld.unexpected_keys[:3]
        _ml = [k for k in _ld.missing_keys if not k.startswith("base.") or ".lora_" in k]; _has = any(k.endswith(".lora_A") for k in sd["model"])
        if _has: assert not _ml and (sd.get("lora") or {}).get("rank") == LORA["rank"] and (sd.get("lora") or {}).get("alpha") == LORA["alpha"], (_ml[:3], sd.get("lora"), LORA)
        else: assert len(_ml) == 2 * LORA["n_modules"] and all(".lora_" in k for k in _ml), _ml[:3]
        log("resume:", len(sd["model"]), "tensors loaded; control-branch keys missing 0; LoRA", "restored from the checkpoint" if _has else "not in the checkpoint -> fresh adapters (B = 0)", "|B|", lora.b_norm(model))
    log("resumed", args.resume, "step", step)
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[lr_], find_unused_parameters=False, gradient_as_bucket_view=True, broadcast_buffers=False)
if args.inject == "concat":
    from torch.distributed.optim import ZeroRedundancyOptimizer
    opt = ZeroRedundancyOptimizer(params, optimizer_class=torch.optim.AdamW, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
elif LORA:
    _lp = {id(p) for p in lora.lora_params(model)}; P_BR = [p for p in params if id(p) not in _lp]; P_LO = [p for p in params if id(p) in _lp]
    opt = torch.optim.AdamW(P_BR, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
else:
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
if args.resume and "opt" in sd and args.inject != "concat":
    if LORA and len(sd["opt"]["param_groups"]) == 2: opt.add_param_group({"params": P_LO, "lr": LLR})
    opt.load_state_dict(sd["opt"])
if LORA and len(opt.param_groups) == 1: opt.add_param_group({"params": P_LO, "lr": LLR})
if args.weight_decay is not None:
    for g_ in opt.param_groups: g_["weight_decay"] = args.weight_decay
if LORA and args.resume: del sd
if V_ON: log(f"accum {ACC} (optimizer step every {ACC} forward passes; step counts forward passes) | optimizer groups: " + "; ".join(f"{len(g_['params'])} tensors weight_decay {g_['weight_decay']} lr {g_['lr']}" for g_ in opt.param_groups) + f" | ctl_drop {args.ctl_drop} force {sorted(FORCE)}")
def lr_at(s): return args.lr * min(1.0, (s + 1) / args.warmup)

if args.group_sampling:
    from sampler import GroupTrainSetD as GroupTrainSet
    SW = {k: float(v) for k, v in (x.split("=") for x in args.subset_weights.split(",") if x)} or None
    _ds = GroupTrainSet(train, args.nf, seed=args.seed + rank + 100003 * step, domain_weights=DW, subset_weights=SW, group_power={k: float(v) for k, v in (x.split("=") for x in args.group_power.split(",") if x)})
    log("group_sampling on; subset_weights", SW, "groups", {f"{d}/{s}": len(g) for (d, s), g in _ds.groups.items()})
else:
    from sampler import TrainSetD
    _ds = TrainSetD(train, args.nf, seed=args.seed + rank + 100003 * step, domain_weights=DW)
dl = torch.utils.data.DataLoader(_ds, batch_size=None, num_workers=args.workers, prefetch_factor=2, persistent_workers=True)
it = iter(dl)
from sampler import subset_of
SUBS = sorted({f"{e.get('domain', 'ad')}/{subset_of(e)}" for e in train}); os.makedirs(f"{OUT}/samples_log", exist_ok=True)
slog = open(f"{OUT}/samples_log/rank{rank:03d}.tsv", "a", buffering=1); hist2 = []

def ctl_of(ctl_t):
    return torch.zeros_like(ctl_t) if args.ctl_mode == "blank" else ctl_t
_drop_rng = random.Random(f"ctl_drop-{args.seed}-{rank}-{step}")
def ctl_drop_now(pass_no):
    r = _drop_rng.random() if args.ctl_drop > 0 else 1.0
    return r < args.ctl_drop or pass_no in FORCE
def ctl_blank(ctl_t):
    return torch.zeros_like(ctl_t)
n_drop = 0; dlog = None
if DROP_ON: os.makedirs(f"{OUT}/ctl_drop_log", exist_ok=True); dlog = open(f"{OUT}/ctl_drop_log/rank{rank:03d}.tsv", "a", buffering=1)

def save(tag, with_opt=False):
    if rank != 0: return
    d = {"model": trainable_state(model), "step": step, "args": vars(args)}
    if with_opt and args.inject != "concat": d["opt"] = opt.state_dict()
    if LORA: d["lora"] = LORA
    p = f"{OUT}/ckpt/{tag}.pt"; torch.save(d, p + ".tmp"); os.replace(p + ".tmp", p); log("saved", p)

def quick_samples():
    model.eval()
    if rank < len(qtest):
        e = qtest[rank]
        rgb, ctl = load_sample(e, 0, args.nf)
        if V2P: rgb, ctl = ctl, rgb
        rgb_t = to_video_tensor(torch.from_numpy(rgb.copy()), dev); ctl_t = ctl_of(to_video_tensor(torch.from_numpy(ctl.copy()), dev))
        cl = vae_encode(vae, mean, std, ctl_t)
        out = sample(model, vae, mean, std, rgb_t[:, :, :1], cl, pad512(TC[CAPS[e["key"]]], dev), NEGE, cl.shape[2], steps=30, cfg=5.0, seed=0)
        g = to_u8(out)
        write_mp4(f"{OUT}/samples/s{step:06d}_{e['key'][:40]}.mp4", np.concatenate([ctl, g[:len(ctl)], rgb], 2), fps=max(1, round(e["fps"] / e.get("stride", 1))))
    torch.cuda.empty_cache(); model.train(); dist.barrier()

stop_ts = None
if args.stop_at:
    s_ = args.stop_at if len(args.stop_at) > 11 else f"{datetime.datetime.now(TZ).year}-{args.stop_at}"
    stop_ts = datetime.datetime.strptime(s_, "%Y-%m-%d %H:%M").replace(tzinfo=TZ).timestamp()
sample_steps = {int(s) for s in args.sample_steps.split(",") if s}
SAVE_STEPS = {int(s) for s in args.save_steps.split(",") if s}
t_save = t_sample = time.time(); t0 = time.time(); hist = []
model.train()
acc_k = 0; n_opt = 0; step0 = step; gn = torch.tensor(float("nan")); dropped = False
_pp = P_BR if LORA else params
PROBE = [_pp[0], _pp[len(_pp) // 2], _pp[-1]] if args.v_debug and rank == 0 else []
_lb = [m_.lora_B for _, m_ in lora.lora_modules(model)] if LORA and PROBE else []; PROBE_L = [_lb[0], _lb[-1]] if _lb else []
while step < args.max_steps:
    tA = time.time()
    b = next(it)
    rgb = to_video_tensor(b["rgb"], dev); ctl = ctl_of(to_video_tensor(b["ctl"], dev))
    if DROP_ON:
        dropped = ctl_drop_now(step + 1)
        if dropped: ctl = ctl_blank(ctl); n_drop += 1; dlog.write(f"{step + 1}\t{b['key']}\n")
    if V2P: rgb, ctl = ctl, rgb
    x0 = vae_encode(vae, mean, std, rgb); c = vae_encode(vae, mean, std, ctl)
    emb = EMPTY if random.random() < args.cap_drop else pad512(TC[CAPS[b["key"]]], dev)
    u = torch.rand(1, device=dev); sig = args.shift * u / (1 + (args.shift - 1) * u)
    noise = torch.randn_like(x0)
    xt = (1 - sig.view(1, 1, 1, 1, 1)) * x0 + sig.view(1, 1, 1, 1, 1) * noise
    m = ff_mask(x0); xin = (1 - m) * x0 + m * xt
    ts = token_timesteps(sig * 1000, x0)
    tB = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = ddp(xin, c, ts, emb).float()
    tgt = noise - x0
    loss = ((v - tgt) ** 2)[:, :, F0:].mean()
    if PROBE: _pb = [p_.detach().clone() for p_ in PROBE]
    if PROBE_L: _pl = [p_.detach().clone() for p_ in PROBE_L]
    for g_ in opt.param_groups[:1]: g_["lr"] = lr_at(step)
    for g_ in opt.param_groups[1:]: g_["lr"] = LLR * min(1.0, (step + 1) / args.warmup)
    if acc_k == 0: opt.zero_grad(set_to_none=True)
    (loss if ACC == 1 else loss / ACC).backward()
    acc_k += 1; did_opt = acc_k == ACC
    if did_opt:
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); n_opt += 1; acc_k = 0
    step += 1
    if PROBE: log(f"pass {step} opt_step {int(did_opt)} changed {int(any(not torch.equal(a_, p_.detach()) for a_, p_ in zip(_pb, PROBE)))} n_opt {n_opt} ctl_dropped {int(dropped)} ctl_absmax {ctl.abs().max().item():.4f} wd {opt.param_groups[0]['weight_decay']} lr {opt.param_groups[0]['lr']:.2e} gn {gn.item():.3f}" + (f" | lora_changed {int(all(not torch.equal(a_, p_.detach()) for a_, p_ in zip(_pl, PROBE_L)))} lr_lora {opt.param_groups[1]['lr']:.2e} wd_lora {opt.param_groups[1]['weight_decay']}" if PROBE_L else ""))
    torch.cuda.synchronize(); tC = time.time()
    hist.append((loss.item(), sig.item(), tB - tA, tC - tB))
    hist2.append((SUBS.index(b["subset"]), hist[-1][0])); slog.write(f"{step}\t{b['key']}\t{int(b['start'])}\t{int(b['x0'])}\t{b['subset']}\t{hist[-1][0]:.5f}\t{hist[-1][1]:.4f}\n")
    if step % args.subset_log_every == 0:
        S_ = torch.zeros(2 * len(SUBS), device=dev)
        for i_, l_ in hist2: S_[2 * i_] += l_; S_[2 * i_ + 1] += 1
        dist.all_reduce(S_); hist2 = []; S_ = S_.tolist()
        bs_ = {SUBS[i_]: {"loss": (S_[2 * i_] / S_[2 * i_ + 1] if S_[2 * i_ + 1] else None), "n": int(S_[2 * i_ + 1])} for i_ in range(len(SUBS))}
        log(f"step {step} loss by subset (last {args.subset_log_every} steps, all ranks): " + "  ".join(f"{k} {v['loss']:.4f} (n={v['n']})" if v["n"] else f"{k} - (n=0)" for k, v in bs_.items()))
        if rank == 0: open(f"{OUT}/loss_subset.jsonl", "a").write(json.dumps({"step": step, "by_subset": bs_, "t": now()}, ensure_ascii=False) + "\n")
    if LORA and rank == 0 and step % args.subset_log_every == 0: log(f"step {step} lora |B| {lora.b_norm(model):.4f} lr_lora {opt.param_groups[1]['lr']:.2e} wd_lora {opt.param_groups[1]['weight_decay']}")
    if step % args.log_every == 0:
        L = torch.tensor([np.mean([h[0] for h in hist])], device=dev); dist.all_reduce(L); L = L.item() / world
        lo = [h[0] for h in hist if h[1] < 0.5]; hi = [h[0] for h in hist if h[1] >= 0.5]
        log(f"step {step} loss {L:.4f} (rank0 lo-sig {np.mean(lo) if lo else float('nan'):.4f} hi-sig {np.mean(hi) if hi else float('nan'):.4f}) gn {gn.item():.3f} lr {lr_at(step):.2e} "
            f"data+vae {np.mean([h[2] for h in hist]):.2f}s fwdbwd {np.mean([h[3] for h in hist]):.2f}s mem {torch.cuda.max_memory_allocated()/2**30:.1f}G elapsed {(time.time()-t0)/60:.1f}min" + (f" | opt_steps {n_opt} ctl_dropped_rank0 {n_drop}" if V_ON else ""))
        if rank == 0:
            open(f"{OUT}/loss.jsonl", "a").write(json.dumps({"step": step, "loss": L, "t": now()}) + "\n")
        hist = []
    flag = torch.tensor([0, 0, 0], device=dev)
    if rank == 0:
        flag[0] = int(step in sample_steps or time.time() - t_sample > args.sample_min * 60)
        flag[1] = int(time.time() - t_save > args.save_min * 60)
        flag[2] = int(stop_ts is not None and time.time() > stop_ts)
        for i, f in enumerate(["SAMPLE_NOW", "SAVE_NOW", "STOP_NOW"]):
            if os.path.exists(f"{OUT}/{f}"):
                flag[i] = 1; os.remove(f"{OUT}/{f}")
    dist.broadcast(flag, 0)
    if flag[1] or flag[2]:
        save(f"step{step:06d}"); save("latest", with_opt=True); t_save = time.time()
    elif step in SAVE_STEPS:
        save(f"step{step:06d}"); save("latest", with_opt=True); t_save = time.time()
    elif args.save_every and step % args.save_every == 0:
        save("latest", with_opt=True); t_save = time.time()
    if flag[0] or flag[2]:
        log("quick samples at step", step); quick_samples(); t_sample = time.time(); log("samples done")
    if flag[2]:
        log("stop_at reached"); break
if not args.no_save: save(f"step{step:06d}")
if V_ON: log(f"totals: passes {step - step0} optimizer_steps {n_opt} pending_passes_not_applied {acc_k} ctl_dropped_rank0 {n_drop}")
log("finished", step)
dist.destroy_process_group()
