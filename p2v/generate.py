"""Proxy-to-video inference on the test entries of an index.

For every selected test entry: the evaluation window (49 frames from entry["test_start"] or 0) is read once with the training reader
(resize to height 480, centre crop to a multiple of 32) and stored as <inputs_dir>/<key>/{arrays.npz, ctrl.mp4, ref.mp4, item.json};
then the first real frame + the proxy video + the caption are given to the model and the result is written to <out>/<key>.mp4.
Existing outputs are skipped, so the command can be re-run. Checkpoints with backbone LoRA keys are loaded un-merged (lora.load_ckpt).

  python generate.py --index test_index.json --model vace --ckpt multi_domain.pt --out out/multi --inputs_dir inputs/ --cfg 3.0
  python generate.py --index test_index.json --model vace --out x --inputs_dir inputs/ --prep_only     # only write inputs (no GPU)
"""
import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import common
import ctl_crop; ctl_crop.install(common)
import lora

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True, help="index json (list of entries); entries whose split starts with 'test' are used")
ap.add_argument("--captions", default="", help="optional {key: caption} json")
ap.add_argument("--model", required=True, choices=["none", "vace"], help="vace = baseline with control branch; none = plain Wan2.2-TI2V-5B")
ap.add_argument("--ckpt", default="", help="baseline checkpoint (control branch + LoRA)")
ap.add_argument("--task", default="p2v", choices=["p2v"])
ap.add_argument("--ctl_mode", default="real", choices=["real", "blank"], help="blank = empty proxy (all-zero control video)")
ap.add_argument("--keys", default="", help="comma-separated keys to run (default: all test entries)")
ap.add_argument("--domains", default="", help="only these domains, e.g. ad,indoor")
ap.add_argument("--out", required=True, help="output directory for <key>.mp4")
ap.add_argument("--inputs_dir", required=True, help="directory of the stored evaluation windows (created if missing)")
ap.add_argument("--shard", default="0/1", help="r/n: process every n-th entry starting at r")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--cfg", type=float, default=3.0, help="classifier-free guidance scale (paper: 3.0)")
ap.add_argument("--nf", type=int, default=49)
ap.add_argument("--prep_only", action="store_true", help="only write the inputs, do not load the model (no GPU)")
ap.add_argument("--require_inputs", action="store_true", help="fail instead of creating inputs/<key>/arrays.npz")
args = ap.parse_args()
def prompt_of(e): return entry_caption(e, caps)
r, n = map(int, args.shard.split("/"))
OUT = args.out
INP = args.inputs_dir
caps = json.load(open(args.captions)) if args.captions else {}
items = [e for e in json.load(open(args.index)) if e["split"].startswith("test") and span(e, args.nf) <= e["n"]]
if args.keys: items = [e for e in items if e["key"] in set(args.keys.split(","))]
if args.domains: items = [e for e in items if e.get("domain", "ad") in set(args.domains.split(","))]
items = items[r::n]

def start_of(e): return min(e.get("test_start", 0), e["n"] - span(e, args.nf))
def prep(e):
    d = f"{INP}/{e['key']}"
    if os.path.exists(f"{d}/arrays.npz"):
        z = np.load(f"{d}/arrays.npz"); return z["ctrl"], z["ref"]
    assert not args.require_inputs, f"--require_inputs: missing {d}/arrays.npz"
    os.makedirs(d, exist_ok=True)
    start = start_of(e)
    rgb, ctl = load_sample(e, start, args.nf)
    fps = max(1, round(e["fps"] / e.get("stride", 1)))
    np.savez(f"{d}/arrays.npz.tmp.npz", ctrl=ctl, ref=rgb); os.replace(f"{d}/arrays.npz.tmp.npz", f"{d}/arrays.npz")
    write_mp4(f"{d}/ctrl.mp4", ctl, fps); write_mp4(f"{d}/ref.mp4", rgb, fps)
    json.dump(dict(key=e["key"], domain=e.get("domain", "ad"), start=start, stride=e.get("stride", 1), fps=fps, nf=args.nf,
                   scene_json=e.get("scene_json"), prompt=entry_caption(e, caps)), open(f"{d}/item.json", "w"), ensure_ascii=False, indent=1)
    return ctl, rgb

if args.prep_only:
    for e in items: prep(e); print("prep", e["key"], flush=True)
    sys.exit(0)
dev = torch.device("cuda")
model = load_model(args.model, 3, dev, None).eval()
if args.ckpt:
    ck = torch.load(args.ckpt, map_location="cpu")
    miss, nl = lora.load_ckpt(model, ck)
    print("loaded", args.ckpt, "missing", len(miss), "lora modules", nl, "lora meta", ck.get("lora"), flush=True)
    del ck
vae, mean, std = load_vae(dev)
os.makedirs(CACHE, exist_ok=True)
TC = build_text_cache([prompt_of(e) for e in items] + [NEG], dev)
NEGE = pad512(TC[NEG], dev)
os.makedirs(OUT, exist_ok=True)
for e in items:
    o = f"{OUT}/{e['key']}.mp4"
    if os.path.exists(o): continue
    ctl, rgb = prep(e)
    first = to_video_tensor(torch.from_numpy(rgb[:1].copy()), dev)
    cl = None
    if args.model != "none":
        ct = to_video_tensor(torch.from_numpy(ctl.copy()), dev)
        cl = vae_encode(vae, mean, std, torch.zeros_like(ct) if args.ctl_mode == "blank" else ct)
    F_lat = (args.nf - 1) // 4 + 1
    out = sample(model, vae, mean, std, first, cl, pad512(TC[prompt_of(e)], dev), NEGE, F_lat, steps=args.steps, cfg=args.cfg, seed=0)
    g = to_u8(out)[:args.nf]
    write_mp4(o, g, max(1, round(e["fps"] / e.get("stride", 1)))); print("done", e["key"], flush=True)
