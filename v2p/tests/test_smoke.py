#!/usr/bin/env python3
"""Minimal smoke test (CPU, no data, no weights): every module imports, every config parses, every command line entry prints its help,
and the dense head A and the ground head C run one forward pass on random backbone features.
usage: python -B tests/test_smoke.py      (exit code 0 = pass)"""
import glob, importlib, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, torch
MODS = ["models.backbone", "models.dense_base", "models.dense", "models.traj_head", "models.ground", "models.adapter", "models.bev_head", "models.joint",
        "data.traj_clips", "data.bev_label", "data.bev_label_outer", "infer.traj_cache_base", "post.stitch_core", "eval.eval3d", "eval.eval3d_common", "eval.gold_side"]
ok = True
for m in MODS:
    try: importlib.import_module("proxyverse_v2p." + m)
    except Exception as e: ok = False; print("IMPORT FAIL", m, repr(e))
for f in sorted(glob.glob(os.path.join(ROOT, "configs", "*.json"))): json.load(open(f))
print("imports + configs ok" if ok else "imports FAILED")
NOHELP = {"filter_pred.py", "valmon_tab.py", "geval_merge.py", "tab_test_oi.py", "eval_dense.py", "eval_ref_cache.py", "indoor_fix.py"}   # positional-argument tools
for s in sorted(glob.glob(os.path.join(ROOT, "scripts", "*.py"))):
    if os.path.basename(s) in NOHELP: continue
    r = subprocess.run([sys.executable, "-B", s, "--help"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0: ok = False; print("HELP FAIL", os.path.basename(s), r.stderr.strip().splitlines()[-1:] if r.stderr else "")
print("script --help ok" if ok else "script --help FAILED")
from proxyverse_v2p.models import dense as C, ground as G, bev_head as BV
C.set_classes(json.load(open(os.path.join(ROOT, "configs", "classes_mix27.json"))))
torch.manual_seed(0); BN, h, w = 2, 21, 37
hid = torch.randn(BN, h, w, 2048); z = torch.rand(BN, h, w) * 10 + 1
K = torch.tensor([[300.0, 0, 259], [0, 300.0, 147], [0, 0, 1]]).expand(BN, 3, 3).contiguous()
with torch.no_grad():
    heat, reg = C.Head(len(C.CLS))(hid, z, K)
    assert heat.shape == (BN, len(C.CLS), 2 * h, 2 * w) and reg.shape == (BN, len(C.CLS), 8, 2 * h, 2 * w), (heat.shape, reg.shape)
    lg, ph = G.build()()(hid, z, K)
    assert lg.shape == (BN, G.NC, 2 * h, 2 * w), lg.shape
print("dense head A", tuple(heat.shape), "ground head C", tuple(lg.shape))
print("SMOKE_OK" if ok else "SMOKE_FAIL"); sys.exit(0 if ok else 1)
