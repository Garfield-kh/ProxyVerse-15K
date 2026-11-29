"""Pre-check before scoring: for every key of --inputs (or --keys k1,k2 / --keys @file) and every method, <dir>/<key>.mp4 must exist,
decode to --nf frames (counted by decoding) and have the size of the stored proxy window. Exit code 0 = pass, 1 = errors listed.
  python precheck.py --inputs <inputs> --gen_dirs name=dir[,name=dir] [--keys @keys.txt]
"""
import os, sys, argparse, numpy as np, cv2
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True); ap.add_argument("--gen_dirs", default=""); ap.add_argument("--links_root", default="")
ap.add_argument("--nf", type=int, default=49); ap.add_argument("--keys", default="")
a = ap.parse_args()
gens = {}
if a.gen_dirs: gens.update(dict(kv.split("=", 1) for kv in a.gen_dirs.split(",") if kv))
if a.links_root:
    for d in sorted(os.listdir(a.links_root)):
        if os.path.isdir(f"{a.links_root}/{d}"): gens.setdefault(d, f"{a.links_root}/{d}")
if not gens: sys.exit("no method: give --gen_dirs or --links_root")
keys = sorted(d for d in os.listdir(a.inputs) if os.path.exists(f"{a.inputs}/{d}/arrays.npz"))
if a.keys:
    want = [l.strip() for l in open(a.keys[1:])] if a.keys.startswith("@") else a.keys.split(",")
    want = [k for k in want if k]
    miss_in = [k for k in want if k not in keys]
    if miss_in: print("error: keys not in inputs:", miss_in); sys.exit(1)
    keys = want
if not keys: sys.exit("no key in inputs")
def decode(p):
    c = cv2.VideoCapture(p); n = 0; wh = None
    while True:
        ok, x = c.read()
        if not ok: break
        n += 1; wh = wh or (x.shape[1], x.shape[0])
    c.release(); return n, wh
errs, warns = [], []
ref_wh = {}
for k in keys:
    with np.load(f"{a.inputs}/{k}/arrays.npz") as z: s = z["ctrl"].shape
    ref_wh[k] = (s[2], s[1])
    if s[0] != a.nf: errs.append(f"[inputs frames] {k}: proxy has {s[0]} frames != {a.nf}")
print(f"inputs: {a.inputs}  keys {len(keys)}  methods {len(gens)}: {', '.join(gens)}")
missing = []
for g, d in gens.items():
    if not os.path.isdir(d): errs.append(f"[missing dir] {g}: {d}"); continue
    have = {f[:-4] for f in os.listdir(d) if f.endswith(".mp4")}
    extra = sorted(have - set(keys))
    if extra and not a.keys: warns.append(f"[note] {g}: {len(extra)} keys not in inputs (ignored): {extra[:5]}{' ...' if len(extra) > 5 else ''}")
    for k in keys:
        p = f"{d}/{k}.mp4"
        if not os.path.exists(p): missing.append((g, k)); continue
        n, wh = decode(p)
        if n != a.nf: errs.append(f"[frames] {g}/{k}: decoded {n} frames != {a.nf}")
        if wh != ref_wh[k]: errs.append(f"[size] {g}/{k}: generated {wh[0] if wh else '?'}x{wh[1] if wh else '?'} != proxy {ref_wh[k][0]}x{ref_wh[k][1]}")
if missing:
    errs.insert(0, f"[missing files] {len(missing)} (method, key):")
    for g, k in missing: errs.insert(1, f"    {g}  {k}")
for w in warns: print(w)
if errs:
    print("precheck FAILED:")
    for e in errs: print("  " + e)
    sys.exit(1)
print(f"precheck passed: {len(gens)} methods x {len(keys)} keys complete, {a.nf} frames each, sizes match the inputs")
