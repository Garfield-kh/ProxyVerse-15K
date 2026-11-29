"""LPIPS (AlexNet) of generated vs real frames. lpips_vs_real_excl0 (default key) starts at frame 1; _incl0 includes frame 0.
The AlexNet LPIPS weights are fetched by the lpips package (torch hub cache: set TORCH_HOME to a local cache when offline).
"""
import os, json, argparse, numpy as np, torch, decord
import lpips
ap = argparse.ArgumentParser(); ap.add_argument("--inputs", required=True); ap.add_argument("--gen_dirs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--skip_first", type=int, default=1); a = ap.parse_args()
gens = dict(kv.split("=", 1) for kv in a.gen_dirs.split(","))
net = lpips.LPIPS(net="alex").cuda().eval()
def T(x): return torch.from_numpy(x).permute(0, 3, 1, 2).float().div(127.5).sub(1).cuda()
res = {}
for nm in sorted(os.listdir(a.inputs)):
    if not os.path.exists(f"{a.inputs}/{nm}/arrays.npz"): continue
    ref = np.load(f"{a.inputs}/{nm}/arrays.npz")["ref"]; row = {}
    for g, d in gens.items():
        f = f"{d}/{nm}.mp4"; assert os.path.exists(f), f"missing {f}"
        vr = decord.VideoReader(f); assert len(vr) >= len(ref), f"{f} has only {len(vr)} frames"
        v = vr.get_batch(list(range(len(ref)))).asnumpy(); assert v.shape == ref.shape, (f, v.shape, ref.shape)
        with torch.no_grad():
            per = torch.cat([net(T(v[i:i+7]), T(ref[i:i+7])).flatten() for i in range(0, len(ref), 7)]).cpu().numpy()
        row[g] = dict(first_lpips=float(per[0]), lpips_vs_real_excl0=float(per[1:].mean()), lpips_vs_real_incl0=float(per.mean()))
        row[g]["lpips_vs_real"] = row[g]["lpips_vs_real_excl0" if a.skip_first else "lpips_vs_real_incl0"]
    res[nm] = row; print(nm, json.dumps(row), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
