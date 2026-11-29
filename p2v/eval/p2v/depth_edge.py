"""Structure metrics of generated vs real video (struct.json).
  depth_absrel_vs_real: Pi3X depth of the generated video vs Pi3X depth of the real video (frames 0,4,...,48; median-scaled AbsRel);
                        _excl0 = without frame 0 (the given real first frame).
  edge_f1_vs_real:      Canny edge F1 with 2-pixel tolerance on frames 0,2,...,48 (supplementary).
Reference row: _blockout (the proxy video itself vs the real video).
"""
import os, sys, json, argparse
import numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_metrics as FM

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True); ap.add_argument("--gen_dirs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--every_depth", type=int, default=4); ap.add_argument("--every_edge", type=int, default=2); ap.add_argument("--skip_first", type=int, default=1)
args = ap.parse_args(); r, n = map(int, args.shard.split("/"))

FM.init("cuda")
read, run_pi3, absrel, edge_f1 = FM.read, FM.run_pi3, FM.absrel, FM.edge_f1

gens = dict(kv.split("=", 1) for kv in args.gen_dirs.split(","))
names = sorted(d for d in os.listdir(args.inputs) if os.path.exists(f"{args.inputs}/{d}/arrays.npz"))[r::n]
res = {}
for nm in names:
    it = json.load(open(f"{args.inputs}/{nm}/item.json")); z = np.load(f"{args.inputs}/{nm}/arrays.npz"); ctl, ref = z["ctrl"], z["ref"]
    sel = list(range(0, len(ctl), args.every_depth)); sel_e = list(range(0, len(ctl), args.every_edge))
    _, d_real = run_pi3(ref[sel])
    row = {"domain": it["domain"]}
    srcs = dict(gens); srcs["_blockout"] = None
    for name, d in srcs.items():
        if name == "_blockout": v = ctl
        else:
            f = f"{d}/{nm}.mp4"
            assert os.path.exists(f), f"missing {f} (run precheck.py first)"
            v = read(f)
            assert v.shape == ctl.shape, f"{f} shape {v.shape} != {ctl.shape} (run precheck.py first)"
        _, dp = run_pi3(v[sel])
        k1 = [j for j, i in enumerate(sel) if i >= 1]
        ef = [edge_f1(v[i], ref[i]) for i in sel_e]
        m = dict(depth_absrel_vs_real_excl0=absrel([dp[j] for j in k1], [d_real[j] for j in k1]), depth_absrel_vs_real_incl0=absrel(dp, d_real),
                 edge_f1_vs_real_excl0=float(np.mean([x for i, x in zip(sel_e, ef) if i > 0])), edge_f1_vs_real_incl0=float(np.mean(ef)), n_frames=len(v))
        suf = "_excl0" if args.skip_first else "_incl0"
        m["depth_absrel_vs_real"] = m["depth_absrel_vs_real" + suf]; m["edge_f1_vs_real"] = m["edge_f1_vs_real" + suf]
        row[name] = m
    res[nm] = row
    print(nm, json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items()}) for k, v in row.items()}), flush=True)
json.dump(res, open(args.out, "w"), indent=1)
print("wrote", args.out)
