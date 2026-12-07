

import json, sys, numpy as np
H = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/humans_temporal_v30")
tag, out = sys.argv[1], sys.argv[2]
z = np.load(f"{H}/out/_h3r_dense/{tag}.npz"); d = json.load(open(f"{H}/out/_h3r_dense/{tag}_dense.json"))
geo = json.loads(str(z["geo"])); s, x0, y0 = geo["s"], geo["x0"], geo["y0"]
ks = {s_: k for k, s_ in enumerate(d["keys"])}
rec = dict(src=[], key=[], box=[], conf=[], tid=[], app=[], fidx=[])
for n in range(len(z["f"])):
    f = int(z["f"][n]); J = z["j24_cam"][n]; fc = float(z["focal"][f]); pp = z["pp"][f]
    if not np.isfinite(J).all() or (J[:, 2] <= 0).any():
        continue
    u = J[:, 0] / J[:, 2] * fc + pp[0]; v = J[:, 1] / J[:, 2] * fc + pp[1]
    u = (u + x0) / s; v = (v + y0) / s; hh = v.max() - v.min()
    b = [u.min() - .15 * hh, v.min() - .12 * hh, u.max() + .15 * hh, v.max() + .05 * hh]
    si = d["dense"][f]
    rec["fidx"].append(f); rec["src"].append(si); rec["key"].append(ks.get(si, -1)); rec["box"].append(b); rec["conf"].append(1.0)
    rec["tid"].append(int(z["pid"][n])); rec["app"].append(np.zeros(64, np.float16))
np.savez_compressed(out, **{k: np.array(v) for k, v in rec.items()}, dense=np.array(d["dense"]), keys=np.array(d["keys"]), W=geo["W1"], H=geo["H1"],
                    step=d["step"], src_fps=30.0)
print(tag, "h3r boxes", len(rec["tid"]), "ids", len(set(rec["tid"])))
