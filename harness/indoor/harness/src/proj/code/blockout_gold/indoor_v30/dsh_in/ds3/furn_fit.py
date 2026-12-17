#!/usr/bin/env python3
"""furn_fit.py KEY SCENE IDS.json OUT.json: best xy shift (+-0.8 m) per object: maximise this recording's semidense points on the box surface, punish points inside it. No shape change."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, json, glob, numpy as np, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
P = (V2B_PROJ); key, scene, idsf, out = sys.argv[1:5]; dev = "cuda" if torch.cuda.is_available() else "cpu"
pk = f"{P}/data/indoor_v30/gold/_pkgs/{key}"
try: z = np.load(f"{pk}/materials/labels/semidense_points.npz"); Pn = z[z.files[0]][:, :3]
except Exception: Pn = np.load(f"{pk}/materials/points.npz")["P"]
sc = json.load(open(scene)); ids = set(map(str, json.load(open(idsf)))); res = {}
g = torch.arange(-.8, .801, .05, device=dev); DX, DY = torch.meshgrid(g, g, indexing="ij"); D = torch.stack([DX.flatten(), DY.flatten(), torch.zeros_like(DX.flatten())], 1)
for o in sc["objects"]:
    if str(o.get("id")) not in ids: continue
    B = [b for b in o.get("boxes") or [] if "center" in b and "size" in b and b.get("frame", -1) in (-1, None)] or (o.get("boxes") or [])[:1]
    if not B: continue
    C = np.array([b["center"] for b in B], float); lo = (C - np.array([b["size"] for b in B]).max(1, keepdims=True) / 1.4).min(0) - 1; hi = (C + np.array([b["size"] for b in B]).max(1, keepdims=True) / 1.4).max(0) + 1
    Q = Pn[((Pn >= lo) & (Pn <= hi)).all(1)]
    if len(Q) < 30: continue
    if len(Q) > 40000: Q = Q[np.random.default_rng(0).choice(len(Q), 40000, replace=False)]
    Qt = torch.tensor(Q, device=dev, dtype=torch.float32); on = torch.zeros(len(D), device=dev); ins = torch.zeros(len(D), device=dev)
    for b in B:
        c = torch.tensor(b["center"], device=dev, dtype=torch.float32); h = torch.tensor(b["size"], device=dev, dtype=torch.float32).abs() / 2; R = torch.tensor(b.get("R") or np.eye(3).tolist(), device=dev, dtype=torch.float32)
        for k in range(0, len(D), 256):
            q = (Qt[None] - (c + D[k:k + 256])[:, None]) @ R            # S,N,3 local coords
            d = (q.abs() - h).amax(-1); on[k:k + 256] += (d.abs() < .05).sum(1).float(); ins[k:k + 256] += (d < -.06).sum(1).float()
    s = on - 2 * ins; i0 = int(((D[:, :2].abs().sum(1)).argmin())); pen = D[:, :2].norm(dim=1) * .05 * s.abs().max(); j = int((s - pen).argmax())
    res[str(o["id"])] = dict(dx=round(float(D[j, 0]), 2), dy=round(float(D[j, 1]), 2), s0=int(s[i0]), s1=int(s[j]), gain=round(float((s[j] - s[i0]) / max(abs(float(s[i0])), 50.)), 2))
json.dump(res, open(out, "w")); print(len(res))
