#!/usr/bin/env python3
"""storey_clip.py KEY IN.json OUT.json [--dry]: defect class "wall-top ring": a lower storey's wall / structure pokes through the floor of the storey this recording walks on.
Detector: floors walked on = z peaks of sensor points under the camera (per camera height cluster). A structure part (kind stuff or wall-like) whose top is above such a floor by <= MAXUP and whose bottom is well below it,
and whose footprint has floor points of that storey around it (within R) is a lower-storey piece that pierces the floor. Fix: lower its top to just under the floor (keeps the piece, keeps everything below). Objects and people untouched."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, sys, argparse, os
import numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--maxup", type=float, default=.6); ap.add_argument("--r", type=float, default=.5); a = ap.parse_args()
G = (V2B_PROJ + "/data/indoor_v30/gold")
s = json.load(open(a.inp)); P = np.load(f"{G}/_pkgs/{a.key}/materials/points.npz")["P"]; P = P[np.isfinite(P).all(1) & (np.abs(P) < 200).all(1)]
C = np.array([np.array(f["c2w"], float)[:3, 3] for f in s["frames"]]); cz = np.sort(C[:, 2])
cl = np.split(cz, np.where(np.diff(cz) > .9)[0] + 1); floors = []
for g in cl:
    if len(g) < max(5, .02 * len(C)): continue
    m = np.median(g); z = P[(P[:, 2] > m - 2.1) & (P[:, 2] < m - .9), 2]
    if len(z) < 200: continue
    h, e = np.histogram(z, np.arange(m - 2.1, m - .9, .03)); i = h.argmax(); fz = float(z[(z >= e[i] - .03) & (z < e[i + 1] + .03)].mean())
    F = P[np.abs(P[:, 2] - fz) < .06]; floors.append((fz, F[:, :2]))
print("floors walked on", [(round(f, 2), len(p)) for f, p in floors])
n = 0; hit = {}
for fz, Fp in floors:
    T = cKDTree(Fp)
    for o in s["objects"]:
        cat = str(o.get("category")).lower()
        if o.get("kind") != "stuff" and "wall" not in cat: continue
        if any(w in cat + " " + str(o["id"]).lower() for w in ("floor", "stair", "ceil", "ground", "rail")): continue
        for p in (o.get("parts") or []) + (o.get("boxes") or []):
            if "center" not in p or "size" not in p: continue
            c = np.array(p["center"], float); h = np.array(p["size"], float); top, bot = c[2] + h[2] / 2, c[2] - h[2] / 2
            if not (fz + .02 < top <= fz + a.maxup and bot < fz - .4): continue
            R = np.array(p.get("R", np.eye(3)), float); ex = np.abs(R[:2, :2]) @ (h[:2] / 2)
            if not T.query_ball_point(c[:2], float(np.hypot(*ex)) + a.r): continue
            t2 = fz - .12; b2 = bot; p["center"][2] = float((t2 + b2) / 2); p["size"][2] = float(t2 - b2); n += 1; hit.setdefault(str(o["id"]), []).append(round(float(top - fz), 2))
print("pierce parts", n, "objects", len(hit)); [print(" ", k, v) for k, v in list(hit.items())[:12]]
if not a.dry: json.dump(s, open(a.out, "w"), ensure_ascii=False)
