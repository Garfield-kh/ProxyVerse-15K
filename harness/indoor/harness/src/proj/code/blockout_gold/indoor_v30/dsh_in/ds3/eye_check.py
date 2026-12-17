#!/usr/bin/env python3
"""eye_check.py SCENE [--json OUT]: physical detector for floor heights (Loc32: a session raised the lower floor -.38 -> +.30 because sensor points stop at .27; err_c improved, the storey became 1.7 m high).
Per camera-height cluster (storey): height of the camera over the highest floor polygon under it. A person walks there, so the top of that range must be eye height. Also floor-to-floor gaps between storeys must fit a room.
FAIL eye: p95 of camera height over floor below 1.3 m or median above 1.95 m. FAIL storey: two floors with overlapping footprints .9-2.3 m apart. exit 1 on FAIL."""
import json, sys, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--json", default=""); a = ap.parse_args()
s = json.load(open(a.scene)); C = np.array([np.array(f["c2w"], float)[:3, 3] for f in s["frames"]])
Fl = []
for o in s["objects"]:
    if "floor" not in str(o.get("category")).lower(): continue
    if o.get("poly"):
        p = np.array(o["poly"], float); Fl.append((str(o["id"]), float(p[:, 2].mean()), p[:, :2]))
    for q in o.get("parts") or []:      # floors can also be box slabs (Loc32 upper storey)
        if "center" in q and "size" in q:
            c = np.array(q["center"], float); h = np.array(q["size"], float) / 2; R = np.array(q.get("R", np.eye(3)), float)
            Fl.append((str(o["id"]), float(c[2] + h[2]), np.array([(c + R @ np.array([x, y, 0]))[:2] for x, y in ((-h[0], -h[1]), (h[0], -h[1]), (h[0], h[1]), (-h[0], h[1]))])))
def inside(pts, poly):
    x, y = pts[:, 0], pts[:, 1]; r = np.zeros(len(pts), bool); n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]; x1, y1 = poly[(i + 1) % n]; c = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0); r ^= c
    return r
H = np.full(len(C), np.nan); W = [None] * len(C)
for i_, z, p in Fl:
    m = inside(C[:, :2], p) & (z < C[:, 2] - .3) & (np.isnan(H) | (C[:, 2] - z < H))
    H[m] = C[m, 2] - z
    for j in np.nonzero(m)[0]: W[j] = i_
Z = {i_: z for i_, z, _ in Fl}; res = []; bad = []; lab = np.array([round(Z[w] / .25) if w else 9999 for w in W])
for l in np.unique(lab):
    m = (lab == l) & np.isfinite(H)
    if m.sum() < max(5, .03 * len(C)): continue
    p95, med = np.percentile(H[m], 95), np.median(H[m]); r = dict(floor_z=round(l * .25, 2), frames=int(m.sum()), med=round(float(med), 2), p95=round(float(p95), 2)); res.append(r)
    if p95 < 1.3 or med > 1.95: bad.append(("eye", r))
big = [f for f in Fl if np.prod(np.ptp(f[2], 0)) > 4]
for i in range(len(big)):
    for j in range(i + 1, len(big)):
        A, B = big[i], big[j]; g = abs(A[1] - B[1])
        if .9 < g < 2.3 and (inside(A[2], B[2]).any() or inside(B[2], A[2]).any()): bad.append(("storey", dict(a=A[0], b=B[0], gap=round(g, 2))))
print("no_floor_under_frames", int(np.isnan(H).sum()), "of", len(C)); [print(r) for r in res]; print("FAIL" if bad else "OK", bad[:6])
if a.json: json.dump(dict(res=res, bad=bad), open(a.json, "w"))
sys.exit(1 if bad else 0)
