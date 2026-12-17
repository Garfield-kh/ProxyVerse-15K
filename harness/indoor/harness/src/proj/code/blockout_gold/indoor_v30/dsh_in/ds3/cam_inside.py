#!/usr/bin/env python3
"""cam_inside.py SCENE [--md OUT.md] : physical detector. The camera is on a person's head, so it cannot be inside a solid piece.
For every frame test the camera centre against every non-human part (oriented box, shrunk by M). Prints per object: frames inside, seconds; total frames with the camera inside something."""
import json, sys, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--md", default=""); ap.add_argument("--margin", type=float, default=.03); a = ap.parse_args()
s = json.load(open(a.scene)); F = s["frames"]
C = []; Tm = []
for f in F:
    m = np.array(f.get("c2w") or f["pose"], float); C.append(m[:3, 3]); Tm.append(float(f.get("t", 0)))
C = np.array(C); Tm = np.array(Tm); R = {}; anyin = np.zeros(len(C), bool); skip = {}
for o in s["objects"]:
    if o.get("kind") == "human": continue
    P = o.get("parts") or o.get("boxes") or []; ins = np.zeros(len(C), bool)
    for p in P:
        if "center" not in p or "size" not in p: skip[o["id"]] = 1; continue
        if p.get("shape") not in (None, "box", "cylinder", "cyl"): continue      # open shells (trays, cups, glass) are not solid
        c = np.array(p["center"], float); h = np.array(p["size"], float) / 2 - a.margin; Rm = np.array(p.get("R", np.eye(3)), float)
        if (h <= 0).any(): continue
        ins |= (np.abs((C - c) @ Rm) < h).all(1)
    if ins.any(): R[str(o["id"])] = (str(o.get("category")), ins); anyin |= ins
L = [f"frames {len(C)} inside_any {int(anyin.sum())} ({anyin.mean():.1%})"]
rows = sorted(R.items(), key=lambda kv: -kv[1][1].sum())
for i, (c, m) in rows:
    t = Tm[m]; L.append(f"- {i} ({c}): camera inside in {int(m.sum())} frames, t={t.min():.1f}-{t.max():.1f} s")
print("\n".join(L[:25]))
if a.md:
    open(a.md, "w").write("\n## CAMERA INSIDE: the camera is on a person's head and sits inside this solid piece. Physically impossible: the piece is wrong here (moved, too big or a false wall). Fix it: FIT line if it has one, else look at a photo at those seconds, then move, shrink or delete.\n" + "\n".join(L[1:15]) + "\n" if rows else "")
