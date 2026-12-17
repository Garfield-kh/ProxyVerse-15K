"""st_passfix.py <key> <structure_fix.json> : the segment's own GT camera path must never pass through a wall.  Every wall part crossed by
the camera path (consecutive frames) gets a passage cut: along-line interval = crossing positions +- 0.35 m (half a body width: the wearer
physically walked through), full part height; leftover pieces < 0.10 m dropped.  In place; prints the cuts."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import os, sys, json, numpy as np
P = (V2B_PROJ)
key, f = sys.argv[1], sys.argv[2]
sf = json.load(open(f)); cams = json.load(open(os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws") + f"/_st/segs/{key}/cameras.json"))["frames"]
C = np.array([np.array(x["c2w"])[:3, 3] for x in cams]); cuts = []
for o in sf["objects"]:
    if o["category"] != "wall":
        continue
    new = []; hit_o = False
    for p in o["parts"]:
        c = np.array(p["center"]); R = np.array(p["R"]); h = np.array(p["size"]) / 2; xs = []
        for i in range(len(C) - 1):
            a = R.T @ (C[i] - c); b = R.T @ (C[i + 1] - c)
            if a[2] * b[2] < 0:
                u = a[2] / (a[2] - b[2]); x = a[0] + u * (b[0] - a[0]); y = a[1] + u * (b[1] - a[1])
                if abs(x) < h[0] + 0.35 and abs(y) < h[1]:
                    xs.append(x)
        if not xs:
            new.append(p); continue
        hit_o = True; lo, hi = min(xs) - 0.35, max(xs) + 0.35; cuts.append((o["id"], round(lo, 2), round(hi, 2)))
        for s0, s1 in ((-h[0], max(-h[0], lo)), (min(h[0], hi), h[0])):
            if s1 - s0 >= 0.10:
                q = dict(p); q["size"] = [s1 - s0, p["size"][1], p["size"][2]]; q["center"] = (c + R[:, 0] * (s0 + s1) / 2).tolist(); new.append(q)
    if hit_o:
        o["parts"] = new; o["evidence"] = o.get("evidence", "") + " | passage cut where this segment's GT camera walked through"
sf["objects"] = [o for o in sf["objects"] if o["category"] != "wall" or o["parts"]]
json.dump(sf, open(f, "w"), indent=1); print(key, "passage cuts", cuts)
