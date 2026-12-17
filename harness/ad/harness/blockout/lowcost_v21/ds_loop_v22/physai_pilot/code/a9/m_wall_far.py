

import argparse, json, os
import numpy as np
from shapely.geometry import LineString, Point

def wall_dist(S):
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"]]); path = LineString(cams[:, :2]); out = []
    for o in S["objects"]:
        if o.get("category") != "wall": continue
        pts = [q["center"][:2] for q in o.get("parts") or [] if "center" in q] or ([np.array(o["poly"])[:, :2].mean(0)] if o.get("poly") else [])
        if pts: out.append((o, path.distance(Point(np.mean(pts, 0)))))
    return out

ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp"); ap.add_argument("--out"); ap.add_argument("--thr"); ap.add_argument("--thick")
ap.add_argument("--calib"); ap.add_argument("--gold_dir"); ap.add_argument("--thr_out"); a = ap.parse_args()
if a.calib:
    d = [x for k in open(a.calib).read().split() for _, x in wall_dist(json.load(open(f"{a.gold_dir}/{k}/scene.json")))]
    r = dict(n=len(d), p50=float(np.percentile(d, 50)), p90=float(np.percentile(d, 90)), p95=float(np.percentile(d, 95)), src=a.gold_dir)
    json.dump(r, open(a.thr_out, "w"), indent=1); print(r); raise SystemExit
T = json.load(open(a.thr)); TK = json.load(open(a.thick)); S = json.load(open(a.inp)); lim = T["p90"]
log = dict(module="m_wall_far", lim=round(lim, 1), to_building=0, dropped=0, kept=0); drop = set()
for o, dist in wall_dist(S):
    if dist <= lim: log["kept"] += 1; continue
    zs = [q["center"][2] + s / 2 for q in o.get("parts") or [] if "center" in q for s in [float((np.abs(np.array(q.get("R", np.eye(3)), float)) @ np.array(q["size"], float))[2])]]
    zl = [q["center"][2] - s / 2 for q in o.get("parts") or [] if "center" in q for s in [float((np.abs(np.array(q.get("R", np.eye(3)), float)) @ np.array(q["size"], float))[2])]]
    h = (max(zs) - min(zl)) if zs else float(o.get("height") or 0)
    if h >= TK["fence_zext_p90"]:
        o["category"] = "building"; o.setdefault("provenance_a9", {})["wall_far"] = f"wall {dist:.0f} m from path (> gold wall p90 {lim:.0f} m), {h:.1f} m tall -> building facade"; log["to_building"] += 1
    else:
        drop.add(id(o)); log["dropped"] += 1
S["objects"] = [o for o in S["objects"] if id(o) not in drop]
os.makedirs(a.out, exist_ok=True); json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/wall_far.json", "w"), indent=1); print(json.dumps(log))
