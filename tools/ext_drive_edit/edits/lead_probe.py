"""List vehicles of the v2p scene that drive ahead in the ego lane over the first 49 frames (|lateral| median < 2 m, always > 5 m ahead).
The lead-car brake edit only looks real when such a car exists (a new lead car would have to be in the real first frame).
usage: python edits/lead_probe.py <W> <key>"""
import sys, json, numpy as np
W, key = sys.argv[1:3]; sc = json.load(open(f"{W}/scene/{key}/ctl/{key}/scene_cam.json"))
P = np.array([f["c2w"] for f in sc["frames"]])[:, :3, 3]; FW = np.array([f["c2w"] for f in sc["frames"]])[:, :3, 2]
for o in sc["objects"]:
    if o["category"] not in ("car", "truck", "bus", "vehicle"): continue
    bb = {b["frame"]: b for b in o["boxes"]}
    if -1 in bb: continue
    fr = [f for f in range(49) if f in bb]
    if len(fr) < 10: continue
    out = []
    for f in fr:
        d = np.array(bb[f]["center"][:2]) - P[f, :2]; fw = FW[f, :2] / np.linalg.norm(FW[f, :2]); lon = d @ fw; lat = fw[0] * d[1] - fw[1] * d[0]
        out.append((f, lon, lat))
    a = np.array(out)
    if np.median(np.abs(a[:, 2])) < 2.0 and a[:, 1].min() > 5: print(key[:12], o["id"], o["category"], "frames", int(a[0, 0]), "-", int(a[-1, 0]), len(a), "lon", np.round(a[[0, len(a) // 2, -1], 1], 1), "lat", np.round(a[[0, len(a) // 2, -1], 2], 1))
