

import argparse, json, math, os, sys
import numpy as np, cv2
W80 = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/code"); sys.path.insert(0, W80)
import g3c_orbit_near as G
B, look_at, freeze = G.B, G.look_at, G.freeze
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--width-m", type=float, default=50.0); ap.add_argument("--elev", type=float, default=55.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import render_i24 as M; GR = M.GR
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/data/_scout/gt3dpw_v30/code")); import near_patch
if os.environ.get("WALK_NEAR_FIX", "1") != "0": near_patch.install(GR)
S0 = B.jl(a.scene); mpu = B.mpu_of(S0)
C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S0["frames"]]); fids = [f["frame"] for f in S0["frames"]]; mid = fids[len(fids) // 2]
seg = np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1); arc = np.concatenate([[0], np.cumsum(seg)]); L_m = float(arc[-1] * mpu)
lo, hi = C.min(0), C.max(0); ctr = (lo + hi) / 2; rad = max(0.5 * np.linalg.norm(hi[:2] - lo[:2]), 6.0 / mpu) + 8.0 / mpu; el = math.radians(a.elev)
views = []
def orbit_cam(az, W, H):
    fx = 0.5 * W / math.tan(math.radians(30)); dist = rad / math.tan(math.radians(28))
    Cc = ctr + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return dict(label=f"whole scene", K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], c2w=look_at(Cc, ctr).tolist())
if L_m <= 80.0:
    W, H = 640, 360
    for i in range(6): views.append(orbit_cam(2 * math.pi * i / 6, W, H))
else:
    W, H = 960, 540; fx = 0.5 * W / math.tan(math.radians(30)); dist = (0.5 * a.width_m / mpu) / math.tan(math.radians(30)) / math.cos(el)
    views.append(orbit_cam(math.pi / 3, W, H))
    k = min(5, max(3, int(math.ceil(L_m / a.width_m))))
    for i in range(k):
        s = arc[-1] * (i + 0.5) / k; j = int(np.searchsorted(arc, s)); j = min(max(j, 1), len(C) - 1); P = C[j - 1] + (C[j] - C[j - 1]) * ((s - arc[j - 1]) / max(arc[j] - arc[j - 1], 1e-9))
        w0, w1 = max(0, j - 5), min(len(C) - 1, j + 5); t = (C[w1] - C[w0])[:2]; t = t / max(np.linalg.norm(t), 1e-9); n = np.array([-t[1], t[0]]) * (1 if i % 2 == 0 else -1)
        Cc = P + dist * np.array([math.cos(el) * n[0], math.cos(el) * n[1], math.sin(el)])
        views.append(dict(label=f"close view at {s * mpu:.0f} m of {L_m:.0f} m along the camera path", K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], c2w=look_at(Cc, P).tolist()))
n = len(views); frames = [dict(frame=i, t=float(i), K=v["K"], c2w=v["c2w"]) for i, v in enumerate(views)]
sc = freeze(dict(B.jl(a.scene), frames=frames, width=W, height=H), mid, n)
raster = GR.Raster("cuda"); ch = list(range(n))
res = GR.passes(json.loads(json.dumps(sc)), ch, 1.0, raster=raster, scene_dir=os.path.dirname(a.scene), shade=True)
for g in ch:
    im = res[g][2]; im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im); im = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR).copy()
    cv2.rectangle(im, (0, 0), (W, 26), (0, 0, 0), -1); cv2.putText(im, views[g]["label"], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f"{a.out}/{g:02d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
json.dump(dict(n=n, path_m=L_m, mode="orbit" if L_m <= 80.0 else "segments", mpu=mpu, labels=[v["label"] for v in views]), open(f"{a.out}/views.json", "w"), indent=1)
print("done", n, round(L_m))
