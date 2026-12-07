

import sys, json, numpy as np, cv2
from matplotlib.path import Path
P = (__import__('os').environ['V2B_PROJ']); WK = f"{P}/data/indoor_v30/nymeria_work"; OUT = f"{P}/data/indoor_v30/gold"
key, outp, frs = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
srcs = sys.argv[4:] or [f"{WK}/struct/{key}/structure_fix.json"]
sc = json.load(open(f"{OUT}/starts/{key}/init_scene.json"))
S = 2

def load_objs(f):
    d = json.load(open(f)); ob = d["objects"]
    return [o for o in ob if o.get("category") in ("wall", "floor", "ceiling")]

def render(objs, fr):
    K = np.array(fr["K"], float) / S; K[2, 2] = 1; c2w = np.array(fr["c2w"], float)
    W, H = sc["width"] // S, sc["height"] // S
    u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    d = d @ c2w[:3, :3].T; d /= np.linalg.norm(d, axis=1, keepdims=True); o = c2w[:3, 3]
    N = len(d); tb = np.full(N, np.inf); idb = np.full(N, -1); nz = np.zeros(N)
    for i, ob in enumerate(objs):
        if ob["category"] == "wall":
            for p in ob["parts"]:
                c = np.array(p["center"]); R = np.array(p["R"]); h = np.array(p["size"]) / 2
                ol = R.T @ (o - c); dl = d @ R
                with np.errstate(divide="ignore", invalid="ignore"):
                    t1 = (-h - ol) / dl; t2 = (h - ol) / dl
                tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
                tnear = np.nanmax(tn, 1); tfar = np.nanmin(tf, 1)
                hit = (tnear <= tfar) & (tfar > 0.05)
                tt = np.where(tnear > 0.05, tnear, tfar)
                m = hit & (tt < tb)
                tb[m] = tt[m]; idb[m] = i; ax = np.nanargmax(tn[m], 1); nz[m] = np.abs((R[:, ax].T * d[m]).sum(1))
        else:
            q = np.array(ob["poly"], float); z0 = q[0, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (z0 - o[2]) / d[:, 2]
            ok = (t > 0.05) & (t < tb)
            if not ok.any():
                continue
            X = o[None, :2] + d[ok, :2] * t[ok, None]
            ins = Path(q[:, :2]).contains_points(X)
            idx = np.nonzero(ok)[0][ins]
            tb[idx] = t[idx]; idb[idx] = i; nz[idx] = np.abs(d[idx, 2])
    img = np.full((N, 3), 30, np.uint8)
    for i, ob in enumerate(objs):
        m = idb == i
        if not m.any():
            continue
        if ob["category"] == "floor":
            base = np.array([90, 140, 200])
        elif ob["category"] == "ceiling":
            base = np.array([235, 225, 205])
        else:
            rng = np.random.RandomState(i * 7 + 3); base = rng.randint(80, 230, 3)
            if ob.get("inferred"):
                base = np.array([90, 90, 230])
        img[m] = np.clip(base[None] * (0.45 + 0.55 * nz[m, None]), 0, 255).astype(np.uint8)
    img = img.reshape(H, W, 3); idm = idb.reshape(H, W)
    edge = np.zeros((H, W), bool); edge[1:] |= idm[1:] != idm[:-1]; edge[:, 1:] |= idm[:, 1:] != idm[:, :-1]
    return img, edge

rows = []
for f in frs:
    fr = sc["frames"][f]; ph = cv2.imread(fr["image"]); ph = cv2.resize(ph, (sc["width"] // S, sc["height"] // S))
    row = [ph]
    for s in srcs:
        img, edge = render(load_objs(s), fr)
        ov = ph.copy(); ov[edge] = (0, 255, 255)
        cv2.putText(img, f"f{f} {s.split('/')[-1][:18]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        row += [img, ov]
    rows.append(np.hstack(row))
cv2.imwrite(outp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(outp)
