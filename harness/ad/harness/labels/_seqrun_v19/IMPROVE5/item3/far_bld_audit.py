
"""far_bld_audit.py (release copy; see the README)"""

import argparse, glob, json, os, re, collections
import numpy as np, cv2
P = (__import__('os').environ['V2B_PROJ'])
ST = f"{P}/blockout/gold_seqrun_v20/staging"; OUT = f"{P}/labels/_seqrun_v19/IMPROVE5/item3/audit"
GROUND = re.compile(r"road|sidewalk|ground|terrain|crosswalk|drivable|lane|walkway|path|carpark|parking|ped_crossing|marking|curb|grass|"
                    r"driveway|plaza|median|island|pavement|footpath|lawn|soil|gravel|water|flat|other.?ground")
BINS = [(0, 30), (30, 60), (60, 100), (100, 1e9)]

def poly_in(xy, q):
    x, y = xy[:, 0], xy[:, 1]; ins = np.zeros(len(xy), bool); n = len(q)
    for i in range(n):
        x1, y1 = q[i]; x2, y2 = q[(i + 1) % n]
        c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        ins ^= c
    return ins

def seg_dist(xy, q):
    d = np.full(len(xy), np.inf); n = len(q)
    for i in range(n):
        a = q[i]; b = q[(i + 1) % n]; ab = b - a; L = ab @ ab
        t = np.clip(((xy - a) @ ab) / (L + 1e-12), 0, 1); pr = a + t[:, None] * ab
        d = np.minimum(d, np.linalg.norm(xy - pr, axis=1))
    return d

def dist_box(X, c, s, R):
    l = (X - np.asarray(c)) @ np.asarray(R)
    return np.linalg.norm(np.maximum(np.abs(l) - np.asarray(s) / 2, 0), axis=1)

def solids(S):
    out = []
    for o in S["objects"]:
        cat = str(o.get("category", "")).lower()
        if GROUND.search(cat):
            continue
        out.append((o, cat))
    return out

def dist_obj(X, o):
    if o.get("parts"):
        return np.min([dist_box(X, p["center"], p["size"], p["R"]) for p in o["parts"]], axis=0)
    if o.get("boxes"):
        b = o["boxes"][0]; return dist_box(X, b["center"], b["size"], b["R"])
    if o.get("poly"):
        q = np.asarray(o["poly"], float); h = float(o.get("height") or 0)
        if h > 0:
            q2 = q[:, :2]; z0 = q[:, 2].min(); z1 = q[:, 2].max() + h
            d2 = np.where(poly_in(X[:, :2], q2), 0, seg_dist(X[:, :2], q2))
            dz = np.maximum(np.maximum(z0 - X[:, 2], X[:, 2] - z1), 0)
            return np.hypot(d2, dz)
        c = q.mean(0); _, _, Vt = np.linalg.svd(q - c); A = Vt[:2]; nrm = Vt[2]
        q2 = (q - c) @ A.T; x2 = (X - c) @ A.T; dp = np.abs((X - c) @ nrm)
        d2 = np.where(poly_in(x2, q2), 0, seg_dist(x2, q2))
        return np.hypot(d2, np.maximum(dp - float(o.get("thickness") or 0) / 2, 0))
    return np.full(len(X), np.inf)

def inst_points(M, stride):
    cams = json.load(open(f"{M}/cameras.json")); W, H = cams["width"], cams["height"]
    objs = json.load(open(f"{M}/labels/objects_merged.json"))["objects"]
    B = {(o["clip"], int(o["id"])): o for o in objs if (o.get("src_cls") == "building" or o.get("cls_v02") == "building") and o.get("static")}
    meta = json.load(open(glob.glob(f"{M}/labels/*_seq/meta.json")[0])); sc = meta["depth_scale"]
    pts = collections.defaultdict(list); rng = collections.defaultdict(list); c4 = collections.defaultdict(lambda: [0, 0]); nfr = collections.defaultdict(set)
    C = np.array([np.array(c["c2w"])[:3, 3] for c in cams["frames"]])
    for c in cams["frames"]:
        f = c["frame"]
        if f % stride:
            continue
        D = cv2.imread(f"{M}/labels/depth/{f:05d}.png", -1); I = cv2.imread(f"{M}/labels/inst/{f:05d}.png", -1)
        Cf = cv2.imread(f"{M}/labels/depth_conf/{f:05d}.png", -1)
        if D is None or I is None or Cf is None:
            continue
        h, w = D.shape; I = cv2.resize(I, (w, h), interpolation=cv2.INTER_NEAREST)
        K = np.array(c["K"], float); K[0] *= w / W; K[1] *= h / H; T = np.array(c["c2w"])
        for oid in np.unique(I):
            o = B.get((c["clip"], int(oid)))
            if o is None:
                continue
            m = (I == oid) & (D > 0) & (Cf >= 1); y, x = np.where(m)
            if not len(y):
                continue
            z = D[y, x] * sc; cf = Cf[y, x]
            Xc = np.stack([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], 1); Xw = Xc @ T[:3, :3].T + T[:3, 3]
            sel = np.arange(len(z))[::max(1, len(z) // 2000)]
            pts[o["uid"]].append(Xw[sel]); rng[o["uid"]].append(np.linalg.norm(Xc[sel], axis=1))
            c4[o["uid"]][0] += int((cf == 4).sum()); c4[o["uid"]][1] += len(cf); nfr[o["uid"]].add(f)
    res = {}
    r0 = np.random.default_rng(0)
    for u, L in pts.items():
        X = np.concatenate(L); r = np.concatenate(rng[u])
        if len(X) > 4000:
            i = r0.choice(len(X), 4000, replace=False); X, r = X[i], r[i]
        o = [v for v in B.values() if v["uid"] == u][0]
        res[u] = dict(X=X, r=r, has_box=bool(o.get("track")), box_src=o.get("box_src"), tier=(o.get("boxcheck") or {}).get("conf_tier"), lidar_frac=c4[u][0] / max(c4[u][1], 1), n_frames=len(nfr[u]))
    return res, C, B

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args(); key = a.key; ds = key.split("_")[0]
    M = f"{ST}/{key}/materials"; T = np.array(json.load(open(f"{ST}/{key}/bridge/LABELS_TO_SCENE.json"))["T_pkg_to_scene"], float)
    stages = [("init_v12", f"{P}/blockout/gold/teacher_free/{key}/materials/scene_auto.json", T),
              ("strict_ad3", f"{P}/blockout/gold/blk_v17_strictAD3/{ds}/scenes/{key}/scene.json", T),
              ("seqrun_step1", f"{P}/blockout/gold_seqrun_v20/step1/{key}/scene.json", T),
              ("labelonly_init_seq", f"{P}/blockout/init_seq_vs_clip_v20/runs/{key}/b/init_old.json", np.eye(4))]
    inst, C, B = inst_points(M, a.stride)
    rows = []
    for u, d in inst.items():
        Xm = np.median(d["X"], 0); dist = float(np.min(np.linalg.norm(C[:, :2] - Xm[:2], axis=1)))
        rows.append(dict(uid=u, dist=round(dist, 1), range_med=round(float(np.median(d["r"])), 1), has_box=d["has_box"], box_src=d["box_src"], tier=d["tier"],
                         lidar_frac=round(d["lidar_frac"], 3), n_frames=d["n_frames"], n_pts=len(d["X"])))
    for nm, path, Ts in stages:
        if not os.path.exists(path):
            continue
        S = json.load(open(path)); so = solids(S); sb = [x for x in so if "build" in x[1] or "facade" in x[1] or "wall" in x[1]]
        for row in rows:
            d = inst[row["uid"]]; Xs = d["X"] @ Ts[:3, :3].T + Ts[:3, 3]; tol = 1.5 + 0.04 * d["r"]
            for tag, L in (("any", so), ("bld", sb)):
                if not L:
                    row[f"{nm}_{tag}"] = 0.0; continue
                dm = np.min([dist_obj(Xs, o) for o, _ in L], axis=0)
                row[f"{nm}_{tag}"] = round(float((dm <= tol).mean()), 3)
        print(nm, len(so), "solids", len(sb), "building-like", flush=True)
    summ = {}
    for lo, hi in BINS:
        R = [r for r in rows if lo <= r["dist"] < hi]
        s = dict(n=len(R), has_box=sum(r["has_box"] for r in R), lidar_frac_med=round(float(np.median([r["lidar_frac"] for r in R])), 3) if R else None)
        for nm, _, _ in stages:
            for tag in ("any", "bld"):
                k = f"{nm}_{tag}"
                if R and k in R[0]:
                    s[f"cov_{k}"] = sum(r[k] >= 0.5 for r in R)
                    s[f"cov_{k}_boxed"] = sum(r[k] >= 0.5 for r in R if r["has_box"])
                    s[f"cov_{k}_nobox"] = sum(r[k] >= 0.5 for r in R if not r["has_box"])
        summ[f"{lo}-{hi if hi < 1e8 else 'inf'}"] = s
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(key=key, stride=a.stride, n_building_label=len(B), n_with_points=len(rows), stages=[s[0] for s in stages], bins=summ, rows=rows,
                   rule=__doc__), open(f"{OUT}/{key}_s{a.stride}.json", "w"), indent=1)
    print(json.dumps(dict(n_building_label=len(B), n_with_points=len(rows), bins=summ), indent=1))

if __name__ == "__main__":
    main()
