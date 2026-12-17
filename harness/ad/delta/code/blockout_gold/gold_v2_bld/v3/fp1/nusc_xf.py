

import glob, json, math, os
import numpy as np

P = (__import__('os').environ['V2B_PROJ'])
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"
NUS = f"{P}/data/nuscenes/trainval"
OSM = f"{P}/data_ref/city3d/nusc_osm"
HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = f"{HERE}/_t"

MAX_ROT_DEG = 3.0
MAX_T_M = 5.0
_LOC = None

def _meta(key):
    fs = sorted(glob.glob(f"{V2}/_staging/{key}/materials/labels/*_seq/meta.json"))
    if not fs:
        seq = key.split("_", 1)[1]
        fs = [f"{P}/labels/nuscenes/{seq}/meta.json"]
    return json.load(open(fs[0]))

def _location(seq):
    global _LOC
    if _LOC is None:
        logs = {l["token"]: l["location"] for l in json.load(open(f"{NUS}/v1.0-trainval/log.json"))}
        _LOC = {s["name"]: logs[s["log_token"]] for s in json.load(open(f"{NUS}/v1.0-trainval/scene.json"))}
    return _LOC[seq]

def scene_to_map(key):
    m = _meta(key)
    ox, oy = float(m["world_origin_offset"][0]), float(m["world_origin_offset"][1])
    M = np.array([[1.0, 0, ox], [0, 1.0, oy], [0, 0, 1.0]])
    return _location(m["seq"]), M

def apply(M, xy):
    xy = np.asarray(xy, float)
    return xy @ M[:2, :2].T + M[:2, 2]

def _points(key):
    return np.load(f"{V2}/_staging/{key}/materials/points.npz")["P"].astype(np.float64)

def scene_bounds(key):
    f = f"{TDIR}/nusc_xf_bounds_{key}.json"
    if os.path.exists(f):
        return np.array(json.load(open(f)))
    Pt = _points(key)
    b = np.r_[np.percentile(Pt[:, :2], 0.2, 0), np.percentile(Pt[:, :2], 99.8, 0)]
    os.makedirs(TDIR, exist_ok=True); json.dump(b.tolist(), open(f, "w"))
    return b

def _rings(geom):
    t, c = geom["type"], geom["coordinates"]
    if t == "Polygon":
        return [np.array(c[0], float)[:, :2]]
    if t == "MultiPolygon":
        return [np.array(p[0], float)[:, :2] for p in c]
    if t == "LineString":
        return [np.array(c, float)[:, :2]]
    if t == "MultiLineString":
        return [np.array(l, float)[:, :2] for l in c]
    return []

def load_osm(key, pad=80, refined=False, props=False):
    name, M = scene_to_map(key)
    if refined:
        M = np.array(refine(key)["M_refined"])
    Mi = np.linalg.inv(M)
    b = scene_bounds(key); lo, hi = b[:2] - pad, b[2:] + pad
    out = []
    for layer in ("buildings", "roads"):
        g = json.load(open(f"{OSM}/{name}/{layer}_mapframe.geojson"))
        arrs, pr = [], []
        for ft in g["features"]:
            for r in _rings(ft["geometry"]):
                q = apply(Mi, r)
                if (q.max(0) < lo).any() or (q.min(0) > hi).any():
                    continue
                arrs.append(q); pr.append(ft["properties"])
        out.append((arrs, pr))
    if props:
        return out[0][0], out[1][0], (out[0][1], out[1][1])
    return out[0][0], out[1][0]

def facade_points(key, force=False):
    f = f"{TDIR}/nusc_xf_facade_{key}.npz"
    if os.path.exists(f) and not force:
        return np.load(f)["xy"]
    from scipy.spatial import cKDTree
    from scipy.ndimage import distance_transform_edt
    Pt = _points(key)

    cell = 2.0
    lo = Pt[:, :2].min(0)
    ij = np.floor((Pt[:, :2] - lo) / cell).astype(int)
    W, H = ij.max(0) + 1
    lin = ij[:, 1] * W + ij[:, 0]
    order = np.argsort(lin, kind="stable"); ls = lin[order]; zs = Pt[order, 2]
    starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1]; ends = np.r_[starts[1:], len(ls)]
    gz = np.full(W * H, np.nan)
    for s, e in zip(starts, ends):
        if e - s >= 5:
            gz[ls[s]] = np.percentile(zs[s:e], 10)
    gz = gz.reshape(H, W)
    nanm = np.isnan(gz)
    if nanm.any():
        _, (ii, jj) = distance_transform_edt(nanm, return_indices=True)
        gz = gz[ii, jj]

    from scipy.ndimage import minimum_filter, median_filter
    gz = np.minimum(gz, median_filter(minimum_filter(gz, 5), 5) + 0.5)
    h = Pt[:, 2] - gz[ij[:, 1], ij[:, 0]]
    Q = Pt[(h > 2.0) & (h < 12.0)]

    v = np.floor(Q / 0.2).astype(np.int64)
    _, ui = np.unique(v, axis=0, return_index=True)
    Q = Q[ui]
    if len(Q) < 50:
        xy = np.zeros((0, 2))
    else:
        tr = cKDTree(Q)
        _, nb = tr.query(Q, k=16, workers=16)
        X = Q[nb] - Q[nb].mean(1, keepdims=True)
        C = np.einsum("nki,nkj->nij", X, X) / 16
        w, vec = np.linalg.eigh(C)
        nrm = vec[:, :, 0]
        l1, l2, l3 = w[:, 2], w[:, 1], w[:, 0]
        planar = (l2 - l3) / np.maximum(l1, 1e-9)
        keep = (np.abs(nrm[:, 2]) < 0.25) & (planar > 0.35)
        xy = Q[keep, :2]
    os.makedirs(TDIR, exist_ok=True)
    np.savez_compressed(f, xy=xy.astype(np.float32))
    return xy

def sample_edges(polys, step=0.5):

    pts, eid, edges = [], [], []
    for pi, r in enumerate(polys):
        for a, b in zip(r[:-1], r[1:]):
            L = np.linalg.norm(b - a)
            if L < 0.3:
                continue
            n = max(2, int(math.ceil(L / step)) + 1)
            t = np.linspace(0, 1, n)[:, None]
            pts.append(a + t * (b - a)); eid.append(np.full(n, len(edges))); edges.append((pi, L))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0, int), edges
    return np.vstack(pts), np.concatenate(eid), edges

def edge_stats(polys, fac_xy, near=None, near_r=60.0, cover_r=3.0, seen_ids=None):

    from scipy.spatial import cKDTree
    S, E, edges = sample_edges(polys)
    if len(S) == 0 or len(fac_xy) == 0:
        return dict(n_edges=0, seen_ids=[])
    d, _ = cKDTree(fac_xy).query(S, workers=16)
    if near is not None:
        dn, _ = cKDTree(near).query(S, workers=16)
    per, per_seen, ids = [], [], []
    for k, (pi, L) in enumerate(edges):
        m = E == k
        if L < 3.0 or not m.any():
            continue
        if near is not None and np.median(dn[m]) > near_r:
            continue
        md = float(np.median(d[m])); per.append(md)
        if (seen_ids is None and (d[m] < cover_r).mean() >= 0.5) or (seen_ids is not None and k in seen_ids):
            per_seen.append(md); ids.append(k)
    per, per_seen = np.array(per), np.array(per_seen)
    q = lambda a, p: round(float(np.percentile(a, p)), 3) if len(a) else None
    return dict(n_edges=int(len(per)), all_med=q(per, 50), all_p75=q(per, 75), all_p90=q(per, 90),
                n_seen=int(len(per_seen)), seen_med=q(per_seen, 50), seen_p25=q(per_seen, 25), seen_p75=q(per_seen, 75),
                seen_p90=q(per_seen, 90), seen_ids=ids)

def _rigid2d(A, B, w):

    w = w / w.sum()
    ca, cb = (w[:, None] * A).sum(0), (w[:, None] * B).sum(0)
    Hm = ((A - ca) * w[:, None]).T @ (B - cb)
    th = math.atan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return th, R, cb - R @ ca

def icp2d(S, F, center, truncs=(4.0, 3.0, 2.0, 1.5, 1.0), iters=15, rot=True):

    from scipy.spatial import cKDTree
    tr = cKDTree(F)
    T = np.eye(3)
    hist = []
    for tc in truncs:
        for _ in range(iters):
            Sc = apply(T, S)
            d, j = tr.query(Sc, workers=16)
            m = d < tc
            if m.sum() < 30:
                break
            A, B = Sc[m] - center, F[j[m]] - center
            w = 1.0 / np.maximum(d[m], 0.25)
            th, R, t = _rigid2d(A, B, w)
            if not rot:
                ww = w / w.sum(); R = np.eye(2); t = (ww[:, None] * (B - A)).sum(0)

            Dc = np.eye(3); Dc[:2, :2] = R; Dc[:2, 2] = t + center - R @ center
            Tn = Dc @ T

            tht = math.atan2(Tn[1, 0], Tn[0, 0]); tt = apply(Tn, center[None])[0] - center
            tht_c = max(-math.radians(MAX_ROT_DEG), min(math.radians(MAX_ROT_DEG), tht))
            nt = np.linalg.norm(tt); tt_c = tt * min(1.0, MAX_T_M / max(nt, 1e-9))
            Rc = np.array([[math.cos(tht_c), -math.sin(tht_c)], [math.sin(tht_c), math.cos(tht_c)]])
            Tn = np.eye(3); Tn[:2, :2] = Rc; Tn[:2, 2] = tt_c + center - Rc @ center
            step = np.abs(Tn - T).max(); T = Tn
            if step < 1e-4:
                break
        hist.append(dict(trunc=tc, inliers=int(m.sum()), med=round(float(np.median(d[m])), 3) if m.any() else None))
    tht = math.atan2(T[1, 0], T[0, 0]); tt = apply(T, center[None])[0] - center
    return T, dict(dtheta_deg=math.degrees(tht), dt_xy=tt.tolist(), clamped=bool(abs(math.degrees(tht)) >= MAX_ROT_DEG - 1e-6 or
                                                                                  np.linalg.norm(tt) >= MAX_T_M - 1e-6), hist=hist)

def trajectory(key):
    cams = json.load(open(f"{V2}/_staging/{key}/materials/cameras.json"))
    return np.array([np.array(f["c2w"])[:2, 3] for f in cams["frames"]])

def refine(key, force=False, pad=80):
    f = f"{TDIR}/nusc_xf_{key}.json"
    if os.path.exists(f) and not force:
        return json.load(open(f))
    name, M = scene_to_map(key)
    blds, roads = load_osm(key, pad=pad)
    F = facade_points(key)
    traj = trajectory(key)
    center = traj.mean(0)
    st0 = edge_stats(blds, F, near=traj)
    S, E, _ = sample_edges(blds)

    from scipy.spatial import cKDTree
    if len(S):
        dn, _ = cKDTree(traj).query(S); S = S[dn < 60.0]
    seen0 = set(st0.get("seen_ids", []))
    cands = {}
    if len(S) >= 30 and len(F) >= 30:
        for mode in ("trans", "rigid"):
            T_, info_ = icp2d(S, F, center, rot=(mode == "rigid"))
            st_ = edge_stats([apply(T_, b) for b in blds], F, near=traj, seen_ids=seen0)
            cands[mode] = (T_, info_, st_)

    mode, T, info, st1 = "none", np.eye(3), dict(dtheta_deg=0.0, dt_xy=[0.0, 0.0], clamped=False, hist=[]), st0
    if cands:
        mode = "trans"
        if cands["rigid"][2]["seen_med"] is not None and cands["trans"][2]["seen_med"] is not None and\
                cands["rigid"][2]["seen_med"] < 0.9 * cands["trans"][2]["seen_med"]:
            mode = "rigid"
        T, info, st1 = cands[mode]
    accepted = bool(cands) and st0.get("n_seen", 0) >= 8 and st0.get("seen_med") and st1.get("seen_med") is not None\
        and st1["seen_med"] <= 0.85 * st0["seen_med"]
    Tsel = T if accepted else np.eye(3)
    Mr = M @ np.linalg.inv(Tsel)
    strip = lambda d: {k: v for k, v in d.items() if k != "seen_ids"}
    res = dict(key=key, map=name, M_base=M.tolist(), M_refined=Mr.tolist(), T_scene_corr=Tsel.tolist(), accepted=accepted,
               mode=mode, center=center.tolist(),
               dtheta_deg=round(info["dtheta_deg"], 4), dt_xy=[round(x, 3) for x in info["dt_xy"]], clamped=info["clamped"],
               dt_map=[round(x, 3) for x in (apply(Mr, center[None]) - apply(M, center[None]))[0]],
               icp_hist=info["hist"], n_osm_bld=len(blds), n_osm_roads=len(roads), n_facade_pts=int(len(F)),
               stats_before=strip(st0), stats_after=strip(st1),
               cand={k: dict(T=v[0].tolist(), dtheta_deg=round(v[1]["dtheta_deg"], 4), dt_xy=[round(x, 3) for x in v[1]["dt_xy"]],
                             stats=strip(v[2])) for k, v in cands.items()},
               note="T_scene_corr maps base-transformed OSM (scene) onto LiDAR; M_refined = M_base @ inv(T_scene_corr) "
                    "(identity if not accepted). stats_after evaluated on the edges 'seen' under the base transform. "
                    "dt_xy = scene-frame displacement of the trajectory centre; dt_map = refined-minus-base map xy of the centre. "
                    "bounds: rot<=3 deg, t<=5 m.")
    os.makedirs(TDIR, exist_ok=True)
    json.dump(res, open(f, "w"), indent=1)
    return res

def plot(key, out=None, pad=40, res=0.15):
    import cv2
    r = refine(key)
    blds0, roads = load_osm(key, pad=pad)
    T = np.array(r["cand"][r["mode"]]["T"]) if r["mode"] in r["cand"] else np.eye(3)
    blds1 = [apply(T, b) for b in blds0]
    Pt = _points(key)[::3]
    b = scene_bounds(key); lo, hi = b[:2] - pad, b[2:] + pad
    W, H = (np.ceil((hi - lo) / res)).astype(int)
    img = np.full((H, W, 3), 255, np.uint8)
    px = lambda q: np.c_[(q[:, 0] - lo[0]) / res, H - 1 - (q[:, 1] - lo[1]) / res].round().astype(np.int32)
    p = px(Pt[:, :2]); ok = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    img[p[ok, 1], p[ok, 0]] = (200, 200, 200)
    F = facade_points(key); p = px(F); ok = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    img[p[ok, 1], p[ok, 0]] = (60, 60, 60)
    for q in roads:
        cv2.polylines(img, [px(q)], False, (230, 180, 120), 1, cv2.LINE_AA)
    for q in blds0:
        cv2.polylines(img, [px(q)], True, (0, 0, 230), 2, cv2.LINE_AA)
    for q in blds1:
        cv2.polylines(img, [px(q)], True, (0, 170, 0), 2, cv2.LINE_AA)
    cv2.polylines(img, [px(trajectory(key))], False, (200, 0, 200), 2, cv2.LINE_AA)
    s0, s1 = r["stats_before"], r["stats_after"]
    txt = [f"{key} {r['map']}  grey=lidar dark=facade red=OSM base green=OSM ICP  magenta=ego  orange=OSM roads",
           f"seen-edge median dist {s0.get('seen_med')} -> {s1.get('seen_med')} m ; ICP[{r['mode']}] rot {r['dtheta_deg']:.2f} deg t {r['dt_xy']} m accepted={r['accepted']}"]
    for i, t in enumerate(txt):
        cv2.putText(img, t, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    out = out or f"{TDIR}/nusc_xf_{key}.png"
    cv2.imwrite(out, img)
    return out

if __name__ == "__main__":
    import sys
    keys = sys.argv[1:] or [f"nuscenes_scene-{s}" for s in ("0016", "0247", "0302", "0364", "0852", "0410", "1048", "1085")]
    for k in keys:
        r = refine(k, force=True)
        print(json.dumps(dict(key=k, map=r["map"], n_bld=r["n_osm_bld"], nfac=r["n_facade_pts"], before=r["stats_before"],
                              after=r["stats_after"], mode=r["mode"], acc=r["accepted"], rot=r["dtheta_deg"], t=r["dt_xy"], dt_map=r["dt_map"],
                              cand={m: {kk: vv for kk, vv in c.items() if kk != "T"} for m, c in r["cand"].items()})), flush=True)
