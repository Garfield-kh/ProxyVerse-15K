

import argparse, collections, copy, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import traj_replay_check as TR
F1 = f"{C.P}/code/blockout_gold/gold_v2_bld/v3/fp1"
sys.path.insert(0, F1); sys.path.insert(0, f"{F1}/_pylib")

CODE_VERSION = "sv_sidebld_v1"
FRONT_MAX, SIDE_MAX, CLEAR = 80.0, 40.0, 1.0
MIN_PTS, MIN_LEN, MIN_COV, MIN_TOP, INL = 30, 4.0, 0.5, 4.0, 0.35
MIN_AREA, MIN_W, GROW = 20.0, 4.0, 0.3

BLD_SEG = {"waymo": (14,)}; SEG_MIN, SEG_FRAC = 20, 0.5
GROUNDLIKE = {"road", "sidewalk", "curb", "terrain", "ground", "crosswalk", "marking", "parking", "driveway", "lane", "grass", "path"}
FORBID = {"road", "crosswalk", "lane"}

def _R():
    import fp2_build_r10 as R
    return R

def solids_xy(S):

    from shapely.geometry import Polygon
    out = []
    for o in S["objects"]:
        c = C.cat(o)
        if c in GROUNDLIKE or o.get("kind") in ("human", "dynamic"):
            continue
        try:
            sl = TR.solids(o)
        except Exception:
            sl = []
        for s in sl:
            if s[0] == "prism":
                if len(s[1]) >= 3:
                    out.append((Polygon(s[1]).buffer(0), c, o["id"]))
            else:
                sh, cc, R, sz, ax = s
                q = cc[:2] + (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * np.abs(sz[:2])) @ np.asarray(R)[:2, :2].T
                out.append((Polygon(q).buffer(0), c, o["id"]))
        if not sl and o.get("parts") is None and o.get("boxes") and C.is_static_box(o):
            b = o["boxes"][0]; R = np.asarray(b["R"], float); sz = np.abs(np.asarray(b["size"], float)); cc = np.asarray(b["center"], float)
            q = cc[:2] + (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * sz[:2]) @ R[:2, :2].T
            out.append((Polygon(q).buffer(0), c, o["id"]))
    return out

def front_visible(S, X):

    vis = np.zeros(len(X), bool); W, H = S.get("width"), S.get("height")
    for fr in S["frames"][::2]:
        K = np.asarray(fr["K"], float); w2c = np.linalg.inv(np.asarray(fr["c2w"], float))
        Y = X @ w2c[:3, :3].T + w2c[:3, 3]; z = Y[:, 2]; ok = (z > 0.5) & (z < FRONT_MAX)
        u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        vis |= ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return vis

def side_cams(key):
    ds, clip = key.split("_", 1); cm = json.load(open(f"{C.MV}/{ds}/{clip}/cameras_mv.json"))
    FRONT = "FRONT" if ds == "waymo" else "CAM_FRONT"
    out = {}
    for ch, c in cm["cams"].items():
        if ch == FRONT:
            continue
        out[ch] = (np.array([np.asarray(f["c2w"], float)[:3, 3] for f in c["frames"]]), c)
    return out

def side_visible(key, X):

    vis = np.zeros(len(X), bool); near = np.full((len(X), 3), np.nan); best = np.full(len(X), np.inf)
    for ch, (Pc, c) in side_cams(key).items():
        K = np.asarray(c["K"], float); W, H = c["W"], c["H"]
        for i, f in enumerate(c["frames"][::2]):
            T = np.asarray(f["c2w"], float); w2c = np.linalg.inv(T)
            Y = X @ w2c[:3, :3].T + w2c[:3, 3]; z = Y[:, 2]; ok = (z > 0.5) & (z < SIDE_MAX)
            u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
            m = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            d = np.where(m, z, np.inf); upd = d < best
            best[upd] = d[upd]; near[upd] = T[:3, 3]; vis |= m
    return vis, near

def ransac_lines(P2, rng):

    out = []; rest = np.arange(len(P2))
    for _ in range(6):
        if len(rest) < MIN_PTS:
            break
        Q = P2[rest]; best = None
        for _ in range(150):
            i, j = rng.choice(len(Q), 2, replace=False); d = Q[j] - Q[i]; L = np.linalg.norm(d)
            if L < 1.0:
                continue
            u = d / L; n = np.array([-u[1], u[0]]); inl = np.abs((Q - Q[i]) @ n) <= INL
            if best is None or inl.sum() > best[0].sum():
                best = (inl, Q[i], u)
        if best is None or best[0].sum() < MIN_PTS:
            break
        inl = best[0]; Qi = Q[inl]; c = Qi.mean(0); w, V = np.linalg.eigh(np.cov((Qi - c).T)); u = V[:, 1]
        out.append((rest[inl], c, u)); rest = rest[~inl]
    return out

def facades(key, S, LD=None):
    R = _R(); LD = LD or R.Lidar(key, S)
    V = LD.V; hag = LD.Vh
    m = hag >= 2.0
    X = V[m]; h = hag[m]
    if not len(X):
        return [], LD
    sol = solids_xy(S)
    from shapely.strtree import STRtree
    from shapely import contains_xy, distance
    geoms = [g for g, _, _ in sol]; tree = STRtree(geoms) if geoms else None
    fv = front_visible(S, X); sv, near = side_visible(key, X)

    keep = sv.copy()
    if tree is not None and keep.any():
        from shapely.geometry import Point
        idx = np.where(keep)[0]
        from shapely import points as spoints
        pts = spoints(X[idx, 0], X[idx, 1])
        hit = tree.query(pts, predicate="dwithin", distance=CLEAR)
        bad = np.unique(hit[0]); keep[idx[bad]] = False
    X = X[keep]; h = h[keep]; near = near[keep]
    rng = np.random.default_rng(0); segs = []; ds = key.split("_")[0]; SEG = None
    if ds in BLD_SEG:
        z = np.load(f"{TR.STG}/{key}/materials/points.npz"); sg = z["lidar_seg"].astype(int); mm = sg >= 0
        if mm.sum():
            from scipy.spatial import cKDTree
            SEG = (cKDTree(z["P"][mm].astype(np.float64)), sg[mm])

    if len(X) < MIN_PTS:
        return [], LD
    from scipy import ndimage as ndi
    lo = X[:, :2].min(0) - 1; ij = np.floor((X[:, :2] - lo) / 0.5).astype(int); n = ij.max(0) + 2
    occ = np.zeros(n, bool); occ[ij[:, 0], ij[:, 1]] = True
    lab, nl = ndi.label(ndi.binary_dilation(occ, np.ones((3, 3))), np.ones((3, 3)))
    g = lab[ij[:, 0], ij[:, 1]]
    for gi in range(1, nl + 1):
        ii = np.where(g == gi)[0]
        if len(ii) < MIN_PTS:
            continue
        for inl, c, u in ransac_lines(X[ii, :2], rng):
            k = ii[inl]; a = (X[k, :2] - c) @ u; a0, a1 = np.percentile(a, [2, 98]); L = a1 - a0
            if len(k) < MIN_PTS or L < MIN_LEN:
                continue
            nb = max(1, int(math.ceil(L / 0.5))); hb = np.bincount(np.clip(((a - a0) / 0.5).astype(int), 0, nb - 1), minlength=nb)
            cov = float((hb > 0).mean())
            if cov < MIN_COV:
                continue
            col = np.full(nb, -np.inf); np.maximum.at(col, np.clip(((a - a0) / 0.5).astype(int), 0, nb - 1), X[k, 2])
            top = float(np.percentile(col[np.isfinite(col)], 70)); g0 = float(np.median(LD.ground(X[k, :2])))
            if top - g0 < MIN_TOP:
                continue
            nrm = np.array([-u[1], u[0]]); cam = np.nanmean(near[k], 0)[:2]
            if np.isfinite(cam).all() and (c - cam) @ nrm < 0:
                nrm = -nrm
            b = (X[k, :2] - c) @ nrm; front = float(np.percentile(b, 10))
            nl = nb_ = 0
            if SEG is not None:
                d_, j_ = SEG[0].query(X[k], k=1, distance_upper_bound=0.3)
                ok_ = np.isfinite(d_); lab_ = SEG[1][j_[ok_]]; nl = int(ok_.sum()); nb_ = int(np.isin(lab_, BLD_SEG[ds]).sum())
            segs.append(dict(c=c, u=u, n=nrm, a0=float(a0), a1=float(a1), front=front, top=top, ground=g0, npts=int(len(k)), cov=round(cov, 2),
                             L=float(L), cam=cam, seg_labelled=nl, seg_building=nb_,
                             evidence=("building_seg" if SEG is not None and nl >= SEG_MIN and nb_ >= SEG_FRAC * nl else
                                       ("no_semantic" if SEG is None else "seg_not_building"))))
    return segs, LD

def detect(key, S, LD=None):
    segs, LD = facades(key, S, LD)
    return dict(SIDE_BLD_MISSING=len(segs), length_m=round(sum(s["L"] for s in segs), 1),
                SIDE_BLD_MISSING_seg=sum(1 for s in segs if s["evidence"] == "building_seg"),
                segs=[dict(c=[round(float(x), 2) for x in s["c"]], L=round(s["L"], 1), H=round(s["top"] - s["ground"], 1), npts=s["npts"]) for s in segs]), LD

def city_type(key, S):
    R = _R(); hs = []
    for o in S["objects"]:
        if C.cat(o) != "building":
            continue
        try:
            sl = TR.solids(o)
        except Exception:
            continue
        if not sl:
            continue
        bb = [TR.s_aabb(s) for s in sl]; lo = np.min([b[0] for b in bb], 0); hi = np.max([b[1] for b in bb], 0)
        if max(hi[0] - lo[0], hi[1] - lo[1]) >= 4.0:
            hs.append(hi[2] - lo[2])
    class _F:
        def __init__(self, h):
            self.h = h; self.L = 4.0
    ct, hmed, ms = R.city_type(key, [_F(h) for h in hs])
    return ct

def forbidden(key, S, sol):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    F = []
    for o in S["objects"]:
        if C.cat(o) in FORBID and "poly" in o and len(o["poly"]) >= 3:
            F.append(Polygon(np.asarray(o["poly"], float)[:, :2]).buffer(0))
    boxes, _, _ = TR.load_tracks(key)
    SQ = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    for (f, tid, cat, cls, mv, c, Rm, sz) in boxes:
        F.append(Polygon(c[:2] + (SQ * (sz[:2] + 2 * GROW)) @ np.asarray(Rm)[:2, :2].T))
    try:
        for g in C.load_gt360(key):
            for t in g["track"][::2]:
                c = np.asarray(t["center"], float); sz = np.abs(np.asarray(t["size"], float)); Rm = C.yaw_R(t["R"])
                F.append(Polygon(c[:2] + (SQ * (sz[:2] + 2 * GROW)) @ Rm[:2, :2].T))
    except Exception:
        pass
    F += [g.buffer(GROW) for g, _, _ in sol]
    return unary_union([f for f in F if f.is_valid and not f.is_empty])

def fix(key, S, LD=None):
    from shapely.geometry import Polygon, box as sbox
    from shapely.ops import unary_union
    t0 = time.time(); R = _R()
    segs, LD = facades(key, S, LD)
    S1 = copy.deepcopy(S); log = []
    if not segs:
        return S1, dict(summary=dict(key=key, code=CODE_VERSION, before=0, added=0, changed=False, secs=round(time.time() - t0, 1)), log=log)
    sol = solids_xy(S); Fb = forbidden(key, S, sol); ct = city_type(key, S); KD = R.KNNDepth(); new = []
    cam_path = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
    for i, s in enumerate(sorted(segs, key=lambda x: -x["L"])):
        H = s["top"] - s["ground"]
        if s["evidence"] != "building_seg":
            log.append(dict(seg=i, L=round(s["L"], 1), H=round(H, 1), npts=s["npts"], result="not_added_" + s["evidence"],
                            seg_labelled=s["seg_labelled"], seg_building=s["seg_building"])); continue
        droad = float(np.min(np.linalg.norm(cam_path[:, :2] - s["c"], axis=1)))
        depth, dinfo = KD.query(ct, H, s["L"], droad)
        o0 = s["c"] + s["n"] * s["front"]
        Q = np.array([o0 + s["u"] * s["a0"], o0 + s["u"] * s["a1"], o0 + s["u"] * s["a1"] + s["n"] * depth, o0 + s["u"] * s["a0"] + s["n"] * depth])
        rect = Polygon(Q).buffer(0); rec = dict(seg=i, L=round(s["L"], 1), H=round(H, 1), depth=round(depth, 1), depth_src=dinfo.get("src"), npts=s["npts"])
        pc = rect.difference(Fb)
        if new:
            pc = pc.difference(unary_union(new))

        if not pc.is_empty:
            minx, miny, maxx, maxy = pc.bounds; xs = np.arange(minx + 0.25, maxx, 0.5); ys = np.arange(miny + 0.25, maxy, 0.5)
            if len(xs) and len(ys):
                G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
                from shapely import contains_xy
                inn = contains_xy(pc, G[:, 0], G[:, 1]); fr = np.zeros(len(G), bool)
                if inn.any():
                    fr[inn] = LD.is_free(G[inn], H)
                if fr.any():
                    pc = pc.difference(unary_union([sbox(x - 0.25, y - 0.25, x + 0.25, y + 0.25) for x, y in G[fr]]))
                rec["free_cells"] = int(fr.sum())
        pcs = [q for q in (getattr(pc, "geoms", [pc]) if not pc.is_empty else []) if q.geom_type == "Polygon"]
        if not pcs:
            rec["result"] = "dropped_empty"; log.append(rec); continue
        q = max(pcs, key=lambda q: q.area).simplify(0.5).buffer(0)
        if q.geom_type != "Polygon" or q.area < MIN_AREA or q.buffer(-MIN_W / 2).is_empty:
            rec.update(result="dropped_small_or_thin", area=round(q.area, 1)); log.append(rec); continue
        xy = np.asarray(q.exterior.coords)[:-1]
        zb = float(np.min(LD.ground(xy))) - 0.2
        G2 = np.stack(np.meshgrid(np.linspace(q.bounds[0], q.bounds[2], 6), np.linspace(q.bounds[1], q.bounds[3], 6)), -1).reshape(-1, 2)
        zb = min(zb, float(np.min(LD.ground(G2))) - 0.2)
        o = dict(id=f"sv_sidebld_{len(new)}", category="building", kind="static",
                 poly=[[round(float(x), 4), round(float(y), 4), round(zb, 4)] for x, y in xy], height=round(s["top"] - zb, 3),
                 provenance=dict(sv_sidebld=dict(tool=CODE_VERSION, facade="360 LiDAR vertical points (fp2 Lidar.V), side-camera only",
                                                 npts=s["npts"], cov=s["cov"], depth=dinfo, city_type=ct, inferred=True)))
        new.append(q); S1["objects"].append(o)
        rec.update(result="added", id=o["id"], area=round(q.area, 1)); log.append(rec)
    S1.setdefault("converted_from", {})
    if isinstance(S1["converted_from"], dict) and new:
        S1["converted_from"]["sv_sidebld"] = dict(version=CODE_VERSION, added=len(new))
    return S1, dict(summary=dict(key=key, code=CODE_VERSION, before=len(segs), added=len(new), changed=bool(new), city_type=ct,
                                 secs=round(time.time() - t0, 1)), log=log)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--detect_only", action="store_true"); a = ap.parse_args()
    S = json.load(open(a.inp))
    if a.detect_only:
        d, _ = detect(a.key, S); print(a.key, json.dumps({k: v for k, v in d.items() if k != "segs"})); C.jdump(d, a.out) if a.out else None; return
    S2, lg = fix(a.key, S)
    json.dump(S2, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    C.jdump(lg, os.path.splitext(a.out)[0] + "_sidebld.json"); print(a.key, json.dumps(lg["summary"]))

if __name__ == "__main__":
    main()
