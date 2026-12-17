"""W2 shared helpers (FINAL121_v2,/27): scene IO, LiDAR, ground union, CLI skeleton.  Generic rules only (no scene ids)."""
import argparse, json, math, os, sys, time
import numpy as np
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks")
import gclib as G  # noqa: E402
STG = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
LG_CLS = ("road", "sidewalk", "terrain", "ground", "parking", "other_ground", "lane_marking", "crosswalk", "curb")
ST_CLS = ("building", "wall", "fence")
GROUND_CATS = {"terrain", "road", "sidewalk", "crosswalk", "marking", "grass", "parking", "ground", "drivable_area", "lane", "carpark",
               "ped_crossing", "plaza", "path", "footpath", "driveway", "median", "island", "gravel", "dirt", "sand", "lawn", "other_ground"}


def cat(o):
    return str(o.get("category", "")).lower()


def is_ground_poly(o):
    return G.is_flat_poly(o) and cat(o) != "curb"


def measured_entity(o):
    pv = o.get("provenance")
    s = json.dumps(pv).lower() if pv is not None else ""
    if isinstance(pv, str):
        return pv.lower() in ("fitted", "measured", "observed", "gt", "lidar")
    if isinstance(pv, dict):
        g = str(pv.get("geometry", "")).lower()
        if g in ("fitted", "measured", "gt", "observed"):
            return True
    parts = o.get("parts") or []
    if parts and any(str(p.get("provenance", "")).lower() in ("observed", "measured", "fitted") for p in parts):
        return True
    return False


class Lidar:
    """static semantic LiDAR (materials/points_static_sem.npz): ground z (10th pct within r) and structure points (building/wall/fence)."""
    def __init__(self, key):
        self.ok = False
        f = (__import__("sys").path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/gm_360')) or __import__("mat360")).sem_path(key, f"{STG}/{key}/materials/points_static_sem.npz")
        if not (key and os.path.exists(f)):
            return
        from scipy.spatial import cKDTree
        d = np.load(f); cls = [str(x) for x in d["seg_classes"]]; sem = d["sem"]; X = d["xyz"].astype(np.float64)
        g = np.isin(sem, [i for i, c in enumerate(cls) if c in LG_CLS]); s = np.isin(sem, [i for i, c in enumerate(cls) if c in ST_CLS])
        self.Xg, self.Xs, self.Xa = X[g], X[s], X
        self.kg = cKDTree(self.Xg[:, :2]) if len(self.Xg) > 10 else None
        self.ks = cKDTree(self.Xs[:, :2]) if len(self.Xs) > 10 else None
        self.ka = cKDTree(self.Xa[:, :2]) if len(self.Xa) > 10 else None
        self.ok = True

    def ground_z(self, xy, r=2.0, nmin=10):
        if not self.ok or self.kg is None:
            return None
        idx = self.kg.query_ball_point(np.asarray(xy, float)[:2], r)
        return float(np.percentile(self.Xg[idx, 2], 10)) if len(idx) >= nmin else None

    def count_in(self, p, which="s", tol=0.5):
        """points (structure 's' / all 'a') inside primitive p inflated by tol"""
        if not self.ok:
            return 0
        kd, X = (self.ks, self.Xs) if which == "s" else (self.ka, self.Xa)
        if kd is None:
            return 0
        V = G.prim_vertices(p); lo, hi = V.min(0), V.max(0)
        idx = kd.query_ball_point(((lo + hi) / 2)[:2], float(np.linalg.norm((hi - lo)[:2]) / 2) + tol)
        if not idx:
            return 0
        return int(G.inside(p, X[idx], tol).sum())


def cams_xy(S):
    return np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S.get("frames", []) if "c2w" in f])


def ground_union(S, buf=0.05):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    gs = []
    for o in S["objects"]:
        if not is_ground_poly(o):
            continue
        Pp = np.asarray(o["poly"], float)
        if Pp.ndim != 2 or len(Pp) < 3:
            continue
        g = Polygon(Pp[:, :2])
        if not g.is_valid:
            g = g.buffer(0)
        if not g.is_empty:
            gs.append(g.buffer(buf, join_style=2))
    return unary_union(gs) if gs else Polygon()


def frozen_keys():
    f = f"{P}/blockout/gold_seqrun_v20/gold_new/rounds/FP2r10c16/keys16.txt"
    return set(x.strip() for x in open(f) if x.strip()) if os.path.exists(f) else set()


def cli(name, detect, fix):
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--only", default="", help="comma list of registry ids / codes the fix may act on (default: all); I1")
    a = ap.parse_args(); t0 = time.time()
    S = json.load(open(a.inp)); ctx = dict(key=a.key, frozen=a.frozen, only=set(x for x in a.only.split(",") if x))
    os.makedirs(a.out, exist_ok=True)
    out_scene = os.path.join(a.out, "scene.json")
    hits0 = detect(S, ctx)
    log = dict(module=name, key=a.key, inp=a.inp, frozen=a.frozen, detect_before=summ(hits0), hits_before=hits0)
    if not a.detect_only:
        if os.path.exists(out_scene):
            sys.exit(f"refuse: {out_scene} exists")
        S2, flog = fix(S, ctx)
        hits1 = detect(S2, ctx)
        log.update(fix=flog, detect_after=summ(hits1), hits_after=hits1)
        json.dump(S2, open(out_scene + ".tmp", "w")); os.replace(out_scene + ".tmp", out_scene)
    log["secs"] = round(time.time() - t0, 1)
    json.dump(log, open(os.path.join(a.out, f"{name}_log.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(key=a.key, before=log["detect_before"], after=log.get("detect_after"), secs=log["secs"])))


def summ(hits):
    c = {}
    for h in hits:
        c[h["code"]] = c.get(h["code"], 0) + 1
    return c
