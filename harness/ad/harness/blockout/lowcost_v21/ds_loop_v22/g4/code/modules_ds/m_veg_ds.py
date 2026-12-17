

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import copy, json, os, re, sys, collections
import numpy as np
C2M = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
GC = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks")
OCD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_seqrun_v20/object_tmpl")
MDS = os.path.dirname(os.path.abspath(__file__))
for p in (C2M, GC, OCD, MDS):
    if p not in sys.path:
        sys.path.insert(0, p)
import w2lib as W
import w7lib as L7
import m_lampveg as LV
import obj_templates as OT
import gclib as GCL
import check_all as CA
import m_vegsplit_ds as VS
import g10_treepole_rules as TP
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

VERSION = "g10_tree_photo_evidence (retains g8v leaf-on and branch pruning)"

SEE_SCENE = float(os.environ.get("VEG_SEE_SCENE", "0.15")); SEE_TREE = float(os.environ.get("VEG_SEE_TREE", "0.30"))
BR_SUP = 1.0; BR_RATIO = 0.6
TREE_RE = re.compile(r"(?<!s)tree|palm|vegetation", re.I)
VEG_RE = re.compile(r"(?<!s)tree|palm|vegetation|shrub|hedge|bush", re.I)
LOWV_RE = re.compile(r"shrub|hedge|bush", re.I)
MIN_VEG = 30; TRUNK_GAP = 1.5; GAP_TRUNK = 0.8; LOW_H = 2.5; SPLIT_MIN = 10.0
OVER_W = 1.0; OVER_TOP = 1.0; BLOCK_Z = 2.5; BLOCK_A = 1.0; LOW_SHARE = 0.15
SEASON_BARE = float(os.environ.get("VEG_SEASON_BARE", "0.6")); SEASON_MIN = int(os.environ.get("VEG_SEASON_MIN", "3"))
GATE_CODES = ("SUP_FLOAT", "SUP_PART", "OOB_ROAD", "TRAJ_HIT")
_C = {}

def cat(o):
    return str(o.get("category", "")).lower()

def is_veg(o):
    return bool(VEG_RE.search(cat(o))) and str(o.get("kind", "static")).lower() in ("static", "") and any(
        b.get("frame", -1) == -1 for b in (o.get("boxes") or []))

def is_tree(o):
    return bool(TREE_RE.search(cat(o))) and not LOWV_RE.search(cat(o))

def real_tmpl(o):
    t = o.get("obj_tmpl")
    if not t:
        return None
    if isinstance(t, dict):
        for it in t.get("items") or []:
            if str(it.get("how", "")) not in ("already_template", "") and str(it.get("template", "")).startswith("tree."):
                return it["template"].split(".", 1)[1], str(it.get("how", ""))
        return None
    return None

def pts(key):
    if ("pts", key) not in _C:
        _C[("pts", key)] = LV.load_pts(key)
    return _C[("pts", key)]

def raw_pts(key):

    if ("raw", key) not in _C:
        f = f"{LV.STG}/{key}/materials/points.npz"
        if not os.path.exists(f):
            _C[("raw", key)] = None
        else:
            from scipy.spatial import cKDTree
            X = np.load(f)["P"].astype(np.float64)
            _C[("raw", key)] = dict(X=X, veg=np.ones(len(X), bool), kd=cKDTree(X[:, :2]))
    return _C[("raw", key)]

def lidar(key):
    if ("lid", key) not in _C:
        try:
            _C[("lid", key)] = W.Lidar(key)
        except Exception:
            _C[("lid", key)] = None
    return _C[("lid", key)]

def find_report(inp, key):
    e = os.environ.get("VEG_OT_REPORT")
    if e and os.path.exists(e):
        return e
    cur = os.path.abspath(inp); seen = set()
    for _ in range(8):
        d = os.path.dirname(cur)
        if d in seen:
            break
        seen.add(d)
        r = os.path.join(d, "obj", "object_report.json")
        if os.path.exists(r):
            return r
        nxt = None
        for cand in (os.path.join(d, "SRC.txt"), os.path.join(os.path.dirname(d), "base", "SRC.txt")):
            if os.path.exists(cand):
                s = open(cand).read().split()[0] if open(cand).read().split() else ""
                if s and os.path.abspath(s) != cur:
                    nxt = s if s.endswith(".json") else os.path.join(s, "scene.json"); break
        if not nxt:
            break
        cur = os.path.abspath(nxt)
    return None

def load_votes(inp, key):
    r = find_report(inp, key)
    if not r:
        return {}, None
    try:
        with open(r) as stream:
            R = json.load(stream)
    except Exception:
        return {}, r
    out = {}
    for it in R.get("items") or []:
        if it.get("family") == "tree" and it.get("votes"):
            oid = str(it.get("id"))
            out[oid] = TP.normalized_votes(out.get(oid, []) + TP.normalized_votes(it["votes"]))
    return out, r

def vote(views, drop=("unclear", "back", "other")):
    labs = [v["label"] for v in views or [] if v["label"] not in drop]
    if not labs:
        return None, 0
    c = collections.Counter(labs).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, c[0][1]
    return c[0][0], c[0][1]

def raster(S, key):
    k = ("ras", key, id(S))
    if k not in _C:
        _C.clear() if len(_C) > 12 else None
        _C[k] = GCL.Raster(S, res=0.25)
    return _C[k]

def slab_z(R, xy, r=0.3):
    q = np.array([[xy[0] + dx, xy[1] + dy] for dx in (-r, 0, r) for dy in (-r, 0, r)], float)
    z = R.ground_z(q); z = z[np.isfinite(z)]
    return float(np.median(z)) if len(z) else None

def ground_at(S, key, xy, trunk_bottom=None):
    z = slab_z(raster(S, key), xy)
    if z is not None:
        return z, "slab"
    L = lidar(key)
    if L is not None and getattr(L, "ok", False):
        g = L.ground_z(np.asarray(xy, float)[:2])
        if g is not None:
            return float(g), "lidar"
    return (trunk_bottom, "trunk") if trunk_bottom is not None else (None, None)

def ent_bottom(o):
    pr = W.G.prims_of(o)
    return min(W.G.prim_zrange(p)[0] for p in pr) if pr else None

def own_cluster_g(P, o, c, s, R, grow=1.0, cell=1.0):

    from scipy import ndimage
    idx, L, a, bb = LV.column(P, c, s, R, grow=grow)
    v = P["veg"][idx]; idx, L = idx[v], L[v]
    if len(idx) < MIN_VEG:
        return None, int(len(idx))
    ij = np.floor((L - L.min(0)) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool); grid[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    tr = LV.trunks_of(o)
    anchor = np.asarray(tr[0]["center"], float)[:2] if tr else c[:2]
    la = (anchor - c[:2]) @ R[:2, :2]
    d = np.linalg.norm(L - la, axis=1)
    if np.min(d) <= 3.0:
        k = int(np.bincount(pl[d <= max(2.0, np.min(d) + 0.01)]).argmax())
    else:
        k = int(np.bincount(pl)[1:].argmax() + 1)
    m = pl == k
    return idx[m], int(len(idx))

def measure(o, P, key=None, S=None):

    mc = LV.main_crown(o)
    if mc is None or P is None:
        return None
    c, s, R, cp = mc
    idx, n = own_cluster_g(P, o, c, s, R)
    if idx is not None and len(idx) >= MIN_VEG:
        return dict(n_veg=n, X=P["X"][idx], I=idx, c=c, s=s, R=R, cp=cp, src="static_sem_veg")

    if key is not None and len(P["kd"].query_ball_point(c[:2], max(s[0], s[1]) / 2 + 1.0)) == 0:
        RP = raw_pts(key)
        if RP is not None:
            ci, L_, a_, b_ = LV.column(RP, c, s, R, grow=1.0)
            if len(ci) >= MIN_VEG:
                g, _ = ground_at(S, key, c[:2]) if S is not None else (None, None)
                if g is not None:
                    ci = ci[RP["X"][ci, 2] > g + 0.5]
                    if len(ci) >= MIN_VEG:
                        return dict(n_veg=int(len(ci)), X=RP["X"][ci], c=c, s=s, R=R, cp=cp, src="raw_lidar")
    return dict(n_veg=n)

def fit_dims(o, m, g):

    X = m["X"]; c, s, R = m["c"], m["s"], m["R"]
    hi = X[X[:, 2] > g + TRUNK_GAP]
    gap = len(hi) >= MIN_VEG and float(np.percentile(X[:, 2], 5)) >= g + GAP_TRUNK
    use = hi if len(hi) >= MIN_VEG else X
    top = float(np.percentile(use[:, 2], 99))
    zb = float(np.percentile(use[:, 2], 5)) if len(hi) >= MIN_VEG else g

    if len(hi) >= MIN_VEG and zb < g + BLOCK_Z:
        hb = X[X[:, 2] > g + BLOCK_Z]
        if len(hb) >= MIN_VEG and (len(hi) - len(hb)) / max(len(hi), 1) < LOW_SHARE:
            use = hb; zb = float(np.percentile(hb[:, 2], 5))
    Lc = (use[:, :2] - c[:2]) @ R[:2, :2]
    l0, l1 = np.percentile(Lc[:, 0], [3, 97]); w0, w1 = np.percentile(Lc[:, 1], [3, 97])
    L = min(float(l1 - l0) + 0.5, float(s[0])); Wd = min(float(w1 - w0) + 0.5, float(s[1]))
    top = min(top + 0.2, float(c[2] + s[2] / 2))
    cxy = c[:2] + R[:2, :2] @ np.array([(l0 + l1) / 2, (w0 + w1) / 2])
    return dict(top=top, zb=zb, L=max(L, 0.6), W=max(Wd, 0.6), cxy=cxy, gap=bool(gap), n=int(len(use)),
                crown_width=float(max(l1 - l0, w1 - w0)), crown_height=float(np.percentile(use[:, 2], 99) - np.percentile(use[:, 2], 5)),
                yaw=float(np.arctan2(R[1, 0], R[0, 0])), lw=float(max(l1 - l0, w1 - w0)), p99=float(np.percentile(use[:, 2], 99)))

def footprint_union(S, pred):
    fps = []
    for o in S["objects"]:
        if not pred(o):
            continue
        if o.get("poly") is not None:
            try:
                p = Polygon(np.asarray(o["poly"], float)[:, :2]).buffer(0)
                if not p.is_empty:
                    fps.append(p)
            except Exception:
                pass
        else:
            for p in W.G.prims_of(o):
                f = W.G.footprint(p).buffer(0)
                if not f.is_empty:
                    fps.append(f)
    return unary_union(fps) if fps else Polygon()

def block_zone(S, key):
    k = ("blk", key, id(S))
    if k not in _C:
        SC = L7.Scene(S, key)
        side = footprint_union(S, lambda o: cat(o) in ("sidewalk",) and o.get("poly") is not None)
        shel = footprint_union(S, lambda o: any(w in cat(o) for w in ("shelter", "bus stop", "canopy", "kiosk")) or cat(o) in W.G.BLD_CATS)
        _C[k] = unary_union([g for g in (SC.road, SC.camz, side, shel) if g is not None and not g.is_empty])
    return _C[k]

def crown_parts(o):
    return [p for p in (o.get("parts") or []) if p.get("role") == "crown" or (p.get("shape") in ("ell", "cone") and p.get("role") != "trunk")]

def tree_type_audit(S, ctx):
    votes, report = load_votes(ctx.get("inp", ""), ctx["key"])
    out = []
    for o in S["objects"]:
        if not is_veg(o) or not any(p.get("shape") == "cone" for p in crown_parts(o)):
            continue
        oid = str(o.get("id")); parent = oid
        for it in (o.get("obj_tmpl") or {}).get("items", []) if isinstance(o.get("obj_tmpl"), dict) else []:
            parent = str(it.get("split_from", parent))
        m = measure(o, pts(ctx["key"]), ctx["key"], S); f = None
        if m and "X" in m:
            g, _ = ground_at(S, ctx["key"], m["c"][:2])
            if g is not None:
                f = fit_dims(o, m, g)
        ev = TP.conifer_evidence(votes.get(parent), f)
        source = re.search(r"conifer via ([\w+]+)", str(o.get("provenance", "")))
        source = source.group(1) if source else "other"
        reasons = list(ev["reasons"])
        if source.startswith(("lidar", "own_")):
            reasons.append("nonphoto_source")
        out.append(dict(code="TREE_TYPE", id=oid, source=source, reasons=reasons, evidence=ev, report=report))
    return out

def detect(S, ctx):
    key = ctx["key"]; P = pts(key); out = []
    out.extend(x for x in tree_type_audit(S, ctx) if x["reasons"])
    BZ = block_zone(S, key)
    for o in S["objects"]:
        if not is_veg(o):
            continue
        oid = str(o.get("id")); parts = o.get("parts") or []
        if TREE_RE.search(cat(o)) and not o.get("obj_tmpl") and any(p.get("shape") == "ell" and max(p["size"]) > 3.0 for p in parts):
            out.append(dict(code="VEG_UNTMPL", id=oid))
        top = max((W.G.prim_zrange(p)[1] for p in W.G.prims_of(o)), default=None); bot = ent_bottom(o)
        if is_tree(o) and top is not None and top - bot >= 3.0 and not LV.trunks_of(o):
            out.append(dict(code="VEG_NOTRUNK", id=oid, h=round(top - bot, 1)))
        for p in crown_parts(o):
            if tuple(np.round(p.get("rgb", (0, 0, 0)), 2)) == tuple(np.round(OT.TWIGS, 2)) and p.get("shape") == "ell":
                out.append(dict(code="VEG_BARE_BALL", id=oid)); break
        m = measure(o, P, key, S)
        if m and "X" in m:
            g, _ = ground_at(S, key, m["c"][:2])
            if g is not None:
                f = fit_dims(o, m, g)
                crown = float(max(m["s"][0], m["s"][1])); ctop = float(m["c"][2] + m["s"][2] / 2)
                if crown > f["lw"] + 0.5 + OVER_W or ctop > f["p99"] + OVER_TOP:
                    out.append(dict(code="VEG_OVER_LIDAR", id=oid, crown=round(crown, 1), lidar_w=round(f["lw"] + 0.5, 1), top=round(ctop, 1),
                                    lidar_top=round(f["p99"], 1)))
        if is_tree(o):
            for p in crown_parts(o):
                Cn = LV.corners(p["center"], p.get("R", np.eye(3)), np.abs(np.asarray(p["size"], float)))
                z0 = float(Cn[:, 2].min())
                g, _ = ground_at(S, key, np.asarray(p["center"], float)[:2])
                if g is None or z0 - g >= BLOCK_Z:
                    continue
                cc = np.asarray(p["center"], float); sz = np.abs(np.asarray(p["size"], float)); Rp = np.asarray(p.get("R", np.eye(3)), float)
                fp = Point(0, 0).buffer(1.0, 16)
                from shapely import affinity
                fp = affinity.scale(fp, sz[0] / 2, sz[1] / 2); yaw = float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0])))
                fp = affinity.translate(affinity.rotate(fp, yaw, origin=(0, 0)), cc[0], cc[1])
                a = fp.intersection(BZ).area
                if a > BLOCK_A:
                    out.append(dict(code="VEG_BLOCK", id=oid, area=round(a, 1), crown_bottom=round(z0 - g, 2))); break
    return out

def rgb_of(key):
    if ("rgb", key) not in _C:
        try:
            import mat360
            d = np.load(mat360.sem_path(key, f"{LV.STG}/{key}/materials/points_static_sem.npz")); c = d["rgb"].astype(float)
            _C[("rgb", key)] = c * 255 if c.max() <= 1.0 else c
        except Exception:
            _C[("rgb", key)] = None
    return _C[("rgb", key)]

def sky_share(key, m):

    C = rgb_of(key)
    if C is None or not m or "I" not in m or len(m["I"]) < MIN_VEG:
        return None, 0
    z = m["X"][:, 2]; up = m["I"][z > np.percentile(z, 40)]
    c = C[up]; br = c.mean(1)
    return float(((c[:, 2] > c[:, 0] + 8) & (br > 140)).mean()), int(len(up))

def prune_bare(q, X, H):

    from scipy.spatial import cKDTree
    if X is None or len(X) < MIN_VEG:
        return 0, 0
    kd = cKDTree(X); Lmax = max(BR_RATIO * H, 1.0); keep = []; segs = []; nc = nd = 0; twigs = []
    for p in q["parts"]:
        r = p.get("role")
        if r == "trunk" or r not in ("branch", "twig"):
            if r == "trunk":
                Rm = np.asarray(p["R"], float); c = np.asarray(p["center"], float); a = Rm[:, 2] * p["size"][2] / 2
                segs.append((c - a, c + a))
            keep.append(p); continue
        if r == "twig":
            twigs.append(p); continue
        Rm = np.asarray(p["R"], float); c = np.asarray(p["center"], float); L = float(p["size"][2]); ax = Rm[:, 2]
        e1, e2 = c - ax * L / 2, c + ax * L / 2
        b0, b1 = (e1, e2) if e1[2] <= e2[2] else (e2, e1); u = (b1 - b0) / max(L, 1e-6)
        ss = np.arange(0.5, L + 1e-6, 0.5); ok = kd.query(b0 + ss[:, None] * u)[0] <= BR_SUP
        Lk = 0.0; miss = 0
        for s_, o_ in zip(ss, ok):
            if o_:
                Lk = float(s_); miss = 0
            else:
                miss += 1
                if miss >= 2:
                    break
        Lk = min(Lk, L, Lmax)
        if Lk < 1.0:
            nd += 1; continue
        if Lk < L - 0.25:
            b1 = b0 + u * Lk; p = dict(p, center=((b0 + b1) / 2).tolist(), size=[p["size"][0], p["size"][1], Lk]); nc += 1
        keep.append(p); segs.append((b0, b1))
    def on_seg(x):
        for a, b in segs:
            ab = b - a; t = np.clip((x - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
            if np.linalg.norm(a + t * ab - x) <= 0.3:
                return True
        return False
    for p in twigs:
        Rm = np.asarray(p["R"], float); c = np.asarray(p["center"], float); L = float(p["size"][2]); ax = Rm[:, 2]
        e1, e2 = c - ax * L / 2, c + ax * L / 2; b0 = e1 if e1[2] <= e2[2] else e2
        if on_seg(b0) and kd.query(c)[0] <= BR_SUP:
            keep.append(p)
        else:
            nd += 1
    q["parts"] = keep
    return nc, nd

def decide(o, vv, f, season_bare, majority_bare=None):

    fallback_bare = season_bare if majority_bare is None else majority_bare
    H = f["top"] - f["foot"] if f else None
    v, nv = vote(vv)
    low = H is not None and (H <= LOW_H or (LOWV_RE.search(cat(o)) and H <= 3.5))
    gap = bool(f and f["gap"])
    elong = bool(f) and max(f["L"], f["W"]) / max(min(f["L"], f["W"]), 0.1) >= 2.5
    if v is not None:
        if v == "palm" and H is not None and H >= 3:
            return "palm", "photo"
        if v == "conifer":
            if TP.conifer_evidence(vv, f)["accepted"]:
                return "conifer", "photo_confirmed"
            sub = TP.broadleaf_fallback(vv, fallback_bare)
            if sub == "bare" and f and f.get("leafon"):
                sub = "broadleaf"
            return sub, "photo_conifer_rejected"
        if v == "bare":
            return ("broadleaf", "photo_bare_leafon_rgb") if (f and f.get("leafon")) else ("bare", "photo")
        if v == "broadleaf":
            if low and not gap and not LV.trunks_of(o):
                return ("hedge" if elong else "shrub"), "photo_tree_low_no_gap"
            return "broadleaf", "photo"
        if v in ("shrub", "hedge"):
            if low:
                return ("hedge" if (v == "hedge" or elong) else "shrub"), "photo+size"
            if (real_tmpl(o) or (None,))[0] == "conifer" or any(p.get("shape") == "cone" for p in crown_parts(o)):
                return TP.broadleaf_fallback(vv, fallback_bare), "conifer_conflicting_shrub_photo"
            return None, "conflict_photo_shrub_tall"
    rt = real_tmpl(o)
    sub, how = (rt[0], "own_tmpl") if rt else (None, None)
    if sub == "conifer" or (sub is None and any(p.get("shape") == "cone" for p in crown_parts(o))):
        sub, how = TP.broadleaf_fallback(vv, fallback_bare), "conifer_without_photo"
    if sub is None and "palm" in cat(o):
        sub, how = "palm", "class"
    if sub is None and is_tree(o) and LV.trunks_of(o) and len(crown_parts(o)) == 1 and crown_parts(o)[0].get("shape") == "ell":
        sub, how = "broadleaf", "own_structure"
    if sub is None and f is not None:
        if low and not gap:
            sub, how = ("hedge" if elong else "shrub"), "lidar_low_no_gap"
        elif gap and not low:
            sub, how = "broadleaf", "lidar_profile"
    if sub == "broadleaf" and season_bare and v is None:
        sub, how = "bare", how + "+season_photo"
    if sub is None:
        return None, "undetermined"
    if sub == "bare" and f and f.get("leafon"):
        return "broadleaf", how + "+leafon_rgb"
    return sub, how

def build(o, sub, f, nid):
    H = f["top"] - f["foot"]; zb = float(np.clip(f["zb"] - f["foot"], 0.0, H - 0.5))
    tr = LV.trunks_of(o)
    d = float(max(tr[0]["size"][:2])) if tr else 2 * max(0.12, 0.05 * min(f["L"], f["W"]))
    d = min(d, 1.0 if sub == "palm" else 0.8)
    txy = np.asarray(f["txy"], float)
    yaw = f["yaw"]; Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    off = (Rz.T @ np.r_[f["cxy"] - txy, 0.0])[:2]
    m = dict(H=H, zb=zb, L=f["L"], W=f["W"], d=d, off=off.tolist(), bare_mode="skeleton")
    if sub == "palm":
        m["keep_crown"] = True
    if sub in ("shrub", "hedge"):
        m["off"] = (0, 0); txy = np.asarray(f["cxy"], float); m["H"] = H
    Pp = OT.tree_parts(sub, m, nid)
    return VS.world(Pp, [float(txy[0]), float(txy[1]), float(f["foot"])], Rz)

def gate_items(S):

    R = GCL.Raster(S, res=0.25); ents = CA.entity_list(S); viol = []; st = {}
    CA.sup_checks(S, R, viol, st, ents)
    try:
        CA.road_checks(S, R, viol, st, ents)
    except Exception as e:
        st["road_err"] = str(e)[:200]
    out = collections.Counter()
    for v in viol:
        if v["severity"] == "gate" and v["check"] in GATE_CODES:
            out[(v["id"], v["check"])] += 1
    return out

def apply_tmpl(q, sub, how, f, nid, extra=None):
    q["parts"] = build(q, sub, f, nid)
    for b in q.get("boxes") or []:
        if b.get("frame", -1) == -1:
            b["R"] = np.eye(3).tolist()
    LV.refit_box(q)
    it = dict(item=nid, template=f"tree.{sub}", how=f"g5v_{how}", confidence=1.0 if how.startswith("photo") else 0.5, n_pts=f.get("n"))
    if extra:
        it.update(extra)
    q["obj_tmpl"] = dict(version=VERSION, family="tree", items=[it])
    prov = q.get("provenance") if isinstance(q.get("provenance"), dict) else {"orig": q.get("provenance")}
    q["provenance"] = dict(prov, g5v_veg=f"{sub} via {how}; crown {f['L']:.1f}x{f['W']:.1f} top {f['top'] - f['foot']:.1f} m (LiDAR n={f.get('n')})")

def fix(S, ctx):
    key = ctx["key"]; P = pts(key)
    S2 = copy.deepcopy(S)
    votes, rep = load_votes(ctx.get("inp", ""), key)
    lab = collections.Counter()
    for o in S2["objects"]:
        if is_veg(o):
            v, _ = vote(votes.get(str(o.get("id"))))
            if v in ("bare", "broadleaf"):
                lab[v] += 1
    nd = lab["bare"] + lab["broadleaf"]
    season_bare = nd >= SEASON_MIN and lab["bare"] / nd >= SEASON_BARE
    log = dict(report=rep, n_voted=len(votes), season=dict(bare=lab["bare"], broadleaf=lab["broadleaf"], leafless=bool(season_bare)),
               items=[], how=collections.Counter())
    newobjs = []; groups = {}
    MC = {}; sky = {}; sw = sn = 0.0
    for o in S2["objects"]:
        if not is_veg(o):
            continue
        oid = str(o.get("id")); v, _ = vote(votes.get(oid))
        if v == "bare" or (season_bare and v is None and is_tree(o)):
            MC[oid] = measure(o, P, key, S2); sh, nu = sky_share(key, MC[oid])
            if sh is not None:
                sky[oid] = sh; sw += sh * nu; sn += nu
    leafoff = (sw / sn >= SEE_SCENE) if sn > 0 else True
    log["see_through"] = dict(scene_sky=round(sw / sn, 3) if sn else None, n_pts=int(sn), leafoff_confirmed=bool(leafoff),
                              trees={k_: round(v_, 3) for k_, v_ in sky.items()})
    lon = set() if leafoff else {k_ for k_, v_ in sky.items() if v_ < SEE_TREE}
    log["TREE_TYPE_before"] = tree_type_audit(S, ctx)
    log["prune"] = []
    for o in S2["objects"]:
        if not is_veg(o):
            newobjs.append(o); continue
        oid = str(o.get("id")); rec = dict(id=oid, cat=cat(o))
        m = MC[oid] if oid in MC else measure(o, P, key, S2)
        tr = LV.trunks_of(o)
        mc = LV.main_crown(o)
        if mc is None:
            rec["result"] = "no crown part"; newobjs.append(o); log["items"].append(rec); log["how"]["no_crown"] += 1; continue
        c, s, R, cp = mc
        txy = np.asarray(tr[0]["center"], float)[:2] if tr else c[:2]
        tb = (np.asarray(tr[0]["center"], float)[2] - tr[0]["size"][2] / 2) if tr else ent_bottom(o)
        g, gsrc = ground_at(S2, key, txy, tb)
        f = None
        if m and "X" in m and g is not None:
            f = fit_dims(o, m, g); f["foot"] = g; f["gsrc"] = gsrc; f["src"] = m.get("src")
            if tr:
                f["zb"] = max(f["zb"], float(c[2] - s[2] / 2))
                f["zb"] = min(f["zb"], f["top"] - 0.5)

            f["txy"] = txy if tr else f["cxy"]
            f["leafon"] = oid in lon

        if f and is_tree(o) and max(s[0], s[1]) >= SPLIT_MIN:
            try:
                ci = LV.column(P, c, s, R)[0]; ci = ci[P["veg"][ci]]
                trees, why = VS.split_one(o, ci, P, lidar(key))
            except Exception as e:
                trees, why = None, f"split error {e}"
            if trees and len(trees) > 1:
                sub0, how0 = decide(o, votes.get(oid), f, season_bare, lab["bare"] > lab["broadleaf"])
                sub0 = sub0 or TP.broadleaf_fallback(votes.get(oid), lab["bare"] > lab["broadleaf"])
                ids = []
                for k, t in enumerate(trees):
                    q = copy.deepcopy(o); nid = f"{oid}_v{k}"; q["id"] = nid
                    gz, gs2 = ground_at(S2, key, t["foot"][:2], t["foot"][2])
                    mm = t["m"]; foot = gz if gz is not None else t["foot"][2]
                    ft = dict(top=t["foot"][2] + mm["H"], zb=t["foot"][2] + mm["zb"], L=mm["L"], W=mm["W"], foot=foot, yaw=0.0,
                              txy=np.asarray(t["foot"][:2], float), cxy=np.asarray(t["foot"][:2], float) + np.asarray(mm["off"], float), n=t["n"])

                    ft["crown_width"] = max(float(mm["L"]), float(mm["W"]))
                    ft["crown_height"] = float(mm["H"] - mm["zb"])
                    subk, howk = sub0, how0
                    if subk == "conifer" and not TP.conifer_evidence(votes.get(oid), ft)["accepted"]:
                        subk, howk = TP.broadleaf_fallback(votes.get(oid), lab["bare"] > lab["broadleaf"]), "split_conifer_rejected"
                    apply_tmpl(q, subk, "photo_confirmed_split" if subk == "conifer" else "lidar_split_" + str(howk),
                               ft, nid, dict(split_from=oid))
                    newobjs.append(q); ids.append(nid)
                groups[oid] = (o, ids); rec.update(result="split", n=len(ids), sub=sub0); log["items"].append(rec); log["how"]["split"] += 1
                continue
        sub, how = decide(o, votes.get(oid), f, season_bare, lab["bare"] > lab["broadleaf"])
        rec.update(sub=sub, how=how, n_veg=(m or {}).get("n_veg"))
        if f is None and sub in ("broadleaf", "bare") and any(p.get("shape") == "cone" for p in crown_parts(o)) and g is not None:

            f = dict(top=float(c[2] + s[2] / 2), zb=float(c[2] - s[2] / 2), foot=g,
                     L=float(s[0]), W=float(s[1]), yaw=float(np.arctan2(R[1, 0], R[0, 0])),
                     txy=txy, cxy=c[:2], n=0)
        if sub is None or f is None:

            rec["result"] = "kept (" + ("no LiDAR crown" if f is None else how) + ")"; newobjs.append(o)
            log["items"].append(rec); log["how"][rec["result"]] += 1; continue
        q = copy.deepcopy(o)
        if sub == "bare" and m and "X" in m:

            Xc = m["X"]; dd = np.linalg.norm(Xc[:, :2] - np.asarray(f["txy"], float), axis=1)
            if (dd <= 1.5).sum() < 5:
                ij = np.floor(Xc[:, :2]).astype(int); u_, cnt = np.unique(ij, axis=0, return_counts=True)
                f["txy"] = u_[cnt.argmax()] + 0.5; rec["trunk_moved"] = True
        apply_tmpl(q, sub, how, f, oid)
        if sub == "bare" and m and "X" in m:
            nc, nd_ = prune_bare(q, m["X"], f["top"] - f["foot"]); LV.refit_box(q)
            if nc or nd_:
                log["prune"].append(dict(id=oid, cut=nc, dropped=nd_))
        newobjs.append(q); groups[oid] = (o, [oid]); rec["result"] = "templated"; log["how"][f"{sub}:{how}"] += 1
        log["items"].append(rec)
    S2["objects"] = newobjs

    try:
        g0 = gate_items(S); g1 = gate_items(S2)

        Rr = GCL.Raster(S2, res=0.25); nre = 0
        idx_of = {str(x.get("id")): k for k, x in enumerate(S2["objects"])}
        for oid, (o, ids) in groups.items():
            for i in ids:
                if g1[(i, "SUP_FLOAT")] <= g0[(oid, "SUP_FLOAT")]:
                    continue
                q = S2["objects"][idx_of[i]]
                gaps = [CA.prim_ground_gap(p, Rr)[0] for p in W.G.prims_of(q)]
                gaps = [x for x in gaps if np.isfinite(x)]
                if not gaps or min(gaps) <= 0.01:
                    continue
                dz = min(gaps) + 0.02
                tr_ = [p for p in q.get("parts") or [] if p.get("role") == "trunk"]
                if tr_:
                    for p in tr_:
                        pp = [x for x in W.G.prims_of(dict(parts=[p], boxes=[], kind="static", category=q.get("category")))]
                        gp = CA.prim_ground_gap(pp[0], Rr)[0] if pp else np.nan
                        if not np.isfinite(gp) or gp <= 0.01:
                            continue
                        dz = gp + 0.02
                        c = np.asarray(p["center"], float); sz = np.asarray(p["size"], float)
                        p["center"] = [float(c[0]), float(c[1]), float(c[2] - dz / 2)]; p["size"] = [float(sz[0]), float(sz[1]), float(sz[2] + dz)]
                else:
                    for p in q.get("parts") or []:
                        c = np.asarray(p["center"], float); p["center"] = [float(c[0]), float(c[1]), float(c[2] - dz)]
                LV.refit_box(q); nre += 1
        log["relanded_trunks"] = nre
        if nre:
            g1 = gate_items(S2)
        byid0 = collections.Counter(); byid1 = collections.Counter()
        for (i, c_), n in g0.items():
            byid0[(i, c_)] += n
        for (i, c_), n in g1.items():
            byid1[(i, c_)] += n
        bad = []
        for oid, (o, ids) in groups.items():
            for c_ in GATE_CODES:
                if sum(byid1[(i, c_)] for i in ids) > byid0[(oid, c_)]:
                    bad.append((oid, c_)); break
        def revert(S_, badset):
            drop = set()
            for oid in badset:
                drop |= set(groups[oid][1])
            objs = [x for x in S_["objects"] if str(x.get("id")) not in drop]
            return dict(S_, objects=objs + [groups[oid][0] for oid in badset])
        done = set()
        if bad:
            done = {b[0] for b in bad}; S2 = revert(S2, done)

        gid = {i: oid for oid, (o, ids) in groups.items() for i in ids}
        def bbox(o):
            P = W.G.prims_of(o, static_only=False)
            if not P:
                return None
            V_ = np.vstack([W.G.prim_vertices(p) for p in P]); return V_.min(0), V_.max(0)
        byid_obj = {str(x.get("id")): x for x in S["objects"]}
        nb = []
        for _r in range(3):
            g2 = gate_items(S2); extra = set()
            for (i, c_), n in g2.items():
                if n > g0.get((i, c_), 0):
                    if i in gid and gid[i] not in done:
                        extra.add(gid[i]); continue
                    if i in gid or i not in byid_obj:
                        continue
                    bb = bbox(byid_obj[i])
                    if bb is None:
                        continue
                    for oid, (o, ids) in groups.items():
                        if oid in done:
                            continue
                        b2 = bbox(o)
                        if b2 is not None and np.all(b2[0] <= bb[1] + 0.1) and np.all(b2[1] >= bb[0] - 0.1):
                            extra.add(oid); nb.append(dict(id=oid, for_entity=i, gate=c_))
            if not extra:
                break
            done |= extra; S2 = revert(S2, extra)
        log["revert"] = dict(n=len(done), items=[dict(id=a, gate=b) for a, b in bad], neighbour=nb)
    except Exception as e:
        log["revert_error"] = str(e)[:300]
    from _g12_entity_guard_ds import guard
    S2, log["registry_guard"] = guard(S, S2, ctx["key"], ctx.get("out"),
                                      groups=[[oid, *ids] for oid, (_, ids) in groups.items()])
    log["TREE_TYPE_after"] = tree_type_audit(S2, ctx)
    log["how"] = dict(log["how"])
    return S2, log

if __name__ == "__main__":

    _a = sys.argv
    if "--in" in _a:
        _inp = _a[_a.index("--in") + 1]
        _fix = fix
        fix = lambda S, ctx: _fix(S, dict(ctx, inp=_inp, out=_a[_a.index("--out") + 1]))
        _detect = detect
        detect = lambda S, ctx: _detect(S, dict(ctx, inp=_inp))
    W.cli("m_veg_ds", detect, fix)
