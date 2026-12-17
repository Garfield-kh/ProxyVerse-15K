#!/usr/bin/env python
"""f16_traj (final16_fix, #34): GT trajectories vs static solids on the FINAL merged scene (after gn_merge + tree_yield).

Hard boxes: every per-frame box of the dataset GT tracks of ego / vehicles / cyclists (labels objects_gt.json + cameras.json, exactly
traj_replay_check.load_tracks; parked = non-moving tracks are included), plus every box of the scene's own vehicle objects (dynamic or
static; category in VEH).  Pedestrians are not used here (traj_clip handles them for buildings).

A. Buildings (category building / house) -- traj_clip rule, its functions imported unchanged:
   zone = hard box grown by GROW (0.3 m, traj_clip.GROW).  INFERRED box parts: cheapest whole-face retreat (traj_clip.retreat; < 2 m left
   -> removed); inferred poly prisms: traj_clip.poly_retreat; then traj_clip.cleanup (small / thin / detached inferred leftovers, thin3).
   Observed parts, cylinders and observed poly prisms are only logged ("observed_hit").
B. Non-building static prisms with a height (fences, walls, hedges / vegetation boundaries, billboards ...; ground-like stuff such as
   road / sidewalk / curb / terrain is excluded): a prism is hit when an UNGROWN hard box enters it in 3-D.  The cut region is the union of
   the GROWN footprints of those boxes.  LiDAR check: the static semantic cloud (materials/points_static_sem.npz) is searched for points of
   the prism's own class inside (cut region & prism footprint) within the prism's z range.
     * zero own-class points -> the prism is not measured there: footprint := footprint - cut region (shapely difference).  Every
       remaining piece becomes its own object (id + "_y<k>", same attributes, z from the nearest original vertex); pieces < MIN_PIECE m2
       (0.5) are dropped as fragments.
     * own-class points present -> logged only ("observed_hit", with the point count): the GT box or the prism needs a human look.
   Prisms whose class has no semantic label (or scenes without the cloud) are logged only.
  python f16_traj.py --in SCENE.json --out OUT.json [--key KEY] [--log LOG.json]
  (key defaults to the directory name two levels above SCENE: .../<key>/ty/scene.json)
"""
import argparse, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/checks'))
import traj_replay_check as TR
import traj_clip as TC
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

GROW = TC.GROW
MIN_PIECE = 0.5
VEH = {"car", "truck", "bus", "trailer", "van", "vehicle", "motorcycle", "bicycle", "construction_vehicle", "emergency_vehicle"}
GROUNDLIKE = {"road", "sidewalk", "curb", "terrain", "ground", "crosswalk", "marking", "parking", "driveway", "lane", "grass", "path"}
# own LiDAR class of a barrier category (names of points_static_sem seg_classes)
OWN = {"vegetation": ("vegetation",), "hedge": ("vegetation",), "shrub": ("vegetation",), "bush": ("vegetation",),
       "wall": ("wall", "fence"), "fence": ("fence", "wall"), "barrier": ("fence", "wall"), "guard_rail": ("fence",),
       "billboard": ("traffic_sign",), "sign": ("traffic_sign",), "pole": ("pole",)}
SQ = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])


def hard_boxes(S, key):
    out = []                                            # (frame, tid, cat, center, R, size)
    boxes, nF, _ = TR.load_tracks(key)
    for (f, tid, cat, cls, mv, c, R, sz) in boxes:
        if cat in ("ego", "vehicle", "cyclist"):
            out.append((f, tid, cat, c, R, sz))
    for o in S["objects"]:
        if str(o.get("category", "")).lower() in VEH and o.get("kind") in ("dynamic", "static"):
            for b in o.get("boxes") or []:
                out.append((b.get("frame", -1), "scene:" + str(o["id"]), "vehicle", np.asarray(b["center"], float), np.asarray(b["R"], float),
                            np.abs(np.asarray(b["size"], float))))
    return out


def foot(c, R, sz, g):
    return Polygon(c[:2] + (SQ * (sz[:2] + 2 * g)) @ R[:2, :2].T)


def aabb(c, R, sz, g):
    C = c + (TR.CORN * (sz + 2 * g)) @ R.T
    return C.min(0), C.max(0)


def pack(B, g):
    L = [(b, *aabb(b[3], b[4], b[5], g)) for b in B]
    return dict(L=L, LO=np.array([x[1] for x in L]).reshape(-1, 3), HI=np.array([x[2] for x in L]).reshape(-1, 3))


def cand(H, lo, hi):
    if not len(H["L"]):
        return []
    idx = np.where(np.all(H["LO"] <= hi, 1) & np.all(H["HI"] >= lo, 1))[0]
    return [H["L"][i] for i in idx]


# ---------------------------------------------------------------- A: buildings (traj_clip rule)
def fix_buildings(S, HB, log):
    rep = dict(changed=[], removed=[], orphan_removed=[], dropped_entities=[], observed_hits=[], poly_or_cyl_hits=[], cleanup=[], cut_m3=0.0)
    th0 = TC.thin3_ids(S); g0 = {}
    for o in S["objects"]:
        if not TR.is_bld(o):
            continue
        if not o.get("parts"):
            Sd = TR.solids(o)
            if not Sd:
                continue
            lo = np.min([TR.s_aabb(s)[0] for s in Sd], 0); hi = np.max([TR.s_aabb(s)[1] for s in Sd], 0)
            bad = []; trs = set()
            for (b, blo, bhi) in cand(HB, lo, hi):
                if True:
                    X = TC.box_points(b[3], b[4], b[5], GROW); m = np.zeros(len(X), bool)
                    for s_ in Sd:
                        m |= TR.inside(s_, X)
                    if m.any():
                        bad.append(X[m]); trs.add(b[1])
            if not bad:
                continue
            info = dict(id=o["id"], part="poly" if "poly" in o else "box", n_pts=int(sum(len(x) for x in bad)), tracks=sorted(trs)[:8])
            if "poly" in o and TC.poly_inferred(o):
                V = np.asarray(o["poly"], float); V2, a = TC.poly_retreat(V[:, :2], np.concatenate(bad)[:, :2])
                h = float(o.get("height") or 0); A0 = TC.poly_area(V[:, :2])
                if V2 is None:
                    rep["removed"].append(dict(info, **a, cut_m3=round(A0 * h, 1))); rep["cut_m3"] += A0 * h
                    o["_drop"] = True; rep["dropped_entities"].append(o["id"])
                else:
                    z = V[0, 2] if V.shape[1] > 2 else None
                    o["poly"] = [[float(x), float(y)] + ([float(z)] if z is not None else []) for x, y in V2]
                    o["evidence_f16_traj"] = a
                    cut = (A0 - TC.poly_area(V2)) * h; rep["cut_m3"] += cut; rep["changed"].append(dict(info, **a, cut_m3=round(cut, 1)))
            else:
                rep["observed_hits"].append(dict(info, kind="poly" if "poly" in o else "box"))
            continue
        g0[o["id"]] = TC.n_groups(o["parts"])
        new = []; changed = False; body_before = [p for p in o["parts"] if TC.is_body(p) and "center" in p]
        for p in o["parts"]:
            if "center" not in p:
                new.append(p); continue
            C = np.asarray(p["center"], float) + (TR.CORN * np.abs(np.asarray(p["size"], float))) @ np.asarray(p["R"], float).T
            plo, phi = C.min(0), C.max(0); Us = []; trs = set()
            for (b, blo, bhi) in cand(HB, plo, phi):
                U, s = TC.part_local(p, TC.box_points(b[3], b[4], b[5], GROW))
                if len(U):
                    Us.append(U); trs.add(b[1])
            if not Us:
                new.append(p); continue
            U = np.concatenate(Us); s = np.abs(np.asarray(p["size"], float))
            info = dict(id=o["id"], part=p.get("name"), provenance=p.get("provenance"), shape=p.get("shape", "box"), n_pts=int(len(U)), tracks=sorted(trs)[:8])
            if not TC.is_inferred(p) or p.get("shape", "box") != "box":
                (rep["observed_hits"] if not TC.is_inferred(p) else rep["poly_or_cyl_hits"]).append(info); new.append(p); continue
            p2, a = TC.retreat(p, U, s); changed = True; vol0 = float(np.prod(s))
            if p2 is None:
                rep["removed"].append(dict(info, **a, cut_m3=round(vol0, 1))); rep["cut_m3"] += vol0
            else:
                cut = vol0 - float(np.prod(p2["size"])); rep["cut_m3"] += cut; rep["changed"].append(dict(info, **a, cut_m3=round(cut, 1))); new.append(p2)
        if not changed:
            continue
        body_after = [p for p in new if TC.is_body(p) and "center" in p]; keep = []
        for p in new:
            if TC.is_body(p) or "center" not in p:
                keep.append(p); continue
            c = np.asarray(p["center"], float)[None]
            def near(bl):
                return any(np.all(np.abs((c - np.asarray(q["center"], float)) @ np.asarray(q["R"], float)) <= np.abs(np.asarray(q["size"], float)) / 2 + 0.5) for q in bl)
            if near(body_before) and not near(body_after):
                rep["orphan_removed"].append(dict(id=o["id"], part=p.get("name"))); continue
            keep.append(p)
        if body_after:
            o["parts"] = keep; o["boxes"] = [TC.env([x for x in keep if "center" in x])]
        else:
            o["_drop"] = True; rep["dropped_entities"].append(o["id"])
    S["objects"] = [o for o in S["objects"] if not o.get("_drop")]
    TC.cleanup(S, rep, g0, th0)
    frag = []
    for o in S["objects"]:
        if o["id"] in g0 and any(c["id"] == o["id"] for c in rep["changed"] + rep["removed"]):
            g1 = TC.n_groups(o.get("parts") or [])
            if g1 > g0[o["id"]]:
                frag.append(dict(id=o["id"], groups_before=g0[o["id"]], groups_after=g1))
    th1 = TC.thin3_ids(S)
    rep.update(cut_m3=round(rep["cut_m3"], 1), fragments_new=frag, thin3_new=sorted(th1 - th0))
    for k in ("changed", "removed", "dropped_entities", "orphan_removed", "cleanup"):
        for x in rep[k]:
            log.append(dict(step="bld", what=k, **(x if isinstance(x, dict) else dict(id=x))))
    for x in rep["observed_hits"] + rep["poly_or_cyl_hits"]:
        log.append(dict(step="bld", what="observed_hit", **x))
    for x in frag:
        log.append(dict(step="bld", what="fragment_new", **x))
    for x in rep["thin3_new"]:
        log.append(dict(step="bld", what="thin3_new", id=x))
    return rep


# ---------------------------------------------------------------- B: non-building prisms
def load_sem(key):
    f = f"{TR.STG}/{key}/materials/points_static_sem.npz"
    if not os.path.exists(f):
        return None
    d = np.load(f); names = [str(x) for x in d["seg_classes"]]
    return d["xyz"].astype(float), d["sem"].astype(int), names


def is_barrier(o):
    c = str(o.get("category", "")).lower()
    return ("poly" in o and o.get("height") is not None and float(o.get("height") or 0) > 0 and c not in GROUNDLIKE
            and not TR.is_bld(o) and c not in VEH and o.get("kind") not in ("dynamic", "human"))


def fix_barriers(S, HBraw, sem, log):
    from scipy.spatial import cKDTree
    n_cut = n_obs = n_drop = 0; new_objs = []; drop = set()
    for o in S["objects"]:
        if not is_barrier(o):
            continue
        V = np.asarray(o["poly"], float)
        if len(V) < 3:
            continue
        Pg = Polygon(V[:, :2]).buffer(0)
        z0 = float(V[:, 2].min()) if V.shape[1] > 2 else 0.0; z1 = z0 + float(o["height"])
        s = ("prism", V[:, :2], z0, z1); lo, hi = TR.s_aabb(s)
        hits = []
        for (b, blo, bhi) in cand(HBraw, lo, hi):
            X = b[3] + (TR.grid() * b[5]) @ b[4].T
            if TR.inside(s, X).any():
                hits.append(b)
        if not hits:
            continue
        cut = unary_union([foot(b[3], b[4], b[5], GROW) for b in hits])
        reg = Pg.intersection(cut)
        cat = str(o.get("category")).lower(); own = OWN.get(cat)
        rec = dict(step="barrier", id=o["id"], category=cat, height=round(z1 - z0, 2), n_box_hits=len(hits),
                   tracks=sorted({b[1] for b in hits})[:8], frames=[min(b[0] for b in hits), max(b[0] for b in hits)],
                   cut_area_m2=round(reg.area, 2), area_before=round(Pg.area, 2), provenance=o.get("provenance"))
        if sem is None or not own:
            rec.update(what="observed_hit", why="no semantic cloud / no own LiDAR class for this category"); log.append(rec); n_obs += 1; continue
        X, L, names = sem; ids = [names.index(n) for n in own if n in names]
        m = np.isin(L, ids) & (X[:, 2] >= z0) & (X[:, 2] <= z1)
        if reg.is_empty:
            m[:] = False
        else:
            m &= (X[:, 0] >= reg.bounds[0]) & (X[:, 0] <= reg.bounds[2]) & (X[:, 1] >= reg.bounds[1]) & (X[:, 1] <= reg.bounds[3])
        npts = 0
        if np.any(m):
            from shapely import contains_xy
            npts = int(contains_xy(reg, X[m, 0], X[m, 1]).sum())
        rec["own_class_pts_in_cut"] = npts; rec["own_classes"] = list(own)
        if npts > 0:
            rec.update(what="observed_hit", why="own-class LiDAR points inside the cut region: GT box or prism needs review"); log.append(rec); n_obs += 1; continue
        rest = Pg.difference(cut)
        pieces = [q for q in (getattr(rest, "geoms", [rest]) if not rest.is_empty else []) if q.geom_type == "Polygon"]
        kept = [q for q in pieces if q.area >= MIN_PIECE]
        kd = cKDTree(V[:, :2])
        drop.add(o["id"])
        for k, q in enumerate(sorted(kept, key=lambda q: -q.area)):
            xy = np.asarray(q.exterior.coords)[:-1]
            z = V[kd.query(xy)[1], 2] if V.shape[1] > 2 else np.zeros(len(xy))
            o2 = copy.deepcopy(o); o2["id"] = f"{o['id']}_y{k}"
            o2["poly"] = [[round(float(a), 4), round(float(b_), 4), round(float(c), 4)] for (a, b_), c in zip(xy, z)]
            o2["f16_traj"] = dict(rule="barrier yields to GT tracks (no own-class LiDAR in the cut)", parent=o["id"], piece=k)
            new_objs.append(o2)
        rec.update(what="cut" if kept else "removed", pieces_after=[round(q.area, 2) for q in kept], fragments_dropped=[round(q.area, 2) for q in pieces if q.area < MIN_PIECE],
                   area_after=round(sum(q.area for q in kept), 2))
        log.append(rec); n_cut += 1; n_drop += 0 if kept else 1
    if drop:
        S["objects"] = [o for o in S["objects"] if o["id"] not in drop] + new_objs
    return dict(n_cut=n_cut, n_observed=n_obs, n_removed=n_drop)


def traj_fix(S, key, log):
    """modify scene dict S in place; append records to log (list).  -> summary dict"""
    t0 = time.time()
    B = hard_boxes(S, key)
    HB = pack(B, GROW); HBraw = pack(B, 0.0)
    rb = fix_buildings(S, HB, log)
    bb = fix_barriers(S, HBraw, load_sem(key), log)
    summ = dict(step="f16_traj_summary", key=key, n_hard_boxes=len(B), bld_changed=len(rb["changed"]), bld_removed=len(rb["removed"]),
                bld_dropped_entities=len(rb["dropped_entities"]), bld_cleanup=len(rb["cleanup"]), bld_cut_m3=rb["cut_m3"],
                bld_observed_hits=len(rb["observed_hits"]), bld_poly_or_cyl_hits=len(rb["poly_or_cyl_hits"]), bld_fragments_new=len(rb["fragments_new"]),
                bld_thin3_new=rb["thin3_new"], barrier_cut=bb["n_cut"], barrier_removed=bb["n_removed"], barrier_observed=bb["n_observed"],
                sec=round(time.time() - t0, 1))
    log.append(summ)
    return summ


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=""); ap.add_argument("--log", default="")
    a = ap.parse_args()
    key = a.key or os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.inp))))
    S = json.load(open(a.inp)); log = []
    s = traj_fix(S, key, log)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S, open(a.out, "w"))
    json.dump(log, open(a.log or os.path.splitext(a.out)[0] + "_traj_log.json", "w"), indent=1, default=str)
    print(json.dumps(s, default=str))


if __name__ == "__main__":
    main()
