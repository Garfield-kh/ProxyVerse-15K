#!/usr/bin/env python
"""sv_detect (FINAL121_SV) -- DETECTOR: GT objects seen by the side cameras (unoccluded) that the gold scene does not have.

Input: a scene.json + the scene's objects_gt_360.json + cameras_mv.json + labels points/ (360 deg LiDAR, label world).
Per GT object with side visibility (objects_gt_360 'vis' on a non-front camera):
  occlusion (same rule as code/multiview_v24/occl.py): per (side cam, frame) in the FOV test, the label-frame LiDAR sweep -> camera ->
  min-depth grid (8 px cells); inside the box's 2D bbox a cell occludes if its nearest point is > 0.7 m in front of the box's nearest corner;
  visible if >= 3 cells have points and the occluded share < 0.6.  nf = max over side cams of the unoccluded frame count.
  tier: H nf = 0 | A min range < 15 m and nf >= 10 | B < 30 m and nf >= 3 | C otherwise (min range = min over the track of the planar
  distance to the front-camera path).
  match against the scene: same GT id (gold id aliases) -> 'id'; else (vehicles) median centre distance over shared frames to the
  nearest scene vehicle / rider < 2.5 m -> 'dist'; (cones / barriers / other) to the nearest scene object of the same family < 1.0 m.
  missing = not matched.  ridden two-wheelers: nuScenes attribute cycle.with_rider (majority over the object's annotations, cache
  R/FINAL121_SV/cars/_cache/nus_cycle_attr.json made by nus_cycle_attr.py); Waymo class 'cyclist' is always ridden.
  side-only people (kind human, only_side) are counted, never added.
Output (import detect(key, scene) or CLI):  {key, missing:[rows], counts:{...}, side_people, ...}
  python sv_detect.py --key K --scene SCENE.json [--gt360 F] [--out OUT.json] [--occ_cache DIR]
No scene ids; thresholds are the occl.py / gt360.py ones."""
import argparse, collections, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
def _seq_dir(ds, c, P=None):   # sequence label pack: labels/<ds>/<seq> (production layout) or $PV_SEQ_LABELS (default labels/_seqrun_v19)/<ds>/<seq>
    P = P or os.environ['V2B_PROJ']; a = f"{P}/labels/{ds}/{c}"
    return a if os.path.isdir(a) else (os.environ.get('PV_SEQ_LABELS') or f"{P}/labels/_seqrun_v19") + f"/{ds}/{c}"

CELL = 8
SGN = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
ATTR_CACHE = f"{C.G}/gold_new/rounds/FINAL121_SV/cars/_cache/nus_cycle_attr.json"


def family(cls):
    c = str(cls)
    if c in C.TWO_WHEEL:
        return "two_wheeler"
    if c == "cyclist":
        return "cyclist"
    if c.startswith("vehicle") or c == "vehicle":
        return "vehicle"
    if c in C.OTHER_CONE:
        return "cone"
    if c in C.OTHER_BARRIER:
        return "barrier"
    if c.startswith("human") or c == "pedestrian":
        return "human"
    if c.startswith("movable_object") or c.startswith("static_object"):
        return "other"
    return None


def occlusion(key, objs, cache_dir=None):
    """{gt id: {cam: n unoccluded frames}} for every object with side visibility (occl.py rule, all classes)"""
    ds, clip = key.split("_", 1); FRONT = "FRONT" if ds == "waymo" else "CAM_FRONT"
    cf = f"{cache_dir}/occ_{key}.json" if cache_dir else None
    want = [o for o in objs if family(o["cls"]) not in (None,) and any(ch != FRONT for ch in (o.get("vis") or {}))]
    if cf and os.path.exists(cf):
        d = json.load(open(cf))
        if all(str(o["id"]) in d for o in want):
            return {int(k) if str(k).isdigit() else k: v for k, v in d.items()}
    cm = json.load(open(f"{C.MV}/{ds}/{clip}/cameras_mv.json")); pdir = f"{_seq_dir(ds, clip, C.P)}/points"
    need = collections.defaultdict(list)
    for o in want:
        for t in o["track"]:
            for ch in o["vis"]:
                if ch != FRONT:
                    need[(t["f"], ch)].append((o["id"], t))
    pts = {}; grids = {}; res = {o["id"]: {} for o in want}
    for (f, ch), lst in sorted(need.items()):
        if f not in pts:
            fn = f"{pdir}/{f:05d}.npz"
            if not os.path.exists(fn):
                pts[f] = None
            else:
                d = np.load(fn); pts[f] = d["xyz_cm"].astype(np.float64) * 0.01 + d["origin"]
            for ff in [x for x in pts if x < f - 2]:      # frames are visited in order; keep memory small
                pts.pop(ff, None)
        X = pts.get(f)
        if X is None:
            continue
        c = cm["cams"][ch]; K = np.array(c["K"]); W, H = c["W"], c["H"]; w2c = np.linalg.inv(np.array(c["frames"][f]["c2w"]))
        if (f, ch) not in grids:
            Xc = X @ w2c[:3, :3].T + w2c[:3, 3]; m = Xc[:, 2] > 0.5; Xc = Xc[m]; u = Xc @ K.T; u = u[:, :2] / u[:, 2:3]
            ok = (u[:, 0] >= 0) & (u[:, 0] < W) & (u[:, 1] >= 0) & (u[:, 1] < H)
            gw, gh = (W + CELL - 1) // CELL, (H + CELL - 1) // CELL; g = np.full(gh * gw, np.inf)
            np.minimum.at(g, (u[ok, 1] // CELL).astype(int) * gw + (u[ok, 0] // CELL).astype(int), Xc[ok, 2]); grids = {(f, ch): g.reshape(gh, gw)}
        g = grids[(f, ch)]
        for oid, t in lst:
            Xb = (np.asarray(t["R"]) @ (SGN * np.asarray(t["size"])).T).T + np.asarray(t["center"]); Xbc = Xb @ w2c[:3, :3].T + w2c[:3, 3]
            if (Xbc[:, 2] < 0.5).any() or t.get("npts", 0) < 1:
                continue
            cc = w2c[:3, :3] @ np.asarray(t["center"]) + w2c[:3, 3]; uc = K @ cc; uc = uc[:2] / uc[2]
            if not (0.5 < cc[2] < 60 and 0 <= uc[0] < W and 0 <= uc[1] < H):
                continue
            u = Xbc @ K.T; u = u[:, :2] / u[:, 2:3]
            x0, y0 = np.clip(u.min(0), 0, [W - 1, H - 1]); x1, y1 = np.clip(u.max(0), 0, [W - 1, H - 1])
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            sub = g[int(y0 // CELL):int(y1 // CELL) + 1, int(x0 // CELL):int(x1 // CELL) + 1]; has = np.isfinite(sub)
            if has.sum() < 3:
                continue
            if (sub[has] < Xbc[:, 2].min() - 0.7).mean() < 0.6:
                res[oid][ch] = res[oid].get(ch, 0) + 1
    if cf:
        C.jdump({str(k): v for k, v in res.items()}, cf)
    return res


def min_range(key, o):
    ds, clip = key.split("_", 1)
    cams = _cams(key)
    Cc = np.array([t["center"] for t in o["track"]])
    return float(np.min(np.linalg.norm(Cc[:, None, :2] - cams[None, :, :2], axis=2)))


_CAMS = {}


def _cams(key):
    if key not in _CAMS:
        ds, clip = key.split("_", 1)
        _CAMS[key] = np.array([np.array(c["c2w"])[:3, 3] for c in json.load(open(f"{_seq_dir(ds, clip, C.P)}/cameras.json"))])
    return _CAMS[key]


def tier_of(r, nf):
    return "H" if nf == 0 else ("A" if r < 15 and nf >= 10 else ("B" if r < 30 and nf >= 3 else "C"))


def scene_index(S):
    """scene objects by family for matching: vehicles (+ riders), cones, barriers, other small objects"""
    ids = {}; fam = collections.defaultdict(list)
    for o in S["objects"]:
        ids[str(o["id"])] = o
        c = C.cat(o)
        if C.is_vehicle_obj(o) or C.is_rider_obj(o):
            fam["vehicle"].append(o)
        elif "cone" in c:
            fam["cone"].append(o)
        elif "barrier" in c:
            fam["barrier"].append(o)
        elif o.get("kind") == "static" and ("movable_object" in c or "static_object" in c or "pushable" in c or "debris" in c or "rack" in c):
            fam["other"].append(o)
    return ids, fam


def track_dist(gt, o):
    """median planar centre distance between a GT track and a scene object over shared frames (static scene object: all GT frames)"""
    fb = C.frame_boxes(o); d = []
    for t in gt["track"]:
        b = C.box_at(fb, int(t["f"]))
        if b is not None:
            d.append(np.linalg.norm(np.asarray(t["center"])[:2] - b[0][:2]))
    return float(np.median(d)) if d else np.inf


def match(gt, ids, fam, fm):
    for a in C.id_aliases(gt["src_id"]):
        if a in ids:
            return "id", a, 0.0
    pool = fam.get("vehicle" if fm in ("vehicle", "two_wheeler", "cyclist") else fm, [])
    thr = 2.5 if fm in ("vehicle", "two_wheeler", "cyclist") else 1.0
    c0 = np.median([t["center"] for t in gt["track"]], 0)
    best = (np.inf, None)
    for o in pool:
        b0 = (o.get("boxes") or [{}])[0].get("center")
        if b0 is None:
            continue
        # cheap prefilter on any box near the GT track
        bc = np.array([b["center"] for b in o["boxes"][:: max(1, len(o["boxes"]) // 20)]])
        if np.min(np.linalg.norm(bc[:, :2] - c0[:2], axis=1)) > 60:
            continue
        d = track_dist(gt, o)
        if d < best[0]:
            best = (d, o["id"])
    if best[0] < thr:
        return "dist", best[1], round(best[0], 2)
    return None, best[1], (round(best[0], 2) if np.isfinite(best[0]) else None)


def ridden_attr():
    return json.load(open(ATTR_CACHE)) if os.path.exists(ATTR_CACHE) else {}


def detect(key, scene, gt360=None, occ_cache=None, attrs=None):
    t0 = time.time(); ds = key.split("_")[0]; FRONT = "FRONT" if ds == "waymo" else "CAM_FRONT"
    S = json.load(open(scene)) if isinstance(scene, str) else scene
    objs = C.load_gt360(key, gt360)
    occ = occlusion(key, objs, occ_cache)
    attrs = ridden_attr() if attrs is None else attrs
    ids, fam = scene_index(S)
    rows = []; people = collections.Counter()
    for o in objs:
        fm = family(o["cls"]); side = {ch: n for ch, n in (o.get("vis") or {}).items() if ch != FRONT}
        if fm == "human":
            if o.get("only_side") and side:
                sv = occ.get(o["id"], {}); people["only_side"] += 1; people["only_side_unoccluded"] += int(bool(sv and max(sv.values()) > 0))
            continue
        if fm is None or not side:
            continue
        sv = occ.get(o["id"], {}); nf = max(sv.values()) if sv else 0
        r = min_range(key, o); tr = tier_of(r, nf)
        how, mid, md = match(o, ids, fam, fm)
        ridden = None
        if fm == "cyclist":
            ridden = True
        elif fm == "two_wheeler":
            a = attrs.get(str(o["src_id"]))
            ridden = None if a is None else (a.get("with_rider", 0) > a.get("without_rider", 0))
        Cc = np.array([t["center"] for t in o["track"]]); fmid = o["track"][len(o["track"]) // 2]["f"]
        rows.append(dict(id=o["id"], src_id=o["src_id"], cls=o["cls"], family=fm, moving=bool(o.get("moving")), static=bool(o.get("static")),
                         only_side=bool(o.get("only_side")), in_orig_gt=bool(o.get("in_orig_gt")), n_frames=len(o["track"]),
                         side_vis=side, side_vis_occ=sv, nf_occ=nf, best_cam=(max(sv, key=sv.get) if sv else max(side, key=side.get)),
                         min_range_m=round(r, 1), tier=tr, matched=how, match_id=mid, match_dist_m=md, ridden=ridden,
                         center_mid=[round(float(x), 2) for x in np.median(Cc, 0)], f_mid=fmid,
                         size=[round(float(x), 2) for x in np.median([t["size"] for t in o["track"]], 0)]))
    miss = [r for r in rows if r["matched"] is None]
    cnt = collections.Counter((r["family"], r["tier"]) for r in miss)
    return dict(key=key, scene=scene if isinstance(scene, str) else None, n_side_visible=len(rows), n_missing=len(miss),
                missing_by_family_tier={f"{a}:{b}": n for (a, b), n in sorted(cnt.items())},
                side_people=dict(people), rows=rows, secs=round(time.time() - t0, 1))


def sel(row, spec):
    """selection spec 'A,B:5' = tier A (all) + tier B with nf_occ >= 5"""
    for it in spec.split(","):
        t, _, n = it.partition(":")
        if row["tier"] == t and row["nf_occ"] >= (int(n) if n else 0):
            return True
    return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--gt360", default=None); ap.add_argument("--out", default=None); ap.add_argument("--occ_cache", default=None)
    ap.add_argument("--select", default="A,B:5")
    a = ap.parse_args()
    d = detect(a.key, a.scene, a.gt360, a.occ_cache)
    d["select"] = a.select
    d["n_missing_selected"] = sum(1 for r in d["rows"] if r["matched"] is None and sel(r, a.select))
    d["missing_selected_by_family"] = dict(collections.Counter(r["family"] for r in d["rows"] if r["matched"] is None and sel(r, a.select)))
    if a.out:
        C.jdump(d, a.out)
    print(a.key, "side_visible", d["n_side_visible"], "missing", d["n_missing"], "selected", d["n_missing_selected"], d["missing_selected_by_family"], "people", d["side_people"], d["secs"], "s")


if os.environ.get("MV_ROOTS") and __name__ != "__main__":   # optional extra multiview roots (g4/svng2/mv_roots.py)
    sys.path.append(os.environ["V2B_PROJ"] + "/blockout/lowcost_v21/ds_loop_v22/g4/svng2"); import mv_roots as _mvr; _mvr.detect(sys.modules[__name__])

if __name__ == "__main__":
    main()
