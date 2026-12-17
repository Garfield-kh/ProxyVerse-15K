#!/usr/bin/env python
"""mat360 (GM task B) -- ONE switch for "build the gold world from all cameras + 360 LiDAR".

Switch:  environment GOLD_CAMS=all   (unset / "front" = current front-view behaviour, bit-identical: every resolver returns the
         caller's own default path / object unchanged).  Child processes inherit it, so one `GOLD_CAMS=all` on the driver turns the
         whole chain to 360 evidence.
360 materials (never overwrite the originals):  R/FINAL121_v2/GM/B/mat360/<key>/
   lidar_rays360.npz        O [F,3] sensor origins, X [N,3] returns, fi [N], P (static cloud) -- same format as v2far/_adref/<k>/lidar_rays.npz,
                            but from every per-frame 360 sweep (labels/<ds>/<clip>/points/<f>.npz) instead of LiDAR projected into the front camera
   points_static_sem360.npz xyz / rgb / weight / sem / sem_frac / seg_classes -- same format as materials/points_static_sem.npz:
                            the original front points (sem unchanged) + the 360 static LiDAR (points.npz, 0.15 m voxels) labelled by
                            SegFormer-b5 Cityscapes votes over all non-front cameras (+ the front label by nearest original point);
                            Waymo points with dataset lidar_seg use lidar_seg
   objects_gt_360_list.json the 'objects' list of labels/_multiview_v24/<ds>/<clip>/objects_gt_360.json (same schema as objects_gt.json)
Resolvers (all return the default when the switch is off or the 360 file does not exist):
   rays_path(key, default) / sem_path(key, default) / gt_path(key, default) / photo_class(default_cls)
   seeds360(key, gold_scene, LD) -> extra building observations from 360 LiDAR facades for fp2_build_r10 (all mode only)."""
import json, os, sys, math
P = os.environ["V2B_PROJ"]
R = f"{P}/blockout/gold_seqrun_v20/gold_new/rounds"
M360 = os.environ.get("GM_MAT360", f"{R}/FINAL121_v2/GM/B/mat360")
MV = f"{P}/labels/_multiview_v24"
CODE_VERSION = "mat360_v25a"


def cams():
    return "all" if os.environ.get("GOLD_CAMS", "front").strip().lower() in ("all", "360", "sv") else "front"


def on():
    return cams() == "all"


def _pick(key, name, default):
    if not on():
        return default
    f = f"{M360}/{key}/{name}"
    return f if os.path.exists(f) else default


def rays_path(key, default):
    return _pick(key, "lidar_rays360.npz", default)


def sem_path(key, default):
    return _pick(key, "points_static_sem360.npz", default)


def gt_path(key, default):
    # objects_gt_360.json wraps the list ({"objects": [...]}); objects_gt_360_list.json = the bare list (objects_gt.json schema)
    return _pick(key, "objects_gt_360_list.json", default)


def photo_class(default_cls):
    if not on():
        return default_cls
    sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3/sv_v25")
    import photo_check_sv as PS
    return PS.PhotoSV


def log(msg):
    if on():
        print(f"[mat360 all] {msg}", flush=True)


# ------------------------------------------------------------------------------------------- 360 building seeds for fp2_build_r10
# A 360 LiDAR facade becomes a building OBSERVATION (same role as a gold building observation: fp2 then marches its footprint with
# its own rules -- zone / road / obstacles / strict free space (360 rays) / OSM / KNN depth) only when
#   * it is a facade line of fp2's own vertical-point layer LD.V (veg / vehicles / poles removed with the 360 semantics),
#     fitted by sv_sidebld.facades rules (RANSAC 0.35 m, >= 30 pts, >= 4 m long, >= 50 % coverage, top >= 4 m above the DTM),
#     seen by a side / back camera within 40 m and > 1 m from every gold solid (the gold has nothing there), and
#   * the 360 semantics (points_static_sem360: all cameras + Waymo lidar_seg) label the facade building: >= SEM_MIN labelled points
#     within 0.3 m and building share >= SEM_FRAC; wall / fence / pole / vegetation majorities (hoardings, stair rails, viaduct piers,
#     hedges) never seed.
SEM_MIN, SEM_FRAC, OBS_T = 20, 0.5, 0.6


def seeds360(key, sc, LD):
    if not on():
        return [], []
    import numpy as np
    from scipy.spatial import cKDTree
    sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3/sv_v25")
    import sv_sidebld as SB
    f = sem_path(key, "")
    if not f:
        log(f"{key}: no sem360 -> no 360 seeds"); return [], []
    z = np.load(f, allow_pickle=True); cls = [str(c) for c in z["seg_classes"]]; sem = z["sem"]; T = cKDTree(z["xyz"].astype(np.float64))
    bi = cls.index("building")
    segs, _ = SB.facades(key, sc, LD)
    out, rep = [], []
    for i, s in enumerate(sorted(segs, key=lambda x: -x["L"])):
        o0 = s["c"] + s["n"] * s["front"]
        a = np.linspace(s["a0"], s["a1"], max(2, int(s["L"] / 0.5)))
        zz = np.linspace(s["ground"] + 1.0, s["top"], 6)
        Q = np.array([[*(o0 + s["u"] * t), h] for t in a for h in zz])
        d_, j_ = T.query(Q, k=1, distance_upper_bound=0.5)
        ok = np.isfinite(d_); lab = sem[j_[ok]]; lab = lab[lab != 255]
        nl = int(len(lab)); nb = int((lab == bi).sum())
        hist = {cls[c]: int(n) for c, n in zip(*np.unique(lab, return_counts=True))} if nl else {}
        r = dict(i=i, c=[round(float(x), 2) for x in s["c"]], L=round(s["L"], 1), H=round(s["top"] - s["ground"], 1), npts=s["npts"],
                 sem_labelled=nl, sem_building=nb, sem_hist=hist)
        if nl < SEM_MIN or nb < SEM_FRAC * nl:
            r["result"] = "not_seeded_sem"; rep.append(r); continue
        # observation = the facade's street face as a thin (OBS_T) prism, bottom at the DTM, top = facade p70 top; fp2 orients thin
        # facades away from the cameras and marches the depth itself
        p0 = o0 + s["u"] * s["a0"]; p1 = o0 + s["u"] * s["a1"]; nn = s["n"] * OBS_T
        zb = float(s["ground"])
        poly = [[float(p0[0]), float(p0[1]), zb], [float(p1[0]), float(p1[1]), zb], [float(p1[0] + nn[0]), float(p1[1] + nn[1]), zb],
                [float(p0[0] + nn[0]), float(p0[1] + nn[1]), zb]]
        oid = f"gm360_{i}"
        out.append(dict(id=oid, category="building", kind="static", label="building (360 LiDAR facade)", poly=poly,
                        height=round(float(s["top"] - zb), 3),
                        provenance=dict(gm360=dict(tool=CODE_VERSION, facade="360 LiDAR vertical points (fp2 Lidar.V), side/back camera",
                                                   npts=s["npts"], cov=s["cov"], sem_building=nb, sem_labelled=nl))))
        r.update(result="seeded", id=oid); rep.append(r)
    log(f"{key}: 360 facades {len(segs)}, seeded {len(out)}")
    return out, rep
