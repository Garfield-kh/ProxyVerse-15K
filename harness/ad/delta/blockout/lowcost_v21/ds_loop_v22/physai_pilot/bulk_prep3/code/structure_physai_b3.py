"""PhysicalAI-AV structure layer.  PhysicalAI has NO map, NO LiDAR semantics, NO drivable-area polygons.
Fallback = labelpack/structure/outdoor.py functions imported unchanged (slab_chain, comps, close, XY, ground_filter,
facade_planes, finish), Oxford-style geometric ground + vertical facades, plus a class split that the map/LiDAR-semantics
would have given on Waymo:
  ground points  : outdoor.ground_filter (2 m cell, +25 cm) & upward normal, on LiDAR with all GT-box points removed per frame
  class per point: multi-frame SegFormer votes (point projected into every 2nd frame, visible = |z - merged depth| < 5 % + 0.3 m)
                   road / sidewalk / terrain(+vegetation) / other  -> PSEUDO (provenance cls = 'inferred_seg_votes')
  ego path       : every frame's rig footprint (vehicle width from calibration/vehicle_dimensions) rasterised on the ground grid
                   -> road for sure (provenance 'observed_ego_path' = the vehicle actually drove there)
  road region    : connected components of (seg-road cells | ego-path cells) that touch the ego path, plus other seg-road
                   components >= 10 m2; sidewalk = seg-sidewalk cells not in road; 'ground' = remaining ground cells
  facades        : vertical non-ground points; building-voted ones -> 'building' facade planes, the rest (not vegetation-voted)
                   -> 'wall' (Oxford rule: >= 6 m2, >= 2.5 m tall)
Every threshold above is copied from outdoor.py (run_oxford / run_waymo) except the visibility test and the vote rule.
usage: structure_physai.py SEQ [SEQ...]  -> $PP/labels/_seqrun/physai/_structure/<SEQ>/structure.json (+ check images)"""
import os, sys, json, glob, time
import numpy as np, cv2
sys.path.insert(0, os.environ["V2B_PROJ"] + "/code/labelpack/structure")
import outdoor as O, common as C
import pandas as pd

PP = os.environ["V2B_PROJ"] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot"
LAB = f"{PP}/labels/_seqrun"; O.LAB = LAB
BULK_ROOT = os.environ.get("V2B_PHYSAI_RAW", os.environ["V2B_PROJ"] + "/data/physicalai_av")
BULK = BULK_ROOT + "/bulk"
def _bulk(cid):
    import os
    d = f"{BULK_ROOT}/bulk/{cid}"
    return next((x for x in (f"{BULK_ROOT}/{b}/{cid}" for b in ("bulk","bulk2","bulk3","bulk3b","b1000")) if os.path.isdir(x)), d)  # [bulk_prep3] bulk3, bulk3b
CS_ROAD, CS_SIDE, CS_BLD, CS_WALL, CS_FENCE, CS_VEG, CS_TERR = 0, 1, 2, 3, 4, 8, 9


def in_boxes(X, boxes, margin=0.3):
    keep = np.ones(len(X), bool)
    for b in boxes:
        R = np.array(b["R"]); c = np.array(b["center"]); s = np.array(b["size"]) / 2 + margin
        q = (X - c) @ R
        keep &= ~(np.abs(q) <= s).all(1)
    return keep


def run(seq):
    t0 = time.time(); d = f"{LAB}/physai/{seq}"; out = f"{LAB}/physai/_structure/{seq}"
    meta = json.load(open(f"{d}/meta.json")); cams = json.load(open(f"{d}/cameras.json")); gt = json.load(open(f"{d}/objects_gt.json"))
    nF = len(cams)
    by_f = [[] for _ in range(nF)]
    for o in gt:
        for b in o["track"]:
            if b["f"] == -1:
                for f in range(nF): by_f[f].append(b)
            else: by_f[b["f"]].append(b)
    pts = []
    for f in range(nF):
        z = np.load(f"{d}/points/{f:05d}.npz"); X = z["xyz_cm"].astype(np.float64) / 100 + z["origin"]
        X = X[in_boxes(X, by_f[f])]; pts.append(X)
    P = np.vstack(pts); P, _ = C.voxel_down(P, 0.08)
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.4, max_nn=30))
    Nz = np.abs(np.asarray(pc.normals))[:, 2]
    gm = O.ground_filter(P, cell=2.0, above=0.25) & (Nz > 0.85)
    # seg votes (CS trainIds) for all points
    W, H = meta["W"], meta["H"]; sd = meta["depth_res_scale"]; votes = np.zeros((len(P), 19), np.int16)
    for f in range(0, nF, 2):
        c2w = np.array(cams[f]["c2w"]); w2c = np.linalg.inv(c2w); K = np.array(cams[f]["K"])
        Xc = P @ w2c[:3, :3].T + w2c[:3, 3]; zc = Xc[:, 2]; v = zc > 1.0
        uv = (K @ Xc[v].T).T; uv = uv[:, :2] / uv[:, 2:]; idx = np.where(v)[0]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1); idx = idx[ok]; uv = uv[ok]
        D = cv2.imread(f"{d}/depth/{f:05d}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) * meta["depth_scale"]
        du = np.clip((uv[:, 0] * sd).astype(int), 0, D.shape[1] - 1); dv = np.clip((uv[:, 1] * sd).astype(int), 0, D.shape[0] - 1)
        dz = D[dv, du]; vis = (dz > 0) & (np.abs(zc[idx] - dz) < 0.05 * dz + 0.3); idx = idx[vis]; uv = uv[vis]
        S = cv2.imread(f"{d}/seg/{f:05d}.png", cv2.IMREAD_UNCHANGED)
        cl = S[np.clip((uv[:, 1] * 0.5).astype(int), 0, S.shape[0] - 1), np.clip((uv[:, 0] * 0.5).astype(int), 0, S.shape[1] - 1)]
        okc = cl < 19; np.add.at(votes, (idx[okc], cl[okc].astype(int)), 1)
    nv = votes.sum(1); lab = np.where(nv >= 2, votes.argmax(1), 255)
    G = P[gm]; LG = lab[gm]
    lo, hi = P[:, :2].min(0) - 2, P[:, :2].max(0) + 2; g = O.XY(lo, hi); rng = np.random.default_rng(0)
    # ego path footprint
    vd = pd.read_parquet(f"{_bulk(meta['clip_uuid'])}/calibration/vehicle_dimensions.parquet").iloc[0]
    ego = np.zeros((g.H, g.W), np.uint8); half_w = float(vd.width) / 2
    C_ = np.array([np.array(c["c2w"])[:3, 3] for c in cams])
    for a, b in zip(C_[:-1], C_[1:]):
        dxy = b[:2] - a[:2]; L = np.linalg.norm(dxy)
        if L < 1e-3: continue
        nrm = np.array([-dxy[1], dxy[0]]) / L * half_w
        poly = np.array([a[:2] + nrm, b[:2] + nrm, b[:2] - nrm, a[:2] - nrm]); cv2.fillPoly(ego, [g.px(poly)], 1)
    occ_g = O.close(g.occ(G), 0.5)
    road_seed = O.close(g.occ(G[LG == CS_ROAD]), 0.5) if (LG == CS_ROAD).sum() >= 50 else np.zeros_like(ego)
    road_m = ((road_seed | ego) & (occ_g | ego)).astype(np.uint8)
    n, cc, st_, _ = cv2.connectedComponentsWithStats(road_m, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if (ego[cc == i] > 0).any() or st_[i, cv2.CC_STAT_AREA] * O.RES ** 2 >= 10.0: keep[i] = True
    road_m = keep[cc].astype(np.uint8)
    side_m = (O.close(g.occ(G[LG == CS_SIDE]), 0.5) & (1 - road_m) & occ_g) if (LG == CS_SIDE).sum() >= 50 else np.zeros_like(ego)
    grd_m = (occ_g & (1 - road_m) & (1 - side_m)).astype(np.uint8)
    ents, qc, notes, absent = [], {}, [], {}
    gi = g.ij(G)
    for cls, m, minA, prov in [("road", road_m, 10.0, {"cls": "inferred_seg_votes+observed_ego_path", "extent": "fit (closure of ground points voted road, union ego footprint)", "pose": "fit", "z": "fit"}),
                               ("sidewalk", side_m, 3.0, {"cls": "inferred_seg_votes", "extent": "fit", "pose": "fit", "z": "fit"}),
                               ("ground", grd_m, 10.0, {"cls": "fit", "extent": "fit", "pose": "fit", "z": "fit"})]:
        k = 0
        for cm in O.comps(m, minA):
            cm, filled = O.fill_small_holes(cm, 50.0)
            sel = cm[gi[1], gi[0]] > 0
            if sel.sum() < 30: continue
            e = O.slab_chain(f"{cls}_{k:03d}", cls, cm, g, G[sel], rng=rng, provenance=prov,
                             extra={"z_support_pts": int(sel.sum()), "filled_unobserved_m2": round(filled, 1),
                                    "uncertainty": "PhysicalAI has no map / LiDAR semantics: class from SegFormer votes (pseudo) + ego path"})
            if e is not None: ents += e; k += 1
        if k == 0: absent[cls] = "no region"
    qc["ground_pts"] = int(gm.sum()); qc["ground_vote_share"] = {n_: round(float((LG == i).mean()), 3) for n_, i in [("road", CS_ROAD), ("sidewalk", CS_SIDE), ("terrain", CS_TERR), ("veg", CS_VEG), ("none", 255)]}
    qc["ego_path_m2"] = round(float(ego.sum()) * O.RES ** 2, 1); qc["road_m2"] = round(float(road_m.sum()) * O.RES ** 2, 1)
    qc["ego_path_outside_ground_frac"] = round(float((ego & (1 - occ_g)).sum() / max(ego.sum(), 1)), 3)
    vert = (~gm) & (Nz < 0.2)
    Vb = P[vert & np.isin(lab, [CS_BLD])]; Vw = P[vert & ~np.isin(lab, [CS_BLD, CS_VEG, CS_TERR])]
    if len(Vb) >= 100:
        b, fnote = O.facade_planes(Vb, cams, rng, "building", "building", min_area=3.0, min_height=1.0,
                                   provenance={"cls": "inferred_seg_votes", "pose": "fit", "extent": "fit"},
                                   extra={"subtype": "facade_plane", "src_cls": "segformer building votes on LiDAR"})
        ents += b; notes.append("building: " + fnote)
    else: absent["building"] = "fewer than 100 building-voted vertical LiDAR points"
    if len(Vw) >= 100:
        w, fnote = O.facade_planes(Vw, cams, rng, "wall", "wall", min_area=6.0, min_height=2.5,
                                   provenance={"cls": "fit", "pose": "fit", "extent": "fit"},
                                   extra={"subtype": "facade_or_freestanding_wall", "uncertainty": "no semantic GT"})
        ents += w; notes.append("wall: " + fnote)
    C.add_render_thickness([e for e in ents if e["cls"] == "wall"])
    absent["curb"] = "no LiDAR semantics / map: not derived"; absent["crosswalk"] = "no map: not derived"
    absent["building_footprint"] = "not produced (facade planes only, same rule as Waymo)"
    O.finish(out, "physai", seq, d, meta, cams, ents,
             [{"id": "lidar", "kind": "sensor", "ref": f"labels/_seqrun/physai/{seq}/points (128-beam LiDAR, GT-box points removed)"},
              {"id": "seg_votes", "kind": "pseudo", "ref": "SegFormer-b5 Cityscapes votes projected onto LiDAR points"},
              {"id": "ego_path", "kind": "sensor", "ref": "egomotion.offline x vehicle_dimensions width (drivable for sure)"}],
             absent, notes, qc, P[::3], O.show_colors(P[::3]), t0, f"physai {seq}: road(grey)/sidewalk/ground slabs + facades; NO map/LiDAR semantics")
    m2 = dict(meta); m2["structure"] = {"path": f"../_structure/{seq}/structure.json", "scene_or_segment": seq, "T_clip_to_structure": np.eye(4).tolist(),
                                        "layer": "physai pilot fallback (geometric + seg votes + ego path)", "check": None}
    import shutil
    if not os.path.exists(f"{d}/meta.json.bak_prestruct"): shutil.copy2(f"{d}/meta.json", f"{d}/meta.json.bak_prestruct")
    json.dump(m2, open(f"{d}/meta.json.tmp", "w")); os.replace(f"{d}/meta.json.tmp", f"{d}/meta.json")
    print("STRUCT_DONE", seq, json.dumps(qc)[:600], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]: run(s)
