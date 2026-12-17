"""PhysicalAI-AV pilot: per-key chain inputs that Waymo/nuScenes get from official maps / multiview GT, built into
$PP/{ground_inputs/map, mvcache/physai, inputs}/ (same layout as g4/g12/mods/ground_inputs, g4/full/mvcache, g4/full/inputs).
  map/<K>.json  : NO official map exists.  regions.drivable_area = the EXISTING GR2 no-map fallback, called unchanged
                  (g4/full/map_tools/build_waymo_roadpoly_full.py: RoadGrid = near-ground LiDAR voxels whose SegFormer vote is 'road'
                  (points_static_sem), majority over non-road classes; components that contain camera points within 30 m; union
                  camera path buffered 1.2 m).  regions.walkway = same rule on 'sidewalk' votes (aux, low confidence).
                  source_kind says it is derived, never official.
  mvcache/physai/<seq>/objects_gt_360.json : every obstacle.offline track (no camera-view filter), same schema as gt360.py.
  inputs/<K>/inputs.json : FULL gold-free stub (same text pattern as g4/full/inputs).
usage: physai_inputs.py SEQ [SEQ...]"""
import os, sys, json
import numpy as np
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/map_tools'))
import build_waymo_roadpoly_full as GR2
GR2.STAGING = f"{PP}/_staging"
import shapely
from shapely.geometry import mapping
from shapely.ops import unary_union


def _cam_height_file():
    p = os.environ.get("PV_CAM_HEIGHT")
    if not p or not os.path.isfile(p):
        raise SystemExit("PV_CAM_HEIGHT must name a JSON file {sequence: front-wide camera height in m}, built from your own copy of the PhysicalAI-AV calibration (see ad/README.md)")
    return p


def cam_height(seq):
    """front_wide camera height above the rig origin (rig z = 0 on the ground plane) from the dataset calibration."""
    return json.load(open(_cam_height_file()))[seq]   # from calibration/sensor_extrinsics.offline.parquet (z of camera_front_wide_120fov)


WAYMO_FRONT_H = 2.1   # GR2 RoadGrid 'low' = z < cam_z - 1.4 was tuned on Waymo FRONT (~2.1 m above ground) = points below ~0.7 m


def sem_grid(key, cams, name, below):
    """= GR2.RoadGrid with (a) the 'low' cut expressed as height above ground (same 0.7 m as Waymo, PhysicalAI camera is lower)
    and (b) the target class as a parameter (road -> drivable, sidewalk -> low-confidence walkway aux)."""
    rg = GR2.RoadGrid.__new__(GR2.RoadGrid); rg.ok = False
    z = np.load(f"{PP}/_staging/{key}/materials/points_static_sem.npz"); cls = list(z["seg_classes"])
    xyz = z["xyz"].astype(float); sem = z["sem"].astype(int)
    from scipy.spatial import cKDTree
    _, ci = cKDTree(cams[:, :2]).query(xyz[:, :2]); low = xyz[:, 2] < cams[ci, 2] - below
    tgt = low & (sem == cls.index(name)); oth = low & np.isin(sem, [cls.index(c) for c in cls if c != name and c in ("road", "terrain", "vegetation", "building", "wall", "fence", "sidewalk")])
    if tgt.sum() < 100: return None
    rg.lo = xyz[:, :2].min(0) - 5; hi = xyz[:, :2].max(0) + 5; rg.shape = tuple(((hi - rg.lo) / GR2.GRID).astype(int) + 1)
    def occ(m):
        g = np.zeros(rg.shape, np.int32); ij = ((xyz[m, :2] - rg.lo) / GR2.GRID).astype(int); np.add.at(g, (ij[:, 0], ij[:, 1]), 1); return g
    from scipy.ndimage import binary_closing
    rg.road = binary_closing(occ(tgt) > np.maximum(occ(oth), 0), iterations=1); rg.ok = True
    return rg.polygon()


def run(seq):
    K = f"physai_{seq}"; L = f"{PP}/labels/_seqrun/physai/{seq}"
    fr = json.load(open(f"{PP}/_staging/{K}/referee/frames.json"))["frames"]
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in fr])
    below = cam_height(seq) - (WAYMO_FRONT_H - 1.4)
    rpoly = sem_grid(K, cams, "road", below)
    drv = shapely.Polygon(); fb = 0.0
    if rpoly is not None:
        lp = rpoly.intersection(shapely.MultiPoint(cams[:, :2]).buffer(GR2.FALLBACK_R))
        comps = [c for c in getattr(lp, "geoms", [lp]) if c.geom_type == "Polygon" and shapely.contains_xy(c.buffer(1.0), cams[:, 0], cams[:, 1]).any()]
        if comps: drv = GR2.clean(unary_union(comps)); fb = float(drv.area)
    pb = shapely.LineString(cams[:, :2]).buffer(1.2, cap_style="flat")
    path_m2 = float(pb.difference(drv).area); drv = GR2.clean(unary_union([drv, pb]))
    walk = sem_grid(K, cams, "sidewalk", below)
    walk = walk.difference(drv) if walk is not None else None
    out = dict(key=K, world_origin_offset=[0.0, 0.0, 0.0], roi="camera trajectory (pilot)", lines={},
               source="none: PhysicalAI-AV ships no map", source_kind="derived_physai_GR2_nomap_fallback (NOT an official map)",
               regions=dict(drivable_area=mapping(GR2.as_multi(drv))),
               regions_aux=dict(walkway_seg_lowconf=mapping(GR2.as_multi(walk))) if walk is not None and not walk.is_empty else {},
               gr2_meta=dict(version="physai_pilot_v30 (GR2 gr2_v2_v26 fallback branch only)", n_lanes=0, n_edges=0, lidar_ok=rpoly is not None, low_cut_below_cam_m=round(below, 3),
                             lidar_fallback_m2=round(fb, 1), path_fill_m2=round(path_m2, 1), drivable_m2=round(float(drv.area), 1),
                             rule="GR2 RoadGrid (SegFormer road votes on near-ground static LiDAR [below cam - (cam_h - 0.7 m)], majority) components touching the camera path + camera path buffered 1.2 m"))
    for sub in ("map", "gr2"):
        os.makedirs(f"{PP}/ground_inputs/{sub}", exist_ok=True); json.dump(out, open(f"{PP}/ground_inputs/{sub}/{K}.json", "w"))
    # mvcache
    gt = json.load(open(f"{L}/objects_gt.json")); n = len(json.load(open(f"{L}/cameras.json")))
    objs = []
    for o in gt:
        o = dict(o); tr = o["track"]
        if tr and tr[0]["f"] == -1: tr = [dict(tr[0], f=f) for f in range(n)]
        o.update(group=("vehicle_parked" if o["static"] else "vehicle_moving") if o["cls"] == "vehicle" else o["cls"], in_orig_gt=True, orig_id=o["id"],
                 vis={"FRONT": len(tr)}, only_side=False, n_frames=len(tr), track=tr); objs.append(o)
    od = f"{PP}/mvcache/physai/{seq}"; os.makedirs(od, exist_ok=True)
    json.dump(dict(seq=seq, dataset="physai", note="physai pilot: objects_gt.json tracks (front camera view filter of the adapter applies; the other 6 cameras are not used in the pilot)", objects=objs), open(f"{od}/objects_gt_360.json", "w"))
    os.makedirs(f"{PP}/inputs/{K}", exist_ok=True)
    json.dump(dict(key=K, round="FULL gold-free stub (physai pilot): no gold for this key; traj_replay uses only the key (GT tracks) and --sub scenes", new="", bld_ver="DS"), open(f"{PP}/inputs/{K}/inputs.json", "w"))
    print("INPUTS_DONE", K, out["gr2_meta"], len(objs), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]: run(s)
