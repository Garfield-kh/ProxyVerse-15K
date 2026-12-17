"""SOURCES.md for one teacher v0.2 workdir: what each layer is (GT / semi-GT / pseudo), confidence tiers, measured
reliability (numbers from docs/spec/LABELING_METHOD_v13.md, labels/_pose_v2_v16/README.md + _summary.json,
labels/_boxcheck_v16/README.md, labels/dronescapes/README.md, labels/ca1m/_summary_expert_val_v16.json,
docs/reports/GT_AUDIT_v14.md, docs/reports/STRUCTURE_LAYER_v15.md, ext_rgbd/notes/09)."""
import collections, json, os

HEAD = """# SOURCES — where every material comes from and how far to trust it

**Read this before using any label.** Only a few layers are ground truth. Everything marked PSEUDO is the output of
our own models: it is NOT ground truth, it is wrong in a measurable fraction of cases (numbers below), and its low
tiers must be checked against the photos (`frames_all/`) and the sensor points before you build on them. A label being
in this directory is not evidence that it is right. When a label and the photos disagree, the photos win; record the
decision (kept / corrected / rejected and why) in NOTES.md and in the entity's provenance.

Provenance mapping for scene.json: dataset GT box / annotation -> `annotation`; sensor points / sensor depth ->
`observed` (or `fitted` when you fit a primitive to them, with residual); our pseudo labels -> at most `fitted` /
`inferred` (never `annotation`); template defaults -> `prior`.

Scene: **{key}** ({ds}), clips {clips}; {nf} frames; images {W}x{H}; scale: {scale}.
"""

COMMON_LAYERS = """
## Files in this directory
| file | what | status |
|---|---|---|
| frames_all/<g>.jpg | every frame of the clip(s), global index g (cameras.json `frames[g]`) | GT (sensor RGB) |
| frames/ | {nkey} key frames (copies) | GT |
| cameras.json | K / c2w per global frame, clip offsets, held-out frame lists | {cam_status} |
| sensor_depth/<g>.png | {sensor_desc}; uint16 x {unit} {units}; visible frames only | {sensor_status} |
| {points_file} | {points_note} | {points_status} |
| labels/structure.json | scene structure layer (walls / floors / ceilings / doors / windows, or roads / sidewalks / curbs / facades / ground) | {struct_status} |
| labels/objects_merged.json | all label objects of all clips, global frames, draft class mapping, box-check verdicts | mixed (per object: `box_src`, `cls_src`) |
| labels/<clip>/... | raw per-clip labelpack JSON (objects, humans, boxcheck, meta, qc); frame numbers there are clip-local: g = clip first_frame + f | as below |
| labels/depth, depth_conf (+ depth_src) | merged dense depth (sensor where it agrees, pseudo elsewhere) + confidence 0–4, visible frames only | semi-GT: only conf 4 counts as sensor-verified |
| labels/inst, seg (+ inst_conf) | per-frame instance / semantic maps, all frames | {inst_status} |
| scene_init.json | mechanical conversion of the labels into v0.2 (structure layer + label boxes); start point, NOT gold | derived |
| class_mapping.json | raw class -> classes-0.2 keyword draft (not reviewed) | draft |

Held-out frames: referee {nref} frames (used by `blk metrics`) and final_test {nfin} frames (only used for the final
score) have no depth in this directory. You may look at their photos. The structure layer and the label boxes were built
from all frames' sensors, so they are not independent of the held-out frames.
"""

DS = {}
DS["waymo"] = dict(cam_status="GT (Waymo vehicle pose + calibration; images undistorted)", struct_status="semi-GT (from LiDAR semantic GT + map: roads / sidewalks / crosswalks / curbs; building FACADES only — no footprints, depth behind facades unknown)",
                   inst_status="PSEUDO (SAM3 / SegFormer; dynamic objects prompted by GT boxes)", points_status="GT (LiDAR)", text="""
## Waymo specifics
- Boxes `box_src=gt`: Waymo LiDAR 3-D labels (vehicles, pedestrians, cyclists, signs): annotation, reliable.
- Boxes `box_src=fit` (buildings, poles, signs, vegetation, fences ...): PSEUDO boxes fitted to masks x merged depth.
  The independent LiDAR re-check (`boxcheck`) — Waymo 306 boxes over 6 clips: tier A 22 / B 62 / C 88 / U 134.
  Poles often get 3–7 m horizontal size (35 of 50 C-tier); far facades are fitted on the visible upper half only.
  162 of 306 could not be checked by LiDAR (U). Treat C as wrong until the photos / points confirm, U as unverified.
- `humans.json`: GT keypoints (Waymo camera_hkp 2D + lidar_hkp 3D, 15-joint skeleton, not SMPL), only some people.
- `humans_pose_v2.json`: PSEUDO 24-joint poses, anchored to the GT box (see tiers below).
- seg: SegFormer-b5 Cityscapes classes (pseudo). Depth png scale 0.004 m (labels/depth).
- Merged depth: LiDAR farther than pseudo by > 10 % on 1.7 % of pixels (33 % of them on vegetation: LiDAR passes through).
""")
DS["nuscenes"] = dict(cam_status="GT (nuScenes ego pose x calibration), height-corrected per frame (zfix-rev16b, same frame as the structure layer)",
                      struct_status="semi-GT (official map polygons: roads / sidewalks / parking / crosswalks, fitted to LiDAR; NO buildings, NO facades)",
                      inst_status="PSEUDO (SAM3 / SegFormer; dynamic objects prompted by GT boxes)", points_status="GT (LIDAR_TOP, 32 beams, sparse)", text="""
## nuScenes specifics
- World: since every clip-frame quantity (cameras, points, boxes, poses) is height-corrected into the structure
  frame (nuScenes ego z was pinned to 0; slabs and boxes disagreed by 0.3–2 m before). Do not add dz again.
  After the fix the far-range slab-minus-LiDAR ground median is 0.7 cm (p10 −7.7 cm); about 24 % of slab parts still
  have p90 > 30 cm (no LiDAR semantics in nuScenes).
- Boxes `box_src=gt`: annotation at 2 Hz, interpolated to every frame (`key` / `interp` flags) — interpolated frames
  are as good as key frames. Far boxes have no LiDAR points (vehicles at 35–50 m: 30.1 % with 0 points) = unverifiable.
- Boxes `box_src=fit` (vegetation, poles, buildings, signs, fences): PSEUDO. boxcheck over 6 clips (after zfix):
  A 56 / B 105 / C 104 / U 135; 189 of 400 not checkable by LiDAR.
- LiDAR is sparse: only 1.3 % of pixels are depth conf 4, so the dense depth is mostly pseudo; LiDAR farther than
  pseudo on 10.1 % of pixels (24 % on vegetation). LiDAR–camera time offset median 14.1 ms.
- `humans_pose_v2.json`: PSEUDO poses anchored to GT boxes; nuScenes physical check after zfix: 335 ok / 42
  penetrating / 26 floating.
""")
DS["ca1m"] = dict(cam_status="GT (laser-registered poses gt/RT.json)", struct_status="semi-GT (from the Faro laser mesh + annotated boxes: walls, floor, ceiling, doors, windows; wall thickness rarely measured)",
                  inst_status="PSEUDO (GT-box-derived mask fused with SAM3 by IoU, conf in objects.json inst_conf)", points_status="GT (Faro laser)", text="""
## CA-1M specifics
- Object boxes: GT annotation (static, oriented, laser-registered). 66.3 % of visible box-frames are truncated.
- Classes: val captures have almost no names ("object"). `cls_src`: gt = dataset name; `vlm_qwen38` = Qwen3.8-Flash
  vote (valid class, keep `cls_conf`; tier by number of views: T1 = 3/3 of the first 3 views, T3 = >= 4/5 of 5 views,
  T4 = 10 views top class >= 4 votes and >= 80 %). Calibration against GT names (strict match, 600 boxes):
  **T1 0.76, T3 0.72, T4 0.77** (all 0.758, lenient synonyms 0.845) — i.e. about 1 in 4 VLM names is wrong.
  `vlm` (397B 3 votes): 3/3 trustworthy, 2/3 about 11/13, 1/3 about 4/19 (treat 0.333 as unknown). `none` = no class.
  In this val set 22 % of boxes remain unclassed.
- Laser depth is GT geometry of the scan, but scan and video were not captured together: doors, curtains, furniture,
  the operator, glass. `scan_mismatch` (in the labelpack): 1 = iPad LiDAR confirms the laser is wrong, 2 = unverified,
  3 = LiDAR sides with the laser. 22.7 % of frames changed, 1.24 % of laser pixels replaced. Audit: 10 of 20
  spot-checked clips had a GT error. Windows / glass: treat laser as conf 1.
- Depth conf (val, pixel shares 0/1/2/3/4): 0.0001 / 0.0551 / 0.0176 / 0.081 / 0.8462; conf-3 pseudo vs laser
  median 0.885 %.
- Structure QC: wall point coverage p10/p50/p90 81.5 / 89.5 / 94.5 %; 58 % of doors / windows could not be attached to
  a wall (host_wall null); measured wall thickness only on 2.9 % of walls.
""")
DS["scannetpp"] = dict(cam_status="GT (ScanNet++ iPhone COLMAP aligned to the laser scan)", struct_status="semi-GT (from the laser mesh + annotation: walls, floor, ceiling, doors)",
                       inst_status="GT (ScanNet++ mesh instance / semantic annotation ray-cast; ids >= 60000 = wall / floor / ceiling regions)", points_status="GT (laser mesh depth)", text="""
## ScanNet++ specifics
- Object boxes: GT (`gt_anno_obb` = annotation OBB; `gt_mesh_fit` = PCA box of the annotated vertices when the OBB
  axis tilts >= 8 degrees). Classes: GT annotation names (`cls_src=gt_anno`), many raw names are "object".
- points.npz carries `instance` = ScanNet++ objectId per point (GT) = objects.json `id` of the clip.
- Mesh depth bleeds at object edges: 38 % of mesh-vs-pseudo disagreement lies in the +-4 px edge band (10.8 % of
  pixels). Mesh vs iPhone LiDAR median relative error 1.16 %.
- Depth conf shares (official set) 0/1/2/3/4: 0.0005 / 0.0408 / 0.0183 / 0.1186 / 0.8218.
- Fitted boxes (`gt_mesh_fit`) boxcheck over 14 clips: A 25 / B 103 / C 92 / U 4 (iPhone LiDAR; small objects use the
  annotation OBB = not independent).
- Structure QC: wall coverage p10/p50/p90 94.9 / 98.7 / 99.8 %; 41 % of doors / windows unattached; wall thickness
  measured on 10.8 %.
""")
DS["dronescapes"] = dict(cam_status="semi-GT (RECONSTRUCTED: visual PnP on the official SfM depth + telemetry / GPS; focal length estimated, f = 760 px)",
                         struct_status="none for barsana (other scenes: road / ground slabs from segprop8)", inst_status="PSEUDO (SAM3 text prompt + Mapillary connected components; inst_conf 0–2)",
                         points_status="semi-GT (SfM reconstruction, not laser)", text="""
## Dronescapes specifics
- No laser anywhere: the "sensor" depth is the dataset's SfM/MVS depth (reconstruction). Depth png 0.05 m per step
  (not mm; depth reaches ~1.8 km).
- Merged depth conf has no 4: SfM pixel 3 if pseudo agrees within 5 %, else 2; hold-out SfM vs pseudo AbsRel conf 3 /
  all: barsana 2.3 % / 6.8 %.
- seg: Mask2Former Mapillary-65 (pseudo). barsana has no human segprop8 labels.
- Objects: all PSEUDO (Mapillary class family, fitted boxes; `cls_unclear` = unreliable). boxcheck (single-model
  depths, semi-independent) over 3 clips: A 246 / B 296 / C 213 / U 41; large tree / terrain boxes span 100–480 m;
  21 hard "sinks below ground" flags.
""")
DS["oxspires"] = dict(cam_status="GT (TLS-registered trajectory gt-tum x official cam0 calibration; fisheye undistorted)",
                      struct_status="semi-GT (TLS: ground slabs + wall / facade planes only, classes all `fit`, no semantics)",
                      inst_status="PSEUDO (Mask2Former Mapillary + SAM3, tracked via TLS voxels)", points_status="GT (TLS map; static: people / buses / moved objects can be missing)", text="""
## Oxford Spires specifics
- points.npz = the TLS map (3 cm voxels). The sensor depth here = TLS rendered into each frame (depth_src 1); the
  hand-held LiDAR (labelpack depth_lidar, sparse) was used to verify: final depth vs LiDAR AbsRel 1.68 % (mean of per-clip
  medians), 0.56 % of frames still have > 10 % raw TLS-vs-LiDAR error.
- Objects: no dataset annotation at all. Static boxes are TLS point fits (`box_src=fit`), dynamic ones per-frame depth
  fits (`box_src=depth`); classes from Mapillary segmentation or 397B votes. boxcheck (hand-held LiDAR, independent):
  static A 25 / B 27 / C 54 / U 16 (3 clips); dynamic tracks A 57 / B 33 / C 40 / U 13.
- Structure QC: ground coverage p10/p50/p90 83.5 / 91.7 / 96.7 %.
""")
for k in ("dl3dv", "spatialvid"):
    DS[k] = dict(cam_status="semi-GT (dataset's own estimate: DL3DV COLMAP / SpatialVID MegaSaM — not ground truth; cameras_vggt_omega.json in the clip labels is an independent re-estimate)",
                 struct_status="none", inst_status="PSEUDO (SAM3 video tracking x Mask2Former COCO panoptic)",
                 points_status="PSEUDO (model depth, relative scale)", text=f"""
## {'DL3DV' if k == 'dl3dv' else 'SpatialVID'} specifics — no sensor at all
- RELATIVE SCALE: units are the dataset's SfM units, not metres (meta scale_to_metric_est is only a rough guess).
  `scale_mode` must be `relative`; never apply metre thresholds.
- Depth is the median of three models (DA3, VGGT-Omega, pi3) aligned to triangulated sparse points: PSEUDO.
  Agreement with the sparse points (this clip's qc.json) is only a consistency figure, not accuracy against a sensor.
  {'DL3DV is inside the training data of DA3 and VGGT-Omega, so the agreement is optimistic.' if k == 'dl3dv' else 'SpatialVID depth is only partly valid and its motion masks are weak.'}
- `blk metrics` compares with conf-3 PSEUDO depth: a hint for gross errors only.
- Objects: COCO panoptic classes, fitted boxes (`fit` / `fit_per_frame`): all PSEUDO. boxcheck (single-model depths,
  semi-independent): {'A 37 / B 13 / C 6 / U 12 (3 clips)' if k == 'dl3dv' else 'A 52 / B 34 / C 30 / U 10 (5 clips)'}.
""")

TIERS = """
## Confidence tiers and measured reliability
**Merged depth `depth_conf` (0–4).** 4 = sensor pixel that agrees with the pseudo depth within 5 % (sensor-verified);
1 = disagreement (the value is the sensor's for laser / LiDAR datasets — or a replaced value where the scan is known
wrong); 3 / 2 / 1 in sensor holes = pseudo tiers (3 = models agree within 5 % + multi-view check; 2 = models agree;
1 = disagree); 0 = no value. Measured pseudo error vs sensor (hold-out, AbsRel): conf 3 — CA-1M 0.83 %, ScanNet++ 0.89 %,
Waymo 1.9 %, nuScenes 4.2 %; conf >= 2 — 0.88 / 1.03 / 2.2 / 4.7 %; conf 1 pixels 12–29 % error; dynamic objects
nuScenes 13.0 %, Waymo 5.3 %. Only conf 4 is sensor truth.

**Static fitted boxes — `boxcheck` (labels/<clip>/objects_boxcheck_v16.json, summarised in objects_merged.json).**
Only boxes we fitted (`box_src=fit` / `gt_mesh_fit`) are checked; dataset GT boxes are not. A second independent source
(per-frame LiDAR / hand-held LiDAR / iPhone LiDAR; single-model depth for DL3DV / SpatialVID / Dronescapes =
semi-independent) is fitted again and compared:
- A: second source agrees (>= 80 % of its points inside the box + horizontal match), fit quality >= 0.5, no hard flags;
- B: agrees with weaker fit (0.3–0.5) or partial agreement, no hard flags;
- C: hard flags (e.g. sunk into the ground, implausible size), disagreement or fit quality < 0.3 — treat as wrong until confirmed;
- U: the second source saw too little to check — unverified, only physically checked.
`recommended`: existing / existing_unverified / sensor (use the sensor box in alt_boxes) / existing_lowconf / drop.
All datasets together: 2042 boxes, A 462 / B 640 / C 584 / U 356.

**Dynamic fitted tracks — `boxcheck_dyn`** (only where tracks were fitted: Oxford, DL3DV, SpatialVID, Dronescapes): the
same A/B/C/U per frame and per track (`track_tier`, `frame_tiers`, `smoothed_frame_tiers`, `recommended_per_frame`).

**Human poses — `humans_pose_v2.json`** (PSEUDO, Waymo / nuScenes picks only): two models (Multi-HMR, Human3R) posed
the same person-frame, both anchored to the GT box (box yaw, soles on the box bottom), so they are NOT independent of
the box. Tier A: both agree (PA-MPJPE <= 5 cm, anchored <= 4.5 cm, roots within ~1 m); B: PA <= 8 cm, anchored <= 7 cm;
C: disagree; S_mh: only Multi-HMR; S_h3r: only Human3R (no chosen pose). Measured on Waymo GT keypoints (PCK@0.05h /
@0.10h): A 0.719 / 0.984, B 0.679 / 0.965, C 0.581 / 0.902, S_mh 0.573 / 0.932, S_h3r 0.519 / 0.862; 3-D PA-MPJPE A
6.66 cm, B 7.62, C 7.80. Human3R's own root position is off by ~83 cm and is never used. In v0.2 a person is a
box-only mannequin unless you have joints you trust (person_skeleton, motion H).

**Instances / classes.** inst_conf 3 / 2 / 1 per object-frame (box-prompted IoU >= 0.7 / 0.5–0.7 / below; without a GT
box: semantic consistency + SAM score). CA-1M pixel shares 59 / 19 / 22 %. Classes: `cls_src` gt / gt_anno = dataset
annotation; seg = segmentation class family (pseudo); vlm / vlm_qwen38 = VLM vote with `cls_conf` (see dataset notes);
none = unknown. `cls_v02` in objects_merged.json is a keyword draft mapping — check it.

**Structure layer (labels/structure.json).** Per-field `provenance`: sensor (measured), dataset_annotation, fit (CPU
geometric fit on GT points), inferred; `thickness` only when measured (else null and `render_thickness` with
source display_default = not a measurement); `absent` / `missing` say what was deliberately not produced. Built only
from dataset 3-D truth (laser mesh, LiDAR semantics, official maps, TLS), no learned models.
"""


def render(pk):
    ds = pk.ds; d = DS[ds]
    s = HEAD.format(key=pk.key, ds=ds, clips=", ".join(c["name"] for c in pk.C), nf=len(pk.G), W=pk.W, H=pk.H,
                    scale="metric (m)" if pk.metric else "RELATIVE (dataset units, not metres)")
    s += COMMON_LAYERS.format(nkey=len(pk.key_frames), cam_status=d["cam_status"], sensor_desc=pk.sensor["desc"],
                              unit=pk.sensor["unit"], units="m" if pk.metric else "dataset units", sensor_status=pk.sensor["status"],
                              points_file=pk.points_info["file"], points_note=pk.points_info["note"], points_status=d["points_status"],
                              struct_status=d["struct_status"] if pk.structure else "none for this scene", inst_status=d["inst_status"],
                              nref=len(pk.sets["referee"]), nfin=len(pk.sets["final_test"]))
    s += d["text"]
    # scene-specific counts
    M = pk.objects; lines = []
    bsrc = collections.Counter(str(o.get("box_src")) for o in M); csrc = collections.Counter(str(o.get("cls_src")) for o in M)
    tiers = collections.Counter((o.get("boxcheck") or {}).get("conf_tier") for o in M if o.get("boxcheck"))
    dtiers = collections.Counter((o.get("boxcheck_dyn") or {}).get("track_tier") for o in M if o.get("boxcheck_dyn"))
    ctier = collections.Counter(o.get("cls_tier") for o in M if o.get("cls_tier"))
    lines.append(f"- {len(M)} label objects ({sum(1 for o in M if not o['static'])} with per-frame tracks); box_src {dict(bsrc)}; cls_src {dict(csrc)}")
    if tiers:
        lines.append(f"- static fitted-box check tiers here: {dict(sorted((str(k), v) for k, v in tiers.items()))}")
    if dtiers:
        lines.append(f"- dynamic track check tiers here: {dict(sorted((str(k), v) for k, v in dtiers.items()))}")
    if ctier:
        lines.append(f"- VLM class tiers here: {dict(ctier)}")
    pose = collections.Counter(); ppl = 0
    for c in pk.C:
        p = f"{c['dir']}/humans_pose_v2.json"
        if os.path.exists(p):
            try:
                h = json.load(open(p)); pose.update(h.get("summary", {}).get("tiers", {})); ppl += h.get("summary", {}).get("n_persons", 0)
            except Exception:
                pass
    if pose:
        lines.append(f"- humans_pose_v2: {ppl} persons, person-frame tiers {dict(pose)}")
    qcs = []
    for c in pk.C:
        q = c["meta"]
        try:
            qc = json.load(open(f"{c['dir']}/qc.json"))
            fr = qc.get("depth_conf_frac") or qc.get("conf_frac") or (qc.get("depth") or {}).get("conf_frac")
            if fr:
                qcs.append(f"{c['name']}: {fr}")
        except Exception:
            pass
    if qcs:
        lines.append("- depth conf shares per clip (qc.json): " + "; ".join(qcs))
    s += "\n## This scene in numbers\n" + "\n".join(lines) + "\n"
    s += TIERS
    s += ("\n## Bottom line\nGT here: " + {"waymo": "photos, cameras, LiDAR, dataset boxes (vehicles / people / cyclists / signs), GT keypoints where present.",
          "nuscenes": "photos, cameras, LiDAR, dataset boxes (2 Hz, interpolated), map-derived structure.",
          "ca1m": "photos, cameras, laser depth / points (static scan), dataset boxes; class names mostly NOT GT.",
          "scannetpp": "photos, cameras, laser mesh depth / points, instance + semantic annotation, dataset boxes.",
          "dronescapes": "photos only; cameras, depth and points are reconstructions; all objects pseudo.",
          "oxspires": "photos, cameras, TLS map (static); all objects pseudo.",
          "dl3dv": "photos only; cameras are dataset estimates; depth / points / objects pseudo, relative scale.",
          "spatialvid": "photos only; cameras are dataset estimates; depth / points / objects pseudo, relative scale.", "physai": "photos, cameras, LiDAR (no semantics), dataset autolabel boxes (dynamic classes only)."}[ds]
          + "\nEverything else is a pseudo label with a measured error rate: use it as a hint, verify low tiers (conf <= 2, "
            "boxcheck C / U, pose C / S_*, VLM classes) against the photos and points, and say in provenance which source "
            "each parameter really rests on.\n")
    return s

DS['physai'] = dict(cam_status='GT (PhysicalAI-AV egomotion.offline x extrinsics; front_wide f-theta undistorted to pinhole, HFOV 100 deg)', struct_status='NONE (no map, no LiDAR semantics in PhysicalAI-AV)', inst_status='PSEUDO (SAM3 / SegFormer; dynamic objects prompted by dataset autolabel boxes)', points_status='GT (LiDAR, 128 beams)', text='\n## PhysicalAI-AV specifics\n- Boxes `box_src=gt`: obstacle.offline AUTOLABELS v2 (automatic, not human): vehicles / pedestrians / cyclists only - no signs, poles, buildings.\n- Boxes `box_src=fit`: PSEUDO boxes fitted to masks x merged depth (same as Waymo).\n- No HD map, no drivable-area polygons, no LiDAR semantics, no geo-reference (local frame = first rig pose).\n- seg: SegFormer-b5 Cityscapes classes (pseudo) on undistorted frames. Depth png scale 0.004 m.\n')
