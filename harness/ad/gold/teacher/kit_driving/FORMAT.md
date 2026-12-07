# scene.json format (gt_blockout)

World: metres, z up. Cameras: see cameras.json (K 3x3, c2w 4x4, OpenCV camera axes x right / y down / z forward).
Keep `frames` and all top-level keys of scene_auto.json; you rewrite `objects`.

## Objects
{"id": str (unique), "category": str, "kind": "static" | "stuff" | "dynamic" | "human",
 "boxes": [{"frame": -1, "center": [x,y,z], "size": [L,W,H], "R": 3x3 rotation (columns = box axes in world)}],
 "parts": [...optional, static objects (indoor and outdoor)...]}
- boxes[0] is the object's envelope. Without parts the object IS that box.
- kind "dynamic" / "human" objects have one box per frame (moving cars / people): leave them unchanged.
- R for a box rotated by yaw a about z: [[cos a, -sin a, 0], [sin a, cos a, 0], [0, 0, 1]].

## Parts (static objects, indoor AND outdoor; each part = a world box {center, size, R} = its envelope, plus a shape)
  shape "box"  (default) solid box
  shape "cyl"  solid cylinder along local axis "axis" (0/1/2, default 2 = local z); radii = the other two half sizes
  shape "tray" hollow open box, open toward local +z: "floor" = floor thickness, "t" = wall thickness
               (sink basin, bathtub, drawer, open bin)
  shape "cup"  hollow open cylinder (axis local z, open +z): "t" wall, "floor" floor (round basin, bucket, pot, bin)
  shape "ell"  solid ellipsoid inscribed in the box (semi-axes = half sizes): tree / shrub crowns
  shape "cone" solid cone, base on the local -z face, apex at the +z face centre: ONLY the crown of a conifer the photos show as conical
Indoor non-stuff objects whose envelope is < 0.12 m in every dimension are not rendered.
Walls / floor / ceiling are kind "stuff" objects (category wall / floor / ceiling), usually a few large thin boxes as parts.

## Outdoor (scene "outdoor": true)
Static objects WITH parts are drawn from their parts exactly (shapes above). Objects WITHOUT parts are drawn from their single box by
category template: car / truck / bus / bicycle / tree (trunk + one ellipsoid crown, box from ground to crown top) / pole (cylinder) /
street lamp / sign / traffic light (pole + board/head in one box) / cone / building; any other category = plain box.
Trees (tree rule): ONE object per tree = one trunk (shape "cyl", axis 2, vertical, thin) + ONE crown (shape "ell"; "cone" only
for a conifer the photos show as conical). Trunk foot on the ground, crown base on (or just around) the trunk top, crown outline over the
trunk. Palm = tall slender trunk + small crown at the top; shrub = one low "ell" standing on the ground, no trunk. No stacked
cylinder / box crown layers, no crown split into several objects, no several trunks in one object. Crowns are drawn green, trunks bark.
Poly surfaces: {"id", "category", "kind": "stuff", "poly": [[x,y,z], ...] closed outline in world,
"thickness": slab thickness below the outline, "height": optional extrusion above (buildings)}.
Ground categories: road, sidewalk, ground, terrain, crosswalk, water, ... Buildings are poly footprints with height.

## Metrics (blk metrics)
err_c  = mean over held-out sensor-depth pixels of min(|d_render - d_sensor| / d_sensor, 1), a pixel with no geometry counts 1
AbsRel = mean |d_render - d_sensor| / d_sensor over pixels where both exist
hole   = fraction of sensor pixels where the blockout has no geometry
primitives = rendered boxes/parts of static objects; small_fragments = primitives < 2 L or largest face < 0.012 m^2

## Far-building layers (newlabels/, package world = scene world here)
newlabels/points_static_sem.npz : static points of the whole sequence (pseudo depth conf >= 2 back-projected, voxel-merged; same
  points as the labels' points_static.npz) with a semantic class per point:
  xyz (N,3) float32 world m; rgb (N,3) uint8; weight (N,) float32 = support (conf-weighted observations);
  sem (N,) uint8 = class index into seg_classes (argmax of depth-conf-weighted seg votes; 255 = no vote); sem_frac (N,) float16 =
  share of the winning class; seg_classes (19,) str (Cityscapes: road, sidewalk, building, wall, fence, pole, traffic_light,
  traffic_sign, vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle).
  Points farther than 150 m from the observing camera were cut when the layer was made; far facades are sparse.
newlabels/labels/objects_farbld_v2.json : {"objects": [...]} building instances that have no 3-D box in objects_merged.json
  (same "id"), box_src "far_facade_fit", fitted from pseudo depth (conf >= 2): "track" [{"f": -1, "center", "size", "R"}] (only
  when fit_status "ok"), "facade" = vertical plane {"origin" [x,y,z], "u" horizontal direction, "n" normal towards the cameras,
  "u_range" [a,b] along u from origin, "z_range" [z0,z1] world z, "width_m", "height_m", "depth_spread_m" (pseudo-depth spread
  along n, an uncertainty, not building depth)}, "range_med_m" camera distance, "dist_traj_xy_m" distance to the camera path,
  "frames_tier" multi (>= 3 frames) / few. Hints: check them against the photos before building on them.
