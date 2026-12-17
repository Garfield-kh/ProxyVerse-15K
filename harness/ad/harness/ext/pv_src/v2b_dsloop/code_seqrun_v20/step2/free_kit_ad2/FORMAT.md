# scene.json format (gt_blockout)

World: metres, z up. Cameras: see cameras.json (K 3x3, c2w 4x4, OpenCV camera axes x right / y down / z forward).
Keep `frames` and all top-level keys of scene_auto.json; you rewrite `objects`.

## Objects
{"id": str (unique), "category": str, "kind": "static" | "stuff" | "dynamic" | "human",
 "boxes": [{"frame": -1, "center": [x,y,z], "size": [L,W,H], "R": 3x3 rotation (columns = box axes in world)}],
 "parts": [...optional, indoor static objects only...]}
- boxes[0] is the object's envelope. Without parts the object IS that box.
- kind "dynamic" / "human" objects have one box per frame (moving cars / people): leave them unchanged.
- R for a box rotated by yaw a about z: [[cos a, -sin a, 0], [sin a, cos a, 0], [0, 0, 1]].

## Indoor parts (each part = a world box {center, size, R} = its envelope, plus a shape)
  shape "box"  (default) solid box
  shape "cyl"  solid cylinder along local axis "axis" (0/1/2, default 2 = local z); radii = the other two half sizes
  shape "tray" hollow open box, open toward local +z: "floor" = floor thickness, "t" = wall thickness
               (sink basin, bathtub, drawer, open bin)
  shape "cup"  hollow open cylinder (axis local z, open +z): "t" wall, "floor" floor (round basin, bucket, pot, bin)
Indoor non-stuff objects whose envelope is < 0.12 m in every dimension are not rendered.
Walls / floor / ceiling are kind "stuff" objects (category wall / floor / ceiling), usually a few large thin boxes as parts.

## Outdoor (scene "outdoor": true)
Parts are ignored outdoors: every object is rendered from its single box by category template:
car / truck / bus / bicycle / tree (trunk + crown, box from ground to crown top) / pole (cylinder) /
street lamp / sign / traffic light (pole + board/head in one box) / cone / building; any other category = plain box.
Poly surfaces: {"id", "category", "kind": "stuff", "poly": [[x,y,z], ...] closed outline in world,
"thickness": slab thickness below the outline, "height": optional extrusion above (buildings)}.
Ground categories: road, sidewalk, ground, terrain, crosswalk, water, ... Buildings are poly footprints with height.

## Metrics (blk metrics)
err_c  = mean over held-out sensor-depth pixels of min(|d_render - d_sensor| / d_sensor, 1), a pixel with no geometry counts 1
AbsRel = mean |d_render - d_sensor| / d_sensor over pixels where both exist
hole   = fraction of sensor pixels where the blockout has no geometry
primitives = rendered boxes/parts of static objects; small_fragments = primitives < 2 L or largest face < 0.012 m^2
