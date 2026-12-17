# astra_lib API (r5) - quick reference for DS

Functions distilled from Astra's accepted driving-scene scripts (dev + reserve scenes only). Each docstring names the
source scene + script. Deps: numpy, scipy, cv2 (shapely not needed). Put `astra_lib/` in the work dir: `import astra_lib as AL`.
Rules baked in: every number is measured (LiDAR / map / photo) or a documented Astra template size; when evidence is
missing a function returns None / builds nothing instead of using a default. Provenance strings say where things came from.

## Typical call order
```python
import numpy as np, astra_lib as AL
from astra_lib import common as C, ground as GR, paint as PA, tree as TR, pole as PO, signals as SG, building as BU, farbld as FB, misc as MI
sc = C.Scene('.')
m = GR.class_masks(sc); F, frep = GR.fit_class_fields(sc, m)                 # outlines + robust smooth fields
gobjs, mesh = GR.triangulate_ground(sc, m, F); gobjs += GR.curb_strips(sc, F)
surf = GR.Surface(gobjs); zf = surf.zfun(F['road'].z); gz = surf.zfun(sc.ground_z)
paint = PA.map_line_strips(sc, zf) + PA.crosswalk_stripes(sc, zf); PA.reseat_paint(paint, surf)
road = lambda xy: GR.in_class(m, 'road', xy)
V, Vp = TR.vegetation_points(sc); seeds, src = TR.trunk_seeds(sc, V, road=road)
trees, used, tinfo = TR.build_trees(sc, V, seeds, pseudo=Vp, palms=set(), seed_src=src)   # palms: seed idx seen as palms on photos
rest, _ = TR.residual_vegetation(sc, V[~used])
poles, pa = PO.build_poles(sc, trunks_xy=TR.measured_trunks(sc, seeds, src)); poles, sa, absorbed = PO.absorb_signs(sc, poles)
for p in poles: PO.raise_to_photo_top(sc, p)                                 # LiDAR stops at ~5-6 m on tall masts
poles, _ = SG.attach_signal_heads(sc, poles); poles, _ = SG.overhead_signals(sc, poles)
# lamp arm only with evidence: r, fr = PO.lamp_arm_evidence(sc, xy, top); d, dist, basis = PO.direction_to_road(m, xy); PO.add_lamp_arm(p, d, basis+...)
B, isl = BU.building_points(sc)
fac = BU.facades_from_structure(sc, B); fac += BU.facades_from_points(sc, B[isl] if isl.any() else B, exclude=fac)
fac = BU.merge_collinear(fac + [f for f in FB.farbld_facades(sc) if FB.verify_seg(sc, f)[0]])
bobjs = [o for i, f in enumerate(fac) for o in BU.facade_object(sc, f, road=road, id=f'facade_{i:03d}')]
bad = {a['id'] for a in BU.audit_facades(sc, bobjs) if (a['pass_through'] or 0) > .55 or a['floating'] > .3}
TR.reanchor_trees(trees + rest, gz)                                           # after the ground is final
objs, log = MI.fix_fragments(gobjs + paint + trees + rest + poles + [o for o in bobjs if o['id'] not in bad])
S = C.compose_scene(sc.auto, objs, drop=lambda o: ...)                         # replace the classes you rebuilt
assert not MI.validate(S, sc.auto); C.save_scene(S, 'scene.json')
```

## common
- `Scene(work='.')` - lazy reader: `cams, frames, W, H, key_frames, adref, G, gtree, P, seg (None on nuScenes), ptree, static, auto, merged, farbld, structure, camera_path_xy, dataset`.
- `Scene.ground_z(xy, k=30)` - median z of k nearest LiDAR ground points.
- `Scene.lidar_class(name)` / `Scene.static_class(names, min_frac=.5)` - Waymo LiDAR class mask / pseudo static points by Cityscapes class.
- `Scene.proj(f, X)` -> (uv, depth); `Scene.ray(f,u,v)`; `Scene.atdepth(f,u,v,d)`; `Scene.ray_plane(f, uv, origin, normal)`; `Scene.z_at_xy(f,u,v,xy)`; `Scene.frames_seeing(X, n=2)`.
- `Scene.seg_img(f)`, `Scene.sensor_depth(f)` - full-size seg ids / LiDAR depth (m) or None.
- `part(center, size, shape='box', R=None, axis=None)`; `obj(id, cat, parts, provenance)`; `box_obj(...)`; `poly_obj(id, cat, xy, z, thickness, height=None)`.
- `beam(a, b, d, shape='cyl', width=None)` - part spanning two points; `beam_R(a,b)`; `yawR(a)`; `envelope(parts)`; `refresh_envelope(o)`.
- `obj_zrange(o)`, `obj_xy(o)`, `save_scene(S, path)`, `compose_scene(auto, new_objects, drop)`.

## poly2d (no shapely)
- `area, clean, contains(poly, pts), halfclip(p, n, b, positive), clip_convex(p, clipper), triangulate(poly)`.
- `segment_runs_outside(a, b, inside_fn)` - pieces of a wall line outside e.g. the road mask.
- `Grid(lo, hi, res)`: `rasterize, sample, close, dilate, erode, fill_holes, drop_small, contours, outer_polys, dist_to`.

## ground
- `class_masks(sc, res=.2, close_m=.4, ...)` -> {grid, road, sidewalk, terrain, label}; sidewalk > road > terrain.
- `in_class(masks, cls, xy)` - bool per xy.
- `road_axis_angle(sc)` - camera-path direction for the anisotropic grid.
- `fit_height_field(pts, node=(12,6), angle, cell=1, lam=.3, huber=.035)` -> `HeightField` (`.z(xy)`, `.stats`, `.shifted(dz)`); 1 m medians + Huber IRLS.
- `fit_class_fields(sc, masks, node_road=(12,6), node_side=(10,5), node_terrain=(10,10))` -> (fields, report).
- `robust_plane(pts)`, `cell_medians(pts, cell)`.
- `triangulate_ground(sc, masks, fields, tile=10, tol=.25)` -> (poly objects, mesh); shared vertices, slivers relabelled, seams stitched, < .005 m^2 dropped.
- `curb_strips(sc, fields, half_width=.09)` - ribbons along adref curbs, measured rise.
- `Surface(objects)`: `.query(xy)` (NaN off-ground), `.zfun(fallback)`.
- `stitch_seams(objects, tol=.025)`; `ground_residuals(sc, objects)` - AD(c)-style locator.

## paint
- `map_line_strips(sc, zfun, width=.15, dash=3, period=12.2, dashed=None, phases=None)` - every map line; dashes only when the type says (nuScenes: pass `dashed`/`phases` from photos).
- `crosswalk_stripes(sc, zfun, stripe=.5, period=1.0)` - zebra bars inside map crosswalks.
- `reseat_paint(objects, surface, lift=.012, min_clear=.009)` - run after every ground change.

## building
- `building_points(sc)` -> (pts, is_lidar).
- `facade_height(sc, a, b, base, pts, top_q=.97, struct_top=None, photo_top=None)` -> (top, evidence).
- `facades_from_structure(sc, pts)`, `facades_from_points(sc, pts, exclude=...)` (LiDAR stop plane RANSAC), `facades_from_instances(sc, pts)` -> Facade records {a, b, top, base, ids, src, prov}.
- `merge_collinear(facades)`; `facade_object(sc, f, depth="auto", road=None)` -> poly footprint(s), wall vs building. depth="auto" (default): depth from the LiDAR structure run behind the wall line (`facade_depth`), a 0.24 m sheet only when the sensor saw nothing behind it (o["depth_src"] says which). Do not pass a number unless you measured it.
- `audit_facades(sc, objects)` -> pass-through share / floating per footprint; `drop_duplicates(objects)`.

## farbld (photo measurements -> Facade)
- `facade_from_pixel_span(sc, frame, u0, u1, v_roof, depth)`; `photo_facade(sc, frame, bbox, dist)`.
- `roof_v_from_seg(sc, frame, u0, u1)`; `roof_z_from_seg(sc, a, b, base)` -> photo roofline z (pass as `photo_top`).
- `farbld_facades(sc)` - objects_farbld_v2 hints; `verify_seg(sc, f)` -> (ok, n_frames, frames) (>= 2 photos).

## tree
- `vegetation_points(sc)` -> (V LiDAR foliage, Vp pseudo foliage).
- `lidar_trunk_candidates(sc, V)`, `chm_peaks(sc, V)`, `auto_tree_positions(sc)`.
- `trunk_seeds(sc, V, road=None, min_sep=2.6, extra=None)` -> (seeds, src); `measured_trunks(sc, seeds, src)`.
- `assign_points(V, seeds, ground_z)`; `fit_tree(id, xy, Q, ground, pseudo=None, palm=False)`; `build_trees(sc, V, seeds, pseudo, palms)` -> (objs, used, info).
- `residual_vegetation(sc, R)` -> shrubs / vegetation; `hedge_from_points(id, Q, ground_z)`.
- `reanchor_trees(objects, zfun)`; `trees_in_road(objects, road)`.

## pole
- `build_poles(sc, trunks_xy=None)` -> (poles, audit): all start poles kept, supported clusters added.
- `absorb_signs(sc, poles)` -> (objs, audit, absorbed_ids); `pole_object(sc, id, xy, top, diam)`; `pole_top(sc, xy, r, z0)`.
- `photo_top(sc, xy, z0)`; `raise_to_photo_top(sc, o)`.
- `lamp_arm_evidence(sc, xy, z_top)` (> 3 = arm seen); `direction_to_road(masks, xy)` -> (vec, dist, basis).
- `add_lamp_arm(o, direction, basis, reach=2.0)`; `add_twin_arms(o, direction, basis)`; `dedupe_poles_trees(poles, trees)`.

## signals
- `light_points(sc)`; `cluster_points(Q, link=.5)`; `head_box(Q)` (w .22-.40, d .30, h .70-1.20).
- `attach_signal_heads(sc, poles)` - heads on the pole they hang on.
- `overhead_signals(sc, poles, max_reach=12)` - boom + head for clusters out over the road.
- `add_mast_arm(o, end, basis, heads_t=(.45,.9))` - boom to a measured end point.

## misc
- `board_along_polyline(id, cat, pts, zfun, height)` - fences / hoardings; `shelter(id, center, length, depth, yaw, zfun)`.
- `reground(o, zfun)` - static object bottom onto the final ground (never people / cars).
- `fragments(objects)` (referee definition), `fix_fragments(objects)`, `validate(S, auto)`, `inventory(objects)`.
