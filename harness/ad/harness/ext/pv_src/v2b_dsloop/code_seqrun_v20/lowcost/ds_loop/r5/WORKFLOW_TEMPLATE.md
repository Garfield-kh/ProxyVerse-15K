# Driving-scene blockout: phased workflow template (distilled from 72 Astra sessions)

依据：开发集 60 景（opt 30 + val 30）+ 备用 12 景的 Astra std 直跑会话（72 个）与 38 个 fbfix 补轮会话；
**test 40 景的日志/代码/结果一概未读**（所有脚本先读 test_keys.txt 并断言不相交）。逐调用序列见 `r5/astra_phase_seq.json`，分类器 `r5/_work/phase_tag.py`
（DS 对比 agent 直接 import），统计口径和逐景序列见文末附录 A。上一轮提炼（42 景）见 `analysis/ASTRA_WORKFLOW.md`，本文不重复其中的参数细节，只在需要处引用。

How to use: each `## Px` section below is written in English so it can be pasted as the phase sub-prompt for DS. Function names
follow `r5/LIB_API.md` (`import astra_lib as AL; from astra_lib import common as C, ground as GR, paint as PA, tree as TR, pole as PO,
signals as SG, building as BU, farbld as FB, misc as MI`); steps marked "(not in lib)" must be coded by hand. Every section also says
what to do without the function.
Thresholds quoted as "per TASK.md" are scene-specific and printed in TASK.md / `./blk ad`; never hard-code another scene's numbers.

## Overall shape (what Astra actually does)

- Median session: ~180 tool calls, ~82 blk calls (view 56 / metrics 14 / ad 10), 14–15 metrics rounds, 17 distinct frames viewed,
  22 image looks, 2 reverted trials. Code is organised **by round** (`roundN.py`, `build_scene.py`, `build_ground.py`), not by object
  class: one round usually touches 2–3 phases, then re-checks with metrics + ad.
- Canonical order (72 sessions): **P0 → P1 (+P4, P5 in the same first build) → P3 / P2 / P6 → repeated P1 refits → P7 → P8**.
  The first editing round is ground-led in 66/72 scenes (P1P4P5 ×10, P1P5 ×9, P1P3P4P5 ×6, P1P4 ×5, P1 alone ×4); only ~6 scenes
  start with buildings/trees. Ground is entered before buildings in 55/68, before trees in 48/71; poles and paint are usually built
  in the *same call* as the ground (36 and 44 scenes) because they are seated on it.
- Ground is never "done" early: P1 is re-entered after a gap 2.1 times per scene on average, and owns ~half of all reverted trials.
  Every ground change is followed by re-seating paint (P5) and re-anchoring trees / poles / people (P7).
- The walk-through (P8) starts at ~84 % of the session; most of the late window is spent on small, evidence-backed additions
  found while walking the 16 key frames.

---

## P0 Open: read the materials, look before editing

**Goal.** Know the scene before writing anything: what the start scene gets wrong, what the reference layers contain, what the photos show.

**Inputs.** `FORMAT.md`, `newlabels/SOURCES.md`, `TASK.md` (thresholds), `./blk` (help); key/count dumps of `scene_auto.json`
(objects by category/kind), `ad_ref/adref.json` (surfaces by cls, curbs, map_lines with types, map_crosswalks, pole_clusters with
`supported`, camera_path_xy), `newlabels/labels/objects_merged.json` (box_src / tier), `structure.json` (roads / sidewalks / curbs /
facades / ground), `objects_farbld_v2.json` (far building boxes + facades), `bridge/FRAME_MAP.json`, `cameras.json`, `frames/`.

**Steps.**
1. One python call that prints keys + counts + two samples of every JSON above (no edits).
2. `./blk metrics scene_auto.json` once, then `./blk view` on first / middle / last key frame (3 views). Optionally `./blk top`.
3. Look at the raw photos as one contact sheet (all 16 key frames) to classify the scene: urban / suburban / highway / intersection,
   day / dusk / night, moving or nearly static camera, tree-heavy, palms, bridges, open structures (shelters, canopies, fences).
4. Check environment once (which python has shapely: use the conda python named in the tool description). Do not spend calls hunting libraries.
5. Write a 5-line plan: which defects of the start scene come first (usually: fragmented ground, AABB buildings / vegetation blobs,
   missing poles / paint).

**Do not.** Do not delete or blank the outdoor `parts` of the start scene to "make it valid" — Astra tried this in b30 (R0 diagnosis in
~15 sessions) and always reverted: removing parts exposes huge AABBs. Replace bad parts with meaningful templates instead.

**Checks / exit.** Start metrics + AD line recorded (they are the reference for the gate); 3 views looked at.

统计：P0 占调用 1→约 25（P1 进入调用中位 27），P0 阶段内 blk 中位 5（view 4 / metrics 1），单独看原始照片 5 [3–8] 次/景，位置中位在全程 37 %（开局分类场景，之后在中段用来确认类型/朝向）。

---

## P1 Ground: road / sidewalk / curb / terrain as one continuous surface

**Goal.** One continuous ground: road, curb, sidewalk, terrain as separate entities, no holes where LiDAR sees ground, carriageway
smooth (AD f), heights right (AD c), outlines straight (AD g), nothing covering the road (checklist f).

**Inputs.** `adref.surfaces` (road / sidewalk polygons), `adref.curbs`, `structure.json` roads / sidewalks / curbs (semi-GT),
`ad_ref/ground.npz` (LiDAR ground proxy G), `points.npz` (+ `lidar_seg` road/sidewalk/terrain classes where present),
camera path (`cameras.json` / `adref.camera_path_xy`), photos for ramps, islands, driveways, grass verges.

**Functions.** `m = GR.class_masks(sc)` (outlines, sidewalk > road > terrain) → `F, rep = GR.fit_class_fields(sc, m)` (per-class
`GR.fit_height_field`: 1 m cell medians + Huber IRLS on an anisotropic node grid along `GR.road_axis_angle`) → `gobjs, mesh =
GR.triangulate_ground(sc, m, F)` (shared vertices, slivers relabelled, < 0.005 m² dropped) → `gobjs += GR.curb_strips(sc, F)` →
`GR.stitch_seams(gobjs)`; locate AD(c) failures with `GR.ground_residuals(sc, gobjs)`; `surf = GR.Surface(gobjs)` gives the z-function
everything else is seated on. Convex splitting of concave polys: `poly2d.triangulate` / `clip_convex` (not automatic in lib).

**Without the function (what Astra does).**
1. Outlines: per category union the reference polygons, close narrow slits, simplify (a vertex every few metres, no raster staircase),
   then cut in the order sidewalk → road → terrain so nothing overlaps; drop pieces < 0.005 m². Keep real holes / islands / medians
   of the reference footprint as terrain or sidewalk (they are not road).
2. Carriageway heights: robust fit (Huber / IRLS) to **1 m cell medians** of LiDAR ground on the road within ~30 m of the camera path,
   on long patches (≈ 16–20 m along the road × 4–8 m across) that **share vertices**; keep the measured crown / cross-fall and split a
   patch only where photos and LiDAR show a grade change (intersection approach, side road entry, ramp). Far road (no reliable LiDAR,
   or LiDAR "ground" that is a bridge deck / bus roof / wall) **continues the near plane**.
3. Sidewalk: one plane (or a few large planes) per run between crossings, height = robust median of that run's LiDAR sidewalk ground,
   one curb step above the road edge (measured, typically 0.10–0.20 m); edges parallel to the lane lines.
4. Curb: separate narrow strips (0.15–0.30 m) along the road edge built from the sensor curb chain as many short smooth segments, cut
   against each other at corners and subtracted from road / sidewalk / terrain; extend the curb face slightly below the road so no
   dark step seam shows.
5. Terrain (grass, soil, embankment, planting strips): coarse robust Delaunay (≈ 3–5 m cells of LiDAR ground medians), may follow real
   slopes, never follows foliage, never covers road / sidewalk; outside LiDAR coverage extrapolate gently and mark `inferred`.
6. Topology clean-up: shared edges have equal height (except the one curb step); merge micro-slits into neighbours; **split concave
   polygons into convex pieces** (the renderer fan-triangulates polys: a concave poly draws triangles across the road edge);
   rebuild cuts per connected component; consistent upward winding; remove zero-area faces.

**Checks.** After each ground change: `./blk metrics` + `./blk ad` (AD a, c, f, g must PASS per TASK.md thresholds; c is measured on
5 m cell medians, f = carriageway area > 3 cm off its local 5 m plane ≤ 5 % and normal-turn steps > 2° ≤ 5 %), plus 2–4 `./blk view`
frames including near road with lane lines (look for waves, dark cracks, torn far patches, road bending up at the image edge).

**Rework triggers (Astra's reverted trials, P1 owns the most).**
- Grid too coarse (one 20–25 m global height field, one plane for a sloping scene) → AD (c) fails on cross-fall / grade changes.
- Grid too fine / weak regularisation / per-point fits of side roads → AD (f) normal jumps, bumpy road, wavy lane lines (the user's
  "路面崎岖、车道线扭曲" feedback).
- Global offsets (raise the whole road 2.5 cm, thinner 5 mm slabs) to win depth error → reverted; fix the fit, not the offset.
- Dense / adaptive terrain (1.5 m cells, absolute-height fields, one RBF over a big polygon) → reverted to coarse robust terrain.
- Road patches lifted to a bridge deck / vehicle roof (R05) → exclude those points, continue the near plane.
- After the final ground edit everything sitting on it must be re-seated (paint P5, trees / poles / people P7) — the fbfix rounds
  (R12 paint covered, R01 people floating, AD c) are exactly the cases where this was skipped.

**Scene-type branches.**
- Intersection / side roads: separate planes per arm with shared boundary edges; extra transition only at the measured grade change.
- Highway / expressway: long carriageway patches, shoulders are road; more ground rounds (P1 blk median 21) because far road and
  embankments dominate the view.
- Static camera (path < ~8 m): ground gets the most metric rounds (P1 metrics median 8) — almost no parallax, so heights come from
  LiDAR only; do not extrapolate far road beyond what the map and photos show.
- Night: pseudo segmentation labels dark crowns as road; trust 3-D heights + LiDAR ground, never pave where the 3-D points are foliage.

统计：P1 进入调用中位 27（占全程 0.17），归属 blk 中位 16 命令（view 7 / metrics 5 / ad 2），再进入 2.1 次/景，回滚 36 条（全部阶段最多）；
fbfix 反馈 AD(c) 17 次、R05 6 次、AD(g) 4 次、R08/R06/R09 共 6 次都落在 P1。

---

## P5 Paint: lane lines, crosswalks, photo paint, seated on the ground

(P5 is listed before P2 because Astra builds it together with the ground in the first round in 44/66 scenes.)

**Goal.** Every official map line painted (AD b coverage), dashed where the photo shows dashes, crosswalks inside the map polygons,
paint always above the road it crosses (R12), no off-reference paint without a photo.

**Inputs.** `adref.map_lines` (polyline + type, e.g. solid / BROKEN / double, PASSING_DOUBLE_YELLOW), `adref.map_crosswalks`,
the final road patches (heights), photos for dash phase, stop lines, arrows, bike-lane hatching.

**Functions.** `PA.map_line_strips(sc, zf, dashed=..., phases=...)` (dashes only when the map type says so; on nuScenes pass the
photo-read dash flags / phases), `PA.crosswalk_stripes(sc, zf)`, `PA.reseat_paint(objects, surf)` (after every ground change);
photo-only paint: `sc.ray_plane(f, uv, origin, normal)` per outline vertex (not in lib as one call).

**Without the function.**
1. Each map line → thin flat strips (~0.15 m wide) along the polyline; line type from the map: double = two strips; one-solid-one-dashed
   types = one solid + one dashed; BROKEN = ~3 m paint per 12.2 m period with the phase taken from the photo or lane-marker LiDAR;
   a line the map does not mark BROKEN and the photo does not show dashed is solid. Dashes behind the camera with no phase evidence:
   leave them out rather than painting solid.
2. Crosswalk = stripes inside the map polygon; check the photo — some crossings are two rows of short dashed border paint, not zebra.
3. Clip every strip to the road patch it lies on (cut per actual road triangle), give each clipped piece a unique id, merge collinear
   pieces on the same patch (keep real breaks), top = local road height + 12–18 mm (≥ 9 mm), thickness as small as allowed.
4. Photo-only paint (stop line, arrows, hatching): back-project the photo outline vertices onto the fitted road plane (ray–plane
   intersection), log the frame; never extrapolate an approach slope to place it.
5. **Re-run seating after every ground change.**

**Checks.** `./blk ad` item (b): coverage ≥ per TASK.md (typ. 0.8), crosswalk coverage ≥ 0.85 where present, mean distance ≤ 0.25 m,
no "solid over dashed" warning, off-reference paint logged; `./blk view` of 2–3 near-road frames (paint flat, straight, not wavy).

**Rework triggers.** Paint covered by ground after a refit (R12, the most frequent fbfix item, 23 of 38 补轮); coverage < 0.8 because
far / side-road lines were skipped (AD b, 16 补轮); filling a crosswalk to win coverage when the photo shows border rows (reverted);
paint extending onto the sidewalk (road IoU drops, reverted); painting outside the viewed corridor (reverted).

**Branches.** Intersections: more crosswalk / stop-line / arrow work (P5 blk median 4 vs 1 elsewhere). Highway: paint enters late
(median call 89) after embankments and far road are settled. Night: same rules; dash phase from LiDAR intensity where the photo is dark.

统计：P5 进入调用中位 30，与 P1 同一调用 44/66 景、P1 先于 P5 20 景、P5 先于 P1 2 景；fbfix 中 R12 23 次、AD(b) 16 次。

---

## P4 Poles, street lamps, traffic lights, signs

**Goal.** Add-only: keep every pole / lamp / sign / light of the start (AD d), add every supported pole cluster without an entity,
right template per type (pole / street lamp with arm + head / traffic light / sign = pole + board), standing on the ground.

**Inputs.** Start-scene `lidar_pole_*` objects, `adref.pole_clusters` (`supported`), GT sign boards in `objects_merged.json`,
LiDAR points around each pole (`lidar_seg` traffic-light / pole classes where present), photos for type, arm direction, mast arms.

**Functions.** `poles, audit = PO.build_poles(sc, trunks_xy=TR.measured_trunks(...))` (keeps all start poles, adds supported
clusters), `PO.absorb_signs(sc, poles)`, `PO.raise_to_photo_top(sc, p)`; lamp arms only with evidence: `PO.lamp_arm_evidence` →
`PO.direction_to_road(m, xy)` → `PO.add_lamp_arm` / `PO.add_twin_arms`; signals: `SG.attach_signal_heads(sc, poles)`,
`SG.overhead_signals(sc, poles)`, `SG.add_mast_arm(o, end, basis)`; trunk/pole duplicates: `PO.dedupe_poles_trees(poles, trees)`.

**Without the function.** (parameters as in ASTRA_WORKFLOW §2.1–2.2)
1. Every start pole → vertical cylinder; height = max(original top, 98th percentile of LiDAR z within the pole radius); foot = local
   ground (re-anchor after the final ground).
2. Supported clusters with no entity within ~0.75 m → new pole. GT sign boards: merge with the nearest existing pole (≤ 0.7 m) into one
   entity; give an orphan board its own slender post to the ground.
3. Type from the photos: street lamp = arm (1.3–2.6 m, toward the carriageway, direction read from the photo frame, logged) + flat
   head; traffic light head sized from LiDAR light-class points (clamped), hung on the pole or on a mast arm traced in photo / LiDAR;
   utility poles can be 17–20 m with crossarms (photo top); railway crossings = round heads + cross boards + cabinet.
4. Far signals beyond LiDAR: triangulate the head from two frames, log `inferred`.
5. **A pole cluster can be a tree trunk** (and vice versa): before adding, de-duplicate against trunks; remove only your own new
   duplicates (`removed_pole` needs photo + LiDAR evidence, logged).

**Checks.** `./blk ad` (d) entities ≥ max(start, supported clusters) and coverage ≥ 0.8; checklist e (nothing on driving lanes:
programmatic point-in-road test for every pole foot); 2 views where lamps / signals are visible.

**Rework triggers.** Hand-picked positions from one or two frames (moved after multi-frame reprojection); duplicate masts next to an
existing pole; lamp heads without photo confirmation (removed); trees fitted onto pole clusters (deleted).

**Branches.** Intersection / urban: signals, mast arms and sign gantries — more P4 blk (median 3). Night: lamps and signals are the
brightest evidence; use them to confirm positions. Highway / suburban: tall lamp rows and utility poles; read heights from photos.

统计：P4 进入调用中位 30，与 P1 同调用 36 景；回滚只 6 条（规则明确、第 1 轮补齐后 AD(d) 基本一直 PASS）；removed_pole 很少（val 4 景 + opt 1 景），按规则需照片 + 激光双证据。

---

## P3 Trees and vegetation

**Goal.** One tree = one trunk cylinder + one ellipsoid crown, standing on the ground (AD t), crowns from LiDAR extent (photo only
where LiDAR is cut off), shrubs as one low ellipsoid on the ground, unknown types as `vegetation`; no crown blobs across the road.

**Inputs.** `lidar_tree*` start objects, LiDAR vegetation points (`lidar_seg` vegetation class) ∪ conf-3 depth vegetation, trunk
candidates (low vertical clusters), road polygons, photos (palm vs broadleaf vs shrub, crowns cut at the LiDAR top).

**Functions.** `V, Vp = TR.vegetation_points(sc)`; `seeds, src = TR.trunk_seeds(sc, V, road=road)`; `trees, used, info =
TR.build_trees(sc, V, seeds, pseudo=Vp, palms={seed indices seen as palms in the photos})`; `TR.residual_vegetation(sc, V[~used])`
(shrubs / vegetation), `TR.hedge_from_points`; after the final ground `TR.reanchor_trees(objs, gz)`; check `TR.trees_in_road`.

**Without the function.** (ASTRA_WORKFLOW §2.3 has the numbers)
1. Trunks: start tree centres, LiDAR trunk clusters, local maxima of the crown-height map (> 3 m); drop seeds inside the road polygon;
   spacing ≥ ~2.6 m.
2. Assign each vegetation point once to the nearest trunk (< 10 m); crown = robust percentile envelope of its points; crown base above
   ground + 0.7; trunk top = crown base + 0.1–0.2; trunk inside the crown outline; foot on the current ground.
3. Palms: crown from the upper points only, small and high, slender trunk. Shrubs / hedges: low ellipsoids or low strips only as high as
   their foliage reaches the ground — never a tall box in front of crowns.
4. A canopy spanning several trunks is split at the trunks; a crown cut by the LiDAR top is completed from two photo frames (`inferred`).
5. Vegetation behind the camera or with no photo class → category `vegetation` (no guessing).

**Checks.** `./blk ad` (t) PASS; `./blk view` on 2–3 frames where trees dominate; programmatic "trunk inside road" test.

**Rework triggers.** Crown lowered to fill holes (reverted: photos show bare trunks); unconstrained single ellipsoid hitting size
limits; stacked-cylinder crowns; small trees demoted to shrubs although a trunk is visible; crowns too low over the lane; trees
created on pole clusters. Trees must be re-anchored after every ground change (AD t trunk-foot fails otherwise).

**Branches.** Tree-heavy / palm scenes: P3 gets the second-largest blk share (palm scenes P3 blk median 16, view_image 42, calls 236);
dusk scenes also spend more on trees (median 17). Highway: roadside forest edges and embankment trees — coarse terrain under them first.

统计：P3 进入调用中位 40（占全程 0.21），P1 先于 P3 48 景、同调用 14 景；P3 与 P2 的先后不固定（P3 先 32 景、P2 先 14 景、同调用 22 景）。

---

## P2 Near buildings: LiDAR facades, footprints, audit

**Goal.** Buildings as thin footprint extrusions where the LiDAR stops, full visible height, no phantom boxes (checklist b, AD e),
walls as `wall`, open structures as roof + posts.

**Inputs.** `structure.json` facades (semi-GT), building instances in `objects_merged.json` / `objects_farbld_v2.json`, LiDAR /
conf-3 building points near each instance, photos (roofline, gaps between houses, recessed entrances, canopies).

**Functions.** `B, isl = BU.building_points(sc)`; `BU.facades_from_structure(sc, B)` + `BU.facades_from_points(sc, B[isl], exclude=...)`
(+ `BU.facades_from_instances`) → `BU.merge_collinear` → `BU.facade_object(sc, f, depth=.24, road=road)` (thin footprint, wall vs
building) → `BU.audit_facades(sc, objs)` (drop pass-through > 0.55 or floating > 0.3) and `BU.drop_duplicates`; `BU.facade_height(...,
photo_top=...)` for the roofline. Instance audit table for NOTES: not in lib.

**Without the function.** (ASTRA_WORKFLOW §2.4)
1. Replace exported envelopes / fragments by footprint extrusions on the measured wall line; base = local ground under the wall
   (lowest measured ground along the facade on slopes), top = max(LiDAR 96–98 %, photo roofline).
2. Merge coplanar duplicates of the same facade; split pseudo boxes that merge several houses and open space.
3. Pitched roofs / canopies / eaves = thin rotated slabs (category building / canopy); open ground floors, shelters, walkways =
   roof + posts; walls / fences follow their LiDAR polyline (fences: rails + posts, keep the gaps).
4. Static camera: pseudo tracking creates many ids for the same facade — merge by first-frame overlap instead of one building per id.

**Checks.** `./blk ad` (e): no new / enlarged volume floating or seen through by the laser; every building checked in ≥ 2 frames;
`./blk view` on frames where the facade fills the image.

**Rework triggers.** Whole-street pseudo boxes or one long wall over several houses (reverted 3×+); 4 m deep footprints from unverified
fitted boxes (reverted → thin facades); recessed-storefront hypotheses without evidence; laser-transparent commercial boxes (AD e).

**Branches.** Night: Astra barely edits near buildings (P2 blk median 0, entered late at call 65) — dark facades: keep LiDAR-backed
ones, do not invent volume in dark areas, list them as uncertain. Urban / intersection: most building rounds (P2 blk 5–6).

统计：P2 进入调用中位 44（占全程 0.27），P1 先于 P2 55/68 景；回滚 16 条（伪大盒子、无证据立面）。

---

## P6 Far buildings and skyline (beyond LiDAR)

**Goal.** Every building the photos show down the street / across the intersection / on the skyline is built to its photo roofline
(checklist a, rule 6g); every `objects_farbld_v2` instance > 60 m is built or named in NOTES with a reason.

**Inputs.** `objects_farbld_v2.json` (far boxes + facades), `points_static_sem.npz`, conf-3 depth, `cameras.json` (K, c2w) and
key-frame photos; road / map layout for the vanishing direction.

**Functions.** `FB.farbld_facades(sc)` + `FB.verify_seg(sc, f)` (keep only those seen in ≥ 2 photos); `FB.facade_from_pixel_span(sc,
frame, u0, u1, v_roof, depth)`; `FB.photo_facade(sc, frame, bbox, dist)`; photo roofline `FB.roof_v_from_seg` / `FB.roof_z_from_seg`
(pass as `photo_top`); `sc.atdepth`, `sc.ray`, `sc.frames_seeing`. Two-view triangulation (closest point of two rays): not in lib.

**Without the function.**
1. Measure the building's left / right edge u and roofline v in a key frame, estimate depth from LiDAR where it reaches, else from
   two-view triangulation (two frames with enough baseline) or the road layout; build a thin facade (0.05–0.15 m) at that depth,
   base on the extrapolated ground, `provenance: inferred (frames …)`.
2. Raise near facades whose photo roofline is above the LiDAR top (do not cut buildings at the LiDAR height).
3. Lower or delete when the photo shows a lower roof / sky / trees; never fill sky with a skyline card without a building in two frames.
4. Image size can differ from the K resolution (seen on Waymo: 960×640 photos with K for 1024×683) — scale pixel coordinates before
   casting rays.

**Checks.** `./blk view` on frames looking down the street (start / end of clip); no sky in the render where the photo shows a building;
NOTES "远处建筑实例审计" lists every far instance.

**Rework triggers.** Pseudo-depth-scaled first drafts (reverted), phantom tall buildings lowered to the photo roofline, the mixed
far box (e.g. one instance spanning the road) rejected and replaced by individual facades.

**Branches.** Night: do not invent a skyline from dark sky (Astra explicitly declines and lists the far instances). Static camera: no
parallax → depth from conf-3 + photo only, mark uncertain. Urban / intersection: most skyline work.

统计：P6 几乎都和 P2 在同一脚本里做（P2/P6 同调用 39 景），进入调用中位 38；再进入 1.8 次/景（多在 P8 走查中补远楼）；回滚 15 条。

---

## P7 Shape pass: small structures, objects, fragments, re-anchoring

**Goal.** What the photo shows but the laser barely sees is built as few meaningful parts; nothing is a fragment (< 1 L or < 5 cm);
static GT objects keep their annotated boxes; everything rests on the final ground.

**Inputs.** `objects_merged.json` GT boxes (static vehicles, signs, bins), photos, LiDAR clusters, current ground.

**Functions.** `MI.reground(o, zfun)` (static objects onto the final ground; never people / cars), `MI.shelter(id, center, length,
depth, yaw, zfun)`, `MI.board_along_polyline(...)` (fences / hoardings), `MI.fragments(objs)` / `MI.fix_fragments(objs)`,
`MI.validate(S, auto)`, `C.compose_scene`, `C.save_scene`. Not in lib: GT static-vehicle restore, railings with rails + posts, bridges.

**Without the function.**
1. Static annotated vehicles: restore GT orientation and size (median of the annotation track); dynamic objects / people untouched.
2. Small structures from the photos: bus shelters and kiosks (roof + posts, open inside), cabinets (one solid box), bollards (thin
   cylinder + base), railings (rails + posts with gaps), overpasses (deck slab + piers, underside height from LiDAR, ramps as sloped
   slabs), pedestrian bridges (beams + columns).
3. Absorb sub-litre parts into their parent template or delete them; recompute enclosing boxes after rotating parts.
4. Re-anchor trees, poles, walls and people's ground after the final ground edit (people boxes are fixed: change the ground under them,
   not the person — moving people was reverted in every session that tried).

**Checks.** `small_fragments 0` in `./blk metrics`; in the DS harness also `python sil_check.py frag scene.json` (fragments + tilted
solids, referee definition) must be 0 before finish; AD (e) for every added volume ≥ 10 m³.

**Rework triggers.** Solid booths / blocks over open space (reverted → roof + posts), people floating / sinking after a ground change
(R01, 18 补轮), people intersecting objects (R02, 9), unattached roof plates (R16).

统计：P7 关键词只在 39/72 景单独成段（其余混在 P1/P2 脚本里），进入位置中位 0.62；fbfix 中 R01 18、R02 9、R16 3 次。

---

## P8 Walk-through, validation, NOTES

**Goal.** All 16 key frames reviewed, the visual checklist (7a–i) answered line by line, final metrics + ad recorded, remaining holes listed.

**Steps.**
1. `./blk view` every key frame (Astra views 16–17 distinct frames per session in total; the final pass typically re-views 5–9 of them
   after the last edits); fix what you see — the late additions are almost always evidence-backed small items (a missing far facade,
   a sign post, an arrow, a slit in the ground).
2. Programmatic audits: duplicate ids, schema, fragments, trunks / poles inside road polygons, paint above ground, trunk-foot contact.
3. Stop when a round gives < 1 % relative err_c gain **and** the checklist is done; never trade an AD PASS for err_c (Astra kept AD
   when the depth score preferred the automatic ground).
4. NOTES.md (Chinese): strategy, per-round log, which label layers helped, remaining hole regions (what, which frames), final
   `./blk metrics` / `./blk ad` text, "未达标原因" if any, and **VISUAL CHECKLIST** a–i with frames per item; decisions.jsonl with kept
   true/false for every change and trial. Astra often generates NOTES / decisions with a script (`write_notes.py`) from measured numbers.

**Checks.** Gate per TASK.md: err_c ≤ 0.75 × start, hole ≤ max(0.005, start / 3); all AD items PASS (or N/A); blk budget ≤ 200.

统计：P8 进入位置中位 0.84；最后 30 % 调用里 view 过的不同帧中位 5 [2–9]；write_notes.py 在 25 景出现。

---

## Scene-type branches (summary for the prompt)

- **Urban / intersection** (n=22 / 23): most ground and paint work (P1 blk 22–26; crosswalks, stop lines, arrows, curbs per arm),
  P8 starts late (~call 170–178) because the walk-through finds many small items; per-arm road planes with shared edges.
- **Suburban** (n=16): fewest blk and rounds (40 / 11); houses with pitched roofs (thin rotated roof slabs), fences / yard walls as
  `wall`, many front-yard trees and hedges; terrain matters.
- **Highway / expressway** (n=7): longest sessions (246 calls), ground and embankment heavy (P1 blk 21), roadside forest (P3 blk 11),
  paint late; far carriageway continues the near plane.
- **Night** (n=8): shortest sessions (136 calls); buildings barely edited (P2 blk 0, entered at call 65); rely on LiDAR + conf 4;
  pseudo seg calls dark crowns road / building — trust 3-D heights; never invent skyline from dark sky; list dark areas as uncertain.
- **Dusk** (n=9): same flow as day but trees take more checks (P3 blk 17).
- **Static / queueing camera** (n=6, path < ~8 m): ground gets the most metrics rounds; no two-view triangulation possible; merge
  duplicate pseudo-track ids by overlap; trees barely touched.
- **Tree-heavy / palm** (n=53 / 14): P3 second only to P1 in blk; palms = slender trunk + small top crown from the upper points;
  separate shrubs under palms; complete crowns cut by the LiDAR top from two frames.
- **Datasets**: Waymo enters trees earlier (call 34 vs 43 on nuScenes) and spends more blk on trees and poles; nuScenes spends more on
  paint and P7 objects (static GT vehicles, bridges).

## New vs `analysis/ASTRA_WORKFLOW.md`（val 30 景带来的新结论，中文）

1. **第一轮动手的结构更统一**：val 里 P1+P5 同轮（P1P4P5 ×7、P1P5 ×5）更普遍，P5 早于或同步 P1 的比例更高（val P1 先于 P5 只占 15 %，opt 48 %）；即"地面和标线一起出第一版"是常态，而不是先地面后标线。
2. **补轮集中在 P1/P5 和"重新落地"**：38 个 fbfix 的动作轮几乎只含 P1/P5；val 补轮里 R12 标线被盖 12、AD(c) 10、R01 人飘 9、AD(b) 8、R02 人穿物体 5 —— 都是"地面改了没有重贴/重落地"。DS 要在每次地面改动后自动跑 seat_markings + reanchor_objects。
3. **凹多边形会被渲染器扇形三角化** → 地面多边形要拆成凸片、按连通域重建裁切（val 3 景显式处理；ASTRA_WORKFLOW 没写）。
4. **地图线型语义**：PASSING_DOUBLE_YELLOW = 一实一虚；BROKEN 按 3 m/12.2 m 相位从照片或激光取；地图未标 BROKEN 且照片看不出虚线 = 实线；横道可能是两排短虚线边框而不是斑马线；标线按实际路面三角片裁切、每片唯一 id、共线小片合并。
5. **照片标线（箭头/停止线）用射线-路面求交逐顶点反投影**，不要用进场坡面外推定位（val 2 景因此返工）。
6. **两视图三角化**用于远处尖塔、远处信号灯头、无深度远楼（val 4 景）；**照片分辨率可能与 K 不一致**（Waymo 960×640 vs K 1024×683），投影前要缩放。
7. **自然地形宁粗勿细**：1.5 m 节点、自适应绝对高程场、整片 RBF 都被回滚，最后都是 3–5 m 稳健 Delaunay；全局抬高路面 2.5 cm、5 mm 薄板这类"为分数调偏移"一律回滚。
8. **杆簇与树干互相误认**要双向去重：val 里既有"删除与 pole_cluster 重合的树/棕榈候选"，也有"树干从冠点投影移到路边低位激光簇"；照片定不了类别的一律 vegetation（val 多景把相机后方植被改为 vegetation）。
9. **小结构清单更长**：天桥（板 + 墩，桥底高度取激光实测）、坡道斜板、人行天桥（梁 + 柱）、栏杆（两根横管 + 立柱、留空隙）、柔性隔离桩（细柱 + 底座）、电力杆 17–20 m + 横担、曲臂路灯、铁路信号柜；静态 GT 车辆恢复官方朝向与尺寸（val 3 景第 1 轮就做）。
10. **夜景与静止相机的分支是真实的**：夜景 P2 几乎不动（blk 中位 0）、会话最短；静止相机地面 metrics 轮最多、树几乎不动、伪跟踪重复 id 要按重叠合并。
11. 与上一轮一致、在 72 景上复核的结论：P1 是返工最多的阶段（再进入 2.1 次/景、回滚 36 条居首）；P4 回滚最少；blk 真实次数中位 82（view 56 / metrics 14 / ad 10），view 过 17 个不同帧，三个 split 几乎相同。

## 局限（中文）
- 阶段由命令文本关键词判定（含脚本正文继承），P7 关键词稀疏（39/72 景单独成段），P6 多与 P2 同脚本；"blk 归属"按最近一次动作的主阶段计，所以 P4/P5 的 blk 偏低（它们的检查常在 P1 主导的轮里做）。
- 调用顺序由 events（完成顺序）与 rollout 输出匹配对齐，长时间后台命令的位置有几条调用的误差，对阶段级统计无影响。
- 23 个 b30 景没有 meta，只能按轨迹长度判静止、按 NOTES 判夜景，类型分组中归为 untyped。

## 附录 A 统计表（自动生成：r5/_work/gen_stats.py；分类器 r5/_work/phase_tag.py）

口径：每景只取 std 直跑会话（72 景 = opt 30 + val 30 + reserve 12；test 40 景未读）。"调用"= rollout 里每次 exec_command / view_image / 消息，按时间排；"进入"= 该阶段第一次有落盘动作（写 scene 或写/改会写 scene 的脚本）的调用序号（P0/P8 为第一次出现）；一个调用可同时属于几个阶段（如一个 build_scene.py 同时做地面+杆+标线）。blk 调用（view/metrics/ad/top/list）归到"当前阶段"（最近一次动作的主阶段）。"返工(再进入)"= 某阶段隔了 ≥1 个完整 metrics 轮后又被动手；"回滚"= decisions.jsonl kept=false，按改动文字关键词归阶段。注意：Astra 的脚本按轮次组织（最常见脚本名 roundN.py），一轮常同时动 2–3 个阶段，所以阶段序列是"按轮的阶段集合"。

blk 真实次数（logs/std/blk_log.jsonl；比按命令计数多，因为常有一条命令循环跑多帧 view）：
- all: 总 82 [64–101]；view 56 [43–72]；metrics 14 [11–16]；ad 10 [8–12]；view 过的不同帧 17 [16–18]
- opt: 总 83 [67–100]；view 58 [48–70]；metrics 14 [11–17]；ad 10 [8–12]；view 过的不同帧 17 [16–19]
- val: 总 79 [64–99]；view 55 [42–71]；metrics 14 [11–15]；ad 10 [8–12]；view 过的不同帧 17 [16–17]
- reserve: 总 88 [62–106]；view 64 [35–77]；metrics 15 [13–18]；ad 9 [8–14]；view 过的不同帧 17 [11–21]

#### 全部 72 景（n=72）

| 阶段 | 出现景数 | 进入调用序号 中位[p25–p75] | 进入位置(占全程) | 归属 blk 次数 | 其中 view/metrics/ad 中位 | 返工(再进入)均值 | 回滚条数合计 |
|---|---|---|---|---|---|---|---|
| P0 open | 72 | 1 [1–1] | 0.01 | 5 [3–8] | 4/1/0 | 0.00 | 0 |
| P1 ground | 71 | 27 [24–32] | 0.17 | 16 [8–33] | 7/5/2 | 2.11 | 36 |
| P2 near bld | 68 | 44 [36–62] | 0.27 | 4 [1–8] | 3/1/0 | 1.38 | 16 |
| P3 trees | 71 | 40 [28–48] | 0.21 | 7 [2–15] | 3/2/1 | 1.53 | 13 |
| P4 poles/signals | 68 | 30 [25–43] | 0.17 | 1 [0–5] | 0/0/0 | 1.46 | 6 |
| P5 paint | 66 | 30 [25–42] | 0.20 | 1 [0–6] | 0/1/0 | 1.17 | 5 |
| P6 far bld | 71 | 38 [30–48] | 0.22 | 0 [0–1] | 0/0/0 | 1.79 | 15 |
| P7 shape/objects | 39 | 110 [67–154] | 0.62 | 0 [0–1] | 0/0/0 | 0.24 | 7 |
| P8 walk/deliver | 72 | 137 [102–190] | 0.84 | 2 [1–5] | 1/0/0 | 0.46 | 2 |

全程：调用 180 [124–215]，blk 60 [32–80]，metrics 轮 15 [12–17]，回滚(kept=false) 2 [1–3]，view_image 22 [18–30]。
第一个动手轮的阶段组合（前 6）：P1P4P5×10，P1P5×9，P1P3P4P5×6，P1P4×5，P1×4，P1P4P5P6×3

#### split=opt（n=30）

| 阶段 | 出现景数 | 进入调用序号 中位[p25–p75] | 进入位置(占全程) | 归属 blk 次数 | 其中 view/metrics/ad 中位 | 返工(再进入)均值 | 回滚条数合计 |
|---|---|---|---|---|---|---|---|
| P0 open | 30 | 1 [1–1] | 0.01 | 6 [3–8] | 4/1/0 | 0.00 | 0 |
| P1 ground | 30 | 26 [23–31] | 0.16 | 17 [11–34] | 10/5/2 | 2.43 | 12 |
| P2 near bld | 30 | 45 [35–60] | 0.24 | 5 [2–10] | 3/2/0 | 1.57 | 7 |
| P3 trees | 30 | 43 [30–49] | 0.23 | 5 [2–11] | 3/2/0 | 1.47 | 5 |
| P4 poles/signals | 29 | 29 [25–38] | 0.16 | 4 [0–5] | 2/1/0 | 1.57 | 1 |
| P5 paint | 29 | 37 [25–46] | 0.22 | 4 [0–6] | 1/1/0 | 1.23 | 2 |
| P6 far bld | 30 | 38 [29–47] | 0.21 | 0 [0–1] | 0/0/0 | 1.93 | 8 |
| P7 shape/objects | 19 | 110 [60–147] | 0.49 | 0 [0–3] | 0/0/0 | 0.37 | 1 |
| P8 walk/deliver | 30 | 138 [96–196] | 0.80 | 3 [1–5] | 1/0/1 | 0.57 | 0 |

全程：调用 187 [127–236]，blk 72 [36–83]，metrics 轮 15 [13–18]，回滚(kept=false) 2 [1–3]，view_image 25 [18–40]。
第一个动手轮的阶段组合（前 6）：P1P5×3，P1P4P5×3，P1P4×3，P1P2P3P4P5P6×3，P1×2，P1P3P4P6×2

#### split=val（n=30）

| 阶段 | 出现景数 | 进入调用序号 中位[p25–p75] | 进入位置(占全程) | 归属 blk 次数 | 其中 view/metrics/ad 中位 | 返工(再进入)均值 | 回滚条数合计 |
|---|---|---|---|---|---|---|---|
| P0 open | 30 | 1 [1–1] | 0.01 | 4 [3–8] | 4/1/0 | 0.00 | 0 |
| P1 ground | 29 | 27 [22–31] | 0.18 | 14 [6–31] | 6/5/3 | 1.87 | 12 |
| P2 near bld | 27 | 48 [38–67] | 0.30 | 3 [0–7] | 1/1/0 | 1.03 | 5 |
| P3 trees | 29 | 40 [28–52] | 0.20 | 7 [1–15] | 3/2/1 | 1.43 | 4 |
| P4 poles/signals | 27 | 30 [23–48] | 0.19 | 0 [0–4] | 0/0/0 | 1.17 | 3 |
| P5 paint | 27 | 28 [23–33] | 0.19 | 1 [0–4] | 0/0/0 | 1.00 | 2 |
| P6 far bld | 29 | 38 [29–48] | 0.22 | 0 [0–1] | 0/0/0 | 1.57 | 6 |
| P7 shape/objects | 13 | 116 [87–169] | 0.68 | 0 [0–0] | 0/0/0 | 0.10 | 4 |
| P8 walk/deliver | 30 | 127 [96–186] | 0.88 | 2 [1–5] | 1/0/0 | 0.40 | 2 |

全程：调用 175 [119–208]，blk 48 [26–75]，metrics 轮 14 [11–17]，回滚(kept=false) 2 [1–3]，view_image 22 [17–29]。
第一个动手轮的阶段组合（前 6）：P1P4P5×7，P1P5×5，P1P3P4P5×3，P1P4P5P6×2，P1×2，P1P3P4P5P6×2

#### split=reserve（n=12）

| 阶段 | 出现景数 | 进入调用序号 中位[p25–p75] | 进入位置(占全程) | 归属 blk 次数 | 其中 view/metrics/ad 中位 | 返工(再进入)均值 | 回滚条数合计 |
|---|---|---|---|---|---|---|---|
| P0 open | 12 | 1 [1–1] | 0.01 | 8 [3–9] | 5/2/0 | 0.00 | 0 |
| P1 ground | 12 | 30 [26–34] | 0.18 | 14 [8–25] | 7/4/3 | 1.92 | 12 |
| P2 near bld | 11 | 41 [28–46] | 0.23 | 6 [3–7] | 3/2/0 | 1.75 | 4 |
| P3 trees | 12 | 38 [27–42] | 0.21 | 15 [6–22] | 10/3/1 | 1.92 | 4 |
| P4 poles/signals | 12 | 32 [27–44] | 0.19 | 2 [1–9] | 0/0/0 | 1.92 | 2 |
| P5 paint | 10 | 34 [29–40] | 0.20 | 1 [0–5] | 0/0/0 | 1.42 | 1 |
| P6 far bld | 12 | 38 [33–49] | 0.27 | 0 [0–2] | 0/0/0 | 2.00 | 1 |
| P7 shape/objects | 7 | 89 [78–151] | 0.67 | 0 [0–0] | 0/0/0 | 0.25 | 2 |
| P8 walk/deliver | 12 | 137 [117–182] | 0.86 | 3 [1–5] | 2/0/1 | 0.33 | 0 |

全程：调用 176 [136–207]，blk 63 [47–77]，metrics 轮 16 [14–19]，回滚(kept=false) 4 [3–4]，view_image 20 [18–24]。
第一个动手轮的阶段组合（前 6）：P1P4×2，P2P3P4P6×1，P1P3P4P5×1，P2P3×1，P1P3P4×1，P1P2P4P5×1

### 按场景类型（meta 来自 gold121.json；b30 批 23 景无 meta=untyped，只按相机轨迹长度判静止、按 NOTES 判夜景；tree_heavy = 交付场景树/植被 ≥35 个，palm = 有棕榈）

| 组 | n | 调用 | blk | 轮 | 回滚 | P1 进入/blk | P2 进入/blk | P3 进入/blk | P4 进入/blk | P5 进入/blk | P6 进入 | P7 出现 | P8 进入 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| day | 55 | 181 | 62 | 15 | 2 | 27/17 | 44/5 | 40/7 | 30/1 | 30/1 | 38 | 30/55 | 138 |
| dusk | 9 | 191 | 49 | 15 | 3 | 24/14 | 44/6 | 34/17 | 31/2 | 27/0 | 36 | 4/9 | 136 |
| night | 8 | 136 | 54 | 14 | 1 | 29/12 | 65/0 | 46/4 | 26/4 | 33/4 | 46 | 5/8 | 107 |
| static | 6 | 123 | 52 | 14 | 2 | 24/22 | 42/4 | 45/1 | 41/2 | 30/0 | 36 | 3/6 | 109 |
| intersection | 23 | 197 | 55 | 15 | 2 | 29/22 | 48/5 | 37/5 | 32/3 | 31/4 | 38 | 14/23 | 178 |
| urban | 22 | 194 | 64 | 16 | 2 | 28/26 | 45/6 | 45/10 | 30/2 | 31/1 | 42 | 12/22 | 171 |
| suburban | 16 | 168 | 40 | 11 | 2 | 26/15 | 44/2 | 34/4 | 34/2 | 28/1 | 36 | 8/16 | 122 |
| highway | 7 | 246 | 79 | 15 | 3 | 26/21 | 41/2 | 40/11 | 28/1 | 89/0 | 41 | 4/7 | 158 |
| untyped | 23 | 142 | 62 | 17 | 2 | 28/8 | 32/5 | 40/5 | 28/1 | 28/2 | 33 | 13/23 | 119 |
| tree_heavy | 53 | 181 | 59 | 15 | 2 | 26/14 | 48/3 | 38/9 | 28/1 | 30/1 | 40 | 29/53 | 138 |
| palm | 14 | 236 | 62 | 14 | 3 | 26/21 | 48/6 | 42/16 | 36/0 | 32/0 | 42 | 9/14 | 198 |
| ds=nuscenes | 36 | 172 | 57 | 14 | 2 | 29/16 | 45/4 | 43/4 | 35/0 | 32/2 | 40 | 23/36 | 135 |
| ds=waymo | 36 | 183 | 63 | 16 | 2 | 25/16 | 44/5 | 34/8 | 28/2 | 29/0 | 36 | 16/36 | 137 |

### 阶段先后（72 景；a 先于 b / 同一调用 / b 先于 a 的景数）

P1<P2: 55/3/10；P1<P3: 48/14/9；P1<P4: 23/36/9；P1<P5: 20/44/2；P1<P6: 48/13/10；P1<P7: 37/0/2；P2<P3: 14/22/32；P2<P4: 13/12/40；P2<P5: 17/4/43；P2<P6: 7/39/22；P2<P7: 32/1/4；P3<P4: 13/28/27；P3<P5: 19/13/34；P3<P6: 22/30/19；P3<P7: 33/2/4；P4<P5: 22/26/16；P4<P6: 31/25/12；P4<P7: 34/5/0；P5<P6: 34/13/19；P5<P7: 32/0/4；P6<P7: 34/3/2

### 补轮（fbfix，38 个会话）反馈项出现次数（opt/val/reserve）

R12 23（6/12/5），R01 18（5/9/4），AD(c) 17（3/10/4），AD(b) 16（4/8/4），R02 9（1/5/3），R05 6（1/3/2），AD(g) 4（0/3/1），R09 3（0/2/1），GATE 3（2/1/0），R16 3（1/1/1），R08 2（1/1/0），AD(e) 1（1/0/0），AD(d) 1（0/1/0），R06 1（0/1/0），R10 1（0/1/0）

R 代码：R01 人飘空/陷地，R02 人穿进物体，R05 地面贴上层结构/高处地面片，R06 车行道平整，R08 地面网格锯齿，R09 人行道与车道线平行，R10 树形，R12 标线被地面盖住，R16 托盘片/不附着顶片。fbfix 会话的动作轮几乎只含 P1 和 P5（地面高程与标线重贴），见下表 round_seq。

### 每景阶段序列（std；R = 按 metrics 轮的阶段集合，→ 分隔；只列有动作的轮）

| split | 景 | 类型 | 调用 | blk | 轮 | 回滚 | 阶段序列 |
|---|---|---|---|---|---|---|---|
| opt | nuscenes_scene-0247 | day,untyped | 222 | 106 | 20 | 3 | P0→P0P2→P1P2P4P6→P1P5→P6P7→P1P3P6→P4P7→P1P5P7→P1P7→P7→P5P6P8→P8→P4P8→P6P8 |
| opt | nuscenes_scene-0284 | day,intersection,suburban | 207 | 113 | 22 | 5 | P0→P0P2P3P4P6P7→P1P5→P1P5P7→P1P5→P5→P2P3P5P6→P1P5→P5→P2P3P6→P1→P3→P3P7→P1P4→P1P6→P1→P2P6P8→P8 |
| opt | nuscenes_scene-0362 | day,suburban | 154 | 74 | 15 | 2 | P0→P0P1P2P3P5P6→P1P4→P2P3P6→P1→P2P6→P1P6→P8→P2P4P8→P5→P1P2P6P7P8 |
| opt | nuscenes_scene-0402 | day,highway,tree_heavy,palm | 246 | 72 | 24 | 4 | P0→P0P1P4→P3→P2→P1→P2→P1P3P6→P1P3→P3→P2P6→P7→P1P2P5P6→P3→P1→P3→P3P4P7→P3→P3P4→P2P3P6→P1P6→P1P6P8→P1→P8 |
| opt | nuscenes_scene-0471 | day,urban | 95 | 18 | 15 | 2 | P0→P0P1P5→P1P5→P5→P2P3P6→P3P6→P1P2P6→P2P3P6→P1→P5→P1→P1P5P6→P1P8 |
| opt | nuscenes_scene-0553 | day,static,untyped | 110 | 35 | 21 | 3 | P0P1P5→P1P5→P1→P1P2P6→P2P6→P6→P3P4→P4→P1→P7→P1→P2P6→P1P4P5P6→P4→P1→P1P2P6P7→P1P3→P5→P7P8 |
| opt | nuscenes_scene-0800 | day,intersection,urban,tree_heavy,palm | 243 | 79 | 14 | 3 | P0→P0P1P4P5→P2P6→P3P4→P1P3P6→P1P6→P1→P3→P1P3P5→P1P3→P1→P8 |
| opt | nuscenes_scene-0847 | day,highway,tree_heavy | 321 | 79 | 15 | 1 | P0→P0P1P3P4P5→P2P3P6→P1P3P4→P1P6→P1P3P7P8→P3P8→P1P4P5P6P8→P1P3P6P8→P8 |
| opt | nuscenes_scene-0852 | day,urban,tree_heavy | 412 | 76 | 21 | 2 | P0P1P4P5→P2P6→P1P6→P1P3P4P5→P1P3P4→P2P7→P1P3→P1P3P5→P1P2P3P6P7→P1P2→P1P8→P8→P2P6P8→P2P8→P8 |
| opt | nuscenes_scene-0892 | day,intersection,urban | 197 | 84 | 17 | 0 | P0→P0P4P6P7→P1P5→P2P3P6→P5→P1→P1P2P6→P2P3P6→P4→P5→P2P3P8→P1P3P4→P4→P2P6P8→P8 |
| opt | nuscenes_scene-0916 | day,untyped,tree_heavy | 105 | 33 | 18 | 4 | P0P1→P3P4P6P7→P1→P3P6→P1→P2P6→P1P3P6→P3P6→P3→P1P2P4P5P6→P1→P1P2P6→P1P4→P8 |
| opt | nuscenes_scene-0919 | day,urban,tree_heavy | 187 | 43 | 19 | 2 | P0→P0P1P4→P1P2P6→P1P3→P3→P1→P1P6→P2P4P6→P2→P2P6→P2P3P8→P1→P3P6→P1P2P3P6P7P8→P1P3→P4→P8 |
| opt | nuscenes_scene-0982 | day,static | 213 | 55 | 14 | 1 | P0→P0P1P5→P1P3P6→P1P4P6→P1P2P6P8→P1P3P5P6P8→P5P8→P1P3P5P8 |
| opt | nuscenes_scene-1019 | night,untyped,tree_heavy | 142 | 59 | 14 | 1 | P0→P0P1P4P5P7→P1P3P4P5→P1P7→P1P2P3P4P6→P1P3P5→P1P5→P1P3P5→P3P5P7→P5P7→P5P6P7P8 |
| opt | nuscenes_scene-1101 | night,intersection,urban,tree_heavy | 169 | 83 | 14 | 1 | P0→P0P4→P1→P3P5P6→P1→P2P3P6→P1P4P6→P1→P1P6→P1P7P8→P8 |
| opt | waymo_10203656353524179475_762 | day,highway,tree_heavy | 187 | 89 | 12 | 2 | P0→P0P1P3P4→P1P2P6→P1P3P4P6→P1P4P5P6→P2P3P4P6→P4→P2P3P5P6→P1P3P5→P8 |
| opt | waymo_11017034898130016754_697 | dusk,intersection,suburban,tree_heavy | 120 | 26 | 15 | 0 | P0P1P4P5→P1P2P3P5P6→P2P3→P1P3P4→P1P2→P2P5→P5P8→P5→P1P5P8→P7→P8 |
| opt | waymo_12212767626682531382_210 | dusk,suburban,tree_heavy | 150 | 41 | 10 | 2 | P0P1P3P4P6→P1P3P5P6P8→P3→P1P3P6→P3P6P8→P1P3P5→P1P2P3P6P8→P4P8→P8 |
| opt | waymo_13619063687271391084_151 | day,untyped,tree_heavy | 190 | 72 | 13 | 0 | P0→P0P1P3P4P6→P1P3P5P6→P1P2P3P4P6P7→P1P2P5P8→P1→P1P3P5→P2P3P6→P5P8→P1P5P8→P4P8→P8 |
| opt | waymo_14300007604205869133_116 | night,intersection,suburban,tree_heavy | 238 | 100 | 18 | 2 | P0→P0P1P2P3P4P5P6→P1P6→P1P3P5→P1→P2P6→P1P4→P3P4→P1P5P6→P1P4P5P6→P5→P4P5→P1→P1P4P8→P8 |
| opt | waymo_1887497421568128425_94_0 | day,intersection,urban,tree_heavy | 282 | 117 | 19 | 5 | P0→P0P3P4→P1→P2P3P6→P1P3P4P6→P1P3P6→P1P5→P1P3→P1P6→P1P2P3P5P6→P1→P1P3P5→P1P4→P7P8→P8 |
| opt | waymo_2400780041057579262_660_ | night,static,tree_heavy | 122 | 50 | 15 | 0 | P0→P0P1P4→P1P2P5P6→P3P6→P4→P1P4P5→P1P7→P2P4P8→P1→P8→P2P6→P8 |
| opt | waymo_30779396576054160_1880_0 | day,static,untyped | 77 | 19 | 12 | 5 | P0P1→P1→P1P5→P2P6→P1P4P6→P2P3P4P6→P1→P2P6→P8 |
| opt | waymo_3338044015505973232_1804 | dusk,suburban,tree_heavy,palm | 229 | 16 | 10 | 4 | P0P1P2P3P4P5P6→P2P3P4P6→P1→P1P6→P1→P1P6→P1P2P3P5P6P8→P1P2P3P6P8→P2P8→P8 |
| opt | waymo_3711598698808133144_2060 | day,intersection,urban | 175 | 65 | 12 | 2 | P0→P0P1P2P4P6→P1P3P5→P1P2P6→P1P5→P2P6→P1P5→P4→P2P4→P1P6→P2P4P6→P1P2P4P6P8 |
| opt | waymo_4292360793125812833_3080 | day,urban,tree_heavy | 108 | 33 | 9 | 1 | P0→P0P1P3P4P5→P2P3P4P6→P3P6→P1P2P6→P1P4P6→P4P6→P2P6→P6P8 |
| opt | waymo_4537254579383578009_3820 | day,untyped,tree_heavy | 179 | 82 | 11 | 0 | P0→P0P1P4P5P6→P2P3P6→P2→P4P6→P4→P5→P1→P4→P4P8 |
| opt | waymo_7885161619764516373_289_ | day,intersection,urban,tree_heavy,palm | 610 | 84 | 16 | 2 | P0P1P2P3P4P5P6→P1P6→P1P2P3P4P6→P2P6→P1→P1P2P3P4P6P7P8→P1→P1P3P8→P8→P1P3P4P8→P1P5P8→P1P8→P8 |
| opt | waymo_7950869827763684964_8685 | day,highway,tree_heavy,palm | 404 | 79 | 18 | 3 | P0→P0P1P4P6→P1→P2P3P4P6→P1P3P4P6→P1P6→P1P3P4→P1→P1P2P4P5P6P8→P1→P4P5P6→P2P6→P2P6P8→P1P3P4P6P8→P4P7P8→P8 |
| opt | waymo_9175749307679169289_5933 | night,intersection,urban,tree_heavy | 97 | 29 | 17 | 3 | P0P1P3P4→P1P5→P2P4P6→P1→P5→P1→P1P3P5P6→P4P7→P5→P5P7P8 |
| reserve | nuscenes_scene-0016 | day,urban | 304 | 48 | 13 | 2 | P0→P0P1P2P4P5P6→P1P2P5P6→P1P3→P1P5P6→P1P2P4P6→P1P3P6→P1P2P3P6→P7→P1P3P8→P1P8→P2P4P8→P8 |
| reserve | nuscenes_scene-0123 | day,untyped,tree_heavy | 174 | 75 | 22 | 3 | P0→P0P2P3→P1P4P5→P1P2P3P6→P3→P7→P1→P3→P5→P1P2P3P6→P2→P1P3P4→P1P4→P1P2P6→P4→P2P4P6P8→P8 |
| reserve | nuscenes_scene-0160 | day,untyped | 204 | 100 | 27 | 4 | P0→P0P1P4→P1P3P6→P1P6→P1→P6→P1P6→P1→P3→P1→P1P3P4→P1P7→P1P8→P8 |
| reserve | nuscenes_scene-0220 | day,intersection,urban | 125 | 43 | 17 | 5 | P0→P0P1P5→P2P3P6→P1P2P3P4P5→P1P2P3P4→P3→P2P3P6→P5→P1→P1P3→P1P5P6→P4P8 |
| reserve | nuscenes_scene-0787 | day,intersection,suburban,tree_heavy | 98 | 24 | 9 | 1 | P0P1P5P6→P1→P1P2P3P6→P1P3→P1P3P4→P1P3P4P5P6P7→P1P4P5P6→P1→P3P4P8 |
| reserve | nuscenes_scene-1085 | day,untyped,tree_heavy | 215 | 107 | 16 | 4 | P0→P0P1P3P4→P3→P5→P1→P1P5P6→P1P4P5→P1P3P6→P1P5P8→P5→P2P6→P2→P8 |
| reserve | waymo_1024360143612057520_3580 | day,untyped,tree_heavy | 140 | 62 | 21 | 4 | P0→P2P3P4P6→P1P5→P3→P2P3→P3P4P6→P1P5→P7→P2P6→P5P6→P6P7P8→P6P7→P3→P6P7P8 |
| reserve | waymo_11392401368700458296_108 | day,intersection,suburban,tree_heavy,palm | 478 | 49 | 11 | 4 | P0P1P2P3P4P6→P1P2P3P4P6→P1P3P5P6→P1P2P3P5P6→P1P2P3P4P6P8→P1P3P4P8→P1P3P8→P1P3P5P8→P1P3P4P5P6P8→P1P3P4P5P8 |
| reserve | waymo_16473613811052081539_106 | dusk,intersection,urban,tree_heavy,palm | 191 | 82 | 15 | 3 | P0→P0P1P3P5P6→P2P4P6→P1→P1P2P3P4P5P6P7→P3P6→P2P6→P1→P1P4P5P6→P1P3P5P6→P1P2P6→P4P7→P3→P3P8→P8 |
| reserve | waymo_17912777897400903477_204 | dusk,urban,tree_heavy,palm | 145 | 64 | 16 | 4 | P0→P0P1P4→P1P2P3P4P6→P1P2P6→P1→P1P2P6→P1P3P4→P1→P1P4P6→P2P3P7→P3→P3P6→P4P6→P1P8 |
| reserve | waymo_6324079979569135086_2372 | day,untyped,tree_heavy | 178 | 65 | 17 | 1 | P0→P0P1P2P4P5→P3P6→P4P6→P2P6→P1P3P5P6→P3P4→P2P3P6→P1P2→P2→P4P8→P5P8→P3P4P5→P8 |
| reserve | waymo_6814918034011049245_134_ | day,untyped,tree_heavy | 116 | 20 | 18 | 3 | P0→P0P1P3P4P5→P3P6→P1→P2P3P5P6→P3P6→P2→P1P3P4→P1→P2→P5→P1→P1P2P8→P2→P2P8 |
| val | nuscenes_scene-0171 | day,untyped | 162 | 63 | 21 | 1 | P0→P0P2P6→P1→P1P5→P1P2→P1P2P5→P1→P1P6→P1P3P6→P1→P2P6→P1P6→P1→P2P6P8→P2P5→P1P3P5P6P8→P1P6→P8 |
| val | nuscenes_scene-0175 | day,intersection,suburban | 103 | 26 | 10 | 3 | P0→P0P1P5→P2P6→P3P6→P2P4P6P7→P1P3P4P5P7→P6P7→P1→P8 |
| val | nuscenes_scene-0221 | day,untyped,tree_heavy | 140 | 22 | 14 | 2 | P0P5P6→P1→P1P3→P1→P3→P3P6→P2→P1P4P7→P1P6→P1P4P5→P1P3P4P5→P8 |
| val | nuscenes_scene-0364 | day,highway,palm | 186 | 61 | 14 | 3 | P0→P0P1P4P5→P1P2P3P6→P3P5P6→P1P3P6→P1→P3P6→P1P3→P3P7→P3P8→P8 |
| val | nuscenes_scene-0378 | day,untyped,tree_heavy | 84 | 20 | 12 | 4 | P0P1P5→P1P3→P1P3P6→P1P6→P3→P1P8→P1P4P6→P1→P3P5P6P8 |
| val | nuscenes_scene-0410 | day,highway,tree_heavy,palm | 162 | 81 | 12 | 2 | P0→P0P2P3P6→P1P6→P1→P3→P1P3→P2P6→P1→P8 |
| val | nuscenes_scene-0478 | day,static | 124 | 53 | 14 | 3 | P0→P0P3P4P6→P1P5P6→P1→P2P6→P4→P1→P1P4→P6P8 |
| val | nuscenes_scene-0542 | day,static | 200 | 111 | 17 | 1 | P0→P0P1→P1→P1P2P3P4P5P6→P3P6→P3→P2P3P6→P1→P1P8→P1P7→P6P8 |
| val | nuscenes_scene-0795 | day,intersection,urban,tree_heavy,palm | 324 | 27 | 13 | 2 | P0P1P4P5→P3P6→P1P2P3P6→P2P3P6P7→P1P3P5P6→P1P5→P1P2P3P4→P1P3→P3P4P6→P8→P3→P5P8→P1P4P8 |
| val | nuscenes_scene-0799 | day,intersection,suburban,tree_heavy | 183 | 40 | 9 | 1 | P0→P0P1P3P4P5→P1P2P3P6→P1P3P6→P4→P1→P1P6→P3P8 |
| val | nuscenes_scene-0921 | day,suburban,tree_heavy,palm | 117 | 21 | 9 | 1 | P0P2P3P4P6→P1P5P6→P1P3P6→P1P6→P1→P1P5P6→P1P2P3P6P7→P3→P7P8 |
| val | nuscenes_scene-0927 | day,urban,tree_heavy | 209 | 78 | 14 | 1 | P0→P0P1P5→P1P2→P3→P1P3P6→P1P3→P3P4→P1P6→P1P3P4→P3→P2→P1P3→P8 |
| val | nuscenes_scene-1003 | night,suburban | 129 | 13 | 10 | 1 | P0P1P4P5→P3→P1→P1P2P3P5P6→P1P4P5→P3→P1P3P8→P1P3P5P8→P8 |
| val | nuscenes_scene-1048 | night,untyped,tree_heavy | 83 | 12 | 7 | 0 | P0P1P4P5→P1→P1P4P5→P1P3P5P7→P1P4P5P6→P1→P1P5P6P7P8 |
| val | nuscenes_scene-1095 | day,untyped,tree_heavy | 130 | 30 | 15 | 2 | P0P8→P8 |
| val | waymo_12866817684252793621_480 | day,untyped,tree_heavy | 82 | 19 | 10 | 2 | P0P1P4P5→P2P3P6→P1P2P3P6→P1→P1P3P8→P8 |
| val | waymo_13184115878756336167_135 | day,untyped,tree_heavy | 242 | 102 | 17 | 1 | P0→P0P1P4P5P6→P1→P3P6→P1P2P3P6→P1P2→P1P5→P1→P1P5→P1→P3→P1→P1P3P8 |
| val | waymo_13186511704021307558_200 | day,untyped,tree_heavy | 169 | 71 | 22 | 6 | P0→P0P2P3→P1P5→P1P2P3P4→P1P2P6→P1P3P6→P2P6→P4P5P6→P1P2P6→P2→P7→P4→P4P6P8→P2P6→P5→P4→P2P6→P2P4P6P8→P8 |
| val | waymo_13258835835415292197_965 | day,intersection,suburban,tree_heavy | 181 | 55 | 16 | 1 | P0→P0P1P3P4P5→P3→P1P4P5P6→P1P3P6→P6→P1P5P6→P1P2P3P4P6→P4→P2P4→P1→P1P4P7P8 |
| val | waymo_13585809231635721258_191 | dusk,intersection,urban,tree_heavy,palm | 215 | 49 | 11 | 1 | P0P1P3P4P5P6→P1→P1P2P3→P1P2P3P6→P2P6→P2P6P7→P1P8→P8 |
| val | waymo_14018515129165961775_483 | day,untyped,tree_heavy | 207 | 87 | 17 | 1 | P0→P0P1P4P5→P1P3→P2P3P6→P1→P3→P3P4→P1P3→P1P3P7→P2→P3→P5→P2P6P8→P8 |
| val | waymo_14964131310266936779_329 | day,untyped,tree_heavy | 107 | 26 | 17 | 2 | P0→P0P1P3P4P5→P1P2P6→P7→P2P3P6→P3P6→P1P3P6→P3P4→P3→P1→P8→P1P3P6→P4P6→P1→P1P2P6P8→P2P6P7P8 |
| val | waymo_17270469718624587995_520 | day,urban,tree_heavy | 90 | 32 | 11 | 0 | P0→P0P1P4P5→P2P6→P3→P3P4→P2P3P6P8→P1→P5P8 |
| val | waymo_17694030326265859208_234 | dusk,intersection,urban | 185 | 90 | 21 | 5 | P0→P0P3P4P6→P5→P1P4P6→P2P4P6→P2→P1P2P4P5P6→P1P4P6→P1→P2P4P6→P6→P4P6→P8 |
| val | waymo_2217043033232259972_2720 | night,intersection,urban,tree_heavy | 197 | 64 | 16 | 2 | P0→P0P1P5→P3P4P6→P1P5→P1P5P6→P4P6→P1P4→P1P3P4P6→P1P2P3P5→P1→P1P4→P1P8→P8 |
| val | waymo_3919438171935923501_280_ | dusk,urban,tree_heavy | 209 | 107 | 16 | 3 | P0→P0P1→P2P3P6→P1P3P6→P1P3P4P6→P3P6→P1P2P3P6→P1P3→P8→P2P6→P3→P8→P1P4→P4P8 |
| val | waymo_4604173119409817302_2820 | day,suburban,tree_heavy | 90 | 20 | 16 | 3 | P0P1P3P4P5P6→P1P3P4P5P6→P1→P1P3P6→P1P6→P2P4P6→P1P2P3P6→P1P6→P1P5P6→P2P6→P1P2P6P8→P8 |
| val | waymo_8126606965364870152_985_ | dusk,intersection,suburban,tree_heavy,palm | 442 | 48 | 14 | 3 | P0P1P5→P1P2P3P4P6→P1P4→P1P2P3P4P6→P1P3P4P5P6→P1P2P3P4P5P6→P1P3P6→P1P3→P1P3P4→P1P3P6→P3P4P6P8→P8 |
| val | waymo_9123867659877264673_3569 | day,highway,tree_heavy | 485 | 76 | 20 | 5 | P0P1P2P3P4P6→P1P2→P1P2P3P4P5P6→P1P2P3→P1P3P5→P1P3P6→P2P8→P1P2P3P6P8→P1P3P8→P1P6→P1→P1P3P6→P8 |
| val | waymo_9985243312780923024_3049 | day,intersection,suburban,tree_heavy | 356 | 40 | 11 | 5 | P0P1P4P5P6→P1P2P3P4P6→P1→P1P3P4P5P6→P1P3P4P6P7→P1P2P6→P1→P1P3P5P8→P8→P3P5P8 |

### 补轮会话阶段序列

| split | 会话 | 反馈项 | 调用 | blk | 回滚 | 阶段序列 |
|---|---|---|---|---|---|---|
| reserve | nuscenes_scene-0016_fbfix | AD(b) AD(g) R01 R02 R05 R09 R12 | 99 | 45 | 6 | P0→P0P5→P1→P1P6→P5→P1P5→P5P8 |
| val | nuscenes_scene-0221_fbfix | AD(b) | 76 | 26 | 3 | P0→P0P1P5→P5→P5P8→P8 |
| val | nuscenes_scene-0364_fbfix | R01 R02 R05 R12 | 95 | 41 | 6 | P0→P0P1→P1→P1P5→P1P8 |
| val | nuscenes_scene-0378_fbfix | AD(b) | 94 | 31 | 4 | P0 |
| opt | nuscenes_scene-0402_fbfix | R01 R12 GATE | 129 | 45 | 6 | P0→P0P1→P3P6→P5P8→P1→P1P5P8→P8 |
| val | nuscenes_scene-0410_fbfix | R12 | 100 | 36 | 3 | P0→P0P1→P1→P5→P1P5→P8 |
| opt | nuscenes_scene-0471_fbfix | AD(b) | 89 | 38 | 4 | P0→P0P5→P8 |
| val | nuscenes_scene-0478_fbfix | AD(c) | 143 | 58 | 7 | P0→P0P1→P1→P1P5P7→P1P6P8 |
| reserve | nuscenes_scene-0787_fbfix | AD(b) R01 R02 R12 | 105 | 40 | 8 | P0→P0P1→P5→P1P5→P1→P5→P1P5P7→P5P8 |
| val | nuscenes_scene-0795_fbfix | AD(b) R01 R02 R05 R09 R12 GATE | 102 | 20 | 5 | P0 |
| val | nuscenes_scene-0799_fbfix | AD(b) R01 R02 R12 | 80 | 28 | 2 | P0→P0P1→P1P5→P5→P1→P8 |
| opt | nuscenes_scene-0800_fbfix | AD(b) R01 R05 R12 R16 | 115 | 41 | 8 | P0→P0P1→P1→P5→P1→P1P5→P1→P1P5P7→P2P3P4P5P7P8 |
| opt | nuscenes_scene-0852_fbfix | AD(b) AD(e) R01 R02 R12 GATE | 86 | 21 | 3 | P0→P0P1P5→P1P5→P2P5P6P7→P1P2→P1P5→P2→P1P5→P3P5P8→P1P3P4→P8 |
| val | nuscenes_scene-0921_fbfix | AD(b) AD(c) AD(d) AD(g) R01 R06 R09 R12 | 146 | 55 | 8 | P0→P0P1P5→P1→P1P5→P1→P1P5→P1P5P8→P8 |
| val | nuscenes_scene-0927_fbfix | R01 R02 R05 R12 R16 | 78 | 27 | 4 | P0→P0P1→P1→P2P8→P8 |
| opt | nuscenes_scene-0982_fbfix | AD(c) R01 R12 | 120 | 30 | 11 | P0→P0P1P6→P1P6→P1P5P7→P1→P1P5P7→P1→P5→P1→P1P3→P3→P1→P1P5→P1P3→P1P5P7→P5P7P8→P8 |
| val | nuscenes_scene-1003_fbfix | R01 R10 R12 | 116 | 28 | 3 | P0P1P5→P1P3P5→P1P5→P3→P3P8 |
| opt | nuscenes_scene-1019_fbfix | AD(b) | 71 | 27 | 1 | P0→P0P1P5→P5→P5P6P8 |
| val | nuscenes_scene-1048_fbfix | AD(b) | 89 | 45 | 1 | P0 |
| reserve | nuscenes_scene-1085_fbfix | AD(b) | 37 | 9 | 4 | P0→P0P5→P5→P8 |
| val | nuscenes_scene-1095_fbfix | AD(b) | 123 | 42 | 6 | P0→P0P5→P5→P5P8→P5→P5P8 |
| reserve | waymo_11392401368700458296_1086_42 | AD(c) R12 | 263 | 111 | 7 | P0→P0P1→P1→P3P8→P1P8→P1P5→P1P2P6P8→P8 |
| opt | waymo_12212767626682531382_2100_15 | AD(c) | 117 | 59 | 9 | P0→P0P1P4→P1→P1P8→P8 |
| val | waymo_12866817684252793621_480_000 | AD(c) | 99 | 49 | 6 | P0→P0P1→P1→P5→P1→P1P7P8 |
| val | waymo_13186511704021307558_2000_00 | AD(c) | 265 | 95 | 13 | P0→P0P1P5→P1P5→P1→P1P5→P5→P1P5→P5P8→P8 |
| val | waymo_13258835835415292197_965_000 | AD(c) | 246 | 66 | 3 | P0→P0P1→P3→P1P8→P8 |
| val | waymo_13585809231635721258_1910_77 | AD(c) R12 | 166 | 46 | 13 | P0→P0P1→P1→P5→P1P8→P8 |
| reserve | waymo_16473613811052081539_1060_00 | AD(c) R01 R02 R05 R12 | 226 | 49 | 6 | P0P1→P1P5→P5→P1→P1P5→P4→P1P8→P8 |
| val | waymo_17694030326265859208_2340_00 | AD(b) | 71 | 32 | 10 | P0→P0P1P5→P5→P5P8→P8 |
| reserve | waymo_17912777897400903477_2047_50 | AD(c) R01 R12 R16 | 314 | 129 | 12 | P0→P0P1P6→P2→P1→P1P5→P1P2P3P5→P1P5→P1→P3P4P7→P1→P1P6→P1→P1P5→P7P8→P8 |
| opt | waymo_1887497421568128425_94_000_1 | R01 R08 R12 | 109 | 39 | 9 | P0→P5→P5P8→P8 |
| val | waymo_2217043033232259972_2720_000 | AD(g) R01 R02 R12 | 231 | 26 | 5 | P0P1P5→P1P5→P1P5P6→P1P2P3P5P6→P3P5P8→P8 |
| val | waymo_3919438171935923501_280_000_ | AD(c) R01 R08 R12 | 276 | 64 | 13 | P0→P0P8→P0→P1P3P6P7P8→P8 |
| val | waymo_4604173119409817302_2820_000 | AD(c) | 80 | 21 | 5 | P0→P0P1P6→P1→P1P4→P1→P8 |
| reserve | waymo_6814918034011049245_134_170_ | AD(b) AD(c) | 156 | 54 | 10 | P0→P0P1→P1P8→P8 |
| opt | waymo_7950869827763684964_8685_000 | AD(c) R12 | 94 | 40 | 7 | P0→P0P1P5→P5→P5P8→P8 |
| val | waymo_8126606965364870152_985_090_ | AD(c) AD(g) R12 | 74 | 25 | 13 | P0→P0P5→P1→P1P5→P1P5P6→P3P5P8→P5P8→P8 |
| val | waymo_9123867659877264673_3569_950 | AD(c) R01 R12 | 138 | 49 | 7 | P0→P0P1→P1→P1P5→P1P6P8→P5P7P8→P8 |
