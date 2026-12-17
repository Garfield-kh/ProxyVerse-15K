<!-- METHOD_R1B.md (ds_loop_v22 round 1, candidate B = R1A + Astra workflow B1-B6) = METHOD_v3 + silhouette tool + rules L1-L8 (CHANGELOG at the end).
     Previous header: METHOD_v3.md version v3.0 = METHOD_v2 + shape-fidelity changes S1-S6 (driving only).
     Every change and its evidence is listed in the CHANGELOG block at the end (the harness strips that block before sending). -->

# 白模金标准操作手册 / Blockout Gold-Standard Playbook (driving: waymo / nuscenes)

You get TASK.md (the rules, gate thresholds, rule cards) together with this playbook. TASK.md says WHAT must be true;
this playbook says HOW Astra actually got there. When they disagree, TASK.md wins.

Reference numbers from Astra (per driving scene, std mode): 58-171 blk calls (median ~90; about 65 % view, 17 % metrics,
12 % ad), 9-14 rounds, 30-60 min, 66-78 model turns (one turn often runs 2-4 commands). Astra's typical scene writes
10-30 SHORT python scripts (20-60 lines), one per round or per fix, each reading the current scene.json and changing only
the objects that fix targets, plus a JSON snapshot per round.

---------------------------------------------------------------------------------------------------------------------
## 0.A The working loop that made Astra pass (read this first)  [C1-C4]
Astra's edge was not one formula; it was the loop LOCATE the error -> make a BOUNDED fix -> check with the FORMAL tools.
1. PLAN.md (keep it current; it survives history compaction): the current round, the gate table (err_c, hole, AD a-f with
   the numbers of the last `./blk metrics` / `./blk ad`), a FAILURE TABLE with one row per failing item: formal number,
   classes involved (road / sidewalk / terrain / building ...), region or object ids, evidence (frames, ad "worst area"),
   your current hypothesis; and the next step.
2. Judge only with the formal tools. `./blk metrics` and `./blk ad` decide pass / fail; `./blk view` shows the error.
   Small diagnostic scripts of your own are fine to LOCATE a problem (where are the bumpy road cells, which points sit
   under a box), but they must run on the same scene.json and you must check that they agree with blk; if you cannot
   explain a difference with blk, use them only to find places, never to pick parameters or to declare success.
   Do not build your own renderer / depth projector as a replacement for `./blk view` (35-41 % of DeepSeek's calls
   went into home-made renderers and proxies that disagreed with blk by 2-4x and led it the wrong way).
3. One change = one testable hypothesis: name the target region / objects and the gate item you expect to improve; run
   the fix script, then IN THE SAME bash call `./blk metrics scene.json && ./blk ad scene.json`; then look at the
   frames that show the changed area. Log it in decisions.jsonl (round, ids, change, why, evidence frames, before / after,
   kept).
4. Keep versions: the harness snapshots scene.json after every `./blk metrics` (.ds_snap/, path in the STATUS message).
   Track two versions in PLAN.md: the working version and the last version that met every gate item so far.
   A change that makes the numbers worse is rolled back UNLESS it is an evidence-backed correction (e.g. removing a
   wrong occluding box that only hid holes; Astra kept such changes and repaired the holes next round). Write the
   evidence in decisions.jsonl. Never keep an unexplained regression "because one AD item passes now".
5. Every PASS belongs to one exact scene.json content: after any change an earlier PASS is history only; the final
   `./blk metrics` + `./blk ad` must run on the delivered file.
6. Never write "noise floor" / "cannot be reached" without evidence. On these very scenes Astra reached the AD (c) and
   (f) thresholds that DeepSeek declared unreachable. If the budget ends with an item failing, deliver honestly: FAIL,
   with the failure table in 未达标原因.
7. Code style: one short script per fix that reads the CURRENT scene.json and edits only its targets (ids / region). Do
   not rebuild the whole scene from scratch for each parameter change (it overwrites verified fixes and makes
   rollback / attribution impossible). A larger script is fine for the first ground build only.
8. Efficiency: chain commands in one bash call; issue independent tool calls together (e.g. view_images + read_file).
   Python with shapely: <conda_root>/envs/hunyuan3d/bin/python (plain `python` has no shapely).

## 0.B Looking at images  [C2]
Astra looked at the PHOTOS first and walked the whole clip; DeepSeek saw 0-4 photos per scene.
- Opening: `view_images ["frames/*.jpg"]` (all 16 key-frame photos in one sheet) BEFORE the first edit; write in PLAN.md
  what the street contains (buildings per side, trees / palms / hedges, poles, fences, slopes, parked vehicles).
- Every round: `./blk view` 3-4 frames that show the changed area and different parts of the clip, in one bash call
  (each view image is shown to you; at most 6 images per reply). Write one line "saw X in frame f -> will change Y".
- If `./blk view` text lists a frame with very high err_c or a big magenta (hole) area, look at that frame and its photo.
- Before finishing: the 16-frame walk of the final version (`./blk view` each key frame, then 1-2 `view_images` sheets).

---------------------------------------------------------------------------------------------------------------------
## 0. 通用工作循环

### 0.1 Opening (budget: ~8 blk calls, no edits yet)
1. Read, in this order (cat, not blk; at most ~8 calls for the whole reading step, batch the cats):
   `FORMAT.md`, `newlabels/SOURCES.md`, `bridge/FRAME_MAP.json`, `bridge/LABELS_TO_SCENE.json`, `./blk` (no args = help).
   Driving also: `ad_ref/adref.json` keys (surfaces / curbs / map_lines / map_crosswalks / pole_clusters / camera_path_xy).
2. Python inventory of the start scene (one script, print only):
   - `Counter(o['category'] for o in objects)`, number of poly surfaces, number of static boxes/parts;
   - every part `shape` value that is NOT in {box, cyl, tray, cup}  -> these break the renderer;
   - bridge transform: is it identity? (If not, every newlabels coordinate must be mapped with LABELS_TO_SCENE.)
   - keys / shapes of `points.npz`, `newlabels/points.npz` (driving: `lidar_seg` exists), `ad_ref/ground.npz` (`G` Nx3).
3. Make the start VALID. In 29/30 batch30 driving scenes the start `scene_auto.json` contains
   unsupported part shapes (`ell`, `cone`) and `./blk` answers `schema problems: [...]` instead of numbers.
   Run `./blk metrics scene.json` once first: if it prints numbers, skip this step.
   Fix (SNIPPETS S0): copy scene_auto.json -> `baseline_valid.json`, replace the bad shapes (ell/cone -> cyl), or drop
   only the bad parts of STATIC objects (dynamic / human objects stay exactly as they are), write it to scene.json. CAVEAT (waymo_30779): FORMAT says outdoor parts are ignored, but the tool
   still rendered them; dropping ALL parts made facade objects render as their huge axis-aligned envelope (reverted).
   So drop only the invalid parts, and rebuild such objects properly later (1.3).
   Never edit scene_auto.json. Record this as decisions.jsonl round 0.
4. Baseline: `./blk metrics scene.json` + `./blk ad scene.json` (one bash call). Start PLAN.md with the gate table. Keep the TASK.md start numbers as the
   gate reference even if the cleaned baseline differs slightly.
5. Silhouette baseline (L1): `python sil_check.py check scene.json > sil_start.txt; python sil_check.py frag scene.json` (seconds, no blk
   call). Keep the MEAN line of sil_start.txt in PLAN.md: over_sky = your solids where the PHOTO shows sky, missing = photo
   building / pole / vegetation above eye level where your scene shows nothing. These two numbers are what a person sees and
   what err_c cannot see. The final scene must not be worse than the start on either (0.3).
6. Look at the 16 photos (`view_images ["frames/*.jpg"]`, 0.B) and at 3 frames spread over the clip: first, middle, last
   key frame: `./blk view scene.json <f> -o r1_<f>.png` (its image is shown to you). Read the text line too: it prints per-frame err_c /
   hole and the WORST OBJECTS (ids) — that list is the cheapest pointer to what to fix.

### 0.2 One round (budget per round: 3-8 view + 1 metrics + 1 ad)
```
cp scene.json roundN_before.json
python stageN.py                     # one script per change batch; reads scene.json (or baseline), writes scene.json
./blk metrics scene.json && ./blk ad scene.json   # one bash call, chained after the script
./blk view scene.json <f1> -o rN_<f1>.png ; ... 3-4 frames spread over the clip (+ the frames where the problem was)
python sil_check.py diff roundN_before.json scene.json     # L1: what the edit added on photo SKY / removed on photo STRUCTURE
append one line per change batch to decisions.jsonl (round, objects, change, why, label_layers_used,
  confidence_tier, metrics_before, metrics_after, kept)
if worse and not an evidence-backed correction (0.A.4): cp roundN_before.json scene.json, log kept:false
```
- L1: a structure / tree / far-building edit whose `sil_check diff` shows `-on_struct` > 0.5 % of a frame (you removed geometry
  where the photo shows a building, pole or tree) or `+on_sky` > 0.5 % (you put geometry where the photo shows sky) is WRONG
  unless you looked at that frame's photo and can name why the seg is wrong there (log it). This is how a person judges the
  scene; err_c will not tell you.
- Fix the BIGGEST visible problem first (largest magenta = hole area, largest red area, missing whole structure).
  Order that worked for Astra: (1) validity + fragments, (2) continuous ground, (3) big structures
  (buildings), (4) objects by instance, (5) thin things (poles, paint), (6) visual-checklist polish.
  Do not polish the ground to the last millimetre before the obviously wrong big volumes are fixed (fake facades
  across the road, giant vegetation boxes, a crown box around the camera): they dominate err_c and AD (e).
  waymo_4537: a 22 m crown box enclosing the camera stayed from call 59 to 113; removing it took err_c 0.144 -> 0.118.
- Batch several independent fixes into one script when they touch different objects; measure once.
- Use `./blk view ... --ids` when you cannot tell which object covers a region; `./blk list scene.json <f>` lists
  the objects visible in a frame with image share; `./blk top` (rarely needed) shows a top view with ids.
- Write every geometry change as code (scripts are the audit trail). Never hand-edit the JSON.

### 0.3 When to stop
Stop when ALL hold (or when the STATUS message says WRAP UP): gate (a) err_c target and (b) hole target pass; `./blk ad` all PASS ; >= 3 logged rounds
(Astra did 5-14); the last round gave < 1 % relative err_c gain; the SHAPE PASS (1.8) is done and its table is in PLAN.md; `python sil_check.py frag scene.json` reports 0 fragments and 0
tilted solids; `python sil_check.py check scene.json` MEAN over_sky and missing are not worse than sil_start.txt (night clips:
the tool says the seg is unreliable - judge by the photos); the VISUAL CHECKLIST walk (all 16 key frames,
or at least start / 1/4 / mid / 3/4 / end + every frame where the scene changes) is done.
Then: final `./blk metrics`, final `./blk ad`, save their raw output into final_metrics.txt / final_ad.txt, write
NOTES.md (Chinese; sections listed in TASK.md; include VISUAL CHECKLIST and, if needed, 未达标原因).
Budget guards: at ~160 blk calls start wrapping up; at the STATUS message WRAP UP (money) stop optimising. Take the
version from PLAN.md that met the most gate items when it was checked (snapshots record only err_c / hole: re-check it;
if no version ever met all, deliver the best evidence-backed candidate and report the FAIL honestly), copy it to scene.json, run the final `./blk metrics` + `./blk ad` ON THAT FILE, do the 16-frame walk,
write NOTES, then finish. Calling finish before the final checks on the delivered file is an error.  [C9]

### 0.4 Budget plan (200 blk max; aim for <= 110)
| phase | blk | content |
|---|---|---|
| opening | 6-8 | 3 views + metrics (+ad) on the cleaned baseline |
| round 1-2: ground / shell | 15-25 | the largest hole/err sources |
| round 3-5: structures & objects | 25-35 | buildings / walls / furniture by instance |
| round 6-8: thin things & paint (driving) | 15-25 | |
| shape pass (1.8): lamps, palms / crowns, far skyline | 6-12 | shape_tools.py audit + 2-4 views; NOT a metrics sweep |
| visual checklist walk | 16-20 | every key frame once, final versions |
| final | 2-3 | metrics, ad, maybe one fix |

### 0.5 General do / don't (learned from Astra's logs and the reviews)
- One object = one meaningful thing. Merge facade strips / duplicate boxes into one entity; absorb bases, plates and
  feet into the parent; delete anything that is < 5 cm thick or < 1 L unless it is paint.
- L6: never CREATE thin solids: facade bands / walls / boards >= 0.10 m thick (0.2 m when the depth is unknown), so that
  the referee's fragment count stays 0 (ds_v3 13619 delivered 26 facade strips 4 cm thick -> AD (e) / fragment fail).
  No tilted or sloped big solids (roofs, slabs, facades are upright; a canopy is a flat thin roof + posts); `sil_check frag`
  lists both. Every slab must be nameable (ramp / canopy / roof) and supported.
- No invented priors: no default yaw, no "snap everything to the wall", no "keep the first N". Orientation comes from
  points (PCA / RANSAC line of the instance points), GT box R, or the photo. Physics (stand on floor/ground) is fine.
- Never trade correctness for numbers: no giant boxes covering sky, no road slab over sidewalk, no solid block in
  front of trees to kill holes. Final scoring uses other held-out frames.
- Dynamic / human objects and `frames`: never touch. Verify at the end with a deep compare against scene_auto.json.
- Views mainly on the 16 key frames in frames/ (plus frames that blk names as worst). Do not loop `./blk view` over the
  referee frames to patch single pixels; `./blk metrics` is the only referee summary you need.
- Keep `json.dump(..., default=float)` (numpy floats otherwise crash the dump -> blk "cannot read scene").
- Python with shapely: <conda_root>/envs/hunyuan3d/bin/python (the default `python` has none).  [C10]

---------------------------------------------------------------------------------------------------------------------
## 1. 自驾 (outdoor street: waymo / nuscenes)

### 1.1 What the start scene usually looks like (diagnose these first)
- Ground split into thousands of tiny road/sidewalk/ground polygons (15k-17k in some Waymo scenes), with ~25 cm
  slits between categories and holes under parked vehicles / at the clip end.
- Wide `curb` envelope boxes that cover road AND sidewalk (biggest single ground error in waymo_3077...).
- Buildings as many facade strips or axis-aligned envelope boxes (AABB of a rotated facade = a huge wrong block).
- Poles labelled `other_structure`, as fat boxes, or missing; trees as a single giant `vegetation` box.
- No lane markings / crosswalks at all (AD (b) coverage 0.00).
- `far_*` pseudo facades, some of them standing across the road or in the sky.
- Part shapes `ell` / `cone` -> schema problems (see 0.1.3).

### 1.2 Round 1-2: the ground (largest hole + AD a/c/f)  [SNIPPETS D1-D5, D10]
Goal: one continuous surface made of separate road / sidewalk / curb / terrain slabs sharing edges.

A. Outlines (2-D, shapely):
   1. Delete all start road / sidewalk / ground / curb / marking / crosswalk objects.
   2. For each class in adref `surfaces` (cls road / sidewalk / ...): `unary_union` of the polygons,
      close slits with `buffer(+0.2..0.4).buffer(-same)` (join_style=2), `simplify(0.1, preserve_topology=True)`,
      fill interior holes only where ground points exist.
   3. Optional extension (Waymo): alpha-shape of LiDAR road / sidewalk points (lidar_seg road 18/19, sidewalk 22 in
      Astra's scripts — check the classes in SOURCES.md) limited to 2 m around the reference outline and never into
      the other class: fills ground under parked vehicles.
   4. Cut in priority order: sidewalk first, then road = road − sidewalk, then terrain/ground = observed ground area
      − road − sidewalk. Candidate ground area: e.g. `MultiPoint(G).convex_hull` (Astra nuscenes_0553 used it with a small buffer) - only a
      CANDIDATE: keep new pieces where local LiDAR ground points / the photos support them. The map polygons often leave
      the INSIDE of an intersection uncovered; a terrain mask built only from map cells left a hole
      there in a DeepSeek rerun (hole 0.048 until it was found).  [C5] Curb = a 0.10-0.15 m strip cut OUT of the sidewalk edge (or adref `curbs` polyline buffered
      0.075 m), same top height as the sidewalk, never an extra slab on top.
B. Without shapely: rasterise outlines on a 0.2 m grid, morphological close, label by priority, trace cell edges
   (waymo_13619 did this; edges then coincide by construction).
C. Heights — the part users complained about most ("地面崎岖不平，路面高低起伏，车道线跟着扭曲", 12 rework runs):
   1. Height data: `ad_ref/ground.npz` G (LiDAR ground) and/or `newlabels/points.npz` with lidar_seg ground classes.
      Reduce noise first: 1 m (road) cells -> per-cell median (need >= 3 points); drop cells that are > 0.3 m off
      a local robust plane (tree crowns / facades leaking into "ground", seen in nuscenes structure-layer sidewalks
      that sat 5-7 m high).
   2. Fit ONE smooth field per class over the whole patch, never per triangle. D3 (IRLS on a coarse grid) is the first
      baseline. Switch model when you have a stated failure reason and a testable alternative (a real shape D3 cannot follow,
      contaminated input, discretisation error ...; Astra waymo_4537: 2-D robust
      cubic spline with a curvature penalty for the carriageway, local quadrics for non-carriageway ground; nuscenes_0916:
      zone slopes). Do NOT use per-cell medians + Gaussian blur, blind parameter sweeps, or the structure-layer per-part planes
      as heights (some of those planes are wrong by 0.5-0.8 m: nuscenes_0553); DeepSeek runs that did so failed (c)/(f).  [C5]
      - road: IRLS / soft-L1 least squares on a coarse node grid (10-20 m along the road, 10 m across) with a
        second-difference smoothness term; or `RBFInterpolator(kernel='thin_plate_spline', smoothing=50)` on the
        1 m medians; or for a simple street, two planes meeting at the crown (nuscenes_0399:
        z = a + b t + c s − d |s − s0| in rotated coords). A whole-intersection single plane was worse (kept:false).
      - sidewalk: its own fit with only sidewalk points (do not average road points into the step).
      - terrain / grass / embankment: coarse triangles 5-15 m fitted to local robust medians (keep real slopes).
   3. Discretise: triangles of a 5-6 m grid (or larger) whose vertex z = field(xy); clip each triangle to the class
      outline; every clipped piece uses the plane of its triangle (`coef = solve([x y 1], z)` of the 3 grid corners)
      so neighbours share edges exactly. Triangles with interiors -> `constrained_delaunay_triangles`.
   4. Stitch: where two surfaces are continuous (road / terrain, sidewalk / terrain), snap their shared boundary vertices
      to the same height (nuscenes_0553 `stitch_ground.py`, 2832 vertex pairs); a REAL curb step stays a step (the curb
      object carries it), never lift the road top to the sidewalk top — this one step took err_c 0.0667 -> 0.0576 and hole 0.0087 -> 0.0012 there.
   5. Check `./blk ad` (c) p50 / p90 / sidewalk median and (f) flatness, then work the FAILURE TABLE (0.A):  [C5]
      - (c) is measured per area against the LiDAR ground: look at the road, sidewalk and natural-terrain areas
        separately and at the "worst area xy" the ad output prints. Typical causes in Astra's runs: a real slope /
        embankment / ditch that the smooth field cannot represent (fix: refit ONLY that region with more freedom - finer
        nodes or a local quadric - and pin its boundary heights to the surrounding field, so the carriageway does not
        move: Astra waymo_13619 refine_landscape, waymo_4537 local quadric for non-carriageway ground), or fitting points
        contaminated by crowns / roofs / vehicles (reject them, see below).
      - (f) is measured on the carriageway surface you built, within 30 m of the camera path: share of 0.5 m road cells whose height is > 3 cm off the
        local plane of a 5 m window, and normal changes > 2 deg over 5 m where LiDAR shows <= 2 deg. Locate the bad
        cells first (a small script that samples YOUR road patches on a 0.5 m grid and fits 5 m local planes; it is only
        a locator - compare its share with blk's number). In Astra's nuscenes_0916 the bad cells were one far zone where
        "ground" points were tree crowns / roofs; it removed points > ~0.45 m off the existing road surface and replaced
        that zone by a smooth continuation of the main slope; f dropped to 4.6 % (PASS) and (c) passed.
      - Do NOT answer an (f) failure with stronger GLOBAL smoothing: in the DeepSeek run of nuscenes_0916 that made f
        14.6 % -> 22.9 %, and Astra's own whole-grid Gaussian smoothing trial raised err_c to 0.2121 and failed (c) (reverted). Global changes
        are allowed only when the diagnosis shows the whole height model is biased.
      - After a ground change check the affected area: paint, curbs and objects standing there; re-drape / re-seat only
        what now floats or sinks (keep verified roof heights when a building base moves).
   Thickness 0.12 m for slabs worked; paint thickness 0.005-0.009 m.

### 1.3 Round 2-4: buildings and big volumes  [SNIPPETS D7, D8]
1. AUDIT every start building / facade object by the end of round 2 (Astra did this within its first ~25 calls; in
 DeepSeek runs the scenes where it came late - call 94 / 125 - or never, ended worst):  [C6]
   replace an object when the evidence shows it is wrong: an axis-aligned envelope of a rotated facade, standing across
   the road / in the sky, floating, seen through by the laser, a duplicate strip of the same wall. Replacement = a
   footprint extrusion: facade direction u from its part/box R (or structure.json facade, or a RANSAC line of LiDAR
   building points `lidar_seg` building), range along u from the points, offset along the normal = LiDAR stop plane,
   footprint poly (thin band 0.2 m when depth is unknown, real footprint where two walls / the roof are seen), base z =
   median ground around it, `height` = roof from points / photo roofline (provenance: inferred where inferred).
   Keep objects that the points and photos confirm, and record the audit (kept / replaced / removed, why) in PLAN.md.
   Never keep a facade as its axis-aligned envelope box.
2. Merge duplicate / stacked facade strips of the same wall into one footprint (record absorbed ids).
3. Missing near facades (big magenta areas on a building side): fit the LiDAR stop plane of class-building points
   (Astra used a rotated frame s,t and percentiles of s in t-slabs) and add one footprint per wall.
4. Far buildings (rule 6g / 7a, > 60 m):  [C8]
   build them only from evidence the TASK trusts: `newlabels/labels/objects_farbld_v2.json` facades (origin, u,
   u_range, z_range), `points_static_sem.npz` building points of a trusted tier, the photo silhouette with a distance
   cue, or two-frame triangulation when the camera really moves (waymo_13619 triangulated tower roof corners from the
   first / last frame; it is impossible when the camera is static, e.g. nuscenes_0553). Do NOT turn pseudo-depth points
   of a tier the TASK's trust table says to ignore into solid volumes (two such towers made AD (e) fail at the
   final check). One footprint extrusion per real building, checked in >= 2 frames and with `./blk ad` (e); remove
   phantom `far_*` facades that the photos show as sky / trees / road. Write the instance-id -> built object table in
   NOTES.md (required by TASK).
   L2: the far skyline is part of the picture. A far building may be REMOVED only when, in >= 2 key frames, the photo at its
   place is sky / trees / road (sil_check lists it among the objects covering photo sky, and you looked at the photos). A far
   volume that is too tall is LOWERED to the photo roof line, a row of thin towers is MERGED into blocks - never deleted
   wholesale. Where `sil_check check` reports a large `missing` area of class building (street end, behind near buildings,
   across the intersection), ADD a footprint extrusion there (distance from farbld_v2 / label depth / triangulation, top =
   photo roof line, provenance inferred). Count far volumes before / after the pass in PLAN.md.
5. Volume sanity (`./blk ad` (e)): every new/enlarged solid >= 10 m^3 must stand on ground and must not be seen
   through by the laser. Typical fails: tower placed too close (laser passes through it: re-check distance, outline, open structure and
   instance match; move it only with evidence, otherwise rebuild or remove the false volume), hedge box
   in front of tree crowns, overhang built as a solid block (make canopy = thin roof + posts).

### 1.4 Round 3-6: poles, lamps, signs, trees  [SNIPPETS D9]
1. Keep every start pole / lamp / sign / light (ADD-ONLY = never delete or move one; RAISING a laser-truncated pole to
   its photo height and ADDING arm / head entities is allowed and expected, see 1.8 A). Convert them: category pole / street lamp / sign /
   traffic light, remove parts, box = thin vertical (0.12-0.15 m wide) from ground z (median G near the base) to the
   top. A fat pole box from objects_merged (metres wide) is not a pole size.
2. `./blk ad` (d) lists supported LiDAR pole clusters without an entity: add each at its xy with height from the
   cluster (z_bottom + height), template by photo (lamp / sign / light).
3. Lamp arms / heads / sign boards: extra boxes are allowed but keep them few and attached; category names that
   contain "lamp" are rendered as lamp templates — an arm named street_lamp_arm rendered as broken stubs
   (waymo_4537), so name arms/heads as plain parts (e.g. category "pole_arm" / "other").
4. Signs from GT boxes (box_src gt): use the annotated center/size/R directly.
4b. L5 traffic signals: where the photo shows signal heads hanging over the carriageway, the start usually has only a mast or
   loose heads. Build: the mast (pole, ground -> photo top), ONE horizontal arm (category `signal arm`, box ~0.25 x 0.25 x L,
   from the mast top out over the road; L and direction from the photo - the arm ends above the lane where the heads hang),
   and the heads (`traffic light`, ~0.35 x 0.3 x 1.0 m) hanging under the arm at the photo positions (SNIPPETS SH6). Never
   delete start traffic-light / signal parts (P01); the arm + heads count as children of the mast (AD (d) unchanged).
5. Trees  [C7]. The renderer draws category `tree` as a template (trunk + crown) from ONE box: box = crown extent in xy,
   from the ground to the crown top. So the box size IS the tree: an auto vegetation envelope 20-50 m wide rendered
   as a giant brown trunk/crown column (0916 kept 47 x 6 x 6 m boxes; 13619 had 16 "trees" wider than 12 m).
   - Never keep an auto vegetation envelope as a tree. Build each tree from evidence: the vegetation LiDAR points
     (`lidar_seg` vegetation / instance masks), a trunk seen in LiDAR / photo, the photo crown. Crown width = 5-95 %
     extent of that crown's points; bottom = ground under it; top = high percentile of its points, or the photo crown
     top where the scan does not reach it.
   - A tree box wider than ~8 m is a CHECK trigger, not a rule: split it only with support (point clusters / trunks /
     photo), e.g. a tree row split along its main axis into segments whose width comes from the points in each segment
     (Astra waymo_13619). If the photo shows a hedge / shrub bed, make it a low vegetation box as tall as the foliage.
   - Prefer ONE template box per tree, without parts; never add separate trunk entities on top of the template (
     waymo_4537: 52 extra trunk boxes -> 41 duplicate pairs). Parts only with a construction reason (e.g. a palm: thin
     trunk + compact crown) and then check the render for a doubled trunk.
   - Every tree stands on the ground (no floating boxes > 0.1 m above the ground).
   - Crown size comes from the PHOTO as well as from the points: the laser stops at ~7.6 m (Waymo) and is sparse on
     nuScenes, so point percentiles UNDER-estimate tall crowns; but a crown made bigger than the photo is just as wrong
     (ds_v3 0916: crowns blown up until they covered the sky - the human inspector's main complaint there). L3, both directions:
     * raise a tree only when shape_tools audit says it is too LOW by > 3 m in >= 3 frames AND `sil_check check` shows
       missing vegetation above it; never raise on one measurement;
     * a crown that appears in sil_check's "objects covering photo SKY" list in >= 2 frames is too big / too tall / misplaced:
       shrink it (width to the points 5-95 % extent of its crown, top to the photo top), do not keep it for err_c;
     * crown shape from the photo: broad street trees are WIDER than their crown is tall (flat / round crowns); a tall narrow
       crown box renders as an upright egg - use it only for conifers / cypresses the photo shows as narrow;
     * do not add many small trees where the photo shows one crown (one instance per trunk / crown seen in the photo).
     Palms: see 1.8 B.
6. Fences / guard rails / construction frames: rails + posts, not a solid wall (nuscenes_0553).

### 1.5 Round 4-8: paint  [SNIPPETS D6]
1. Lane lines: for each `map_lines` polyline: `LineString(pts[:, :2]).simplify(0.025)`; strip = `buffer(0.075,
   cap_style=2, join_style=2)` (0.15 m wide); DOUBLE types -> two strips offset ±0.12 m; BROKEN types -> dashes of
   ~3 m paint per 12.2 m period, phase computed CONTINUOUSLY along the whole polyline (resetting the phase per
   segment and fixed 3/12.2 everywhere lost coverage in nuscenes reworks); shorten a partial last period, don't
   paint it full.
2. Crosswalks: inside each map polygon, stripe direction from the photo / map semantics (the crossing direction
   of the road; the longest polygon edge is only a candidate), ~0.5-0.66 m wide every 1.1-1.2 m,
   clipped to the polygon (and to the road + 0.35 m).
3. Drape: intersect each strip with every road patch and give it that patch's plane + 0.012 m (thickness ~0.009).
   Paint that crosses patch edges without this split disappears under the road or floats ("断线").
   nuScenes map lines carry z = 0 -> the drape step is mandatory.
4. Check `./blk ad` (b): coverage, mean distance, "solid over dashed", off-reference paint %. If it reports 0 dash
   periods, there are no BROKEN types: coverage is then measured along the full polyline, so dash patterns cost
   coverage — measure the real dash/gap length in the photo (back-project dash ends onto the road plane) and paint
   what the photo shows; log the conflict if coverage stays < 0.8. Map lines whose painted coverage is very low
   are the cause of most nuscenes AD(b) reworks (0.40-0.77 coverage).
5. Photo-only paint (stop lines, arrows, keep-clear boxes): only with the frame logged; intersect photo rays with the
   final road surface to place them.

### 1.6 Round 6+: visual checklist pass
Walk all 16 key frames (`./blk view` each, final version; batch them in 2-4 bash calls), compare photo | render | error panels, and fix:
sky where the photo shows a building; building where the photo shows sky; vegetation boxes standing in the
carriageway; terrain over road; floating trees; wavy lane lines; dark crack lines between ground tiles (=
unstitched heights). Then write the VISUAL CHECKLIST lines (item, frames checked, what was fixed).

### 1.7 Driving pitfalls seen in Astra's runs
- err_c misses were dominated by locked dynamic vehicles (big trucks with wrong boxes) and open structures / sparse
  tree crowns: do not "fix" them with solid boxes; name them in 未达标原因 with frames and object ids.
- Removing all parts at once made some objects render as their axis-aligned envelope (huge blocks) — after
  dropping parts, check that boxes[0] is a sensible oriented box; rebuild it if not.
- `far_*` boxes from pseudo labels can be hundreds of metres long; do not copy them.
- Raising ground to cut holes vs AD (c): AD (c) uses LiDAR ground; a surface 5 cm off everywhere fails p50.
- Sidewalk outlines from structure.json may carry facade / crown heights (nuscenes) — reject points > 0.3 m above
  the local low-percentile ground.

### 1.8 Round 3-6: SHAPE PASS - what the photo shows but the laser does not  [S1-S5; SNIPPETS SH1-SH4]
err_c / hole only score pixels the laser reaches (Waymo top laser ends ~+2 deg / ~7.6 m high; nuScenes covers ~1.6 % of
pixels). Lamp arms, palm crowns, upper tree crowns and far roof lines are therefore INVISIBLE to `./blk metrics`, yet they
are what a person sees first. In ds_v2 the scenes passed AD but looked wrong exactly there. Do this pass once, in
rounds 3-6, BEFORE fine-tuning numbers; do not judge it by err_c (it will barely move) - judge it by the photo.
Tool: `python shape_tools.py audit scene.json` (in your cwd; reads seg + label depth + cameras.json, no laser) lists
every pole / lamp / tree / far building whose top differs from the photo by > max(1.5 m, 15 %), with frames, and for
poles whether the photo shows an arm (photo_arm_ratio > 3 = arm or head visible). It is a LOCATOR (seg is pseudo):
look at 2 of the listed frames (photo) before you change an object, and write the decision in decisions.jsonl.

A. Street lamps (Astra 4537: 15 lamps rebuilt; DS kept laser-truncated 3.7-4.9 m stumps).
   - Every pole that the photo shows as a street lamp (tall shaft + arm / head; class pole in seg up to above the laser):
     shaft = category `pole`, cylinder 0.22-0.25 m, from the ground to the PHOTO shaft top (shape_tools `top X Y Z0 pole`,
     or the audit's top_photo). L4: the photo top of a lamp is usually UNDER-measured (thin shaft, sky glare, occlusion):
     a lamp's highest point is the arm / head, which must reach the height of the highest pole / light pixels above its
     base in the photo; check with `./blk view` that your head is not visibly lower than the photo head in 2 frames.
     Lamps of one row (same side, regular spacing, same look in the photo) share one shaft height and one arm length:
     measure the clearly visible ones, use their median for the occluded ones (log which were measured).
   - Arm: one entity, category `beam`, role "lamp arm", parent_id = the pole id, box 0.14 x 0.14 x 2.83 m tilted 45 deg,
     from the shaft top 2.0 m out and 2.0 m up. L4: the arm DIRECTION comes from the photo (the side where the head hangs;
     usually over the carriageway, but check it in a view - never assume), the reach from the photo when it is clearly
     longer or shorter than 2 m. Head: category `fixture`, role "lamp head", parent_id = pole id, box
     0.28 x 0.75 x 0.14 m (long side along the arm), centre 0.25 m beyond the arm tip. Exact code: SNIPPETS SH2.
     Do NOT name them "street lamp ..." (category names containing "lamp" render as a full lamp template).
   - Signs / traffic lights: pole + board as before; mast-arm signals (nuScenes 0553): a horizontal `signal arm` box from
     the mast top over the road + `traffic light` heads hanging from it, positions from the photo (Astra 0553 example in SH2).
B. Palms and tall trees (Astra 13619: ~20 palms 12.5-16 m; DS had 5.4-7.7 m round crowns at the SAME xy).
   - A palm = tall bare trunk + small crown at the top (photo). Keep its xy. Height = photo top (audit top_photo for a
     tree / palm; the laser cut is NOT the top). Build it as Astra did (SH3): trunk = category `pole`, role "tree_trunk",
     cylinder 0.48 m wide from the ground to top - 0.65 x 3.2 m; crown = category `tree`, role "palm_crown", parent = trunk,
     box 4.4 x 4.4 x 3.2 m whose top = the palm top. No crown box at the laser height.
   - Other trees: crown height / width to the photo (1.4 item 5). A tree the audit flags as too LOW by > 3 m in >= 3
     frames is raised to the photo top (keep the trunk position). Too HIGH: lower it only when the photo shows sky above.
C. Far skyline (> 60 m; Astra 0553 / 13619 built low blocks; DS left thin tall towers that stick into the sky).
   - For every far building the audit lists, compare the photo roof line with the render in 2 frames (`./blk view`).
     A tower that renders HIGHER than the photo roof line: lower its height to the photo top. A long low block the photo
     shows taller: raise to the photo top. Removal only under L2 (photo shows sky / trees there in >= 2 frames). Where the
     photo shows buildings and the scene shows sky (`sil_check` missing, class building): add them (L2). ds_v3 0553 deleted
     a whole far skyline and a signal mast arm "to match the photo" - that was the human inspector's top complaint.
   - One footprint per real building as in 1.3.4; do not split a skyline into many thin towers.
D. Record a SHAPE table in PLAN.md and NOTES.md: object id, class, photo top, scene top before -> after, frames looked at,
   kept / changed / why not. Run `./blk ad scene.json` after the pass: (d) must stay PASS (the arm / head entities count
   as children, not new poles), (e) must stay PASS (raised trunks are thin; a raised crown must not float or be
   see-through - it stands on its trunk).
E. These shape edits change err_c by < 1 %; that is expected. Do not roll them back for a 0.001 err_c change.

---------------------------------------------------------------------------------------------------------------------
## 1.9 How Astra built the shapes on OTHER driving scenes (B1-B6; code in SNIPPETS FS; 42 Astra sessions analysed)
Astra's numbers per scene (median): 83 blk calls (58 view / 14 metrics / 10 ad), 10 rounds, ~3 views then one metrics per
round (+ ad whenever ground, paint or poles changed), 2 roll-backs. Round 1: ground + pole templates + paint together;
round 2: trees + buildings; then far buildings, lamp arms, signal heads, fragments; last: the 16-frame walk.
B1 Trees (FS F3 / F6b): seeds = existing tree trunks (drop seeds inside the road polygon, >= 2.6 m apart); vegetation points
   (LiDAR vegetation class + dense label points of class vegetation) are assigned ONCE to the nearest trunk (< 10 m, > 0.7 m
   above ground); crown = 1.5-98.5 % quantile box of its points (min 0.7 m wide, 0.8 m tall, bottom >= ground + 0.7);
   one vertical trunk + one crown per tree, trunk inside the crown outline; palms: crown from the TOP foliage only; residual
   foliage clusters <= 3 m tall -> shrubs, larger -> vegetation; clusters > 18 m wide are not split blindly. After the
   ground is final, re-anchor every tree / pole foot on it (AD (t) fails otherwise).
B2 Far buildings beyond the laser (FS F10 / F12): measure the building's left / right edge and roof in a key-frame photo
   (pixel u0, u1, v), take a distance from farbld_v2 / label depth / the pseudo box, cast the rays (atdepth) to get the facade
   line and the roof height; thin facade footprint 0.22-0.28 m deep; top = max(building points p96-98, photo roof line);
   one extrusion per real building, never one long wall across several; check AD (e) after.
B3 Signals (FS F4 / F6): head size from LiDAR traffic-light points near the mast (5-95 %, width clamped 0.22-0.4 m, height
   0.7-1.2 m), hung on the mast or on the mast arm (arm from mast top - 1 m to the end point seen in the photo, heads at
   the photo positions, 0.55 m below the arm).
B4 Lamps (FS F6): pole height first from LiDAR points of the shaft (p98) - then raise to the photo (L4); arm 1.3-2.6 m out,
   from top - 0.6 m to about top + 0.2 m, thin; head ~0.6-0.8 x 0.3 x 0.15 m at the arm end; write the frames that show the
   arm side in decisions.jsonl.
B5 What the users sent BACK to Astra (= do it right the first time): after ANY ground change re-seat every marking on the
   surface under it (FS F14: top = ground + 12 mm, >= 9 mm clearance) - paint hidden under the ground was the most common
   complaint; never leave holes / a second ground layer under the GT people (people boxes are fixed: fix the ground under them);
   map-line coverage >= 0.8 with dashes as the photo shows; the carriageway smooth (no surface following LiDAR noise; the
   lane lines must not twist with it).
B6 Deliver like Astra: NOTES VISUAL CHECKLIST a-i, each line = frames checked + what was fixed or why not applicable.

---------------------------------------------------------------------------------------------------------------------
## 3. NOTES.md / decisions.jsonl checklist
- decisions.jsonl: one line per change batch, with round number, ids, label layers + tier, before/after metrics,
  kept true/false (also log reverted trials).
- NOTES.md (Chinese): result table (start / final / target), method per stage with script names, label layers used
  and trusted tier, round table (err_c / hole per round), VISUAL CHECKLIST (one line per item a-h), remaining hole
  regions (frame + pixel area + what it is), far-building instance table, final metrics + final ad raw
  output, SHAPE table (1.8 D), 未达标原因 if any target failed.


