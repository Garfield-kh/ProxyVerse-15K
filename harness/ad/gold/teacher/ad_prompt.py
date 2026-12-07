"""Task text of the driving gold rounds (nuScenes / Waymo), assembled exactly as the production driver did:
round 1 (std) = std4_prompt(key, info, ad0, work, budget) (rule card, strict gate, AD card, visual checklist, far-building layers);
round 2 (fbfix) = the std text turned into a feedback round on the failing `blk ad` items / gate (task_fbfix).
The text pieces below are copied from the production driver; the teacher's name and dates are left out."""
import re
from pathlib import Path

# ---- from step2/run_init.py
TASK = """Build the GOLD-STANDARD blockout of one real scene ({key}, {kind}).

A blockout is a simplified 3-D model made of a few geometric primitives (see FORMAT.md). scene_auto.json is the
start point: it is an EARLIER GOLD-STANDARD blockout of this scene (made by you earlier, in free mode; its
NOTES.md and code are in old_gold/), not an automatic one. Produce a better gold-standard version, in the way you
think best, and write it to scene.json in this directory.

Materials in this directory:
- points.npz: sensor points in world coordinates (P, metres, z up){inst}
- cameras.json: intrinsics / camera-to-world poses of every frame of the video
- frames/: {nkf} key frames of the video (frame_XXXX.jpg = frame number XXXX)
- scene_auto.json: the start point (the earlier gold standard); scene.json is a copy of it for you to replace
- old_gold/: NOTES.md and teacher_code/ of the earlier run that produced scene_auto.json
- FORMAT.md: the scene format, the primitive shapes and how they are rendered, the metrics
- ./blk: renders / evaluates any scene.json of this scene (run ./blk without arguments for help; images can be
  looked at with your image viewer). It is the only renderer; it compares with held-out sensor depth.
Python 3 with numpy / scipy / opencv is available. No network.

Gold standard (acceptance criteria):
1. Structure complete: {struct}
2. Every object is a FEW MEANINGFUL primitives that say what it is: cabinets / counters / dressers one solid box;
   sinks / washbasins / bathtubs / drawers hollow (tray, or cup when round); tables a top slab plus legs; round
   things (bins, pots, round tables, columns, toilet bowls) cylinders / cups; shelves side boards plus shelf boards.
   No clouds of tiny boxes; meaningless fragments and duplicates removed.
3. Outdoors: signs / street lights / traffic lights are pole plus board, poles cylinders, trees stand on the ground,
   buildings are footprint extrusions, road surface without holes.
4. The depth error must not exceed the START value (= the earlier gold standard, scene_auto.json):
   `./blk metrics scene.json` err_c at most the start value and hole rate at most the start value (strict; lower is
   better; the start values are printed by blk metrics). Final scoring uses other held-out frames than blk metrics,
   so do not overfit the referee numbers.
5. Leave moving objects (kind dynamic / human, per-frame boxes) and the frames unchanged. scene.json must be valid
   per FORMAT.md.
{extra}
NEW LABEL LAYERS. You now also have new label layers for this scene, in newlabels/ (read newlabels/SOURCES.md
first: it says for every layer how it was made and how far it can be trusted; pseudo labels are not ground truth):
- GT boxes with box-check tiers A/B/C/U: newlabels/labels/objects_merged.json (box_src gt / fit, cls_src, tier,
  boxcheck recommended box);
- pose v2 people: newlabels/labels/<clip>/humans_pose_v2.json (tiers A/B/C/S_*);
- structure layer: newlabels/labels/structure.json (walls / floors / ceilings / doors / windows, or roads / sidewalks /
  curbs / facades / ground, with per-field provenance);
- depth + depth_conf: newlabels/labels/depth, depth_conf (conf 4 = sensor);
- instance / semantic: newlabels/labels/inst, seg (+ inst_conf);
- points: newlabels/points.npz (and points_pseudo.npz if present);
- all frames: newlabels/frames_all/ (32 key frames in newlabels/frames/), package cameras newlabels/cameras.json.
The package uses its OWN frame numbers and, for some datasets, its own world frame: bridge/FRAME_MAP.json maps a
scene frame (blk, cameras.json, frames/) to the package frame; bridge/LABELS_TO_SCENE.json gives the 4x4 transform
package world -> scene world (identity for most scenes; for nuScenes a rigid fit with stated residuals).
Use them wherever they make the blockout better.

Record every change in decisions.jsonl (one JSON object per line; one line per change, or per batch of changes you
measured together):
  {{"objects": [ids], "change": "what you changed", "why": "...", "label_layers_used": [...],
   "metrics_before": {{"err_c": x, "hole": x}}, "metrics_after": {{"err_c": x, "hole": x}}, "kept": true|false}}
label_layers_used is a list from: gt_boxes, boxcheck_tiers, pose_v2, structure, depth/depth_conf, inst/seg, points,
photo_only (photo_only = decided from the photos / renders alone, no new label layer). metrics_before / after are
`./blk metrics` referee numbers around that change. Also record changes you tried and reverted (kept false).
Budget: at most {budget} blk calls.

When you are done, write NOTES.md (in Chinese) explaining clearly how you did it: your strategy, the code /
fitting methods you used, what you changed and why, which new label layers helped and which did not, what you
could not fix, and the final blk metrics."""
STRUCT_IN = ("floor, every wall and the ceiling are continuous panels without gaps (doors / windows may stay open).")
STRUCT_OUT = ("the road / sidewalk / ground surface has no holes where the sensor sees ground.")
STRUCT_AIR = ("the terrain surface has no holes; roads cover the visible roads (road IoU against the semantic map is "
              "also reported by blk metrics), no more.")
# ---- from v2far/run_ad_std4.py
NEW = ("dl3dv", "spatialvid", "oxspires")
GATE = """4. STRICT ACCEPTANCE GATE (referee frames, `./blk metrics scene.json`; the start = scene_auto.json):
   a. err_c must drop by at least 25 % vs the start: start {e0:.4f} -> target <= {et:.4f}.
   b. hole <= {ht:.4f} (= the larger of 0.005 and one third of the start hole {h0:.4f}). In NOTES.md list every hole region
      that remains, with what it is.
   c. Work in ROUNDS. One round = `./blk view` on several frames (spread over the video) -> fix the biggest visible problem
      -> `./blk metrics`. Do at least 3 full rounds and log them in decisions.jsonl (field "round"). Passing the gate early
      is not the end: keep improving until a round gives less than 1 % relative err_c gain AND the visual checklist below
      is done.
   d. Visual checklist: structure continuous without holes; buildings as footprint extrusions; every building instance
      more than 60 m from the camera path built as a facade or footprint (otherwise named in NOTES.md with the reason); trees as ONE trunk + ONE
      ellipsoid crown (shape "ell"; "cone" only for a conifer the photos show conical; never stacked cylinder / box crowns),
      trunk on the ground, crown on the trunk top (rule 6h); poles as cylinders; signs as pole + board; crosswalk stripes; indoor furniture built from
      meaningful parts; no fragment clouds.
   e. If (a) or (b) truly cannot be reached, deliver anyway and add a section "未达标原因" to NOTES.md that names the
      specific regions responsible (e.g. mirror reflections, glass, sky, far background beyond sensor range) with the
      frames where they show.
   Final scoring uses other held-out frames than blk metrics, so build real geometry, do not overfit the referee numbers."""
CONF = """HOW FAR EACH LABEL LAYER CAN BE TRUSTED (from newlabels/SOURCES.md; use the high tiers directly and decisively, use
the low tiers as hints that you confirm against the photos / points before building on them):
| layer | tier | use it as |
|---|---|---|
| GT boxes (box_src gt = dataset annotation) | annotation | trust: place / size objects from them directly |
| boxcheck tiers (box_src fit) | A / B | trust the visible extent |
|  | C | suspicious: use only where points support it |
|  | U | unverified: a hint, confirm with photo / points |
| LiDAR semantic points (points.npz lidar_seg, where present) | sensor | trust the geometry; semantics mostly reliable |
| structure layer (structure.json) | semi-GT | observed facades / ground / walls: use directly; may have seams, extend only where photos show it |
| depth + depth_conf | conf 4 / 3 | usable geometry (4 = sensor-verified, 3 = pseudo ~1-4 % error) |
|  | conf 0-2 | ignore |
| inst / seg (+ inst_conf) | pseudo | a hint for what / where, not geometry |
| pose_v2 people | A / B | usable |
|  | C / S_* | do not use |
| building instances > 60 m from the camera path (objects_merged / objects_farbld_v2, inst / seg, depth conf 3) | far | MUST be built as a facade or footprint (category building); any one not built: name it in NOTES.md with the reason |
"""
DEC = """Record every change in decisions.jsonl (one JSON object per line; one line per change, or per batch measured together):
  {{"round": n, "objects": [ids], "change": "what you changed", "why": "...",
   "label_layers_used": [...], "confidence_tier": {{"<layer>": "<tier relied on, e.g. annotation / A / B / C / U / conf4 / conf3 / pseudo / sensor / semi-GT>"}},
   "metrics_before": {{"err_c": x, "hole": x}}, "metrics_after": {{"err_c": x, "hole": x}}, "kept": true|false}}
label_layers_used is a list from: gt_boxes, boxcheck_tiers, pose_v2, structure, depth/depth_conf, inst/seg, points,
photo_only (photo_only = decided from the photos / renders alone, no new label layer); confidence_tier gives, for each
layer used, the tier you relied on. metrics_before / after are `./blk metrics` referee numbers around that change. Also
record changes you tried and reverted (kept false).
Budget: at most {budget} blk calls."""
def notes_new(ds):
    if ds == "oxspires":
        return ("NOTE (Oxford Spires): metric scene (m). The start was produced by an automatic pipeline in a newer format and "
                "converted to this format: facades / walls are stacks of thin vertical box strips, ground surfaces are triangle "
                "poly tiles. blk metrics compare with the dataset's TLS laser map rendered into each camera (ground-truth geometry; "
                "nothing beyond the scanned map has depth).\n")
    return (f"NOTE ({'DL3DV' if ds == 'dl3dv' else 'SpatialVID'}): NO metric depth sensor. World units are the dataset's own SfM units "
            "(relative scale, 1 unit is not 1 m; scale_ref in scene_auto.json = median camera depth of conf-3 pixels), so judge "
            "sizes relative to the scene, not in metres. points.npz and blk metrics use PSEUDO depth (3-model median, conf 3 pixels), "
            "not ground truth: where it clearly contradicts the photos, trust the photos and say so. The start was produced by an "
            "automatic pipeline in a newer format and converted to this format: walls / facades are stacks of thin vertical box "
            "strips, ground / floor surfaces are triangle poly tiles.\n")
AD_CARD = """6. DRIVING-SCENE RULE CARD (HARD, next to rule 4). Depth error barely sees paint, curbs, gentle terrain errors and thin
   poles, so do not trade them for err_c / hole. `./blk ad scene.json` checks them (PASS/FAIL per item + a top-view image);
   `./blk metrics` prints the same as one "AD:" line. Reference in ad_ref/ (scene coordinates, metres; from the label package's
   structure layer + the dataset's official map + LiDAR): adref.json = surfaces (road / sidewalk polygons), curbs, map_lines,
   map_crosswalks, {lanepts}pole_clusters (supported = LiDAR pole cluster confirmed in the photos), camera_path_xy;
   ground.npz = LiDAR ground points G ({gsrc}).
   a. Lane lines and crosswalks follow the official map. Each painted line = thin flat poly strips along its map polyline
      (category "marking", ~0.15 m wide, 1-2 cm above the road top, dashed where the photo shows dashes); each crosswalk =
      stripes inside its map polygon (category "crosswalk"). Confirm paint type and position in the photos. Paint the map
      does not carry (stop lines, arrows, parking stalls) only where a photo shows it, logged with the frame. Delete markings
      that match neither map nor photo.
   b. Road, sidewalk and curb are separate entities: separate poly slabs, categories road / sidewalk (/ curb), following the
      reference polygons. Where LiDAR shows a curb step, the sidewalk sits higher than the road by that step. Never merge road
      and sidewalk into one slab, never cover a sidewalk with a road slab to close holes.
   c. Ground shape -- three kinds of ground, each built differently.
      CARRIAGEWAY (road): large planar patches or gently varying surfaces, each patch at least a few tens of metres,
      adjacent patches sharing edges; heights from a robust fit of the MEASURED LiDAR ground on the road near the camera
      path. Split a patch only where the slope really changes (photos AND LiDAR show a grade change, crown or shoulder).
      Within any 5 m the height stays within 3 cm of the local plane and the normal changes by <= 2 deg -- the LiDAR ground
      is noisy at the cm level, so never let individual vertices follow it.
      FAR ROAD: where the road has no reliable LiDAR ground (beyond ~30 m from the camera path, or where the LiDAR
      "ground" there is an overpass deck, a footbridge, a bus / truck roof, a canopy or a wall -- i.e. it sits more than
      ~1 m above the plane of the nearby road), CONTINUE the near road plane (or its gentle slope) outward; never lift or
      drop a road patch to meet such points. A far road may differ from the extrapolated near plane by more than
      max(1 m, 3 % of the distance) only where the photos clearly show a ramp or hill; log it with the frames.
      SIDEWALK: flat, large pieces too -- one plane (or a few large planes) per sidewalk run between two crossings /
      driveways, outline from the reference polygon (structure layer) or the photos, edges straight or smoothly curved and
      running PARALLEL to the lane lines / road edge beside them, NO staircase outline, NO small tiles. Height = robust median
      of the LiDAR sidewalk ground of that run (a gentle slope along the road is fine), and the sidewalk sits higher than the
      adjacent road edge by ONE curb step measured from LiDAR (typically 0.10-0.20 m; flush only where the photos show a
      ramp / flush kerb). Within any 2 m the sidewalk stays within 3 cm of its plane: never let vertices follow the LiDAR
      noise, planters, grass edges or parked cars.
      CURB: a separate narrow strip entity (category curb, ~0.15-0.30 m wide) along the road edge, its edges straight or
      smoothly curved following the road direction (parallel to the lane lines, no staircase), top = sidewalk top, side
      face = the step.
      NATURAL TERRAIN (grass, soil, embankment): coarse triangles fitted to the LiDAR ground; may follow real slopes.
      No one plane for the whole scene where the ground really slopes.
   d. Poles, street lamps, signs and traffic lights are ADD-ONLY relative to the start: keep every one of scene_auto.json.
      Remove one only with BOTH photo and LiDAR evidence that it is not there, logged in decisions.jsonl as change
      "removed_pole" with the frame(s) and the LiDAR check. Add every supported pole cluster that has no entity yet (blk ad
      lists them) with the right template (pole / street lamp / sign / traffic light), standing on the ground.
   e. Large volumes need ground contact and sensor evidence. Every solid box / extrusion you ADD or ENLARGE (>= 10 m^3:
      buildings, walls, hedges, shrub beds, shelters, kiosks, ...) must stand on the LiDAR ground (or sit on another body you
      built) and must be where the LiDAR actually stops. Low vegetation (hedge / shrub bed) is only as tall as its foliage
      reaches down to the ground in the photos and points: never a tall solid box in front of tree crowns, trunks or sky.
      Open structures (bus shelters, covered walkways, open ground floors) are roof + posts, never a solid block over the
      space people stand in. Tree crowns belong to tree entities, not to hedge boxes. `blk ad` item (e) lists every new /
      enlarged volume that floats or that the laser sees through, with the reason; fix or remove it.
   f. Ground is ONE continuous surface. Order: road (c) -> curb strip along the road edge -> sidewalk planes (c) ->
      terrain. Build each category's outline from the reference polygons, union and close narrow slits, then simplify
      the outline (straight / smooth edges, a vertex every few metres, no raster staircase) and cut them against each
      other (sidewalk, then road, then other ground) so nothing overlaps. Shared edges have the same height except the
      single curb step between road and sidewalk. No gaps, no steps between tiles of the same sidewalk run, no
      overlapping or z-fighting slabs, no thin dark slivers; paint sits on top of the road it crosses, as thin as possible.
      Check the ground in renders across the whole clip, NEAR AND FAR: no dark crack lines, no torn far patches, no far
      road that bends up or down toward a bridge, roof or the image edge.
   g. Distant buildings. Wherever the photos show buildings (down the street, behind the near blocks, across the
      intersection), build them as simple footprint extrusions (category building), also beyond LiDAR range: use LiDAR
      where it reaches and photo evidence (rooflines, vanishing direction, road / map layout) beyond it; log them with
      provenance inferred. Sky in the render where the photo shows a building is a defect even if it costs no depth score.
   h. Trees. One tree = ONE object (category tree / palm tree / shrub): one trunk = a vertical "cyl" part (axis 2;
      diameter and height from the LiDAR trunk points) + exactly ONE crown part of shape "ell" (ellipsoid). Shape "cone" only
      for a conifer whose crown the photos show as conical (log the frames). Never stack cylinders or boxes to build a crown,
      never split one crown into several objects, never put several trunks in one object; a canopy that spans several trunks
      is split at the trunks (one tree per trunk). Class from the photos: palm (slender bare trunk, leaf cluster only at the
      top) = tall thin trunk + small crown on top; broadleaf tree = trunk + ellipsoid crown; shrub (no visible trunk,
      foliage down to the ground) = one low ellipsoid standing on the ground, no trunk; not sure from the photos ->
      vegetation (no guessing, no default class). Write each tree's class and the frames it is based on in NOTES.md.
      Size from the LiDAR crown points (width, base, top); the photo outline only where the LiDAR is cut off (log
      "inferred"); never enlarge a crown beyond the LiDAR / photo extent to win err_c or hole. Crown axis vertical, no
      rotation or offset unless the photos show a lopsided or elongated crown (no default orientation such as "along the
      road"). Trunk foot on the ground (<= 0.3 m), crown base on or around the trunk top (gap <= 0.3 m), the trunk inside the
      crown outline seen from above; trunks never on the driving lanes (crowns may overhang the road as the photos show).
   Dashed map lines (BROKEN types) are scored per dash period (one 12.2 m period should hold ~3 m of paint): paint the
   dashes where the photo shows them; gaps do not count against you, and a dashed line painted solid is wrong.
   Thresholds for this scene (ALL must PASS; start value in brackets):
   (a) road IoU >= {road_iou} [{s_road}], sidewalk IoU >= {sidewalk_iou} [{s_side}]  (top view vs reference polygons)
   (b) map-line coverage >= {line_cov} [{s_line}], map-crosswalk coverage >= {cw_cov} [{s_cw}], marking mean distance <= {mark_dist} m [{s_dist}]
   (c) ground |dz| per 5 m area: p50 <= {gnd_p50} m [{s_p50}], p90 <= {gnd_p90} m [{s_p90}], sidewalk-area median <= {gnd_side} m [{s_gside}]
       -- measured against cell MEDIANS; the sidewalk-area median is a height check, not a licence to follow the LiDAR noise:
       a flat sidewalk plane at the right height passes
   (d) pole / lamp / sign / light entities >= {need} (= max(start {n0}, supported clusters {nc})) [{s_np}], supported-cluster coverage >= {pole_cov} [{s_pc}]
   (e) new / enlarged solid volumes >= 10 m^3: none floating (bottom more than 0.30 m above the median LiDAR ground under it
       over > 50 % of its footprint, unless it sits on another body), none the LiDAR sees through (> 55 % of the laser rays
       that reach it pass through it), none visible in the camera without any LiDAR return
   (f) carriageway flatness (road within 30 m of the camera path, 0.5 m grid): area whose height is more than 3 cm off the
       local 5 m plane <= 5 %, and where the LiDAR ground shows no slope change, share of 5 m steps whose normal turns
       more than 2 deg <= 5 % [start: {s_flat}]
   (g) ground quality, all distances: far road (> 30 m) deviating from the extrapolated near-road plane by more than
       max(1 m, 3 % of the distance) without LiDAR support <= 100 m^2; sidewalk area more than 3 cm off its 2 m plane <= 5 %
       and 10 m tiles failing that <= 2; sidewalk / curb outline raggedness <= 1.05 [start: {s_g}]. Parts without a reference
       (no official map lines / road polygons; no sidewalk reference) are N/A, not FAIL; then the sidewalk parts of (a) and (c)
       are N/A too
   (t) trees (rule h): no object with several trunks or several crown parts, no cylinder / box crown, no trunk foot more than
       0.3 m off the ground, no crown base more than 0.3 m above its trunk top, no trunk outside its crown outline, no trunkless
       crown more than 0.5 m above the ground, no trunk without a crown [start: {s_t}]
   An AD item that truly cannot pass goes into "未达标原因" with the regions and frames responsible."""
CHECKLIST = """7. VISUAL CHECKLIST (HARD; the defects most often found when your earlier blockouts were reviewed frame by frame).
   Before you deliver, go through the clip with `./blk view` (start, middle, end and every frame where the scene changes) and fix
   every item below; in NOTES.md add a section "VISUAL CHECKLIST" with one line per item: what you checked, on which frames,
   what you fixed (or why it does not apply here).
   a. Distant buildings: every building the photos show further away (down the street, behind the near blocks, across the
      intersection) is built, including tall buildings on the skyline: their full height up to the roofline seen in the photo,
      not cut off at the LiDAR range. Sky in the render where the photo shows a building is a defect.
   b. No phantom buildings: delete or move any building / facade / wall where the photo shows sky, trees or open space
      (check every building against at least two frames that see it).
   c. Right category for every structure: canopies, eaves, awnings and roof overhangs are thin horizontal or sloped building
      parts (category building / canopy), never green vegetation slabs or hedges; walls are walls, not buildings, and vice versa.
   d. Small buildings: bus shelters, kiosks, booths, small sheds and similar small structures the photos show are built
      (open structures as roof + posts, see 6e).
   e. Nothing stands in the carriageway: no tree, pole, hedge or other solid object on the driving lanes unless the photo shows
      it there (traffic islands / medians are sidewalk or terrain, not road).
   f. No terrain on the road: terrain / ground / grass tiles never cover the road or the sidewalk; the road surface is the top
      surface wherever the map and photos show road.
   g. No fragments: no object whose envelope is thinner than 5 cm or smaller than 1 L, including small plates whose thickness
      sits right at that limit; a base, foot or plate belongs to its parent entity (absorbed by the parent's template) or is removed.
   h. Smooth road: look at the near road and its lane lines in several frames: the road surface is smooth (one plane or a few
      large patches, rule 6c), no bumps, dips or waves, and lane lines / crosswalks run straight and flat on it, never wavy or
      twisted. `./blk ad` item (f) must PASS.
   i. Trees and ground edges (rules 6c, 6h): every tree is one trunk + one ellipsoid crown standing on the ground (palms:
      tall thin trunk + small top crown; shrubs: one low ellipsoid on the ground), crowns green over their trunks, no
      stacked crown layers; sidewalk and curb edges run straight / smoothly curved parallel to the lane lines, no staircase
      outlines, no sidewalk following LiDAR bumps. `./blk ad` items (g) and (t) must PASS (or be N/A)."""
def ad_card(ad0, ds):
    f = lambda x: "n/a" if x is None else f"{x:.2f}"
    th = ad0["th"]
    return AD_CARD.format(lanepts="lidar_lane_marker_pts (Waymo LiDAR lane-marker paint), " if ds == "waymo" else "",
                          gsrc=("Waymo LiDAR semantic ground: curb / road / lane marker / other ground / walkable / sidewalk" if ds == "waymo" else
                                "geometric ground proxy of points.npz, checked inside the map surfaces only"),
                          road_iou=th["road_iou"], sidewalk_iou=th["sidewalk_iou"], line_cov=th["line_cov"], cw_cov=th["cw_cov"] if ad0["cw_cov"] is not None else "n/a (no map crosswalk here)",
                          mark_dist=th["mark_dist"], gnd_p50=th["gnd_p50"], gnd_p90=th["gnd_p90"], gnd_side=th["gnd_side"], pole_cov=th["pole_cov"],
                          s_road=f(ad0["road_iou"]), s_side=f(ad0["sidewalk_iou"]), s_line=f(ad0["line_cov"]), s_cw=f(ad0["cw_cov"]), s_dist=f(ad0["mark_dist"]),
                          s_p50=f"{ad0['gnd_p50']:.3f}", s_p90=f"{ad0['gnd_p90']:.3f}", s_gside=f(ad0["gnd_side"]), need=ad0["poles_need"], n0=ad0["n_init_poles"],
                          nc=ad0["n_clusters"], s_np=ad0["n_poles"], s_pc=f(ad0["pole_cov"]),
                          s_flat=(f"{ad0['flat_bump_frac'] * 100:.1f} % / {(ad0.get('flat_nrm_frac') or 0) * 100:.1f} %" if ad0.get("flat_bump_frac") is not None else "n/a"),
                          s_g=ad0.get("gq_status", "n/a"),
                          s_t=("n/a" if not ad0.get("tree") else ("PASS" if ad0["tree"].get("pass_") else "FAIL " + ", ".join(
                              f"{k} {v}" for k, v in (ad0["tree"].get("counts") or {}).items() if v))))
def build_prompt(key, info, nkf, budget):
    ds = key.split("_")[0]; new = ds in NEW; g0 = info["referee"]
    air = ds == "dronescapes"
    prompt = TASK.format(key=key, kind="aerial drone video" if air else ("outdoor street" if info["outdoor"] else "indoor room"),
                         inst=", instance (per-point instance id; cameras.json instance_to_object maps it to scene objects)" if ds == "scannetpp" else "",
                         nkf=nkf,
                         struct=STRUCT_AIR if air else (STRUCT_OUT if info["outdoor"] else STRUCT_IN), budget=budget,
                         extra=(notes_new(ds) if new else
                                "NOTE: aerial scene without laser: points.npz and blk metrics use the dataset's SfM depth.\n" if air else ""))
    # opening = automatic start (as initA)
    o0 = ("scene_auto.json is the\nstart point: it is an EARLIER GOLD-STANDARD blockout of this scene (made by you earlier, in free mode; its\n"
          "NOTES.md and code are in old_gold/), not an automatic one. Produce a better gold-standard version, in the way you\n"
          "think best, and write it to scene.json in this directory.")
    assert o0 in prompt
    prompt = prompt.replace(o0, "An automatic pipeline\nproduced scene_auto.json; it has the usual automatic defects. Produce a gold-standard version, in the way you\n"
                            "think best, and write it to scene.json in this directory.")
    o1 = "- scene_auto.json: the start point (the earlier gold standard); scene.json is a copy of it for you to replace\n- old_gold/: NOTES.md and teacher_code/ of the earlier run that produced scene_auto.json\n"
    assert o1 in prompt
    prompt = prompt.replace(o1, "- scene_auto.json: the automatic blockout (start point); scene.json is a copy of it for you to replace\n")
    # rule 4 -> strict gate
    i4 = prompt.index("4. The depth error must not exceed"); i5 = prompt.index("5. Leave moving objects")
    e0, h0 = float(g0["err_c"]), float(g0["hole"]); et, ht = 0.75 * e0, max(0.005, h0 / 3)
    prompt = prompt[:i4] + GATE.format(e0=e0, et=et, h0=h0, ht=ht) + "\n" + prompt[i5:]
    # confidence table after the label paragraph; new decisions format
    iu = prompt.index("Use them wherever they make the blockout better.") + len("Use them wherever they make the blockout better.")
    prompt = prompt[:iu] + "\n\n" + CONF + prompt[iu:]
    i0 = prompt.index("Record every change in decisions.jsonl"); i1 = prompt.index("When you are done, write NOTES.md")
    prompt = prompt[:i0] + DEC.format(budget=budget) + "\n\n" + prompt[i1:]
    prompt = prompt.replace("what you\ncould not fix, and the final blk metrics.",
                            "what you\ncould not fix, the remaining hole regions, the final blk metrics against the gate targets, and (if a target "
                            "was missed) the section \"未达标原因\".")
    if new:
        prompt = prompt.replace("(identity for most scenes; for nuScenes a rigid fit with stated residuals)", "(identity here)")
    assert "old_gold" not in prompt and "earlier gold standard" not in prompt and "must not exceed the START" not in prompt and "未达标原因" in prompt
    return prompt, (e0, h0, et, ht)
# ---- from dual/run_b50.py
FB_GATE = """4. ACCEPTANCE GATE (referee frames, `./blk metrics scene.json`; the start = scene_auto.json = your previous version):
   a. Not worse than the start: err_c <= {e0:.4f} and hole <= {h0:.4f}. Fixing the USER FEEDBACK items visibly comes first;
      if a correct fix costs a little err_c elsewhere, win it back, do not skip the fix.
   b. Every `./blk ad` item that PASSES at the start must still PASS; items that fail may only improve. Start: {adline}
   c. Work in ROUNDS: `./blk view` on several frames spread over the video (include the frames named in the feedback) -> fix
      -> `./blk metrics` + `./blk ad`. At least 3 rounds, logged in decisions.jsonl (field "round").
   d. In NOTES.md, answer each USER FEEDBACK item: what was wrong, what you changed, which frames show it fixed; or why it
      cannot be fixed, under "未达标原因".
   Final scoring uses other held-out frames than blk metrics, so build real geometry, do not overfit the referee numbers."""
FIX_SCOPE = {"a": "the road / sidewalk / curb slab outlines (follow the reference polygons in ad_ref/adref.json)",
             "b": "the paint only (category marking / crosswalk: lane lines along the map polylines, crosswalk stripes inside the map polygons, "
                  "dashed where the photo shows dashes), seated flat on the existing road",
             "c": "the ground heights (road / sidewalk / curb / terrain) where they are off the measured LiDAR ground; the carriageway keeps "
                  "large flat patches at LiDAR-measured heights (rule 6c), sidewalks / curbs / terrain follow the LiDAR ground; paint re-seated on top",
             "d": "add the missing pole / street lamp / sign / traffic light entities (blk ad lists the unsupported clusters), standing on the ground",
             "e": "the listed new / enlarged volumes that float or that the laser sees through (fix their bottom / extent, or remove them)",
             "f": "the carriageway surface (large flat patches at LiDAR-measured heights, rule 6c), paint re-seated on top",
             "g": "the far road / sidewalk / curb surfaces and outlines (rule 6c: far road continuing the near-road plane where LiDAR is missing, "
                  "flat sidewalk planes at the LiDAR height, straight or smoothly curved sidewalk / curb edges parallel to the lane lines), paint re-seated on top",
             "t": "the trees only (rule 6h: each tree one trunk + one ellipsoid / cone crown, standing on the ground, crown on the trunk top)",
             "reg": "the objects named under each failing regression check (fix the defect each check names; nothing else)",
             "gate": "geometry where the referee depth error is largest (use ./blk view error maps on several frames: missing or misplaced buildings, "
                     "facades, vegetation, vehicles, ground heights), to bring err_c / hole down to the strict target below"}
FB_FIX = """7. USER FEEDBACK (HIGHEST PRIORITY; the user reviewed your previous version and its `./blk ad` report):
   Your previous version FAILS these checks (`./blk ad` items / the gate; numbers = the final check of your previous run):
{items}
   Make exactly these PASS. What may change in this round: {scope}.
   Everything else stays as it is (buildings, facades, vegetation, poles, vehicles, people, and every ground / paint part these
   items do not need); only move an object vertically if it would otherwise float above or sink into a changed ground, and log
   that. All other AD items (start: {adline}) must stay PASS, and the gate in rule 4 holds."""
def std4_prompt(key, info, ad0, work, budget):
    """identical assembly to run_ad_std4.main (std3 build_prompt + AD card + checklist + far layers)"""
    prompt, gt = build_prompt(key, info, len(list((work / "frames").glob("*.jpg"))), budget)
    prompt = prompt.replace("(identity for most scenes; for nuScenes a rigid fit with stated residuals)", "(identity here)")
    i_ = prompt.index("NEW LABEL LAYERS.")
    prompt = prompt[:i_] + ad_card(ad0, key.split("_")[0]) + "\n\n" + prompt[i_:]
    prompt = prompt.replace("the final blk metrics against the gate targets,", "the final blk metrics against the gate targets, the final `./blk ad` output,")
    prompt = prompt.replace("inst/seg, points,\nphoto_only (photo_only", "inst/seg, points, ad_ref,\nphoto_only (photo_only")
    i_ = prompt.index("NEW LABEL LAYERS.")
    prompt = prompt[:i_] + CHECKLIST + "\n\n" + prompt[i_:]
    assert "f. Ground is ONE continuous surface" in prompt and "g. Distant buildings" in prompt and "(f) carriageway flatness" in prompt
    _l0 = "- points: newlabels/points.npz (and points_pseudo.npz if present);"
    _far = [x for x, f in (("newlabels/points_static_sem.npz (static points with semantic class)", work / "newlabels" / "points_static_sem.npz"),
                          ("newlabels/labels/objects_farbld_v2.json (far building boxes + facades)", work / "newlabels" / "labels" / "objects_farbld_v2.json")) if f.exists()]
    if _far:
        assert prompt.count(_l0) == 1
        prompt = prompt.replace(_l0, _l0 + "\n- far-building layers: " + "; ".join(_far) + " (fields in FORMAT.md);")
    assert "more than 60 m from the camera path built as a facade or footprint" in prompt
    _a = "is noisy at the cm level, so never let individual vertices follow it."
    assert prompt.count(_a) == 1
    prompt = prompt.replace(_a, _a + "\n      The narrow shoulder outside the white edge line belongs to the carriageway: category road, part of the road\n"
                            "      patches (not sidewalk, not terrain).")
    return prompt, gt


def task_fbfix(key, info, ad0, work, budget, items, ad_lines):
    """feedback round on the failing items of round 1 (production run_b50 --mode fbfix)."""
    prompt, (e0, h0, et, ht) = std4_prompt(key, info, ad0, work, budget)
    o = ("An automatic pipeline\nproduced scene_auto.json; it has the usual automatic defects. Produce a gold-standard version, in the way you\n"
         "think best, and write it to scene.json in this directory.")
    assert o in prompt
    prompt = prompt.replace(o, "scene_auto.json is\nYOUR OWN PREVIOUS VERSION of this scene (made by you, under the same rule card; its NOTES.md and\n"
                            "decisions.jsonl are in prev/). It already passed most checks; the user then reviewed the rendered video and found\n"
                            "the problem listed under USER FEEDBACK below. Improve it, in the way you think best, and write it to scene.json.")
    prompt = prompt.replace("- scene_auto.json: the automatic blockout (start point)", "- scene_auto.json: your previous version (start point)")
    i4 = prompt.index("4. STRICT ACCEPTANCE GATE"); i5 = prompt.index("5. Leave moving objects")
    adline = " ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in ad0["pass"].items())
    prompt = prompt[:i4] + FB_GATE.format(e0=e0, h0=h0, adline=adline) + "\n" + prompt[i5:]
    i7 = prompt.index("7. VISUAL CHECKLIST"); i8 = prompt.index("NEW LABEL LAYERS.")
    fbt = FB_FIX.format(items="\n".join(f"     {ad_lines.get(x, 'AD (' + x + ')')}" for x in items),
                        scope="; ".join(f"for ({x}) {FIX_SCOPE[x]}" for x in items),
                        adline=" ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in ad0["pass"].items() if k not in items) or "none")
    prompt = prompt[:i7] + fbt + "\n\n" + prompt[i8:]
    assert "USER FEEDBACK" in prompt and "STRICT ACCEPTANCE GATE" not in prompt and "VISUAL CHECKLIST" not in prompt
    return prompt, (e0, h0, e0, h0)

