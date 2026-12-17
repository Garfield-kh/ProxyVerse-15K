#!/usr/bin/env python
"""rule card 6c / 6f rewritten (far road continues the near plane, flat sidewalk planes + curb strip parallel to the
lane lines, no chasing LiDAR noise), new 6h trees (one trunk + one ell crown; palm / tree / shrub / conifer from the photos),
AD thresholds (g) ground quality and (t) trees (server: hd/ad_ground.py), checklist 7i. Backup run_ad_std4.py.bak_v21.
run_ad_std4.py = run_ad_std3.py + ONE added prompt block "VISUAL CHECKLIST" (rule 7,: + 7h smooth road; rule card 6c / 6f rewritten for flat road + AD item (f) flatness, right after the AD
rule card 6), distilled from the dual_v20 4-frame reviews (common defects); everything else (rule card, gate, labels, start,
tool server, blk budget) is unchanged. No agent review / fix round any more: the teacher does one pass, then a human reviews and the
user's notes go into a feedback round. Arm ad_std4: runs/ad_std4/<key>/, outputs v2far/std4/<key>/ (start = v2far/<key>/init_scene.json).
  python run_ad_std4.py --key K --host HOST --gpu N [--qstop 40] [--init init4]
  --init init4: start = init4/<key>/init_scene.json (+ poses.json), outputs v2far/std4_init4/<key>/, runs/ad_std4_init4/<key>/
  (start_of(); nothing else changes; default --init v2far = exactly the previous behaviour).
--- run_ad_std3 docstring ---
gold_seqrun_v20 v2far copy of step2/run_ad_std2.py (far-building fix, items a-c). Changes vs run_ad_std2.py ONLY:
  - start = v2far/<key>/init_scene.json (init3.py --install: init pipelines with the far-building branch);
  - newlabels / bridge = v2far/_staging/<key> (seqpack3.py: = seqpack2 + labels/objects_farbld_v2.json + points_static_sem.npz when present);
    ad_ref = v2far/_adref/<key> (adref3.py); tool server blk_srv_far.py (= blk_srv_seq.py with the v2far roots);
  - rule card: one CONF row + one visual-checklist item "building instances > 60 m from the camera path must be built as a facade or
    footprint, otherwise the reason in NOTES.md"; FORMAT.md = free_kit_ad2/FORMAT.md + a section on the two far-building layers;
    the label list names points_static_sem.npz / objects_farbld_v2.json when they are in newlabels/ (nothing else in the prompt changes);
  - outputs v2far/<key>/, runs in code_seqrun_v20/v2far/runs/ad_std_far/, quota csv v2far/_quota_log.csv, QUOTA_LOG.md row as before;
  - --qstop (default 40, as step2).
  python run_ad_std3.py --key K --host HOST --gpu N [--qstop 40]
STEP2 DOCSTRING: gold_seqrun_v20 step2 copy of run_ad_std.py for the 4 NEW seqrun driving scenes. Changes ONLY in plumbing (prompt / rule card / gate untouched):
  start = step2/<key>/init_scene.json (init2.py: teacher pipeline on the whole-seqrun package + multi-facade fix, conv_v03_old);
  newlabels / bridge = step2/_staging/<key> (seqpack2.py, identity bridge); ad_ref = step2/_adref/<key> (adref2.py);
  tool server blk_srv_seq.py (= blk_srv_strictad2 + PkgAdapter on the seqrun package + AD ref root step2/_adref);
  output step2/<key>/ (no <ds>/scenes level), runs in code_seqrun_v20/step2/runs/ad_std/; CPU_HOST host; quota stop 40 %;
  per-round scene snapshots work/rounds/ (run_init.Daemon copy), copied to step2/<key>/rounds/; QUOTA_LOG.md row.
  python run_ad_std2.py --key K --host HOST --gpu N
ORIGINAL: STANDARD driving-scene teacher run (go straight to 3 rounds, then check by hand). = strict_ad2 (strict gate + AD card v2, start = init)
+ AD card v3: rules f (seamless ground) and g (distant buildings), promoted from the strict_ad3 user-feedback round so new scenes get
them in round 1. Workflow: this run -> user reviews the row video -> run_strictad3.py-style feedback round on top of the delivery.
  python run_ad_std.py --key K --host HOST --gpu N      (outputs expert_v17_adstd/, runs/ad_std/)
ORIGINAL (run_strictad2.py): teacher arm "strict_ad2" = strict_ad + rule card v2: (b) dashed map lines scored per dash period (ad_check2.py) and the
new hard check (e) "new / enlarged large solid volumes must stand on the ground (or another body) and be supported by LiDAR"
(vol_check.py; floating 5.7 m grey hedge box in nuScenes 0916 strict_ad). Same init byte copies; + 4 new
driving scenes (waymo 30779 / 12866, nuscenes 0221 / 0103; start = their automatic init = expert_free/<key>/materials/
scene_auto.json, the init_v12.json of the page's "other scenes init"). Server blk_srv_strictad2.py, blk from free_kit_ad2,
AD reference expert_v17_strictAD2/_adref (prep_adref2.py).
  outputs: $P/blockout/gold/expert_v17_strictAD2/<ds>/scenes/<key>/; runs/strict_ad2/<key>/; quota log arm=strict_ad2.
  python run_strictad2.py --key K --host HOST --gpu N
ORIGINAL: teacher arm "strict_ad" = strict1 + the DRIVING-SCENE RULE CARD (AD) + the AD checks (`blk ad`) as HARD gates.
Identical to run_strict.py (same init byte copy, same label package, same old free-mode renderer / referee, same strict gate,
one session, 200 blk calls) except: the AD card in the prompt (after rule 5), ad_ref/ (prep_adref.py: structure-layer surfaces,
official-map lines / crosswalks, LiDAR ground points, photo-supported LiDAR pole clusters, all in scene coordinates) in the work
dir, blk from free_kit_ad (+ `blk ad`), tool server blk_srv_strictad.py, gate pass also needs AD all PASS.
  outputs: $P/blockout/gold/expert_v17_strictAD/<ds>/scenes/<key>/; runs/strict_ad/<key>/; quota log expert_v17/_quota_log.csv arm=strict_ad.
  python run_strictad.py --key K --host HOST --gpu N

ORIGINAL DOCSTRING (run_strict.py): teacher arm "strict1" = init + fit(Label), ONE pass, STRICT gate. Same free-mode infra as initA (run_init.py: agent exec in
the bubblewrap box, blk served by blk_srv_free.py via blk_srv_strict.py = + package adapters for dl3dv / spatialvid / oxspires).
Differences vs initA:
  - rule 4 replaced by the strict gate (err_c -25 % vs init on referee frames, hole <= max(0.005, init/3), >= 3 logged rounds,
    keep going until a round gains < 1 % AND the visual checklist is done; otherwise a "reason not met" section (heading as written in the prompt));
  - a label-confidence table (trust high tiers directly, low tiers are hints to check);
  - decisions.jsonl lines carry round + label_layers_used + confidence tier;
  - 8 datasets: 5 with the exact init file (byte copy), 3 (dl3dv / spatialvid / oxspires) with the teacher pipeline
    replay converted to the old format (conv_v03_old.py, init_scene.json already in the output dir; verify_conv.py checked it).
  outputs: $P/blockout/gold/expert_v17_strict1/<ds>/scenes/<key>/; runs/strict1/<key>/; quota log expert_v17/_quota_log.csv arm=strict1.
  python run_strict.py --key K --host HOST --gpu N
"""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
_V2DIR = Path(__file__).resolve().parent; sys.path.insert(1, str(_V2DIR.parent / "step2"))   # v2far first (srvconn), then step2 (run_init, quota)
import run_init as RI
from run_init import Daemon, direct_runner, ssh, qlog, now_local, TASK, STRUCT_IN, STRUCT_OUT, STRUCT_AIR, CPU_HOST, HERE, RUNS
from srvconn import SafeSrv, P

R19 = f"{P}/blockout/gold/expert_v17"; S2 = f"{P}/blockout/gold_seqrun_v20/v2far"; S1 = S2; ARM = "ad_std4"
RUNS = _V2DIR / "runs"; KIT = _V2DIR / "free_kit_far"
INIT4 = f"{P}/blockout/gold_seqrun_v20/init4"


def start_of(key, init="v2far"):
    """init4 option: (start scene, output dir, arm) for --init v2far (default, unchanged) | init4 (init4/build_init4.py: peer v01 in
    the checked clip half + v2far new init elsewhere; poses.json next to it). Only the start file / output dir / arm name differ."""
    if init == "init4":
        return f"{INIT4}/{key}/init_scene.json", f"{S2}/std4_init4/{key}", "ad_std4_init4"
    return f"{S2}/{key}/init_scene.json", f"{S2}/std4/{key}", "ad_std4"


def _rem(q0, q1):
    """rule: report remaining quota = 100 - used, as "remaining quota: start X% -> end Y%, used by this step Z" (Chinese wording as in the log line)"""
    try:
        return f"remaining quota: start {100 - float(q0):.1f}% -> end {100 - float(q1):.1f}%, used by this step {float(q1) - float(q0):.1f}"
    except Exception:
        return f"remaining quota: start {q0} -> end {q1}"


def qlog(row):
    """append one row to the cluster v2far/_quota_log.csv (same columns as step2)"""
    hdr = "time_local,event,scene,quota_before,quota_after,tokens_in,tokens_cached,tokens_out,tokens_reasoning,wall_s,blk_calls,thread,note"
    line = ",".join(str(row.get(k, "")) for k in hdr.split(","))
    ssh(f"f={S2}/_quota_log.csv; [ -f $f ] || echo '{hdr}' > $f; echo '{line}' >> $f")
INIT = dict(RI.INIT)
INIT.update({"scannetpp_09c1414f1b": "archive/results_v12/gt_quality_v3b/scannetpp_09c1414f1b/scene.json",
             "dronescapes_barsana_2580_121": "data/_unused/gt_blockout/dronescapes/barsana_2580_121/scene.json"})
for _k in ("waymo_30779396576054160_1880_000_1900_000", "waymo_12866817684252793621_480_000_500_000", "nuscenes_scene-0221", "nuscenes_scene-0103",
           "waymo_13186511704021307558_2000_000_2020_000", "nuscenes_scene-0553"):   # new scenes (onboard_prep.sh)
    INIT[_k] = f"blockout/gold/expert_free/{_k}/materials/scene_auto.json"     # automatic init (= expert_v17_tc_v17 init_v12.json, cmp)
NEW = ("dl3dv", "spatialvid", "oxspires")
Q_NOSTART = 40.0   # gold_seqrun_v20: stop and report at >= 40 % used (v2far: --qstop)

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
    o0 = ("scene_auto.json is the\nstart point: it is an EARLIER GOLD-STANDARD blockout of this scene (made by you, Astra, earlier, in free mode; its\n"
          "NOTES.md and code are in old_gold/), not an automatic one. Produce a better gold-standard version, in the way you\n"
          "think best, and write it to scene.json in this directory.")
    assert o0 in prompt
    prompt = prompt.replace(o0, "An automatic pipeline\nproduced scene_auto.json; it has the usual automatic defects. Produce a gold-standard version, in the way you\n"
                            "think best, and write it to scene.json in this directory.")
    o1 = "- scene_auto.json: the start point (the gold standard); scene.json is a copy of it for you to replace\n- old_gold/: NOTES.md and astra_code/ of the run that produced scene_auto.json\n"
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


def main():
    raise SystemExit("run_ad_std4.py: the direct pipeline of this module is not part of the release; "
                     "this module is used as a library by the DeepSeek driver (physai_pilot/code/r_v37/add605_v41/dsf_a6.py)")


if __name__ == "__main__":
    main()
