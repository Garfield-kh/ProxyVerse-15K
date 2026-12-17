"""TASK.md for an teacher v0.2 run: goal + acceptance per BLOCKOUT_SPEC_v0.2 (no method prescribed)."""

KIND = {"physai": "outdoor street (car-mounted camera)", "waymo": "outdoor street (car-mounted camera)", "nuscenes": "outdoor street / parking (car-mounted camera)",
        "ca1m": "indoor home (handheld iPad)", "scannetpp": "indoor room (handheld iPhone)",
        "dronescapes": "aerial drone video", "oxspires": "outdoor campus / historic buildings (handheld rig)",
        "dl3dv": "video of a real scene (indoor or outdoor; relative scale)", "spatialvid": "web video of a real scene (relative scale)"}

TASK = """Build the GOLD-STANDARD blockout of one real scene ({key}, {kind}) under the project's blockout standard v0.2.

A blockout is a simplified, parametric 3-D model of the scene: as little geometry as possible that still explains
the scene's silhouettes, occlusions, support, free space / passage and motion, while keeping apart what was observed
and what was completed. Surface detail may be simplified; space that must stay empty (under tables and chairs, inside
basins, between shelf boards, door openings, under roofs) may not. Write it to scene.json in this directory, in the
way you think best.

Materials (read SOURCES.md first — most labels are PSEUDO labels, not ground truth):
- frames_all/: all {nf} frames (global index; cameras.json maps them to clips); frames/: {nkey} key frames
- cameras.json: K / c2w of every frame; held-out frame lists
- sensor_depth/, {points}: {sensor}
- labels/: structure layer (structure.json), all label objects (objects_merged.json, per-clip raw JSON incl. box
  checks and human poses), dense depth + confidence, instance / semantic maps
- scene_init.json: a mechanical conversion of the labels into v0.2 (scene.json starts as a copy). It is not gold:
  rebuild, merge, degrade or remove anything (with a reason).
- FORMAT.md (the v0.2 scene.json format, templates, hard checks), templates.json, classes.json, class_mapping.json
- ./blk: renders / evaluates / checks any scene.json of this scene (run ./blk without arguments). It is the only
  renderer; `blk check` is the v0.2 validator; `blk metrics` compares with held-out sensor depth{pseudo_note}.
Python 3 with numpy / scipy / opencv is available. No network.

Gold standard (acceptance criteria):
1. `./blk check scene.json` reports 0 hard failures (format, classes-0.2, registered templates with named parts,
   per-parameter provenance with the six source kinds, glass two attributes, box-only people as static mannequins,
   no grid tiles as entities, assembly check: no structural filling of reserved empty space, no camera inside a solid,
   standing objects on their support).
2. One entity per real instance, stable ids; every entity has class, template (and variant), and its geometry says
   what it is (spec §4: table = top + legs / pedestal / panels as observed; open shelves keep their cells; basins stay
   hollow; vehicles body + cabin + wheels or a box when far; trees trunk + crown, or a vegetation mass when single
   trees cannot be separated — never invent tree counts; buildings footprint extrusion or observed facade with
   extent.scope and prior depth marked; shared-pole street furniture as an assembly).
3. Structure: {struct}
4. Evidence: provenance says per parameter what it rests on; pseudo labels are never `annotation`; low-tier labels
   used only after checking them against photos / points; unobserved parts are `prior` / `inferred` with
   extent.scope partial; do not invent intervals or confidences; no-points does not mean empty (glass, no return).
5. Moving objects and people: keep the label tracks (per-frame, labelpack time t, no interpolation added); box-only
   people = person_mannequin (body_pose unknown, synthetic_glyph true); riders with rider_of.
6. Depth: the blockout should agree with the held-out sensor depth (`blk metrics`: err_c, AbsRel, hole; lower is
   better) — but numbers never replace an explanation: do not raise / enlarge entities without independent evidence to
   fill holes, accept small documented regressions, judge removal + replacement as one group. Final scoring uses other
   held-out frames than blk metrics.
{extra}Budget: at most {budget} blk calls.

When you are done, write NOTES.md (in Chinese) explaining clearly how you did it: your strategy, the code / fitting
methods you used, how you used and verified each label layer (what you trusted, corrected or rejected, and why), what
you simplified, degraded or omitted and why, any template-extension requests, what you could not fix, and the final
`blk check` and `blk metrics` output.
"""

STRUCT = {
    "in": "floor, every wall and the ceiling are continuous where observed; door openings with evidence stay open "
          "(walls carry them as holes); no fake walls to close a room; floors / ceilings not extrapolated outside the room.",
    "out": "road / sidewalk / ground are connected regions (one entity per class and surface layer, holes allowed, "
           "slope kept) with no holes where the sensor sees ground; curbs and markings as such; buildings as entities.",
    "air": "the terrain is a continuous surface (surface_patch / slab_chain) without holes; roads cover the visible "
           "roads, no more; buildings are footprint extrusions; far background without distance evidence goes to backdrop.",
}


def render(pk, budget=200):
    ds = pk.ds
    struct = STRUCT["air"] if ds == "dronescapes" else STRUCT["in"] if ds in ("ca1m", "scannetpp") else STRUCT["out"]
    extra = ""
    if ds in ("dl3dv", "spatialvid"):
        extra = ("NOTE: relative-scale scene without any sensor: scale_mode 'relative', no metre thresholds; blk metrics "
                 "compares with PSEUDO depth only (gross-error hint). Build from the photos, cameras and the rules.\n")
    elif ds == "dronescapes":
        extra = "NOTE: aerial scene without laser: the sensor depth and points are the dataset's SfM reconstruction.\n"
    return TASK.format(key=pk.key, kind=KIND[ds], nf=len(pk.G), nkey=len(pk.key_frames), points=pk.points_info["file"],
                       sensor=pk.sensor["desc"] + " — " + pk.sensor["status"],
                       pseudo_note=" (here: PSEUDO depth)" if ds in ("dl3dv", "spatialvid") else "",
                       struct=struct, extra=extra, budget=budget)
