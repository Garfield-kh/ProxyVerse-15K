<!-- STAGES_R12C.md (round 12, variant C) = STAGES_R12B.md with the shape / final decisions rewritten: the harness pre-runs
     end with `tmpl ruleadopt` (the zero-token rule choice is already adopted when the stage opens); budgets unchanged.
     STAGES_R12B.md (round 12, variant B) = STAGES_R12A.md with the R12 candidate pass moved out of the buildings budget (harness
     pre-run when the shape stage opens, DS judges + adopts at the start of shape) and postab pre-run when the final stage opens (DS adopts
     the rule choice first); budgets trees 35/20 -> 40/22, buildings 60/30 -> 55/30, shape 25/14 -> 38/18, final 55/30 -> 42/26 (295 calls / 176 blk;
     final cut because R12A spent ~all of it on walk + NOTES, two independent reviews both proposed moving it to the fixing stages).
     STAGES_R12A.md (round 12, variant A) = STAGES_R5.md + R12 candidate pass in the buildings stage + R12 post pass in the final stage
     (FINAL121 harness tools through `tmpl`, v12/TOOLS_DS_r12.md); budgets ground 65/40->60/38, buildings 50/30->60/30, shape 30/16->25/14,
     final 45/30->55/30 (295 calls / 172 blk). Everything else verbatim.
     STAGES_R5.md (r5 candidate R5S): stage file for ds_agent_r5.py (LC_STAGED=1, LC_STAGES=STAGES_R5.md), built from the Astra
     workflow template r5/WORKFLOW_TEMPLATE.md (P0-P8, distilled from 72 Astra dev/reserve sessions; @tmpl Px pastes its section, the
     Chinese statistics lines are dropped) + the R1B playbook (METHOD_R1B.md / SNIPPETS_R1B.md via @method / @snippets) for the numbers
     the template only references. astra_lib/ is in the work dir and LIB_API.md is in the system prompt (LC_LIBAPI=r5/LIB_API.md).
     Convention (see ds_agent_r5.py):  ## COMMON  /  ## STAGE <name> calls=N blk=N effort=E check=SPEC retry=R
       check SPEC tokens: metrics | ad:<items> | gate | frag | sil | eave | objalarm | final ; AD items a outlines, b paint, c ground height,
       d poles, e volumes, f road flatness.
     r5int 13:3x: paint_poles no longer checks objalarm (obj_alarm also reports TREE alarms; the smoke model acknowledged 32 of them as
     "deferred", and those stale acks then satisfied the trees-stage check).
     Budgets: 285 model calls / 166 blk calls over 7 stages (+ ~2 blk per harness stage check) - inside the global caps 300 calls / 200 blk /
     4 h wall. Template order: ground with paint + poles seated on it first (66/72 Astra sessions), trees, buildings + skyline, shape pass, walk. -->

## COMMON
This is the gold-standard blockout task for a driving clip (waymo / nuscenes). The text below is (1) the overall shape of how the expert
(Astra) worked on 72 such scenes, (2) the parts of the expert playbook that hold in EVERY stage, (3) scene-type branches. Function names
refer to astra_lib (LIB_API.md below); a step marked "(not in lib)" must be coded by hand; when a library function fails or returns
None, follow the "Without the function" steps of the stage text - never replace missing evidence by a default.
Organise code BY ROUND (round1.py, round2.py ...; each <= ~80 lines that call library functions with explicit arguments and only touch the
objects of this round), not as one big script you patch with string replacements and re-run from scratch.
@tmpl Overall
@method 0.A 0.B 0.5 1.7
@tmpl Scene-type

## STAGE opening calls=20 blk=8 effort=max check=metrics+ad
Goal of this stage: know the scene before writing anything; NO edits to scene.json (except the schema cleaning of 0.1 if the start does not
load). Run the baseline `./blk metrics` + `./blk ad`, `python sil_check.py check scene.json > sil_start.txt`, look at all 16 key-frame
photos as one contact sheet and 3 `./blk view`s, and try `import astra_lib as AL; sc = AL.common.Scene('.')` once (print sc.dataset,
len(sc.key_frames), which layers exist). Write PLAN.md: scene type (urban / suburban / highway / intersection, day / dusk / night, static
camera, tree-heavy, palms), what the street contains per side, the gate table (err_c, hole vs TASK.md targets, AD a-f), the failure table,
and a short plan for the later stages (ground+paint+poles, trees, buildings+skyline, shape, walk).
@tmpl P0
@method 0.1 0.4 1.1
@snippets S0 D1 S3

## STAGE ground calls=60 blk=38 effort=high check=metrics+ad:acf
Goal of this stage: the ground as one continuous surface of road / sidewalk / curb / terrain pieces sharing edges, built once from the
library (GR.class_masks -> GR.fit_class_fields -> GR.triangulate_ground + GR.curb_strips), then fixed LOCALLY where AD (a) / (c) / (f) or a
photo shows a defect (refit the bad cells, do not sweep global grid sizes or smoothing weights). AD (a), (c), (f) must PASS and the largest
ground holes must be closed. Keep your final ground objects in a file (e.g. ground_objs.json) - later stages seat paint / trees / poles on
GR.Surface(ground objects). Do not touch buildings, trees or poles here except deleting a start box that wrongly covers the road.
@tmpl P1
@method 0.2 1.2
@snippets D10 T1 T2 T5

## STAGE paint_poles calls=40 blk=22 effort=high check=metrics+ad:bd
Goal of this stage: what stands or lies on the new ground and is defined by the map / LiDAR: lane lines and crosswalks draped on the road
(AD (b) PASS; PA.map_line_strips / PA.crosswalk_stripes / PA.reseat_paint; dashes only where the map type or the photo says so) and every
supported LiDAR pole cluster covered by a pole / lamp / sign / signal standing on the ground (AD (d) PASS; PO.build_poles keeps all start
poles, PO.absorb_signs, PO.raise_to_photo_top, SG.attach_signal_heads / SG.overhead_signals; lamp arms only with photo evidence).
Run `python obj_alarm.py scene.json` and fix the POLE alarms (tree alarms belong to the next stage - do NOT acknowledge them here).
@tmpl P5
@tmpl P4
@method 1.5 1.4
@snippets D6 D9 F4 F6 F14

## STAGE trees calls=40 blk=22 effort=high check=metrics+ad:c+objalarm
Goal of this stage: trees as individual trunk + crown objects standing on the ground (TR.vegetation_points -> TR.trunk_seeds -> TR.build_trees,
palms where the photo shows palms, TR.residual_vegetation for shrubs / hedges, TR.reanchor_trees onto the final ground surface), no crowns in
the road or in the photo sky, no duplicates with poles (PO.dedupe_poles_trees). `python obj_alarm.py scene.json` UNRESOLVED 0: fix each tree
alarm, or acknowledge it in alarm_ack.json only with photo / point evidence (frames, numbers); an ack that only says "deferred to a later
stage" is not valid - delete such entries first.
@tmpl P3
@snippets F3 F6b T4 SH3

## STAGE buildings calls=55 blk=30 effort=high check=metrics+ad:e+eave
Goal of this stage: near buildings as thin oriented facade extrusions from LiDAR / structure.json (BU.building_points, BU.facades_from_structure,
BU.facades_from_points, BU.merge_collinear, BU.facade_object, BU.audit_facades -> drop pass-through / floating ones), heights from the photo
eave line (`python eave_check.py audit scene.json` UNRESOLVED 0); then the far buildings / skyline the photos show beyond the LiDAR, as a
LIST: go through first / middle / last key frames, measure each visible far facade (FB.farbld_facades + FB.verify_seg, FB.photo_facade /
FB.facade_from_pixel_span with pixel numbers in the 1024-wide K space) and either build it or write why not in PLAN.md. AD (e) PASS.
R12 CANDIDATE PASS: NOT in this stage. When you call stage_done the harness builds the candidates itself (own = your buildings as
they are now, fp3, fp4, all through the reference clip chain) and hands you the table at the start of the shape stage - spend this
stage on your own near facades / skyline (they are also the seeds fp3 / fp4 are built from).
@tmpl P2
@tmpl P6
@method 1.3 1.9
@snippets D7 D8 T3 F10 F12 SH4

## STAGE shape calls=38 blk=18 effort=high check=metrics+ad:acf+frag+r12pick
R12 CANDIDATE DECISION (FIRST, before any shape work): the harness already ran `tmpl begin`, `tmpl cand own|fp3|fp4`, `tmpl cands`,
`tmpl top own,fp3,fp4` AND `tmpl ruleadopt cand` - scene.json is now the rule choice (first row of the cands order: merge FAIL last,
then trajectory violations, hard items, ...; merge `ok_ty` = your trees were moved / shrunk to give way, as the reference does after
its merge; it goes after a plain-ok candidate with the same violations / hard items) and tmpl/base.json is re-frozen.  Check it: view_image tmpl/r12/top_own_fp3_fp4.png, `./blk view scene.json <f>` on 2 frames
next to the photos.  KEEP it unless the photos clearly show the adopted buildings invent volume the photo does not show, cut a facade
the photo shows, or turn walls / fences into buildings; only then `tmpl adopt <other>` + `tmpl begin` and a decisions.jsonl line
containing r12_override with the frames.  Never go back to a merge-FAIL candidate.  Then `./blk metrics` + `./blk ad` (AD (e) must
still PASS) and the shape work.
Goal of this stage: what the photo shows but the laser barely sees (lamp arms, signal booms, shelters, fences, cabinets, bridges, static GT
vehicles) as few meaningful parts; no fragments (MI.fragments / MI.fix_fragments; `python sil_check.py frag scene.json` = 0); every static
object re-grounded on the FINAL ground (MI.reground; people keep their boxes); the ground items AD (a) / (c) / (f) must still PASS.
@tmpl P7
@method 1.8
@snippets SH1 SH2 SH5 SH6

## STAGE final calls=42 blk=26 effort=high check=final+r12post+r12postad retry=1
Goal of this stage: deliver. 16-frame walk on scene.json (one bash loop of `./blk view scene.json <f> -o walk/w_<f>.png` over the 16 key
frames + one view_images ["walk/*.png"]), the visual checklist with the fixes it shows (each fix = walk the changed frames again), then pick
the best version (PLAN.md / snapshots; never trade an AD PASS for err_c), run the final `./blk metrics` + `./blk ad` ON THE DELIVERED
scene.json, save them to final_metrics.txt / final_ad.txt, write NOTES.md (Chinese, sections from TASK.md, VISUAL CHECKLIST with frames)
and decisions.jsonl, and call finish. The harness runs the full check (metrics, AD a-f, gate, fragments, silhouette, eave + object alarms,
16-frame walk) at finish and rejects a finish that fails it.
R12 POST PASS (FIRST, before the walk): the harness already ran `tmpl postab` AND `tmpl ruleadopt post` - scene.json is now the
rule's post version (fewest skipped steps with all four items <= ty; post/ty when no set is).  `tmpl check` + `tmpl registry` and look
at 2-3 walk frames.  The post replaces many ground pieces by the reference's small ground patches and the harness then notes that the
GROUND changed - that is expected (the reference delivers it too): do NOT restore the pre-post scene for that, the object count or a
small err_c change.  If the frames show the post broke something real, fix that object (cheap) rather than dropping the post; if you
edit objects, run `tmpl postab` + `tmpl ruleadopt post` again.  Only if a fix is impossible: decisions.jsonl line with r12_reject +
frames.  The walk, final metrics / ad and NOTES are done on the post-processed scene.json.
@tmpl P8
@method 0.3 1.6 3
@snippets S1 S2
