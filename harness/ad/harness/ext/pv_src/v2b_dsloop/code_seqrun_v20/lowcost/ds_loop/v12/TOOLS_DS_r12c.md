
## HARNESS TOOLS (R12) - the reference pipeline's own tools, called through the `tmpl` function tool
The reference scenes were finished by a harness: several building candidates per scene, one fixed check chain for every candidate, a
per-scene choice, then one fixed post chain whose steps are skipped one by one when they make things worse. You get the SAME tools; YOU do
the per-scene judging (look at the frames and photos, compare numbers, decide). They run outside the sandbox on your work dir (scene.json
in, tmpl/r12/ out), never read any reference answer, and do not count as blk calls. Every command ends with one line `TMPL_<CMD> OK|FAIL ...`.

Commands (one command line per `tmpl` call):
- `begin`                       freeze scene.json -> tmpl/base.json. Candidates are built from and merged onto this base: run it again after
                                you edit scene.json, otherwise the candidates are STALE (`adopt` refuses them).
- `cand own|fp2|fp3|fp4 [--from own|fp2]`   building candidate from YOUR scene:
    own = your buildings as they are; fp2 = facade rules (depth from LiDAR / map / street-type prior, walls kept apart);
    fp3 = one LoD1 solid per building unit (OSM footprints on nuScenes), built on fp2; fp4 = 2-D arrangement + graph cut over LiDAR
    facades / map edges / your footprints, built on fp2. (fp2 is built once automatically.)  Then the reference ingest chain:
    road_clip (no inferred / far volume in the carriageway or the drive corridor) -> traj_clip (buildings give way to every GT vehicle /
    cyclist / ego box) -> road_clip -> road_clip_all -> merged onto tmpl/base.json (only the buildings change) -> checks.
    Prints: building count, merge status, trajectory violations, hard items (thin3 + floating + tilted + over), check_all gates. ~1 min.
    R12C: when the merge FAILs ONLY because the new buildings swallow your trees (crown_cap / trunk_inside), the reference's
    tree_yield_post moves / shrinks those trees and the merge status becomes `ok_ty` (ranked like ok; on equal trajectory violations + hard items a plain-ok candidate goes first); duplicate ids in your scene.json
    are renamed (<id>_dupN) before the candidate is built.
- `ruleadopt cand|post`         adopt the zero-token rule choice (cand: first row of `cands`; post: the `postab` choice, post/ty if no
                                set is <= ty); the R12C harness runs it after its pre-runs, so the rule choice is the default.
- `cands`                       table of all candidates in the reference pick order (merge FAIL last -> trajectory violations -> hard
                                items -> building OOB_ROAD gate -> THIN -> V3D_601 -> thin3 -> fins+floating+tilted). Zero-token ranking only.
- `top own,fp3,fp4`             top-down plan of the candidates side by side -> tmpl/r12/top_<names>.png (view_image it).
- `adopt NAME`                  scene.json <- candidate NAME (or `post/<SUB>`, `clip`); old scene.json kept in tmpl/_old/. Then `begin` again
                                before any other candidate work.
- `clip [--steps road,traj,road,rca]`   only the clip chain on scene.json -> tmpl/r12/clip/scene.json (+ checks); `adopt clip`.
- `post [--skip R,..]`          the reference post chain on scene.json: merge self-test -> tree_yield_post (trees give way to buildings) ->
                                f16_post steps A tree crowns cut to the LiDAR envelope / bare trees, B tree yield, T vehicles yield to
                                fences, C building bottoms extended to the nearest ground, F cyclists, E floating objects landed, H ground
                                apron, G ground patches below LiDAR, K inferred paper-thin sheets removed, D interpenetration re-check
                                (R road extension is always skipped, as in the reference). Prints the four items vs the ty baseline.
- `postab [--sets "R;R,C;R,K;R,H;R,G;R,G,H;R,C,H;R,H,K"]`   the reference rule "a step that makes check_all gates / trajectory violations / hard items /
                                registry gate hits WORSE than ty is skipped alone; among the sets with all four <= ty take the one that
                                skips the fewest steps": runs every set, prints the table and the rule's choice -> `adopt post/ab_<set>`; when no set is <= ty: `adopt post/ty` (tree_yield only, as the reference did).
- `check [FILE]`                check_all (incl. F16_* classes) + strict trajectory replay + building hard items on FILE (default scene.json).
- `registry [FILE]`             defect registry class-wide counts (the user's 40+ named defect classes: paper buildings, comb fins,
                                floating objects, ground holes / fans, old block cars, lamp heads off the pole, ...).

Recommended flow (STAGES say where; in R12B the harness PRE-RUNS the candidate pass when the shape stage opens and `postab` when
the final stage opens - the outputs are in the stage handoff, you judge and adopt):
1. buildings stage, after your own facades / skyline: `begin` -> `cand own` -> `cand fp3` -> `cand fp4` -> `cands` -> `top own,fp3,fp4`
   + view_image -> for the 2 best rows: `./blk view tmpl/r12/cand/<n>/scene.json <f> -o cand_<n>_<f>.png` on 2-3 frames where they
   differ + view_images next to the photos (frames/) -> `./blk metrics tmpl/r12/cand/<n>/scene.json` for their err_c ->
   choose per scene: `adopt <n>` or keep your own. Write the choice + evidence (table row, frames, err_c) to decisions.jsonl.
   Judge by the photos: a candidate that invents volume the photo does not show, cuts a facade the photo shows, or turns walls / fences
   into buildings loses even if its numbers are better. Never adopt a merge-FAIL candidate while an ok one exists.
2. final stage, before the 16-frame walk: `post` -> if "worse than ty: none" `adopt post/p_R`, else `postab` -> adopt the rule choice
   (or nothing if no set is <= ty) -> `check` + `registry` -> fix what is cheap and real (look at the frames first) -> if you edit
   objects after the post, run `post` again -> walk, metrics, ad, NOTES, finish.
Do not sweep: one candidate pass, one post pass (+ postab), re-run only after a real change.
