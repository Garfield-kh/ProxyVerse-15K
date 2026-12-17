# Indoor harness (`indoor/`)

Builds the indoor proxy scenes for Nymeria egocentric recordings. See `../README.md` for the DeepSeek relay and the
Qwen server.

- `harness/` production pipeline: `bin/` (configure + code links), `src/` (code), `env.sh.example`,
  `config.example.yaml`.
- `delta/` additional production files (clean re-render of the training clips).
- `gold/` code that converts and checks the gold scenes (the gold annotations themselves were produced separately and
  are released with the dataset).

## Prepared inputs

The Nymeria open-model pipeline uses a starting scene and same-home references. The Gold window g42epvf and the open-model target m42epvf have separate keys. For a target KEY the required layout includes

~~~
V2B_START_DIR/
  _full/<batch>/target.txt          first field is KEY
  _full/<batch>/post/goldhelp.json
  _full/<batch>/goldhelp.json
  _full/<batch>/gh_log.json
  _home/switch_homes.json
HOME_PRIOR_DIR/
  _pkgs/<KEY>/MANIFEST.json
  _pkgs/<KEY>/materials/
  _pkgs/<KEY>/referee/
~~~

Supply the corresponding home scenes, references, images, cameras, meshes and depth files. The standard package location for later steps is $V2B_PROJ/data/indoor_v30/gold/_pkgs. The repository does not include a converter for creating all these priors from raw video.

To stage the code run `python3 harness/setup_project.py indoor "$RUN"` from the repository root. Set V2B_PROJ to $RUN/proj, V2B_HV to $RUN/hv and V2B_RELEASE_LIB to the absolute harness/shared directory. The helper links the production sources first and adds missing Gold files without replacing those links. Keep the checkout in place.

## Setup

```
cd indoor/harness
cp env.sh.example env.sh        # or: cp config.example.yaml config.yaml; python3 bin/configure.py config.yaml > env.sh
$EDITOR env.sh                  # work roots, conda root, relay / Qwen endpoints, optional prior inputs
. ./env.sh
python3 bin/link_code.py        # makes the code visible at the paths the stage scripts compose ($V2B_HV, $V2B_PROJ/code)
```

The base perception step also requires the Mask2Former COCO panoptic checkpoint at
`$V2B_PROJ/ckpt/m2f_coco_panoptic/` (processor configuration, model configuration and weights).
Provide your downloaded checkpoint at this location before running the base chain; a read-only
link to an existing local checkpoint is sufficient. `PV_CKPT` does not override this particular
path. The input package supplies the normalized frames, cameras and estimated mesh; the fresh
work root computes its own panoptic maps, mesh depth and instance base.

## Chain

Paths are relative to `harness/src/hv/help9/` unless noted.

0. Build the base and run the DeepSeek decision chain first:
   `R8/batch/run13n.sh KEY GPU fwd`. This calls the packaged `base13.sh` / `prep13.py`,
   uses the configured prior inputs, then writes the per-recording `final_class.json` consumed
   by the following stage. A fresh work root must not start with the post-decision chain.
   Before step 1, make the frame-time alignment of the recording's sequence: the people windows read
   `$V2B_PROJ/data/indoor_v30/nymeria_work/raw/SEQ/align.json` (SEQ = the Nymeria sequence of KEY). It comes from the gold
   package: place `gold/src/` under `$V2B_PROJ` (as for the gold branch), then in
   `$V2B_PROJ/code/blockout_gold/indoor_v30/nymeria` run `CUDA_VISIBLE_DEVICES= $PV_PY_RGBD nym_align.py SEQ` (about 1 min).
1. Batch post-decide chain per recording: `R8/batch/kdrv.sh KEY GPU` (people -> window scenes -> mirror / duplicate /
   seat / occlusion fixes -> static fixes -> render jobs; one line per step in `R8/prod_batch.log`), GPU lanes
   `R8/batch/glane.sh GPU`, base chain `R8/batch/run13n.sh`; people windows `d22/ppw.sh KEY T0 T1 GPU`,
   `d22/full.sh KEY`; harvest `R8/pfre3.sh PART NPART`.
2. Per-window repair chain: `R8/fix_v38/full_v40/chainJ.py WIN [--gpu N]` with the steps in
   `R8/fix_v38/full_v40/steps8b/` and `R8/fix_v38/integ/steps/`; seams per recording `R8/fix_v38/full_v40/seampassJ.py`. Then render every window and the review
   film of the recording: `R8/fix_v38/full_v40/rendJ.sh KEY GPU [GPU...]` (`rwinJ.sh` per window -> `full_v40/rend/WIN/final.mp4`,
   `orbJ.sh` orbit cell, `mkfilmJ.sh` -> `full_v40/film/KEY.mp4`); step 3 (`refine_roll.sh ... film`) needs these files.
3. Refinement rolls: `R8/fix_v38/refine_v41/refine_roll.sh MODE STEP [ARGS]` with guard `refine_v41/guard.py`,
   size fix `refine_v41/sizeS/`, TV / mirror ghosts `refine_v41/tvghost/`, ghost people `refine_v41/ghost_v42/code/`,
   hands `refine_v41/handfix4/`, big objects `refine_v41/bigobj/`, wobble `refine_v41/wobfix.py`.
4. Fix classes used by the chains: `R8/fix_v38/bigobj/`, `fb_v40/` (near field, seams), `fix2_hand/` (wearer hand and
   phone layer), `fix2_obj/`, `fix2_people/`, `fragdiag/`, `h2_people/` (missing people).
5. Clean re-render of the training clips (no labels): `delta/hv/clean_v43/code/mk_manifest.py KEY` (current clip per window
   after steps 2-3 -> `clean_v43/manifest.tsv`, `order.txt`), then `lane_clean7.sh "GPU..." clean_v43/order.txt`
   (`rwin_clean_fast2.sh`, `render_person_sw_nolabel_fast.py`), `verify_all.py`, `scene_track.py`.
   `mk_clean_table2.py` (release table) also reads `p2v_pairs_v42.tsv` and `tier_v2.tsv` of the released dataset,
   which no step here produces.

## Notes

- `V2B_EXTRA_GT_ROOT` (optional) adds an extra ground-truth root for the gold renderer in `gold/common/`.
- The released Nymeria scenes were built with the prior inputs `HOME_PRIOR_DIR` and `V2B_START_DIR`;
  `HOME_PRIOR_REPAIRED` is optional (see `env.sh.example`). They point to gold products released with the dataset.

The fresh Nymeria people layer needs raw recording video and MPS inputs under
`$V2B_PROJ/data/nymeria/raw/`, the PromptHMR and GVHMR dependency trees under
`$V2B_PROJ/third_party/`, and the SAM3 checkout at `$V2B_PROJ/gitclone/JOSH/third_party/sam3`.
Provide the configured `main`, `v2b_phmr` and `v2b_josh` Python environments under
`$V2B_CONDA/envs/`. The SAM3 checkpoint is read from `$PV_CKPT/sam3/sam3.pt`, else from the snapshots under `$V2B_LOCAL/.cache/huggingface/hub/`;
PromptHMR caches are read under `$V2B_PROJ/data/_scout/humans_temporal_r2/_phmr_cache/`.
Keep generated caches and outputs inside the work root.
