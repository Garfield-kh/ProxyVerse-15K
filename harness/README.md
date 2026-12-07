# Gold-standard add-on

This folder adds the gold branch to the harness package and must be used together with the base harness (it is not
standalone). It has the same layout as the harness package (`outdoor/gold/`, `indoor/gold/`, `ad/gold/`).

```
<domain>/gold/src/       gold-branch sources, copied over $V2B_PROJ (mostly new files; a few shared files are the versions the gold runs used)
<domain>/gold/teacher/   teacher driver, prompts, tool kit, feedback and finish scripts
indoor/gold/start/       indoor gold start (mesh route)
ad/gold/up/              driving upstream (label pack of the whole sequence) and calibration
```

## Requirements

The gold branch runs on top of the harness package; it is not standalone. Before a run:

1. Unpack the harness package and finish its setup (`<domain>/README.md`): environment variables, conda environments,
   checkpoints, `$V2B_PROJ` with `<domain>/harness/src/` copied in.
2. `export V2B_RELEASE_LIB=<harness package>/outdoor/harness/lib` (shared helpers, used by every domain).
3. `export PV_EXT=<work>/ext` with the external checkouts of the harness package (`pv_src`).
4. Copy `<domain>/gold/src/` over `$V2B_PROJ`.

Then follow `<domain>/gold/teacher/README.md`. The teacher is any coding-agent command line tool you run yourself
(`--teacher` or `TEACHER_CMD`); `teacher_run.py --dry` builds the work folder and the task text without an agent and
prints the start metrics, which is a quick check of the setup.

## Scene renderer

The driving gold folder also holds the scene renderer used for every proxy video: `gpu_render.py` rasterises the scene json
with PyTorch (GPU or CPU, no Blender), `people_patch.py` and `hd_patch.py` add posed people and building detail,
`render_gn.py` is the entry module, `tape_render.py` (with `pp_tape2.py`, `pp_tape.py`, `person_tape.py`) adds the facing tapes on
people and `vehicle_templates_v4.py` builds the vehicle templates. It needs only `torch`, `numpy`, `opencv-python` and
`ffmpeg`, not the base harness. `tools/ext_drive_edit/` uses it through:

```
G=<repo>/harness/ad/gold
export V2B_PROJ=$G/src V2B_HV=$G/hv
export PV_RENDER_GN_DIR=$G/src/code/blockout_gold/gold_seqrun_v20/gold_new
export PV_TAPE_DIR=$G/src/blockout/lowcost_v21/ds_loop_v22/g4/full/tape_v36
export PV_VT_DIR=$G/src/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl
```

## Samples

One sample per line, in https://huggingface.co/datasets/kehong/ProxyVerse-15K-data under `harness/gold_samples/`: raw
input (or where to download it), every intermediate step and the gold scene, with the numbers of each stage in its README.
