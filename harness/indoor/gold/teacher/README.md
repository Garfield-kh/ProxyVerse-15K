# Indoor gold standard (Nymeria): from raw recordings to the gold scene

The chain that produced the indoor gold scenes, run end to end on one sample: the 62 s window `nym_Loc04_g42epvf` of the
Nymeria sequence `20230609_s0_angela_harrell_act2_42epvf` (location Loc_04, the same raw sequence as the open-source sample).
Every step was rerun on the sample in a fresh folder; its intermediates are in the gold sample `nym_Loc04_g42epvf` (https://huggingface.co/datasets/kehong/ProxyVerse-15K-data, `harness/gold_samples/`).

The gold branch has its own start (the mesh route below); it does not start from the open-source indoor init.

Environment: the variables of `../../README.md` plus `PV_PY_RGBD` (depth / structure), `PV_PY_V2B_PHMR` (PromptHMR people),
`PV_PY_SAM3`, a Qwen-VL endpoint (`V2B_QWEN_VL_BASE`, model `V2B_QWEN_VL_MODEL`, default `qwen3-vl-30b`) for the scene
description, and `ffmpeg` on `PATH`. Checkouts / weights: MoGe-2, PromptHMR (`$V2B_PROJ/third_party/PromptHMR`, SMPL-X and
GVHMR body models under `$V2B_PROJ/ckpt`), SAM3.

Raw input: `$V2B_PROJ/data/nymeria/raw/<seq>/` with `metadata`, `recording_head.zip` and `preview_rgb.mp4` for the sequence,
and `metadata` + `recording_head.zip` for every other recording of the location (19 recordings for Loc_04, about 16 GB; the sample lists them in
`input/OTHER_RECORDINGS.md`). The whole-house points of all recordings build the room shell.

### Location manifest for a raw rebuild

Create `$V2B_PROJ/code/blockout_gold/indoor_v30/add60/structure/locs.json` before running the shell step. Set
`locs.Loc_04` to the full list of recording directory names for the location, including the selected sequence. Set
`main.Loc_04` to the recording that defines the reference coordinate frame. It must appear in that list. For the sample
use the recording ending in `_5adv12` as reference and the one ending in `_42epvf` as the selected sequence.

For example, with the 19 recording names in a plain text file (one name per line), run this from the structure directory
in a fresh project. The example refuses to overwrite an existing manifest.

```sh
python3 - recordings.txt <<'PY'
import json, sys
names = [line.strip() for line in open(sys.argv[1]) if line.strip()]
assert len(set(names)) == len(names) == 19
ref, = [n for n in names if n.endswith("_5adv12")]
assert any(n.endswith("_42epvf") for n in names)
with open("locs.json", "x") as f:
    json.dump({"locs": {"Loc_04": names}, "main": {"Loc_04": ref}}, f)
PY
```

The prepared scene in the existing sample archive can also be used to start directly at the teacher stage.

## 1. Start scene (`start/nym_gold_start.sh`)

```
GPU=0 bash nym_gold_start.sh nym_Loc04_g42epvf 20230609_s0_angela_harrell_act2_42epvf Loc_04 auto
```

| step | script (under `code/blockout_gold/indoor_v30`) | output |
|---|---|---|
| frame-time alignment | `nymeria/nym_align.py SEQ` | `nymeria_work/raw/SEQ/align.json` |
| window screening | `nymeria/nym_select.py SEQ` | `windows.json` (best 62 s window) |
| window frames / cameras / points | `nymeria/nym_prep.py` | `nymeria_work/segs/KEY` |
| mesh chain | `nymeria/run_chain.sh` (MoGe-2 depth scaled by MPS points, TSDF structure, SAM3 objects -> templates, PromptHMR people, material pack, conversion) | `gold/_pkgs/KEY`, `blk_auto.json` |
| whole-house points | `add60/prep_loc_a60.sh` / `add60/structure/st_prep.py` | `nymeria_work/struct/LOC` |
| observer head track | `nymeria/nym_observer.py` (only when the observer recording exists) | |
| people layer | `humans/hp_detect.py`, `nymeria/phmr_nym_v2.sh`, `nymeria/nym_humans_v2.py` | PromptHMR v2 people |
| room shell | `add60/structure/st_run.sh` | walls / floor / ceiling |
| merge | `dev10/merge_layers_d10.py` | `gold/starts/KEY/init_scene.json` |
| start entry | `add60/desc_nym_a60.py` (Qwen-VL scene description), `add60/nym_entry_a60.py` | `gold/starts/KEY/start_entry.json` |

## 2. Teacher rounds (`teacher/teacher_run.py --domain indoor`)

```
python teacher_run.py --domain indoor --key KEY --round 1 --start $G/starts/KEY/init_scene.json --note-json $G/starts/KEY/start_entry.json \
    --out OUT/r1 --work WORK/r1 --host HOST --env ENV_SH --gpu 0
GPU=0 python fb_gold_in.py KEY OUT/r1          # indoor checks W200-W207 with their automatic fixes -> items.json, scene_prev.json
python teacher_run.py --domain indoor --key KEY --round 2 --start $G/fb/KEY/scene_prev.json --items $G/fb/KEY/items.json \
    --prev OUT/r1 --note-json $G/starts/KEY/start_entry.json --out OUT/r2 --work WORK/r2 --host HOST --env ENV_SH --gpu 0
```

(`G = $V2B_PROJ/data/indoor_v30/gold`.) Round 1: err_c at least 25 % below the start, hole <= max(0.005, start / 3), every
check item (R01-R16) passes, at least 3 logged rounds. Round 2: the feedback items (failing checks, gate misses, W200-W207
findings), not worse than round 1, nothing that passed may fail.

## 3. Finish (`teacher/fin_gold_in.sh`)

```
GPU=0 bash fin_gold_in.sh KEY OUT/r1 OUT/r2 $G/final/KEY
```

`$G/final/KEY/scene.json` is the gold scene; `row.mp4` shows photo | start | round 1 | round 2 | orbit; `chk/` holds the
indoor checks of the gold scene (report).

## Sample run (nym_Loc04_g42epvf)

| stage | err_c | hole | notes |
|---|---|---|---|
| start | 0.5910 | 0.0296 | 65 objects, 3 people, room shell 43 parts |
| round 1 | 0.2245 | 0.0 | all checks pass |
| round 2 | 0.2245 | 0.0 | 2 items (two isolated walls, W200) fixed; all checks pass |
| finish | | | indoor checks: no feedback item |
