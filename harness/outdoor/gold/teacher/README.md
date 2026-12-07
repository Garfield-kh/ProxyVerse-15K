# Outdoor gold branch (`outdoor/gold/teacher/`)

The gold mode starts from the same initialization as the open-source mode and then hands the scene to a teacher: a
coding agent you run yourself (any agent command line tool), which repairs the automatic start scene over
three rounds under a fixed rule card, with renders, metrics and checks served from the compute machine.

```
raw clip -> shared initialization (outdoor/README.md steps 1-2: frames, upstream labels, base chain -> r11 scene)
         -> prep_gold.py            track stitch, static / dynamic checks, teacher brief
         -> teacher round 1         strict gate on the automatic start
         -> fb_gold.py              automatic round-2 items from the round-1 result
         -> teacher round 2         feedback round
         -> fb_gold.py --for-round 3
         -> teacher round 3         targeted repair (vehicles, people, ground, lane lines + the scan items)
         -> fin_gold.sh             vehicle kinematics, object tape, seal, render
```

The released gold scenes were made with the same teacher rounds plus further batch post-processing and human
review of rendered pages; a run of this branch gives a scene of the same kind, not the released file.

## Setup

1. Copy `outdoor/gold/src/` over `$V2B_PROJ` (it only adds files; nothing in `outdoor/harness/src/` is replaced).
2. Finish the shared initialization for the segment (`outdoor/README.md` steps 1-2) so that
   `$V2B_PROJ/data/_scout/walk5min/out/<TAG>/r11/scene.json` and the staging pack
   `$V2B_PROJ/data/_scout/walk5min/up/blockout/io/_staging/spatialvid_skt-<TAG>/` exist.
3. The teacher machine needs the agent CLI, `ssh` to the compute machine (or run everything on one machine), Python 3
   with numpy and opencv. The compute machine needs the environment of `outdoor/README.md` (`V2B_PROJ`, `PV_PY_MAIN`,
   `PV_PY_RGBD`, a GPU). Put those exports in a shell file and pass it with `--env`.

## Running one segment

On the compute machine (`TAG` = segment tag, `G` = `$V2B_PROJ/data/_scout/walk80_gold/gold/<TAG>`):

```
GPU=0 python prep_gold.py TAG
```

On the teacher machine, one round at a time (each round needs a fresh `--work` directory):

```
python teacher_run.py --key spatialvid_skt-TAG --round 1 --start G/stitch.json --brief G/brief \
    --out OUT/r1 --work WORK/r1 --host HOST --env ENV_SH --gpu 0
```

Then on the compute machine `GPU=0 python fb_gold.py TAG OUT/r1` (writes `G/fb2/`), and

```
python teacher_run.py --key spatialvid_skt-TAG --round 2 --start G/fb2/scene_prev.json --brief G/fb2/brief \
    --items G/fb2/items.json --prev OUT/r1 --out OUT/r2 --work WORK/r2 --host HOST --env ENV_SH --gpu 0
```

Round 3 the same way with `fb_gold.py TAG OUT/r2 --for-round 3` (writes `G/fb3/`) and `--round 3 --start
G/fb3/scene_prev.json --brief G/fb3/brief --items G/fb3/items.json --prev OUT/r2`. Finish with

```
GPU=0 bash fin_gold.sh OUT/r3 G/final TAG
```

`G/final/scene.json` is the gold scene, `G/final/view/render/blockout_full.mp4` its video.

## What the teacher gets

- A work directory with the photos (`frames/`, `newlabels/frames_all/`), cameras, pseudo-depth points, the label
  layers of the staging pack (`newlabels/`), the start scene (`scene_auto.json`, copied to `scene.json`), the brief
  (`brief/SUMMARY.md`, `brief/DEFECTS.md`, key frames), `FORMAT.md`, the `q` query tool and the `blk` client.
- `TASK.md` filled from `prompts/`: the rule card (ground, buildings, trees, people, vehicles, facades, no invented
  defaults), the visual checklist, the GOLD v4 standard (static completeness > accuracy > dynamics > detail), the
  working rules (coverage ledger, rounds, decisions.jsonl, revert a round that makes a check worse) and the round's
  gate or feedback items.
- `blk view | metrics | top | list | ad` answered by the tool server: renders against the photos, held-out
  referee depth error (err_c / AbsRel / hole), the outdoor checklist items R01-R16 and the coverage items R30-R33.

The driver starts the agent command in the work directory and stops it after `--minutes` of wall time (rounds 1-2: 90,
round 3: 40). Sandboxing is the agent command's job: run it with the work directory as its only writable root and no
network access. The gold samples were made with a cap of 150 (rounds 1-2) / 120 (round 3) shell executions per round,
which a local adapter enforced; `--execs` is passed to such an adapter and has no effect in the generic one.

## Gates

- Round 1: err_c at least 25 % below the start and at most the absolute limit, hole at most
  min(max(0.005, start / 3), absolute limit), at least 3 logged rounds, every `blk ad` item passes. Absolute limits
  (`--abs-gate`, default 0.1606 / 0.0668) are the 90th percentiles of earlier gold segments.
- Rounds 2 and 3: not worse than the start (err_c, hole, compared at the 4 decimals the server reports; hole must improve when it is above the absolute limit),
  items that pass at the start keep passing.

`OUT/<round>/phase.json` records the gate, the items, the agent sessions and the number of `blk` calls;
`OUT/<round>/final/` holds the delivered scene, NOTES.md, decisions.jsonl and per-round scene snapshots.

## Sample run (Sekai walking clip wbx200850)

Start = the shared automatic start (open-source walking chain r11 + track stitch) of the same clip, rerun from the raw video.

| stage | err_c | hole | gate |
|---|---|---|---|
| start | 0.1482 | 0.0279 | |
| round 1 | 0.0852 | 0.0094 | err_c pass; hole target 0.0093 missed by 0.0001 -> feedback item of round 2 |
| round 2 (17 items) | 0.0816 | 0.0089 | pass |
| round 3 (15 items) | 0.0813 | 0.0084 | pass |

`fin_gold.sh` output: `final/scene.json` (gold scene) and `final/view/render/blockout_full.mp4`.

The walking clips come from Sekai. `spatialvid_skt-` in keys and paths, and "SpatialVID format" in the task text, are internal historical names of the walking-video package format. All intermediates of this run are in the gold sample `walk_wbx200850` (https://huggingface.co/datasets/kehong/ProxyVerse-15K-data, `harness/gold_samples/`).
