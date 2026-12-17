# Driving with the open-model teacher

Use this directory for DeepSeek. Upstream scripts are in [gold/up](../../gold/up). See the [sample setup](../../../README.md) first. Reference numbers below describe the original Gold demonstration.

# Driving gold standard (nuScenes / Waymo): from raw data to the gold scene

This is the chain that produced the driving gold scenes, run end to end on one sample per dataset
(nuScenes `scene-0061`, Waymo `3644145307034257093_3000_400_3020_400`). Every step below was rerun on the sample in a
fresh folder; the intermediates of that run are in the gold samples (https://huggingface.co/datasets/kehong/ProxyVerse-15K-data, `harness/gold_samples/`), so each step can
be checked on its own. A single unattended rerun can leave one strict AD check failing, as in the sample tables (nuScenes `b`, lane markings; Waymo `c`, terrain heights); the released gold scenes had further human review.

Environment: the variables of `../../../README.md` (`V2B_PROJ`, `PV_EXT`, `PV_CKPT`, `PV_PY_*`, `FFMPEG`) plus

| variable | used by |
|---|---|
| `PV_PY_SAM3` | instance layer (`inst_ad.py`, `pipe_ad.py gpu`) |
| `PV_PY_V2B_HMR`, `PV_PY_V2B_HUMAN3R` | people layers (Multi-HMR, Human3R) |
| `PV_PY_RGBD` | pseudo depth, structure layer |
| `PV_PY_GT` | `conv_waymo_env.py` (needs scikit-image) |
| `ffmpeg` on `PATH` | converters and renderers (`export PATH=$(dirname $FFMPEG):$PATH`) |

External checkouts and weights: `$V2B_PROJ/gitclone/{multi-hmr, dinov2, Human3R}`, `$V2B_PROJ/ckpt/{multihmr, human3r, smplx}`,
`$PV_EXT/ext_models/third_party/sam3` with `$PV_CKPT/sam3/sam3.pt`, and the pseudo-depth models of `../../../README.md`.
Fixed calibration tables (inputs, not recomputed): `labels/_pose_v15/calib/calib.json` (pose v1) and
`labels/_pose_v2_v16/calib/calib_v2.json` (pose v2).

## 1. Shared upstream (label pack of the whole sequence)

The open-source driving branch and the gold branch start from the same sequence label pack.

### nuScenes (`up/nus_up*.sh`)

| step | command (from `code/...`) | output |
|---|---|---|
| raw -> scene dir | `common/scripts/conv_nuscenes.py --scene-name S --out data/_unused/gt_blockout/nuscenes/S` | frames, cameras, GT boxes |
| segmentation | `common/scripts/seg_nuscenes.py --scene-dir D` (+ `--finalize`) | `D/seg/` |
| pseudo depth | `pseudo/v2/lidar_pseudo.py nuscenes 0 1 S` | `$PV_EXT/ext_rgbd/data/pseudo_v2/nuscenes/S` |
| label pack stage A | `labelpack/adapter_nuscenes.py S` | `labels/nuscenes/S_c0`, `S_c1` |
| stage B (instances) | `labelpack/inst_ad.py accept nuscenes --clips S_c0,S_c1` | `inst/`, `objects.json` per clip |
| people v1 | `labelpack/pose/{inventory, pose_infer --hmin 130 --tmax 0.3, pose_post}.py` | `humans_pose.json` per clip |
| structure + link | `up/struct_link_ad.py nuscenes S` | `labels/nuscenes/_structure/S/structure.json`, clip `meta.structure` (+ ego-height rows) |
| ego-height correction | `labelpack/structure/zfix_clips_v16.py --apply S_c0 S_c1`, then `add_static_box_v16.py S_c0 S_c1` | corrected cameras / points / boxes / people; originals in `_prezfix_v16/` |
| people v2 | `labelpack/pose_v2/h3r_infer.py`, `pose_v2.py --stage inter`, `--stage write` | `humans_pose_v2.json` per clip |
| sequence build | `SEQRUN_OUT=labels/_seqrun_v19 SEQRUN_ZFIX=post labelpack/seqrun/build_seq.py nuscenes S` | `labels/_seqrun_v19/nuscenes/S` |
| instances, whole sequence | `seqrun/pipe_ad.py gpu --jobs J`, then `pipe_ad.py cpu --jobs J` | `inst_tc_v17/`, `objects_tc_v17.json` |
| finalize | `seqrun/finalize_seq.py nuscenes S` | cameras, frame map, `humans_pose.json`, `points_static.npz` |
| LiDAR post fix | `seqrun/post_lidar_fix.py --write nuscenes S`, `seqrun/points_after_lidar_fix.py nuscenes --jobs F` | occlusion-cropped GT instances, LiDAR-refitted static boxes |
| far buildings + semantic points | `seqrun/farbld_sem.py --ds nuscenes --seq S` | `objects_farbld_v2.json`, `points_static_sem.npz` |
| people v2, whole sequence | `seqrun/merge_humans_v2.py nuscenes S` | `humans_pose_v2.json` |
| QC | `seqrun/qc_seq.py nuscenes S` | `qc_seqrun.json` (4 gates) |

### Waymo (`up/way_up*.sh`)

Same as nuScenes with the Waymo converters in front and without the ego-height correction / static-box steps:
`conv_waymo.py --segment S --out D` -> `seg_nuscenes.py --scene-dir D` -> `conv_waymo_env.py --segment S --seg`
(GT LiDAR + LiDAR semantics; also writes the `data/waymo/_lidar_pts` cache) -> `waymo_map.py S` (frame-0 map record ->
`map.json`) -> pseudo depth -> `adapter_waymo.py S` -> stage B -> people v1 -> `struct_link_ad.py waymo S` -> people v2 ->
sequence steps as above with `waymo`.

## 2. Gold start (`code/blockout_gold/gold_seqrun_v20/v2far/prep_far.sh KEY`)

`seqpack3.py` (teacher package of the whole sequence + far-building layers + sequence people) -> `adref3.py` (AD reference:
map surfaces, lines, crosswalks, LiDAR ground) -> `init3.py --pipe far --install` (automatic start with the far-building
branch; people with A/B joints as kind human) -> `blockout/gold_seqrun_v20/v2far/KEY/init_scene.json`.
KEY = `nuscenes_scene-0061` / `waymo_<segment>`.

## 3. Teacher rounds (`teacher/teacher_run.py --domain driving`)

Round 1 (std): strict gate (err_c at least 25 % below the start, hole <= max(0.005, start / 3), at least 3 logged rounds),
driving rule card with the per-scene AD thresholds, visual checklist; every `blk ad` item must pass.

```
python teacher_run.py --domain driving --key KEY --round 1 --start $V2B_PROJ/blockout/gold_seqrun_v20/v2far/KEY/init_scene.json \
    --out OUT/r1 --work WORK/r1 --host HOST --env ENV_SH --gpu 0
GPU=0 python fb_gold_ad.py KEY OUT/r1          # failing AD items, gate miss, regression check -> items.json (or NO_FBFIX)
python teacher_run.py --domain driving --key KEY --round 2 --start OUT/r1/final/scene.json \
    --items $V2B_PROJ/blockout/gold_seqrun_v20/v2far/fb/KEY/items.json --prev OUT/r1 --out OUT/r2 --work WORK/r2 --host HOST --env ENV_SH --gpu 0
```

Round 2 (fbfix) changes only what the listed items need; the gate is "not worse than round 1" and every AD item passes.

### Open-model branch (DeepSeek as the teacher)

The same two rounds run with a DeepSeek agent instead of a coding-agent CLI. The agent comes with the driving harness
(`DL=$PV_WORK/ext/pv_src/v2b_dsloop/code_seqrun_v20/lowcost/ds_loop`, options in the docstring of `$DL/ds_teacher.py`):

```
export TEACHER_CMD="$PV_PY_MAIN $DL/ds_teacher.py" LC_API_URL=$V2B_DS_BASE/$(cat ticket.txt)/v1/chat/completions LC_NO_KEY=1 \
       LC_MIN_BALANCE=0 LC_MAX_CNY=3 LC_WALL_H=4 LC_TMPL_PY=$PV_PY_MAIN
DS_TEACHER_RUN=OUT/r1/ds_run $PV_PY_MAIN teacher_run.py --domain driving ... --execs 200 --minutes 240   # round 2 likewise
```

`LC_MAX_CNY` is the cost cap per round on the agent's own estimate: 3 when the relay passes the provider's cache-hit counts
(`dsfwd/dsfwd.py` with the official API does), 10 behind a relay that does not report cache hits (every prompt token then counts
as a miss). At the end of each round `teacher_run.py` repairs or drops malformed object boxes (`box_guard.py`, report
`OUT/rN/ds_run/box_guard.json` / `phase.json`).

`teacher_run.py` needs numpy and cv2 in its python (it stops at start otherwise). The agent runs its own shell commands,
so give them a sandbox that sees only the work directory:
- default: bubblewrap (`bwrap` with user namespaces);
- without bwrap: run `teacher_run.py` as root with `LC_SANDBOX=setpriv` (each run gets its own uid, its work directory is
  made 0700) and, where root cannot create a network namespace, also `LC_SETPRIV_USERNS=1`. Pass
  `--remote-prefix "runuser -u USER --"` so that the tool server, fb and fin keep running as your normal account. Put
  `--work` in a folder that uid can reach (not under a 0700 / 0710 home) and set `PV_CONDA_ROOT` to a copy of the
  `PV_PY_MAIN` environment it can read. Everything the agent must not read (other runs, gold scenes, other projects,
  a listable `/tmp`) must not be readable by other users;
- `LC_SANDBOX=userns` cuts the network only: the commands read every file of the account running the agent. Use it only
  under an account that sees nothing but its own work tree.

## 4. Finish: people on the GT boxes (`teacher/fin_gold_ad.sh`)

People layer of the sequence (`up/nus_adsmpl_up.sh`): `labels/_tc_v17b_ad_v22/<ds>/<seq>` mirror -> Human3R at sequence
level -> Multi-HMR hmin 40 (nuScenes: `tc_v17b_ad_v22/mh40_ad.py`; Waymo: `tc_v17b/mh40_tc_v17b.py`) ->
`tc_v17b_seq_v22/pose_tc_v17_seq.py` -> `tc_v17b_ad_v22/humans_tc_v17b_ad.py`.

```
GPU=0 bash fin_gold_ad.sh KEY OUT/r2/final/scene.json OUT/fin     # OUT/r1/... when no feedback round ran
```

`OUT/fin/ad_smpl/scene.json` is the gold scene; `OUT/fin/video/row.mp4` shows photo | delivered | gold.
